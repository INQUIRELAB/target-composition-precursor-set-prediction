"""Hash-verified loading of the canonical K=300 generator cohorts and target features.

Only the `train` and `validation` splits can be loaded. Every file is read through a
Python file object (so `ArtifactAccessMonitor` sees it), hashed and compared with the
frozen manifests before it is parsed.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import CanonicalConfig, rel
from .sequences import TokenSpec, encode_batch


class DataIntegrityError(RuntimeError):
    """A frozen artifact is missing, altered or misaligned."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_path(path: Path) -> Path:
    """Sibling .zip that may hold an .npy artifact (e.g. train_target_features.zip)."""
    return Path(path).with_suffix(".zip")


@contextmanager
def open_artifact(path: Path):
    """Open a frozen artifact for binary reading.

    An .npy artifact that is absent from disk is read in memory from the sibling .zip
    holding a member of the same name. Callers hash the decompressed bytes, so the
    frozen manifest digests apply unchanged.
    """
    path = Path(path)
    if path.is_file():
        with open(path, "rb") as handle:
            yield handle
        return
    archive = archive_path(path)
    if path.suffix != ".npy" or not archive.is_file():
        raise DataIntegrityError(f"missing artifact: {path}")
    try:
        bundle = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise DataIntegrityError(f"unreadable archive {archive}: {exc}") from exc
    with bundle:
        members = [n for n in bundle.namelist() if Path(n).name == path.name and "__MACOSX" not in n]
        if len(members) != 1:
            raise DataIntegrityError(f"{archive} must contain exactly one {path.name}")
        with bundle.open(members[0]) as handle:
            yield handle


def read_bytes(path: Path) -> bytes:
    with open_artifact(path) as handle:
        return handle.read()


def read_pinned(path: Path, sha256: str) -> bytes:
    data = read_bytes(path)
    actual = sha256_bytes(data)
    if actual != sha256:
        raise DataIntegrityError(f"{rel(path)} sha256 {actual} != frozen {sha256}")
    return data


def load_manifest(config: CanonicalConfig, key: str) -> dict:
    pinned = config.manifests[key]
    return json.loads(read_pinned(pinned.path, pinned.sha256))


def load_labels(config: CanonicalConfig) -> list[str]:
    """Composition keys of the frozen labels, position = label index."""
    data = json.loads(read_pinned(config.vocabulary.path, config.vocabulary.sha256))
    labels = data.get("labels")
    if data.get("k") != config.vocab_k or not isinstance(labels, list) or len(labels) != config.vocab_k:
        raise DataIntegrityError(f"{rel(config.vocabulary.path)} does not hold {config.vocab_k} labels")
    indices = [entry["index"] for entry in labels]
    if indices != list(range(config.vocab_k)):
        raise DataIntegrityError("label indices are not exactly 0..K-1 in file order")
    keys = [entry["composition_key"] for entry in labels]
    if len(set(keys)) != len(keys):
        raise DataIntegrityError("duplicate composition keys in the frozen vocabulary")
    return keys


def expected_split_hashes(config: CanonicalConfig, split: str) -> dict[str, str]:
    """Frozen sha256 of a split's cohort, feature and reaction-id files, keyed by role."""
    cohort_manifest = load_manifest(config, "generator_cohort")
    feature_manifest = load_manifest(config, "features")
    files = config.split(split)
    cohort = cohort_manifest["cohorts"][f"generator_{split}"]
    feats = feature_manifest["outputs"][f"{split}_features"]
    ids = feature_manifest["outputs"][f"{split}_reaction_ids"]
    for role, entry, path in (
        ("cohort", cohort, files.cohort),
        ("features", feats, files.features),
        ("reaction_ids", ids, files.reaction_ids),
    ):
        if entry["path"] != rel(path):
            raise DataIntegrityError(
                f"{split} {role}: configured {rel(path)} but the frozen manifest records {entry['path']}"
            )
        if role == "cohort" and entry["rows"] != files.rows:
            raise DataIntegrityError(f"{split}: manifest rows {entry['rows']} != configured {files.rows}")
    if feats["shape"] != [files.rows, config.feature_dim] or ids["shape"] != [files.rows]:
        raise DataIntegrityError(f"{split}: manifest feature/id shapes do not match the configuration")
    return {"cohort": cohort["sha256"], "features": feats["sha256"], "reaction_ids": ids["sha256"]}


@dataclass(frozen=True)
class SplitData:
    name: str
    reaction_ids: np.ndarray
    features: np.ndarray
    label_sets: tuple[tuple[int, ...], ...]
    sequences: np.ndarray
    file_sha256: dict[str, str]

    def __len__(self) -> int:
        return len(self.reaction_ids)

    def head(self, n: int) -> "SplitData":
        """First n rows in frozen cohort order (deterministic subset for smoke runs)."""
        if not 0 < n <= len(self):
            raise ValueError(f"cannot take {n} rows from {self.name} with {len(self)} rows")
        return SplitData(
            name=f"{self.name}[:{n}]",
            reaction_ids=self.reaction_ids[:n],
            features=self.features[:n],
            label_sets=self.label_sets[:n],
            sequences=self.sequences[:n],
            file_sha256=self.file_sha256,
        )


def _load_npy(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def load_split(config: CanonicalConfig, split: str, spec: TokenSpec) -> SplitData:
    files = config.split(split)
    if spec.num_labels != config.vocab_k or spec.max_total_length != config.max_total_length:
        raise DataIntegrityError("token spec does not match the configuration")
    hashes = expected_split_hashes(config, split)
    label_keys = load_labels(config)

    cohort = pd.read_parquet(io.BytesIO(read_pinned(files.cohort, hashes["cohort"])))
    features = _load_npy(read_pinned(files.features, hashes["features"]))
    ids = _load_npy(read_pinned(files.reaction_ids, hashes["reaction_ids"]))

    n = files.rows
    if len(cohort) != n or features.shape != (n, config.feature_dim) or ids.shape != (n,):
        raise DataIntegrityError(
            f"{split}: cohort rows {len(cohort)}, features {features.shape}, ids {ids.shape}; "
            f"expected {n} rows and {config.feature_dim} features"
        )
    if features.dtype != np.float32:
        raise DataIntegrityError(f"{split}: features dtype {features.dtype}, expected float32")
    if not np.isfinite(features).all():
        raise DataIntegrityError(f"{split}: features contain NaN or Inf")
    cohort_ids = cohort["reaction_id"].to_numpy(dtype=str)
    if not np.array_equal(cohort_ids, ids.astype(str)):
        first = int(np.flatnonzero(cohort_ids != ids.astype(str))[0])
        raise DataIntegrityError(
            f"{split}: reaction id mismatch at row {first}: cohort {cohort_ids[first]} vs features {ids[first]}"
        )
    if len(set(cohort_ids)) != n:
        raise DataIntegrityError(f"{split}: reaction ids are not unique")

    label_sets = []
    for row, (rid, indices, keys) in enumerate(
        zip(cohort_ids, cohort["label_indices_k300"], cohort["precursor_composition_keys"])
    ):
        indices = [int(i) for i in indices]
        if any(not 0 <= i < config.vocab_k for i in indices):
            raise DataIntegrityError(f"{split} row {row} ({rid}): label index outside 0..{config.vocab_k - 1}")
        if sorted(label_keys[i] for i in indices) != sorted(keys):
            raise DataIntegrityError(
                f"{split} row {row} ({rid}): labels {indices} do not map to precursors {list(keys)}"
            )
        label_sets.append(tuple(sorted(indices)))
    sequences = encode_batch(label_sets, spec)

    return SplitData(
        name=split,
        reaction_ids=cohort_ids,
        features=features,
        label_sets=tuple(label_sets),
        sequences=sequences,
        file_sha256=hashes,
    )


def assert_disjoint(*splits: SplitData) -> None:
    seen: dict[str, str] = {}
    for split in splits:
        for rid in split.reaction_ids:
            if rid in seen:
                raise DataIntegrityError(f"reaction {rid} appears in both {seen[rid]} and {split.name}")
            seen[rid] = split.name


class TargetCompositionDataset(Dataset):
    """Rows of (target features, full token sequence, row index) in frozen cohort order."""

    def __init__(self, split: SplitData):
        self.split = split

    @cached_property
    def _features(self) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.split.features))

    @cached_property
    def _sequences(self) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.split.sequences))

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, idx: int):
        return self._features[idx], self._sequences[idx], idx
