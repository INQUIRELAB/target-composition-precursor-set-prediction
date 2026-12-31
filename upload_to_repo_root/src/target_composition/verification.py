"""Preflight verification of the frozen canonical artifacts.

Runs in its own process, never inside training. Test artifacts are checked only by
sha256, parquet footer row counts and .npy headers; no test row or feature value is
parsed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import ROOT, CanonicalConfig, rel
from .data import load_manifest, open_artifact, read_pinned


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open_artifact(path) as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def npy_header(path: Path) -> tuple[list[int], str]:
    with open_artifact(path) as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"unsupported .npy version {version} in {path}")
    return list(shape), dtype.str


def parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


@dataclass
class Report:
    checks: list[dict] = field(default_factory=list)

    def check(self, name: str, expected, observed) -> None:
        self.checks.append(
            {"check": name, "expected": expected, "observed": observed, "passed": expected == observed}
        )

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c["passed"] for c in self.checks)

    def failures(self) -> list[dict]:
        return [c for c in self.checks if not c["passed"]]


def verify_frozen_artifacts(config: CanonicalConfig) -> Report:
    report = Report()
    for key, pinned in config.manifests.items():
        report.check(f"manifest sha256: {key}", pinned.sha256, sha256_file(pinned.path))
    report.check("vocabulary sha256", config.vocabulary.sha256, sha256_file(config.vocabulary.path))

    cohort = load_manifest(config, "generator_cohort")
    policy = load_manifest(config, "evaluation_policy")
    features = load_manifest(config, "features")
    split = load_manifest(config, "split")
    read_pinned(config.vocabulary.path, config.vocabulary.sha256)

    report.check("generator cohort manifest status", "frozen", cohort["status"])
    report.check("feature manifest status", "complete", features["status"])
    report.check("cohort manifest vocabulary sha256", config.vocabulary.sha256, cohort["inputs"]["labels"]["sha256"])
    report.check(
        "cohort manifest evaluation-policy sha256",
        config.manifests["evaluation_policy"].sha256,
        cohort["inputs"]["evaluation_policy"]["sha256"],
    )

    for name in ("train", "validation"):
        files = config.splits[name]
        entry = cohort["cohorts"][f"generator_{name}"]
        report.check(f"{name} generator cohort rows (manifest)", files.rows, entry["rows"])
        report.check(f"{name} generator cohort rows (parquet footer)", files.rows, parquet_rows(files.cohort))
        report.check(f"{name} generator cohort sha256", entry["sha256"], sha256_file(files.cohort))
        report.check(
            f"feature manifest input sha256 matches {name} cohort",
            entry["sha256"],
            features["inputs"][name]["sha256"],
        )

    report.check("evaluation policy version", config.expected["evaluation_policy_version"], policy["policy_version"])
    report.check("evaluation policy vocabulary sha256", config.vocabulary.sha256, policy["vocabulary"]["sha256"])
    test_path = ROOT / policy["primary_evaluation"]["path"]
    report.check("primary test rows (policy)", config.expected["primary_test_rows"], policy["primary_evaluation"]["n"])
    report.check("primary test rows (parquet footer)", config.expected["primary_test_rows"], parquet_rows(test_path))
    report.check("primary test sha256 (policy)", policy["primary_evaluation"]["sha256"], sha256_file(test_path))
    report.check(
        "primary test sha256 (policy split table = policy primary)",
        policy["primary_evaluation"]["sha256"],
        policy["splits"]["test"]["sha256"],
    )
    report.check(
        "primary test sha256 (feature manifest input = policy)",
        policy["primary_evaluation"]["sha256"],
        features["inputs"]["test"]["sha256"],
    )
    report.check("split manifest status", "complete", split["status"])
    report.check("primary test rows (split manifest)", config.expected["primary_test_rows"], split["outputs"]["test"]["rows"])
    report.check(
        "primary test sha256 (split manifest output = policy)",
        policy["primary_evaluation"]["sha256"],
        split["outputs"]["test"]["sha256"],
    )

    secondary = policy["secondary_analysis"]["cohorts"]
    for split_name, cohort_name, key in (
        ("test", "fully_iv", "test_fully_iv_k300_rows"),
        ("test", "oov", "test_oov_k300_rows"),
        ("validation", "fully_iv", "validation_fully_iv_k300_rows"),
    ):
        entry = secondary[split_name][cohort_name]
        path = ROOT / entry["path"]
        report.check(f"{split_name} {cohort_name} K=300 rows (policy)", config.expected[key], entry["rows"])
        report.check(f"{split_name} {cohort_name} K=300 rows (parquet footer)", config.expected[key], parquet_rows(path))
        report.check(f"{split_name} {cohort_name} K=300 sha256", entry["sha256"], sha256_file(path))
    report.check(
        "test Fully-IV + OOV = primary test",
        config.expected["primary_test_rows"],
        secondary["test"]["fully_iv"]["rows"] + secondary["test"]["oov"]["rows"],
    )
    report.check(
        "K=300 restricted ceiling = Fully-IV / primary",
        round(config.expected["test_fully_iv_k300_rows"] / config.expected["primary_test_rows"], 12),
        round(policy["model_capacity_ceilings"]["k300_restricted_models"]["max_primary_exact_match"], 12),
    )

    limits = policy["sequence_limits"]
    report.check("policy max sequence length incl. SOS/EOS", config.max_total_length, limits["max_sequence_length_including_sos_eos"])
    report.check("policy max precursor tokens", config.max_total_length - 2, limits["max_precursor_tokens"])
    report.check("cohort manifest max precursor tokens", config.max_total_length - 2, cohort["label_encoding"]["max_precursor_tokens"])

    report.check("feature dimension (manifest)", config.feature_dim, features["feature_definition"]["dimension"])
    expected_rows = {"train": config.splits["train"].rows, "validation": config.splits["validation"].rows,
                     "test": config.expected["primary_test_rows"]}
    for name, rows in expected_rows.items():
        for kind, shape, dtype in (
            ("features", [rows, config.feature_dim], "<f4"),
            ("reaction_ids", [rows], None),
        ):
            entry = features["outputs"][f"{name}_{kind}"]
            path = ROOT / entry["path"]
            observed_shape, observed_dtype = npy_header(path)
            report.check(f"{name} {kind} shape (.npy header)", shape, observed_shape)
            report.check(f"{name} {kind} shape (manifest)", shape, entry["shape"])
            report.check(f"{name} {kind} dtype", entry["dtype"] if dtype is None else dtype, observed_dtype)
            report.check(f"{name} {kind} sha256", entry["sha256"], sha256_file(path))
    report.check("scaler sha256", features["scaler"]["sha256"], sha256_file(ROOT / features["scaler"]["path"]))
    report.check("scaler fitted on generator train only", "generator_train", features["scaler"]["fitted_on"])
    report.check("scaler fit rows", config.splits["train"].rows, features["scaler"]["n_samples_fit"])

    configured_test = {rel(p) for p in config.test_artifacts}
    report.check(
        "configured test artifacts cover every test file",
        sorted(
            {
                policy["primary_evaluation"]["path"],
                secondary["test"]["fully_iv"]["path"],
                secondary["test"]["oov"]["path"],
                features["outputs"]["test_features"]["path"],
                features["outputs"]["test_reaction_ids"]["path"],
            }
        ),
        sorted(configured_test),
    )
    return report
