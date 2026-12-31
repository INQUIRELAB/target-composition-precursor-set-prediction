"""Immutable, hash-identified training protocol for the canonical K=300 generator.

The resolved protocol is a canonical JSON document built from the validated YAML,
values derived from it (token ids, parameter count, steps per epoch, per-seed RNG
stream seeds), the frozen input hashes, the runtime pins and the sha256 of every
training source file. It is written once, read-only, with its sha256. Every training
process recomputes it and refuses to run unless the bytes are identical, so all seeds
run under one configuration and nothing can drift between seeds or across resumes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import stat
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import torch

from .config import DEFAULT_CONFIG, ROOT, CanonicalConfig, rel
from .data import expected_split_hashes
from .model import ARCHITECTURE, TargetCompositionGenerator
from .run_state import sha256_path
from .training import STOP_EARLY, STOP_MAX_EPOCHS, stream_seeds, token_spec

PROTOCOL_NAME = "target_composition_k300_training_protocol"
SCRIPTS = (
    "scripts/preflight_train.py",
    "scripts/freeze_protocol.py",
    "scripts/train.py",
    "scripts/finalize_selection.py",
)
PACKAGE = ROOT / "src" / "target_composition"
INTERPRETER = "python"
TRAIN_SCRIPT = "scripts/train.py"
FINALIZE_SCRIPT = "scripts/finalize_selection.py"


class ProtocolMismatch(RuntimeError):
    """The frozen protocol is missing, altered, or differs from the current code/config."""


class EnvironmentMismatch(RuntimeError):
    """The runtime does not match the pinned environment."""


class PreflightMissing(RuntimeError):
    """No PASSED artifact preflight exists for the current configuration."""


# --- paths ---------------------------------------------------------------------------


def frozen_dir(config: CanonicalConfig) -> Path:
    return config.protocol_root / "frozen"


def protocol_json_path(config: CanonicalConfig) -> Path:
    return frozen_dir(config) / "resolved_protocol.json"


def protocol_sha_path(config: CanonicalConfig) -> Path:
    return frozen_dir(config) / "resolved_protocol.json.sha256"


def commands_path(config: CanonicalConfig) -> Path:
    return frozen_dir(config) / "commands.sh"


def seed_run_dir(config: CanonicalConfig, seed: int) -> Path:
    return config.protocol_root / "runs" / f"seed{seed}"


def quarantine_dir(config: CanonicalConfig) -> Path:
    return config.protocol_root / "quarantine"


def selection_dir(config: CanonicalConfig) -> Path:
    return config.protocol_root / "selection"


def preflight_path(config: CanonicalConfig) -> Path:
    return config.output_root / "preflight" / f"artifact_verification_config-{sha256_path(config.source)[:16]}.json"


# --- preflight -----------------------------------------------------------------------


def require_passed_preflight(config: CanonicalConfig) -> tuple[Path, dict]:
    path = preflight_path(config)
    if not path.is_file():
        raise PreflightMissing(f"run scripts/preflight_train.py first; {rel(path)} is missing")
    payload = json.loads(path.read_text())
    if payload.get("status") != "PASSED" or payload.get("config", {}).get("sha256") != sha256_path(config.source):
        raise PreflightMissing(f"{rel(path)} did not pass for the current configuration")
    return path, payload


# --- resolution ----------------------------------------------------------------------


def code_hashes() -> dict[str, str]:
    files = sorted(rel(p) for p in PACKAGE.glob("*.py")) + list(SCRIPTS)
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        raise ProtocolMismatch(f"training source files are missing: {missing}")
    return {f: sha256_path(ROOT / f) for f in files}


def count_parameters(config: CanonicalConfig) -> int:
    model = TargetCompositionGenerator(config.feature_dim, token_spec(config), config.model)
    return sum(p.numel() for p in model.parameters())


def resolve_protocol(config: CanonicalConfig) -> dict:
    """Every effective training value, derived quantity and pinned hash, as plain JSON data."""
    spec = token_spec(config)
    preflight, _ = require_passed_preflight(config)
    rows = {name: config.splits[name].rows for name in ("train", "validation")}
    batching = config.batching
    train_steps = (
        rows["train"] // batching.train_batch_size
        if batching.drop_last
        else math.ceil(rows["train"] / batching.train_batch_size)
    )
    return {
        "protocol": PROTOCOL_NAME,
        "protocol_version": config.protocol_version,
        "configuration": {"name": config.name, "path": rel(config.source), "sha256": sha256_path(config.source)},
        "preflight": {"path": rel(preflight), "sha256": sha256_path(preflight), "status": "PASSED"},
        "frozen_inputs": {
            "manifests": {k: {"path": rel(v.path), "sha256": v.sha256} for k, v in sorted(config.manifests.items())},
            "vocabulary": {"path": rel(config.vocabulary.path), "sha256": config.vocabulary.sha256, "k": config.vocab_k},
            "training_splits": {
                name: {
                    "rows": config.splits[name].rows,
                    "files": {
                        role: {"path": rel(getattr(config.splits[name], role)), "sha256": sha}
                        for role, sha in expected_split_hashes(config, name).items()
                    },
                }
                for name in ("train", "validation")
            },
            "feature_dim": config.feature_dim,
            "expected": dict(sorted(config.expected.items())),
        },
        "test_isolation": {
            "forbidden_test_artifacts": [rel(p) for p in config.test_artifacts],
            "enforcement": "ArtifactAccessMonitor audit hook raises on any open() of a forbidden path in every "
                           "training, resume and finalization process",
            "test_evaluation_gate": "selection.require_selection_complete(): checkpoint_selection.json must exist, "
                                    "match its sha256 file and name all seeds as COMPLETED under this protocol",
        },
        "tokens": spec.as_dict(),
        "sequence": {"format": "SOS + ascending label indices + EOS + PAD", "max_total_length": config.max_total_length,
                     "truncation": "none (over-length sets are an error)",
                     "teacher_forcing": "decoder input = tokens[:-1], target = tokens[1:]"},
        "model": {**asdict(config.model), "architecture": ARCHITECTURE, "n_parameters": count_parameters(config),
                  "input_dim": config.feature_dim, "output_dim": spec.vocab_size},
        "initialization": {**asdict(config.init), "generator": "torch CPU generator seeded from rng stream 'initialization'",
                           "order": "nn.Module.named_modules order; every parameter drawn once"},
        "loss": {**asdict(config.loss), "masked_positions": "PAD only"},
        "optimizer": {**asdict(config.optimizer), "betas": list(config.optimizer.betas), "fused": False,
                      "maximize": False, "capturable": False, "differentiable": False},
        "batching": {**asdict(config.batching), "train_steps_per_epoch": train_steps,
                     "validation_batches": math.ceil(rows["validation"] / batching.validation_batch_size),
                     "optimizer_step": "one AdamW step per training batch after gradient clipping"},
        "gradient_clipping": asdict(config.grad_clip),
        "scheduler": {**asdict(config.scheduler), "initial_lr": config.optimizer.lr,
                      "behaviour": "after each epoch's validation; lr *= factor when the validation loss has not "
                                   "improved by more than threshold for more than `patience` consecutive epochs"},
        "stopping": {**asdict(config.stopping), "stop_reasons": [STOP_EARLY, STOP_MAX_EPOCHS],
                     "rule": "stop after the epoch at which `patience` consecutive epochs have not improved; "
                             "early stopping takes precedence when both apply at the same epoch"},
        "checkpoint": {**asdict(config.checkpoint),
                       "improvement": "val_loss < best_val_loss - min_delta (absolute); the first epoch is always "
                                      "an improvement",
                       "validation_loss": "token-weighted mean focal loss (same gamma) over all non-PAD target "
                                          "tokens of the generator-validation cohort, model in eval mode",
                       "cross_seed_selection": "none; every seed's selected checkpoint is carried forward",
                       "resume_state_contents": ["model", "optimizer", "scheduler", "epoch", "run_state (best "
                                                 "validation loss, best epoch, bad-epoch counter, history)",
                                                 "rng: python, numpy, torch CPU, torch CUDA, train-shuffle generator"]},
        "determinism": asdict(config.determinism),
        "rng": {"seed_derivation": config.rng.seed_derivation, "streams": dict(sorted(config.rng.streams.items())),
                "global_seeding": "random.seed(seed); numpy.random.seed(seed); torch.manual_seed(dropout stream)",
                "per_seed": {str(s): stream_seeds(s, config.rng) for s in config.seeds}},
        "environment": asdict(config.environment),
        "seeds": list(config.seeds),
        "seed_invariance": "this document is the complete configuration of every seed; the only per-run input "
                           "is --seed, and every run verifies these exact bytes before training or resuming",
        "execution": {
            "interpreter": INTERPRETER,
            "environment_variables": {"CUBLAS_WORKSPACE_CONFIG": config.determinism.cublas_workspace_config,
                                      "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            "start": f"{INTERPRETER} {TRAIN_SCRIPT} --mode full --seed <seed> --gpu <torch device index>",
            "resume": f"{INTERPRETER} {TRAIN_SCRIPT} --mode resume --seed <seed> --gpu <torch device index>",
            "finalize": f"{INTERPRETER} {FINALIZE_SCRIPT}",
            "device_selection": "any visible CUDA device; the device index is not part of the protocol",
        },
        "outputs": {
            "protocol_root": rel(config.protocol_root),
            "runs": rel(config.protocol_root / "runs") + "/seed<seed>",
            "selection": rel(selection_dir(config)),
            "quarantine": rel(quarantine_dir(config)),
        },
        "code_sha256": code_hashes(),
    }


def canonical_bytes(protocol: dict) -> bytes:
    return (json.dumps(protocol, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_readonly(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.replace(tmp, path)


def freeze_protocol(config: CanonicalConfig, assignment: dict[int, int]) -> tuple[str, bool]:
    """Write the resolved protocol, its sha256 and the seed commands; return (sha, newly_written).

    Re-freezing identical content is a verified no-op; different content is refused,
    because a frozen protocol version is immutable.
    """
    data = canonical_bytes(resolve_protocol(config))
    sha = sha256_bytes(data)
    commands = seed_commands(config, sha, assignment)
    out = frozen_dir(config)
    if protocol_json_path(config).exists():
        existing, existing_sha = read_frozen(config)
        if existing != data:
            raise ProtocolMismatch(
                f"protocol v{config.protocol_version} is already frozen with sha256 {existing_sha}; the current "
                "configuration/code resolve differently. Frozen protocols are immutable: bump protocol.version."
            )
        if commands_path(config).read_text() != commands:
            raise ProtocolMismatch(f"{rel(commands_path(config))} differs from the commands for this protocol")
        return sha, False
    out.mkdir(parents=True, exist_ok=False)
    _write_readonly(protocol_json_path(config), data)
    _write_readonly(protocol_sha_path(config), f"{sha}  resolved_protocol.json\n".encode())
    _write_readonly(commands_path(config), commands.encode())
    return sha, True


def read_frozen(config: CanonicalConfig) -> tuple[bytes, str]:
    path, sha_path = protocol_json_path(config), protocol_sha_path(config)
    if not path.is_file() or not sha_path.is_file():
        raise ProtocolMismatch(f"no frozen protocol at {rel(frozen_dir(config))}; run the freeze script")
    data = path.read_bytes()
    recorded = sha_path.read_text().split()[0]
    if sha256_bytes(data) != recorded:
        raise ProtocolMismatch(f"{rel(path)} does not match its recorded sha256 {recorded}")
    return data, recorded


def verify_frozen_protocol(config: CanonicalConfig) -> tuple[dict, str]:
    """Return the frozen protocol and its sha256 if the current config and code resolve to the same bytes."""
    frozen, sha = read_frozen(config)
    current = canonical_bytes(resolve_protocol(config))
    if current != frozen:
        a, b = json.loads(frozen), json.loads(current)
        diffs = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ProtocolMismatch(f"current configuration/code differ from frozen protocol {sha} in sections {diffs}")
    return json.loads(frozen), sha


# --- runtime environment --------------------------------------------------------------


def observed_environment(device: torch.device | None) -> dict:
    try:
        python_prefix = os.path.relpath(sys.prefix, ROOT)
    except ValueError:
        python_prefix = sys.prefix
    return {
        "python_prefix": python_prefix,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "device_name": torch.cuda.get_device_name(device) if device is not None else None,
    }


def check_environment(config: CanonicalConfig, device: torch.device) -> dict:
    """Require CUDA; record observed runtime. YAML environment values are recommended, not hard pins.

    Exact GPU model / package patch versions from the paper training machine are logged when
    they differ so outsiders can reproduce on any CUDA GPU without failing the gate.
    """
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        raise EnvironmentMismatch("a CUDA GPU is required")
    observed = observed_environment(device)
    pinned = asdict(config.environment)
    diffs = {k: {"recommended": pinned[k], "observed": observed[k]} for k in pinned if pinned[k] != observed[k]}
    if diffs:
        print(
            "NOTE: runtime differs from the paper-training environment (continuing): "
            + ", ".join(f"{k}: recommended={v['recommended']!r} observed={v['observed']!r}" for k, v in sorted(diffs.items())),
            flush=True,
        )
    return observed


# --- commands ----------------------------------------------------------------------------


def seed_commands(config: CanonicalConfig, protocol_sha: str, assignment: dict[int, int]) -> str:
    """Shell commands (one start and one resume line per seed) for the given physical-GPU assignment."""
    if sorted(assignment) != sorted(config.seeds):
        raise ValueError(f"assign exactly the configured seeds {list(config.seeds)}")
    env = (
        f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG={config.determinism.cublas_workspace_config}"
    )
    cfg = "" if config.source == Path(DEFAULT_CONFIG).resolve() else f" --config {shlex.quote(rel(config.source))}"
    lines = [
        "#!/usr/bin/env bash",
        f"# Frozen K=300 target-composition training protocol v{config.protocol_version}",
        f"# resolved_protocol.json sha256: {protocol_sha}",
        "#",
        "# Run each seed as its own process (in parallel or one after another). The physical GPU",
        "# assignment below is an execution detail outside the protocol: any CUDA GPU may be used",
        "# and the device index is not part of the protocol.",
        "# Do not run this file as a whole; copy individual lines.",
        "",
        f"cd {shlex.quote(str(ROOT))}",
        "",
        "# Start (each refuses to run if the seed's run directory already exists):",
    ]
    for seed in config.seeds:
        lines.append(
            f"{env} CUDA_VISIBLE_DEVICES={assignment[seed]} {INTERPRETER} {TRAIN_SCRIPT} --mode full --seed {seed} --gpu 0{cfg}"
        )
    lines += ["", "# Resume after an interruption (continues from the last committed epoch):"]
    for seed in config.seeds:
        lines.append(
            f"{env} CUDA_VISIBLE_DEVICES={assignment[seed]} {INTERPRETER} {TRAIN_SCRIPT} --mode resume --seed {seed} --gpu 0{cfg}"
        )
    lines += [
        "",
        "# Only after all five seeds are COMPLETED: verify and record checkpoint selection.",
        "# Test artifacts stay locked until this has succeeded.",
        f"{INTERPRETER} {FINALIZE_SCRIPT}{cfg}",
        "",
    ]
    return "\n".join(lines)
