"""Checkpoint-selection finalization and the gate that keeps test artifacts locked.

Each seed's checkpoint is chosen during training by validation loss alone (the
earliest epoch that improved the running best by more than min_delta). Finalization
only verifies and records those choices once every configured seed has COMPLETED
under the frozen protocol; it never compares seeds or drops one. Any later test
evaluation must call `require_selection_complete` before opening a test artifact.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import ROOT, CanonicalConfig, rel
from .protocol import quarantine_dir, read_frozen, seed_run_dir, selection_dir, sha256_bytes
from .run_state import STATUS_COMPLETED, RunDirectory, sha256_path, utc_now

SELECTION_FORMAT = "target_composition_k300/checkpoint_selection/v1"


class SelectionIncomplete(RuntimeError):
    """Not every seed has completed and been verified; test artifacts stay locked."""


def selection_path(config: CanonicalConfig) -> Path:
    return selection_dir(config) / "checkpoint_selection.json"


def selection_sha_path(config: CanonicalConfig) -> Path:
    return selection_dir(config) / "checkpoint_selection.json.sha256"


def _verify_seed(config: CanonicalConfig, seed: int, protocol_sha: str) -> dict:
    run = RunDirectory(seed_run_dir(config, seed), protocol_sha, seed)
    if not run.path.is_dir():
        raise SelectionIncomplete(f"seed {seed} has not been started ({rel(run.path)} is missing)")
    if run.failed_path.exists():
        raise SelectionIncomplete(f"seed {seed} FAILED: {json.loads(run.failed_path.read_text())}")
    progress = run.read_progress()
    if progress.get("protocol_sha256") != protocol_sha or progress.get("seed") != seed:
        raise SelectionIncomplete(f"seed {seed} was not run under frozen protocol {protocol_sha}")
    if progress.get("status") != STATUS_COMPLETED or not run.manifest_path.is_file():
        raise SelectionIncomplete(f"seed {seed} is not COMPLETED (status {progress.get('status')})")
    manifest = json.loads(run.manifest_path.read_text())
    best = progress["best_file"]
    checkpoint = run.path / best["name"]
    if not checkpoint.is_file() or sha256_path(checkpoint) != best["sha256"]:
        raise SelectionIncomplete(f"seed {seed}: selected checkpoint {best['name']} is missing or altered")
    if manifest.get("protocol_sha256") != protocol_sha or manifest.get("selected_checkpoint") != best:
        raise SelectionIncomplete(f"seed {seed}: manifest does not match progress.json")
    forbidden = {rel(p) for p in config.test_artifacts}
    opened = set()
    with open(run.sessions_path) as handle:
        sessions = [json.loads(line) for line in handle if line.strip()]
    for record in sessions:
        opened.update(record.get("files_opened_under_artifacts", []))
        if record.get("test_artifact_violations"):
            raise SelectionIncomplete(f"seed {seed}: a session recorded test-artifact access")
    if opened & forbidden:
        raise SelectionIncomplete(f"seed {seed}: sessions opened test artifacts {sorted(opened & forbidden)}")
    return {
        "seed": seed,
        "status": STATUS_COMPLETED,
        "epochs_completed": progress["epoch"],
        "stop_reason": progress["run_state"]["stop_reason"],
        "selected_epoch": best["epoch"],
        "selected_validation_loss": best["val_loss"],
        "checkpoint": {"path": rel(checkpoint), "sha256": best["sha256"], "bytes": best["bytes"]},
        "manifest": {"path": rel(run.manifest_path), "sha256": sha256_path(run.manifest_path)},
        "sessions": len(sessions),
        "files_opened_under_artifacts": sorted(opened),
    }


def finalize_selection(config: CanonicalConfig) -> tuple[dict, bool]:
    """Verify every seed and write the read-only selection record; return (record, newly_written)."""
    _, protocol_sha = read_frozen(config)
    seeds = [_verify_seed(config, seed, protocol_sha) for seed in config.seeds]
    path, sha_path = selection_path(config), selection_sha_path(config)
    if path.exists():
        existing = require_selection_complete(config)
        if existing["seeds"] != seeds:
            raise SelectionIncomplete(f"{rel(path)} exists but no longer matches the run directories")
        return existing, False
    quarantined = sorted(p.name for p in quarantine_dir(config).iterdir()) if quarantine_dir(config).is_dir() else []
    record = {
        "format": SELECTION_FORMAT,
        "protocol_sha256": protocol_sha,
        "selection_rule": "per seed, the earliest epoch that improved the running-best validation loss by more "
                          "than min_delta; no cross-seed selection, every seed is carried forward",
        "test_artifacts_opened_before_selection": False,
        "seeds": seeds,
        "quarantined_run_directories": quarantined,
        "finalized_utc": utc_now(),
    }
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    selection_dir(config).mkdir(parents=True, exist_ok=True)
    for target, payload in ((path, data), (sha_path, f"{sha256_bytes(data)}  {path.name}\n".encode())):
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_bytes(payload)
        os.chmod(tmp, 0o444)
        os.replace(tmp, target)
    return record, True


def require_selection_complete(config: CanonicalConfig) -> dict:
    """Gate for any test evaluation: raise unless selection is finalized and still intact."""
    path, sha_path = selection_path(config), selection_sha_path(config)
    if not path.is_file() or not sha_path.is_file():
        raise SelectionIncomplete(
            f"checkpoint selection is not finalized ({rel(path)} is missing); test artifacts remain locked"
        )
    data = path.read_bytes()
    if sha256_bytes(data) != sha_path.read_text().split()[0]:
        raise SelectionIncomplete(f"{rel(path)} does not match its recorded sha256")
    record = json.loads(data)
    _, protocol_sha = read_frozen(config)
    if record.get("format") != SELECTION_FORMAT or record.get("protocol_sha256") != protocol_sha:
        raise SelectionIncomplete(f"{rel(path)} was not finalized under the frozen protocol {protocol_sha}")
    if [s["seed"] for s in record["seeds"]] != list(config.seeds):
        raise SelectionIncomplete(f"{rel(path)} does not cover exactly the configured seeds")
    for entry in record["seeds"]:
        if sha256_path(ROOT / entry["checkpoint"]["path"]) != entry["checkpoint"]["sha256"]:
            raise SelectionIncomplete(f"selected checkpoint {entry['checkpoint']['path']} was altered")
    return record
