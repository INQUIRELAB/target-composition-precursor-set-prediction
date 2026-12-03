"""Resumable, verifiable per-seed run directories.

Layout of one seed's run directory:

    progress.json            commit record (the only file a resume trusts first)
    state_epochEEE.pt        full resume state after epoch EEE (EEE = 000 before training)
    best_epochBBB.pt         best weights so far (selected by validation loss)
    sessions.jsonl           one line per process start/end, with files opened under artifacts/
    log.txt                  human-readable log
    manifest.json            written once, when the run completes
    FAILED.json              written once, when the run fails terminally

Each epoch writes its new state file (and best file, if improved) atomically, then
atomically replaces progress.json, which names both files and their sha256. Files not
named by progress.json are uncommitted leftovers of an interrupted epoch and are
removed on resume. A resume refuses to continue if any committed file is missing,
altered or inconsistent with the frozen protocol.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .access_guard import ForbiddenArtifactAccess
from .training import NonFiniteError, RunState

PROGRESS_FORMAT = "target_composition_k300/progress/v1"
STATE_FORMAT = "target_composition_k300/run_state/v1"
BEST_FORMAT = "target_composition_k300/best_checkpoint/v1"
STATUS_RUNNING = "RUNNING"
STATUS_COMPLETED = "COMPLETED"
FAILURE_CATEGORIES = ("non_finite", "corrupt_resume_state", "test_artifact_access")


def failure_category(exc: BaseException) -> str | None:
    """Protocol failure category of an exception, or None if it is not a terminal failure."""
    if isinstance(exc, NonFiniteError):
        return "non_finite"
    if isinstance(exc, CorruptRunState):
        return "corrupt_resume_state"
    if isinstance(exc, ForbiddenArtifactAccess):
        return "test_artifact_access"
    return None
_STATE_RE = re.compile(r"^state_epoch(\d{3})\.pt$")
_BEST_RE = re.compile(r"^best_epoch(\d{3})\.pt$")


class CorruptRunState(RuntimeError):
    """A committed run file is missing, altered or inconsistent."""


class RunRefused(RuntimeError):
    """The run directory is not in a state this command may act on (nothing was changed)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def atomic_write_json(path: Path, payload: dict) -> None:
    atomic_write_bytes(path, (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode())


def write_json_new(path: Path, payload: dict) -> None:
    """Atomically write a JSON file that must not already exist."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; records are never overwritten")
    atomic_write_json(path, payload)


def atomic_torch_save(obj, path: Path) -> dict:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return {"name": path.name, "sha256": sha256_path(path), "bytes": path.stat().st_size}


# --- RNG state --------------------------------------------------------------------


def capture_rng(device: torch.device, train_generator: torch.Generator) -> dict:
    version, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state(legacy=True)
    return {
        "python": {"version": version, "state": list(internal), "gauss_next": gauss},
        "numpy": {
            "name": name,
            "keys": torch.from_numpy(keys.astype(np.int64)),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
        "train_shuffle": train_generator.get_state(),
    }


def restore_rng(rng: dict, device: torch.device, train_generator: torch.Generator) -> None:
    py = rng["python"]
    random.setstate((py["version"], tuple(py["state"]), py["gauss_next"]))
    npy = rng["numpy"]
    np.random.set_state(
        (npy["name"], npy["keys"].numpy().astype(np.uint32), npy["pos"], npy["has_gauss"], npy["cached_gaussian"])
    )
    torch.set_rng_state(rng["torch_cpu"])
    torch.cuda.set_rng_state(rng["torch_cuda"], device)
    train_generator.set_state(rng["train_shuffle"])


# --- run directory -----------------------------------------------------------------


@dataclass
class CommittedState:
    progress: dict
    state: dict
    run_state: RunState
    removed_leftovers: list[str]


class RunDirectory:
    def __init__(self, path: Path, protocol_sha256: str, seed: int):
        self.path = Path(path)
        self.protocol_sha256 = protocol_sha256
        self.seed = seed

    progress_path = property(lambda self: self.path / "progress.json")
    failed_path = property(lambda self: self.path / "FAILED.json")
    manifest_path = property(lambda self: self.path / "manifest.json")
    sessions_path = property(lambda self: self.path / "sessions.jsonl")
    log_path = property(lambda self: self.path / "log.txt")

    @staticmethod
    def state_name(epoch: int) -> str:
        return f"state_epoch{epoch:03d}.pt"

    @staticmethod
    def best_name(epoch: int) -> str:
        return f"best_epoch{epoch:03d}.pt"

    def create(self) -> None:
        if self.path.exists():
            raise RunRefused(f"{self.path} already exists; use --mode resume or quarantine it")
        self.path.mkdir(parents=True)

    def append_session(self, record: dict) -> None:
        with open(self.sessions_path, "a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # -- writing --

    def commit(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        run_state: RunState,
        improved: bool,
        rng: dict,
    ) -> dict:
        """Persist the state after `run_state.epoch` and atomically advance progress.json."""
        previous = self.read_progress() if self.progress_path.exists() else None
        model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        state_ref = atomic_torch_save(
            {
                "format": STATE_FORMAT,
                "protocol_sha256": self.protocol_sha256,
                "seed": self.seed,
                "epoch": run_state.epoch,
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "run_state": run_state.as_dict(),
                "rng": rng,
            },
            self.path / self.state_name(run_state.epoch),
        )
        best_ref = previous["best_file"] if previous else None
        if improved:
            best_ref = atomic_torch_save(
                {
                    "format": BEST_FORMAT,
                    "protocol_sha256": self.protocol_sha256,
                    "seed": self.seed,
                    "epoch": run_state.best_epoch,
                    "val_loss": run_state.best_val_loss,
                    "model": model_state,
                },
                self.path / self.best_name(run_state.best_epoch),
            )
            best_ref = {**best_ref, "epoch": run_state.best_epoch, "val_loss": run_state.best_val_loss}
        progress = {
            "format": PROGRESS_FORMAT,
            "protocol_sha256": self.protocol_sha256,
            "seed": self.seed,
            "status": STATUS_RUNNING,
            "epoch": run_state.epoch,
            "state_file": state_ref,
            "best_file": best_ref,
            "run_state": run_state.summary(),
            "updated_utc": utc_now(),
        }
        atomic_write_json(self.progress_path, progress)
        self._remove_unreferenced(progress)
        return progress

    def mark_completed(self, manifest: dict) -> None:
        progress = self.read_progress()
        if progress["run_state"]["stop_reason"] is None:
            raise RuntimeError("cannot complete a run that has not stopped")
        atomic_write_json(self.manifest_path, manifest)
        atomic_write_json(self.progress_path, {**progress, "status": STATUS_COMPLETED, "updated_utc": utc_now()})

    def mark_failed(self, category: str, message: str, epoch: int | None) -> None:
        if category not in FAILURE_CATEGORIES:
            raise ValueError(f"unknown failure category {category}")
        if self.failed_path.exists():
            return
        atomic_write_json(
            self.failed_path,
            {"category": category, "message": message, "last_committed_epoch": epoch, "failed_utc": utc_now(),
             "protocol_sha256": self.protocol_sha256, "seed": self.seed},
        )

    def _remove_unreferenced(self, progress: dict) -> list[str]:
        keep = {progress["state_file"]["name"]}
        if progress["best_file"]:
            keep.add(progress["best_file"]["name"])
        removed = []
        for entry in sorted(self.path.iterdir()):
            if entry.name.endswith(".tmp") or (
                (_STATE_RE.match(entry.name) or _BEST_RE.match(entry.name)) and entry.name not in keep
            ):
                entry.unlink()
                removed.append(entry.name)
        if removed:
            _fsync_dir(self.path)
        return removed

    # -- reading and verification --

    def read_progress(self) -> dict:
        try:
            progress = json.loads(self.progress_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CorruptRunState(f"{self.progress_path} is unreadable: {exc}") from exc
        if not isinstance(progress, dict) or progress.get("format") != PROGRESS_FORMAT:
            raise CorruptRunState(f"{self.progress_path} has an unknown format")
        return progress

    def _verified_file(self, ref: dict, what: str) -> Path:
        if not isinstance(ref, dict) or not {"name", "sha256", "bytes"} <= set(ref):
            raise CorruptRunState(f"progress.json has a malformed {what} reference")
        path = self.path / ref["name"]
        if not path.is_file():
            raise CorruptRunState(f"committed {what} {ref['name']} is missing")
        if path.stat().st_size != ref["bytes"] or sha256_path(path) != ref["sha256"]:
            raise CorruptRunState(f"committed {what} {ref['name']} does not match its recorded sha256/size")
        return path

    def _load(self, path: Path, fmt: str) -> dict:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # torch raises several unrelated types for damaged archives
            raise CorruptRunState(f"{path.name} cannot be loaded: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("format") != fmt:
            raise CorruptRunState(f"{path.name} is not a {fmt} file")
        if payload.get("protocol_sha256") != self.protocol_sha256 or payload.get("seed") != self.seed:
            raise CorruptRunState(f"{path.name} belongs to another protocol or seed")
        return payload

    def ensure_resumable(self) -> dict:
        """Refuse (without changing anything) unless this directory is a resumable run."""
        if not self.path.is_dir():
            raise RunRefused(f"{self.path} does not exist; start the seed with --mode full")
        if self.failed_path.exists():
            raise RunRefused(f"{self.path} has FAILED.json; failed runs are never resumed")
        if not self.progress_path.exists():
            raise CorruptRunState(f"{self.progress_path} is missing")
        progress = self.read_progress()
        if progress.get("protocol_sha256") != self.protocol_sha256:
            raise RunRefused(
                f"{self.path} was produced under protocol {progress.get('protocol_sha256')}, "
                f"not the frozen protocol {self.protocol_sha256}"
            )
        if progress.get("seed") != self.seed:
            raise CorruptRunState(f"progress.json records seed {progress.get('seed')}, expected {self.seed}")
        if progress.get("status") == STATUS_COMPLETED:
            raise RunRefused(f"{self.path} is already complete")
        if progress.get("status") != STATUS_RUNNING:
            raise CorruptRunState(f"progress.json has unknown status {progress.get('status')!r}")
        return progress

    def load_committed(self) -> CommittedState:
        progress = self.ensure_resumable()
        state = self._load(self._verified_file(progress["state_file"], "state file"), STATE_FORMAT)
        epoch = progress["epoch"]
        if state["epoch"] != epoch or progress["state_file"]["name"] != self.state_name(epoch):
            raise CorruptRunState("state file epoch does not match progress.json")
        try:
            run_state = RunState.from_dict(state["run_state"])
        except TypeError as exc:
            raise CorruptRunState(f"state file run_state is malformed: {exc}") from exc
        if run_state.summary() != progress["run_state"] or run_state.epoch != epoch:
            raise CorruptRunState("state file run_state does not match progress.json")
        if [row.get("epoch") for row in run_state.history] != list(range(1, epoch + 1)):
            raise CorruptRunState("history is not one row per completed epoch")
        for row in run_state.history:
            for key in ("train_loss", "val_loss", "max_grad_norm", "lr"):
                if not (isinstance(row.get(key), float) and math.isfinite(row[key])):
                    raise CorruptRunState(f"history epoch {row['epoch']} has a non-finite {key}")
        if run_state.stop_reason is not None:
            raise CorruptRunState("state is marked stopped but the run is not complete")
        best_ref = progress["best_file"]
        if run_state.best_epoch == 0:
            if best_ref is not None or epoch != 0 or run_state.best_val_loss is not None:
                raise CorruptRunState("no best epoch is recorded after training started")
        else:
            best = self._load(self._verified_file(best_ref, "best checkpoint"), BEST_FORMAT)
            expected_loss = run_state.history[run_state.best_epoch - 1]["val_loss"]
            if not (
                best["epoch"] == best_ref["epoch"] == run_state.best_epoch
                and best["val_loss"] == best_ref["val_loss"] == run_state.best_val_loss == expected_loss
                and best_ref["name"] == self.best_name(run_state.best_epoch)
            ):
                raise CorruptRunState("best checkpoint does not match the recorded best epoch and loss")
        removed = self._remove_unreferenced(progress)
        return CommittedState(progress=progress, state=state, run_state=run_state, removed_leftovers=removed)


def check_restored_hyperparameters(optimizer: torch.optim.Optimizer, scheduler, config) -> None:
    """A resume must continue under exactly the frozen optimizer and scheduler settings."""
    opt = config.optimizer
    for group in optimizer.param_groups:
        observed = (tuple(group["betas"]), group["eps"], group["weight_decay"], group["amsgrad"], group["foreach"])
        expected = (opt.betas, opt.eps, opt.weight_decay, opt.amsgrad, opt.implementation == "foreach")
        if observed != expected:
            raise CorruptRunState(f"restored optimizer settings {observed} differ from the protocol {expected}")
        if not opt.lr >= group["lr"] >= config.scheduler.min_lr:
            raise CorruptRunState(f"restored learning rate {group['lr']} is outside [{config.scheduler.min_lr}, {opt.lr}]")
    sch = config.scheduler
    observed = (scheduler.mode, scheduler.factor, scheduler.patience, scheduler.threshold, scheduler.threshold_mode,
                scheduler.cooldown, scheduler.eps, list(scheduler.min_lrs))
    expected = (sch.mode, sch.factor, sch.patience, sch.threshold, sch.threshold_mode, sch.cooldown, sch.eps,
                [sch.min_lr] * len(optimizer.param_groups))
    if observed != expected:
        raise CorruptRunState(f"restored scheduler settings {observed} differ from the protocol {expected}")
