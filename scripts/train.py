#!/usr/bin/env python3
"""Train the canonical K=300 target-composition generator (time_verified_canonical only).

--mode smoke       Deterministic engineering check on the first rows of the train and
                   validation cohorts, run twice to confirm bitwise reproducibility. Its
                   losses are not scientific results and no checkpoint is written.
--mode full        Start one seed of the frozen protocol in a new run directory.
--mode resume      Continue one seed from its last committed epoch.
--mode quarantine  Move a run directory that failed with a corrupted resume state aside,
                   so the seed can be restarted from scratch under the same protocol.

full/resume refuse to run unless the frozen protocol's bytes equal the protocol
resolved from the current configuration, code and preflight, and the runtime matches
the pinned environment. Test artifacts are forbidden for the whole process: any
attempt to open one raises and fails the run.

Exit codes: 0 success; 1 interrupted by an unexpected error (the run stays resumable);
2 terminal protocol failure (FAILED.json written); 3 refused before training
(nothing in the run directory was changed).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.target_composition.access_guard import ArtifactAccessMonitor, ForbiddenArtifactAccess  # noqa: E402
from src.target_composition.config import DEFAULT_CONFIG, ROOT, CanonicalConfig, ConfigError, load_config, rel  # noqa: E402
from src.target_composition.data import DataIntegrityError, SplitData, assert_disjoint, load_split  # noqa: E402
from src.target_composition.protocol import (  # noqa: E402
    EnvironmentMismatch,
    PreflightMissing,
    ProtocolMismatch,
    check_environment,
    observed_environment,
    quarantine_dir,
    seed_run_dir,
    verify_frozen_protocol,
)
from src.target_composition.run_state import (  # noqa: E402
    CorruptRunState,
    RunDirectory,
    RunRefused,
    failure_category,
    sha256_path,
    utc_now,
    write_json_new,
)
from src.target_composition.runner import execute  # noqa: E402
from src.target_composition.training import (  # noqa: E402
    NonFiniteError,
    RunState,
    batch_loss,
    build_model,
    configure_determinism,
    fit,
    make_optimizer,
    make_scheduler,
    make_train_loader,
    make_validation_loader,
    require_cuda,
    seed_global_rngs,
    state_digest,
    token_spec,
)

NOT_SCIENTIFIC = (
    "engineering smoke test on the first rows of each cohort; losses verify that the "
    "pipeline runs and are not scientific results"
)
EXIT_OK, EXIT_INTERRUPTED, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2, 3
GATE_ERRORS = (ConfigError, ProtocolMismatch, EnvironmentMismatch, PreflightMissing, DataIntegrityError, RunRefused)


def make_logger(path: Path | None):
    def log(message: str) -> None:
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        if path is not None:
            with open(path, "a") as handle:
                handle.write(line + "\n")

    return log


# --- smoke ------------------------------------------------------------------------------


def gradient_report(model, batch, spec, gamma, device) -> dict:
    """One forward/backward pass: loss and per-parameter gradient finiteness (no optimizer step)."""
    model.train()
    model.zero_grad(set_to_none=True)
    loss, n_tokens = batch_loss(model, batch, spec, gamma, device)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    report = {
        "loss": float(loss.detach()),
        "loss_finite": bool(torch.isfinite(loss.detach())),
        "target_tokens": n_tokens,
        "n_parameter_tensors": len(grads),
        "n_without_grad": sum(g is None for g in grads.values()),
        "n_nonfinite_grad": sum(g is not None and not bool(torch.isfinite(g).all()) for g in grads.values()),
        "total_grad_norm": float(
            torch.linalg.vector_norm(torch.stack([g.norm() for g in grads.values() if g is not None]))
        ),
        "target_proj_grad_norm": float(model.target_proj.weight.grad.norm()),
    }
    model.zero_grad(set_to_none=True)
    return report


def smoke_once(config: CanonicalConfig, train: SplitData, validation: SplitData, seed: int, device, log) -> dict:
    spec = token_spec(config)
    smoke = config.smoke
    seed_global_rngs(seed, config.rng)
    model = build_model(config, spec, device, seed)
    initial = state_digest(model)
    first_batch = next(iter(make_validation_loader(config, train, batch_size=smoke.batch_size)))
    grads = gradient_report(model, first_batch, spec, config.focal_gamma, device)
    log(f"first batch: loss={grads['loss']:.6f} grad_norm={grads['total_grad_norm']:.4f} "
        f"without_grad={grads['n_without_grad']} nonfinite_grad={grads['n_nonfinite_grad']}")
    optimizer = make_optimizer(model, config.optimizer)
    state = fit(
        model, optimizer, make_scheduler(optimizer, config.scheduler),
        make_train_loader(config, train, seed, batch_size=smoke.batch_size),
        make_validation_loader(config, validation, batch_size=smoke.batch_size),
        spec, config, RunState(), device, log, on_epoch_end=lambda *_: None, max_epochs=smoke.epochs,
    )
    final = state_digest(model)
    return {
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "initial_state_sha256": initial,
        "final_state_sha256": final,
        "parameters_changed": initial != final,
        "first_batch_gradients": grads,
        "history": state.history,
    }


def run_smoke(config: CanonicalConfig, seed: int, gpu: int) -> int:
    configure_determinism(config.determinism)
    device = require_cuda(gpu)
    out = config.output_root / "smoke" / f"config-{sha256_path(config.source)[:16]}" / f"seed{seed}"
    if out.exists():
        raise RunRefused(f"{rel(out)} already exists; runs are never overwritten")
    out.mkdir(parents=True)
    log = make_logger(out / "log.txt")
    spec = token_spec(config)
    started = utc_now()
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        train_full = load_split(config, "train", spec)
        val_full = load_split(config, "validation", spec)
        assert_disjoint(train_full, val_full)
        train = train_full.head(config.smoke.train_rows)
        validation = val_full.head(config.smoke.validation_rows)
        log(f"loaded train={len(train_full)} validation={len(val_full)}; "
            f"smoke subsets train={len(train)} validation={len(validation)} on {device}")
        runs = []
        for repeat in (1, 2):
            log(f"repeat {repeat}")
            runs.append(smoke_once(config, train, validation, seed, device, log))
    opened = monitor.opened_under(ROOT / "artifacts")
    first, second = runs
    grads = first["first_batch_gradients"]
    checks = {
        "first_batch_loss_finite": grads["loss_finite"],
        "all_parameters_received_gradients": grads["n_without_grad"] == 0,
        "all_gradients_finite": grads["n_nonfinite_grad"] == 0,
        "target_projection_gradient_nonzero": grads["target_proj_grad_norm"] > 0,
        "parameters_updated": first["parameters_changed"],
        "repeat_history_identical": first["history"] == second["history"],
        "repeat_final_state_identical": first["final_state_sha256"] == second["final_state_sha256"],
        "no_test_artifact_opened": not monitor.violations
        and not (set(opened) & {os.path.realpath(str(p)) for p in config.test_artifacts}),
    }
    status = "PASSED" if all(checks.values()) else "FAILED"
    write_json_new(out / "smoke_manifest.json", {
        "status": status,
        "mode": "smoke",
        "scientific_results": False,
        "note": NOT_SCIENTIFIC,
        "started_utc": started,
        "finished_utc": utc_now(),
        "config": {"name": config.name, "path": rel(config.source), "sha256": sha256_path(config.source)},
        "seed": seed,
        "token_spec": spec.as_dict(),
        "smoke_settings": asdict(config.smoke),
        "checks": checks,
        "runs": runs,
        "files_opened_under_artifacts": [os.path.relpath(p, ROOT) for p in opened],
        "checkpoint_written": False,
        "environment": observed_environment(device),
    })
    log(f"smoke {status}: " + ", ".join(f"{k}={v}" for k, v in checks.items()))
    return EXIT_OK if status == "PASSED" else EXIT_FAILED


# --- full / resume ----------------------------------------------------------------------


def train_seed(config: CanonicalConfig, seed: int, gpu: int, resume: bool) -> int:
    """Gate checks, then train (or resume) one seed under the frozen protocol.

    Gate failures (protocol, environment, preflight, artifact hashes) raise before the
    run directory is touched. NaN/Inf, test-artifact access and a corrupted resume state
    are terminal: FAILED.json is written and the directory is never resumed.
    """
    if seed not in config.seeds:
        raise RunRefused(f"seed {seed} is not one of the frozen seeds {list(config.seeds)}")
    protocol, protocol_sha = verify_frozen_protocol(config)
    configure_determinism(config.determinism)
    device = require_cuda(gpu)
    environment = check_environment(config, device)
    run = RunDirectory(seed_run_dir(config, seed), protocol_sha, seed)
    try:
        if resume:
            run.ensure_resumable()
        elif run.path.exists():
            raise RunRefused(f"{rel(run.path)} already exists; use --mode resume")
        return _train_monitored(config, protocol, protocol_sha, run, seed, device, environment, resume)
    except BaseException as exc:
        category = failure_category(exc)
        if category is not None and run.path.is_dir():
            run.mark_failed(category, f"{type(exc).__name__}: {exc}", _last_epoch(run))
        raise


def _train_monitored(config, protocol, protocol_sha, run: RunDirectory, seed, device, environment, resume) -> int:
    spec = token_spec(config)
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        train = load_split(config, "train", spec)
        validation = load_split(config, "validation", spec)
        assert_disjoint(train, validation)
        for split in (train, validation):
            frozen_files = protocol["frozen_inputs"]["training_splits"][split.name]["files"]
            if {role: f["sha256"] for role, f in frozen_files.items()} != split.file_sha256:
                raise DataIntegrityError(f"{split.name} file hashes differ from the frozen protocol")

        committed = run.load_committed() if resume else None
        if not resume:
            run.create()
        log = make_logger(run.log_path)
        session = {"event": "session", "mode": "resume" if resume else "full", "started_utc": utc_now(),
                   "pid": os.getpid(), "protocol_sha256": protocol_sha, "seed": seed, "environment": environment,
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        try:
            if committed is not None:
                session["resumed_from_epoch"] = committed.run_state.epoch
                session["removed_uncommitted_files"] = committed.removed_leftovers
                log(f"resume seed={seed} protocol={protocol_sha} on {device} ({environment['device_name']}, "
                    f"CUDA_VISIBLE_DEVICES={session['cuda_visible_devices']}); removed uncommitted files: "
                    f"{committed.removed_leftovers or 'none'}")
            else:
                log(f"start seed={seed} protocol={protocol_sha} train={len(train)} validation={len(validation)} "
                    f"on {device} ({environment['device_name']}, "
                    f"CUDA_VISIBLE_DEVICES={session['cuda_visible_devices']})")

            def deny_if_test_accessed(_: RunState) -> None:
                if monitor.violations:
                    raise ForbiddenArtifactAccess(f"test artifacts were opened: {monitor.violations}")

            t0 = time.time()
            run_state = execute(config, train, validation, run, seed, device, log,
                                committed=committed, before_commit=deny_if_test_accessed)
            if monitor.violations:
                raise ForbiddenArtifactAccess(f"test artifacts were opened: {monitor.violations}")
        except BaseException as exc:
            category = failure_category(exc)
            if category is not None:
                log(f"FAILED ({category}): {type(exc).__name__}: {exc}")
                _end_session(run, session, monitor, f"FAILED:{category}")
            else:
                log(f"interrupted: {type(exc).__name__}: {exc}; the last committed epoch is resumable")
                _end_session(run, session, monitor, "INTERRUPTED")
            raise
        _end_session(run, session, monitor, "COMPLETED", wall_seconds=time.time() - t0)

    progress = run.read_progress()
    run.mark_completed({
        "status": "COMPLETED",
        "protocol_sha256": protocol_sha,
        "seed": seed,
        "completed_utc": utc_now(),
        "epochs_completed": run_state.epoch,
        "stop_reason": run_state.stop_reason,
        "selection_rule": protocol["checkpoint"]["selection_rule"],
        "selected_checkpoint": progress["best_file"],
        "final_state": progress["state_file"],
        "history": run_state.history,
        "inputs": {"train": train.file_sha256, "validation": validation.file_sha256},
    })
    log(f"COMPLETED best_val={run_state.best_val_loss:.6f} at epoch {run_state.best_epoch} "
        f"({run_state.stop_reason} after epoch {run_state.epoch})")
    return EXIT_OK


def _last_epoch(run: RunDirectory) -> int | None:
    try:
        return run.read_progress()["epoch"]
    except (CorruptRunState, KeyError):
        return None


def _end_session(run: RunDirectory, session: dict, monitor: ArtifactAccessMonitor, outcome: str, **extra) -> None:
    run.append_session({
        **session, **extra,
        "ended_utc": utc_now(),
        "outcome": outcome,
        "files_opened_under_artifacts": [os.path.relpath(p, ROOT) for p in monitor.opened_under(ROOT / "artifacts")],
        "test_artifact_violations": [os.path.relpath(p, ROOT) for p in monitor.violations],
    })


def quarantine(config: CanonicalConfig, seed: int) -> int:
    path = seed_run_dir(config, seed)
    failed = path / "FAILED.json"
    if not failed.is_file():
        raise RunRefused(f"{rel(path)} has no FAILED.json; only failed runs can be quarantined")
    category = json.loads(failed.read_text()).get("category")
    if category != "corrupt_resume_state":
        raise RunRefused(
            f"{rel(path)} failed with {category!r}; only corrupt_resume_state failures may be restarted "
            "under the same protocol"
        )
    target = quarantine_dir(config) / f"seed{seed}-{utc_now().replace(':', '').replace('.', '')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(target))
    print(f"moved {rel(path)} -> {rel(target)}")
    return EXIT_OK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("smoke", "full", "resume", "quarantine"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=None, help="defaults to smoke.seed in smoke mode")
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device index as seen by torch")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.mode == "smoke":
            if args.gpu is None:
                raise SystemExit("--gpu is required")
            return run_smoke(config, config.smoke.seed if args.seed is None else args.seed, args.gpu)
        if args.seed is None:
            raise SystemExit(f"--seed is required in {args.mode} mode")
        if args.mode == "quarantine":
            return quarantine(config, args.seed)
        if args.gpu is None:
            raise SystemExit("--gpu is required")
        return train_seed(config, args.seed, args.gpu, resume=args.mode == "resume")
    except GATE_ERRORS as exc:
        print(f"REFUSED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except (NonFiniteError, ForbiddenArtifactAccess, CorruptRunState) as exc:
        print(f"FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("interrupted; resume with --mode resume", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception:
        traceback.print_exc()
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    sys.exit(main())
