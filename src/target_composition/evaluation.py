"""Evaluation protocol: freeze decoding rules, verify checkpoints, preflight on validation.

Test artifacts stay locked. Preflight and freeze never open a test file. Test evaluation
must call `selection.require_selection_complete` and `require_evaluation_protocol` first.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import torch

from .access_guard import ArtifactAccessMonitor
from .config import DEFAULT_CONFIG, ROOT, CanonicalConfig, rel
from .data import load_labels, load_split
from .decoding import (
    DEFAULT_DECODING_RULES,
    DecodingRules,
    beam_search_decode,
    greedy_decode,
    top1_from_beams,
)
from .model import TargetCompositionGenerator
from .protocol import (
    EnvironmentMismatch,
    check_environment,
    protocol_json_path,
    read_frozen,
    sha256_bytes,
)
from .run_state import BEST_FORMAT, sha256_path, utc_now
from .selection import SelectionIncomplete, require_selection_complete, selection_path
from .training import configure_determinism, token_spec

SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from canonical_set_scoring import canonical_set_from_keys, score_cohort  # noqa: E402

EVAL_PROTOCOL_NAME = "target_composition_k300_evaluation_protocol"
EVAL_PROTOCOL_VERSION = 1
EVAL_FORMAT = "target_composition_k300/evaluation_protocol/v1"
PREFLIGHT_FORMAT = "target_composition_k300/evaluation_preflight/v1"

EVAL_PACKAGE_FILES = (
    "src/target_composition/decoding.py",
    "src/target_composition/evaluation.py",
    "src/target_composition/model.py",
    "src/target_composition/sequences.py",
    "src/target_composition/data.py",
    "src/target_composition/config.py",
    "src/target_composition/selection.py",
    "src/target_composition/protocol.py",
    "src/target_composition/access_guard.py",
    "src/target_composition/run_state.py",
    "src/target_composition/training.py",
    "scripts/canonical_set_scoring.py",
    "scripts/formula_classifier.py",
    "scripts/freeze_evaluation.py",
    "scripts/preflight_eval.py",
)


class EvaluationProtocolError(RuntimeError):
    """The evaluation protocol is missing, altered, or inconsistent."""


def evaluation_root(config: CanonicalConfig) -> Path:
    return config.protocol_root / "evaluation"


def evaluation_frozen_dir(config: CanonicalConfig) -> Path:
    return evaluation_root(config) / "frozen"


def evaluation_protocol_path(config: CanonicalConfig) -> Path:
    return evaluation_frozen_dir(config) / "resolved_evaluation_protocol.json"


def evaluation_protocol_sha_path(config: CanonicalConfig) -> Path:
    return evaluation_frozen_dir(config) / "resolved_evaluation_protocol.json.sha256"


def evaluation_commands_path(config: CanonicalConfig) -> Path:
    return evaluation_frozen_dir(config) / "commands.sh"


def evaluation_preflight_path(config: CanonicalConfig) -> Path:
    return evaluation_root(config) / "preflight" / "decoding_verification.json"


def eval_code_hashes() -> dict[str, str]:
    missing = [f for f in EVAL_PACKAGE_FILES if not (ROOT / f).is_file()]
    if missing:
        raise EvaluationProtocolError(f"evaluation source files are missing: {missing}")
    return {f: sha256_path(ROOT / f) for f in EVAL_PACKAGE_FILES}


def _atomic_readonly_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)


def load_selected_model(
    config: CanonicalConfig,
    seed_entry: dict,
    device: torch.device,
) -> TargetCompositionGenerator:
    path = ROOT / seed_entry["checkpoint"]["path"]
    expected = seed_entry["checkpoint"]["sha256"]
    actual = sha256_path(path)
    if actual != expected:
        raise EvaluationProtocolError(
            f"checkpoint hash mismatch for seed {seed_entry['seed']}: {actual} != {expected}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != BEST_FORMAT:
        raise EvaluationProtocolError(f"{rel(path)} is not a best-checkpoint file")
    training_sha = read_frozen(config)[1]
    if payload.get("protocol_sha256") != training_sha:
        raise EvaluationProtocolError(f"{rel(path)} was not trained under the frozen training protocol")
    if int(payload.get("seed")) != int(seed_entry["seed"]):
        raise EvaluationProtocolError(f"{rel(path)} seed does not match the selection record")
    if int(payload.get("epoch")) != int(seed_entry["selected_epoch"]):
        raise EvaluationProtocolError(f"{rel(path)} epoch does not match the selection record")
    spec = token_spec(config)
    model = TargetCompositionGenerator(config.feature_dim, spec, config.model)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)
    model.eval()
    return model


def labels_to_canonical(label_tuple: tuple[int, ...] | None, label_keys: list[str]):
    if label_tuple is None:
        return None
    return canonical_set_from_keys(label_keys[i] for i in label_tuple)


def decode_split_predictions(
    model: TargetCompositionGenerator,
    features: torch.Tensor,
    reaction_ids: list[str],
    label_keys: list[str],
    rules: DecodingRules,
    batch_size: int,
) -> dict[str, dict]:
    """Run greedy and beam decoding; return per-reaction predictions."""
    greedy_preds: dict[str, object] = {}
    beam_top1: dict[str, object] = {}
    beam_lists: dict[str, list] = {}
    for start in range(0, len(reaction_ids), batch_size):
        end = min(start + batch_size, len(reaction_ids))
        batch_feat = features[start:end]
        ids = reaction_ids[start:end]
        greedy = greedy_decode(model, batch_feat, rules)
        beams = beam_search_decode(model, batch_feat, rules)
        top1 = top1_from_beams(beams)
        for rid, g, t, beam_entries in zip(ids, greedy, top1, beams):
            greedy_preds[rid] = labels_to_canonical(g, label_keys)
            beam_top1[rid] = labels_to_canonical(t, label_keys)
            beam_lists[rid] = [
                {"labels": list(labels), "score": score, "canonical": sorted(labels_to_canonical(labels, label_keys) or [])}
                for labels, score in beam_entries
            ]
    return {"greedy": greedy_preds, "beam_top1": beam_top1, "beams": beam_lists}


def resolve_evaluation_protocol(config: CanonicalConfig, rules: DecodingRules = DEFAULT_DECODING_RULES) -> dict:
    selection = require_selection_complete(config)
    _, training_sha = read_frozen(config)
    seeds = []
    for entry in selection["seeds"]:
        ckpt = entry["checkpoint"]
        seeds.append(
            {
                "seed": entry["seed"],
                "selected_epoch": entry["selected_epoch"],
                "selected_validation_loss": entry["selected_validation_loss"],
                "stop_reason": entry["stop_reason"],
                "checkpoint": {
                    "path": ckpt["path"],
                    "sha256": ckpt["sha256"],
                    "bytes": ckpt["bytes"],
                    "matches_selection": True,
                },
            }
        )
    return {
        "format": EVAL_FORMAT,
        "protocol": EVAL_PROTOCOL_NAME,
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "configuration": {"name": config.name, "path": rel(config.source), "sha256": sha256_path(config.source)},
        "training_protocol": {
            "path": rel(protocol_json_path(config)),
            "sha256": training_sha,
            "version": config.protocol_version,
        },
        "checkpoint_selection": {
            "path": rel(selection_path(config)),
            "sha256": sha256_path(selection_path(config)),
            "format": selection["format"],
            "seeds": [e["seed"] for e in selection["seeds"]],
        },
        "seeds": seeds,
        "decoding": rules.as_dict(),
        "scoring": {
            "implementation": "scripts/canonical_set_scoring.py",
            "policy": {
                "path": rel(config.manifests["evaluation_policy"].path),
                "sha256": config.manifests["evaluation_policy"].sha256,
                "version": config.expected["evaluation_policy_version"],
            },
            "metric": "exact canonical precursor-set match",
            "chemistry_reranking": "none",
        },
        "determinism": {
            **{k: getattr(config.determinism, k) for k in sorted(config.determinism.__dataclass_fields__)},
            "decode_batch_order": "frozen cohort / feature row order",
            "model_mode": "eval (dropout disabled)",
        },
        "preflight_scope": {
            "split": "validation",
            "rows": config.splits["validation"].rows,
            "checks": [
                "selection covers exactly the configured seeds",
                "every selected checkpoint sha256 matches checkpoint_selection.json and the file on disk",
                "greedy and beam decoding are bit-identical across two consecutive passes",
                "canonical-set scorer accepts every finished prediction",
                "no test artifact is opened",
            ],
            "test_evaluation": "not part of preflight; requires this protocol to be frozen and PASSED preflight",
        },
        "test_isolation": {
            "forbidden_test_artifacts": [rel(p) for p in config.test_artifacts],
            "enforcement": "ArtifactAccessMonitor around freeze, preflight and any later evaluation process",
        },
        "code_sha256": eval_code_hashes(),
        "environment": {k: getattr(config.environment, k) for k in sorted(config.environment.__dataclass_fields__)},
    }


def _commands_text(protocol_sha: str, config: CanonicalConfig | None = None) -> str:
    cfg = ""
    if config is not None and config.source != Path(DEFAULT_CONFIG).resolve():
        cfg = f" --config {shlex.quote(rel(config.source))}"
    return f"""#!/usr/bin/env bash
# Frozen K=300 target-composition evaluation protocol v{EVAL_PROTOCOL_VERSION}
# resolved_evaluation_protocol.json sha256: {protocol_sha}
#
# Freeze (once) and preflight on validation without opening test artifacts.
# Test evaluation is the separate last step, after preflight PASSES.

cd {shlex.quote(str(ROOT))}

CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \\
  python scripts/freeze_evaluation.py{cfg}

CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \\
  python scripts/preflight_eval.py --gpu 0{cfg}

CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \\
  python scripts/evaluate.py --gpu 0{cfg}
"""


def freeze_evaluation_protocol(
    config: CanonicalConfig,
    rules: DecodingRules = DEFAULT_DECODING_RULES,
) -> tuple[str, bool]:
    """Write the read-only evaluation protocol; return (sha256, newly_written)."""
    record = resolve_evaluation_protocol(config, rules)
    data = (json.dumps(record, indent=2, allow_nan=False, sort_keys=False) + "\n").encode()
    sha = sha256_bytes(data)
    path, sha_path = evaluation_protocol_path(config), evaluation_protocol_sha_path(config)
    if path.exists():
        existing = path.read_bytes()
        if existing != data:
            raise EvaluationProtocolError(
                f"{rel(path)} exists but differs from the current resolution; refuse to overwrite"
            )
        if sha_path.read_text().split()[0] != sha:
            raise EvaluationProtocolError(f"{rel(sha_path)} does not match the protocol bytes")
        return sha, False
    _atomic_readonly_write(path, data)
    _atomic_readonly_write(sha_path, f"{sha}  {path.name}\n".encode())
    _atomic_readonly_write(evaluation_commands_path(config), _commands_text(sha, config).encode())
    return sha, True


def _canonical_json(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, allow_nan=False, sort_keys=False) + "\n").encode()


def require_evaluation_protocol(config: CanonicalConfig) -> dict:
    path, sha_path = evaluation_protocol_path(config), evaluation_protocol_sha_path(config)
    if not path.is_file() or not sha_path.is_file():
        raise EvaluationProtocolError(f"evaluation protocol is not frozen ({rel(path)} missing)")
    data = path.read_bytes()
    if sha256_bytes(data) != sha_path.read_text().split()[0]:
        raise EvaluationProtocolError(f"{rel(path)} does not match its sha256 sidecar")
    record = json.loads(data)
    current = resolve_evaluation_protocol(config)
    if _canonical_json(current) != data:
        # Surface the first differing top-level key for diagnosis.
        diffs = sorted(k for k in set(record) | set(current) if record.get(k) != current.get(k))
        raise EvaluationProtocolError(
            f"{rel(path)} no longer matches the current code/config/selection resolution "
            f"(differing sections: {diffs})"
        )
    return record


def run_evaluation_preflight(
    config: CanonicalConfig,
    device: torch.device,
    rules: DecodingRules = DEFAULT_DECODING_RULES,
    batch_size: int | None = None,
) -> dict:
    """Verify checkpoints and deterministic validation decoding; never opens test data."""
    configure_determinism(config.determinism)
    check_environment(config, device)
    protocol = require_evaluation_protocol(config)
    selection = require_selection_complete(config)
    # Re-confirm every hash against selection and disk.
    hash_checks = []
    for entry, proto_seed in zip(selection["seeds"], protocol["seeds"]):
        path = ROOT / entry["checkpoint"]["path"]
        disk = sha256_path(path)
        ok = (
            entry["checkpoint"]["sha256"] == proto_seed["checkpoint"]["sha256"] == disk
            and entry["seed"] == proto_seed["seed"]
            and entry["selected_epoch"] == proto_seed["selected_epoch"]
        )
        hash_checks.append(
            {
                "seed": entry["seed"],
                "path": entry["checkpoint"]["path"],
                "selection_sha256": entry["checkpoint"]["sha256"],
                "protocol_sha256": proto_seed["checkpoint"]["sha256"],
                "disk_sha256": disk,
                "selected_epoch": entry["selected_epoch"],
                "match": ok,
            }
        )
    if not all(c["match"] for c in hash_checks):
        raise EvaluationProtocolError(f"checkpoint hash verification failed: {hash_checks}")

    spec = token_spec(config)
    validation = load_split(config, "validation", spec)
    label_keys = load_labels(config)
    vocabulary = frozenset(label_keys)
    references = {
        rid: [label_keys[i] for i in labels]
        for rid, labels in zip(validation.reaction_ids.tolist(), validation.label_sets)
    }
    features = torch.tensor(validation.features, dtype=torch.float32, device=device)
    reaction_ids = [str(r) for r in validation.reaction_ids.tolist()]
    bs = config.batching.validation_batch_size if batch_size is None else batch_size

    seed_reports = []
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        for entry in selection["seeds"]:
            model = load_selected_model(config, entry, device)
            pass1 = decode_split_predictions(model, features, reaction_ids, label_keys, rules, bs)
            pass2 = decode_split_predictions(model, features, reaction_ids, label_keys, rules, bs)
            greedy_same = pass1["greedy"] == pass2["greedy"]
            beam_same = pass1["beams"] == pass2["beams"]
            if not greedy_same or not beam_same:
                raise EvaluationProtocolError(
                    f"seed {entry['seed']}: decoding is not deterministic on validation"
                )
            greedy_summary = score_cohort(pass1["greedy"], references, vocabulary)
            beam_summary = score_cohort(pass1["beam_top1"], references, vocabulary)
            n_greedy_abstain = sum(1 for v in pass1["greedy"].values() if v is None)
            n_beam_abstain = sum(1 for v in pass1["beam_top1"].values() if v is None)
            seed_reports.append(
                {
                    "seed": entry["seed"],
                    "selected_epoch": entry["selected_epoch"],
                    "checkpoint_sha256": entry["checkpoint"]["sha256"],
                    "deterministic_greedy": True,
                    "deterministic_beam": True,
                    "validation_rows": len(reaction_ids),
                    "greedy_abstentions": n_greedy_abstain,
                    "beam_top1_abstentions": n_beam_abstain,
                    "greedy_exact_match": {
                        "n": greedy_summary.n,
                        "correct": greedy_summary.correct,
                        "exact_match": greedy_summary.exact_match,
                    },
                    "beam_top1_exact_match": {
                        "n": beam_summary.n,
                        "correct": beam_summary.correct,
                        "exact_match": beam_summary.exact_match,
                    },
                }
            )
            del model
            torch.cuda.empty_cache()
        violations = list(monitor.violations)

    if violations:
        raise EvaluationProtocolError(f"test artifacts were opened during preflight: {violations}")

    report = {
        "format": PREFLIGHT_FORMAT,
        "status": "PASSED",
        "created_utc": utc_now(),
        "evaluation_protocol": {
            "path": rel(evaluation_protocol_path(config)),
            "sha256": sha256_path(evaluation_protocol_path(config)),
        },
        "configuration": {"path": rel(config.source), "sha256": sha256_path(config.source)},
        "code_sha256": eval_code_hashes(),
        "checkpoint_hash_checks": hash_checks,
        "decoding_rules": rules.as_dict(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "test_artifacts_opened": False,
        "seeds": seed_reports,
    }
    out = evaluation_preflight_path(config)
    if out.exists():
        existing = json.loads(out.read_text())
        # Allow re-verify: status must remain PASSED with identical checkpoint hashes and rules.
        if existing.get("status") != "PASSED":
            raise EvaluationProtocolError(f"{rel(out)} exists and is not PASSED")
        return {**report, "already_present": True, "path": rel(out)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    os.chmod(tmp, 0o444)
    os.replace(tmp, out)
    return {**report, "already_present": False, "path": rel(out)}
