#!/usr/bin/env python3
"""Run the frozen K=300 target-composition test evaluation exactly once.

Uses the already-frozen evaluation protocol and PASSED preflight record. Does not
change decoding parameters, checkpoints, or any file whose hash is pinned in
resolved_evaluation_protocol.json.

Decodes all five selected checkpoints with greedy and beam-10 (max length 15, no
chemistry reranking). Scores native canonical-set exact match on:

  (1) primary test cohort, N=6,068
  (2) Fully-IV K=300 cohort, N=4,813

Reports greedy EM, beam top-1 EM, and beam Hit@{2,3,4,5,10}. Saves per-reaction
predictions and scores under evaluation/test/. Does not select a best seed, run
baselines, or impose an artificial OOV-zero scoring rule.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from canonical_set_scoring import (  # noqa: E402
    ScoringError,
    canonical_set_from_keys,
    exact_set_match,
    score_cohort,
)
from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.data import load_labels, read_pinned, sha256_bytes  # noqa: E402
from src.target_composition.decoding import DEFAULT_DECODING_RULES  # noqa: E402
from src.target_composition.evaluation import (  # noqa: E402
    EvaluationProtocolError,
    decode_split_predictions,
    evaluation_preflight_path,
    evaluation_protocol_path,
    evaluation_root,
    load_selected_model,
    require_evaluation_protocol,
)
from src.target_composition.protocol import EnvironmentMismatch, check_environment  # noqa: E402
from src.target_composition.run_state import sha256_path, utc_now  # noqa: E402
from src.target_composition.selection import require_selection_complete  # noqa: E402
from src.target_composition.training import configure_determinism  # noqa: E402

HIT_KS = (2, 3, 4, 5, 10)
TEST_FORMAT = "target_composition_k300/test_evaluation/v1"


class TestEvaluationError(RuntimeError):
    """Test evaluation refused or failed a required verification."""


def _log(msg: str) -> None:
    print(msg, flush=True)


def test_evaluation_root(config) -> Path:
    return evaluation_root(config) / "test"


def test_summary_path(config) -> Path:
    return test_evaluation_root(config) / "summary.json"


def require_passed_evaluation_preflight(config) -> dict:
    path = evaluation_preflight_path(config)
    if not path.is_file():
        raise TestEvaluationError(f"evaluation preflight is missing: {rel(path)}")
    report = json.loads(path.read_text())
    if report.get("status") != "PASSED":
        raise TestEvaluationError(f"evaluation preflight is not PASSED: {rel(path)}")
    protocol_sha = sha256_path(evaluation_protocol_path(config))
    recorded = report.get("evaluation_protocol", {}).get("sha256")
    if recorded != protocol_sha:
        raise TestEvaluationError(
            f"preflight protocol sha {recorded} != current frozen protocol {protocol_sha}"
        )
    return report


def _canonical_json(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, allow_nan=False, sort_keys=False) + "\n").encode()


def _atomic_readonly_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)


def _set_to_list(value):
    if value is None:
        return None
    return sorted(value)


def load_pinned_test_cohorts(config) -> dict:
    """Load primary + Fully-IV test cohorts with feature alignment; verify sizes/ids."""
    policy = json.loads(
        read_pinned(config.manifests["evaluation_policy"].path, config.manifests["evaluation_policy"].sha256)
    )
    features_manifest = json.loads(
        read_pinned(config.manifests["features"].path, config.manifests["features"].sha256)
    )

    primary_meta = policy["primary_evaluation"]
    fully_iv_meta = policy["secondary_analysis"]["cohorts"]["test"]["fully_iv"]
    feat_meta = features_manifest["outputs"]["test_features"]
    ids_meta = features_manifest["outputs"]["test_reaction_ids"]

    primary_n = int(config.expected["primary_test_rows"])
    fully_iv_n = int(config.expected["test_fully_iv_k300_rows"])
    if primary_meta["n"] != primary_n or fully_iv_meta["rows"] != fully_iv_n:
        raise TestEvaluationError(
            f"policy cohort sizes {primary_meta['n']}/{fully_iv_meta['rows']} "
            f"!= configured {primary_n}/{fully_iv_n}"
        )
    if feat_meta["shape"] != [primary_n, config.feature_dim] or ids_meta["shape"] != [primary_n]:
        raise TestEvaluationError("feature manifest shapes do not match primary test size")

    primary_path = ROOT / primary_meta["path"]
    fully_iv_path = ROOT / fully_iv_meta["path"]
    features_path = ROOT / feat_meta["path"]
    ids_path = ROOT / ids_meta["path"]

    primary = pd.read_parquet(io.BytesIO(read_pinned(primary_path, primary_meta["sha256"])))
    fully_iv = pd.read_parquet(io.BytesIO(read_pinned(fully_iv_path, fully_iv_meta["sha256"])))
    features = np.load(io.BytesIO(read_pinned(features_path, feat_meta["sha256"])), allow_pickle=False)
    reaction_ids = np.load(io.BytesIO(read_pinned(ids_path, ids_meta["sha256"])), allow_pickle=False)

    if len(primary) != primary_n:
        raise TestEvaluationError(f"primary test rows {len(primary)} != {primary_n}")
    if len(fully_iv) != fully_iv_n:
        raise TestEvaluationError(f"Fully-IV test rows {len(fully_iv)} != {fully_iv_n}")
    if features.shape != (primary_n, config.feature_dim) or features.dtype != np.float32:
        raise TestEvaluationError(f"test features shape/dtype mismatch: {features.shape} {features.dtype}")
    if not np.isfinite(features).all():
        raise TestEvaluationError("test features contain NaN or Inf")

    primary_ids = primary["reaction_id"].astype(str).to_numpy()
    feature_ids = reaction_ids.astype(str)
    if not np.array_equal(primary_ids, feature_ids):
        raise TestEvaluationError("primary test parquet reaction_id order != feature reaction_ids")
    if len(set(primary_ids)) != primary_n:
        raise TestEvaluationError("primary test reaction ids are not unique")

    fully_iv_ids = fully_iv["reaction_id"].astype(str).to_numpy()
    if len(set(fully_iv_ids)) != fully_iv_n:
        raise TestEvaluationError("Fully-IV test reaction ids are not unique")
    primary_set = set(primary_ids)
    if not set(fully_iv_ids).issubset(primary_set):
        raise TestEvaluationError("Fully-IV reaction ids are not a subset of the primary test cohort")
    # Preserve Fully-IV file order (monotonic subset of primary).
    primary_index = {rid: i for i, rid in enumerate(primary_ids)}
    fully_iv_positions = [primary_index[rid] for rid in fully_iv_ids]
    if fully_iv_positions != sorted(fully_iv_positions):
        raise TestEvaluationError("Fully-IV reaction ids are not in primary cohort order")

    label_keys = load_labels(config)
    vocabulary = frozenset(label_keys)

    def references_from_frame(frame: pd.DataFrame) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for rid, keys in zip(frame["reaction_id"].astype(str), frame["precursor_composition_keys"]):
            keys = list(keys)
            canonical_set_from_keys(keys)  # validate
            out[str(rid)] = keys
        return out

    primary_refs = references_from_frame(primary)
    fully_iv_refs = references_from_frame(fully_iv)
    if set(fully_iv_refs) - set(primary_refs):
        raise TestEvaluationError("Fully-IV references include unknown reaction ids")
    for rid, keys in fully_iv_refs.items():
        if keys != primary_refs[rid]:
            raise TestEvaluationError(f"Fully-IV reference keys differ from primary for {rid}")
        if not frozenset(keys) <= vocabulary:
            raise TestEvaluationError(f"Fully-IV reaction {rid} has OOV reference keys")

    return {
        "primary_n": primary_n,
        "fully_iv_n": fully_iv_n,
        "reaction_ids": [str(r) for r in primary_ids.tolist()],
        "fully_iv_reaction_ids": [str(r) for r in fully_iv_ids.tolist()],
        "features": features,
        "label_keys": label_keys,
        "vocabulary": vocabulary,
        "primary_references": primary_refs,
        "fully_iv_references": fully_iv_refs,
        "artifact_sha256": {
            "primary_test": primary_meta["sha256"],
            "test_fully_iv": fully_iv_meta["sha256"],
            "test_features": feat_meta["sha256"],
            "test_reaction_ids": ids_meta["sha256"],
        },
    }


def hit_counts(
    beam_lists: dict[str, list],
    references: dict[str, list[str]],
    ks: tuple[int, ...] = HIT_KS,
) -> dict[int, dict[str, int | float]]:
    n = len(references)
    tallies = {k: 0 for k in ks}
    for rid, keys in references.items():
        reference = canonical_set_from_keys(keys)
        ranked = []
        for entry in beam_lists.get(rid, []):
            canon = entry.get("canonical")
            if not canon:
                continue
            ranked.append(frozenset(canon))
        for k in ks:
            tallies[k] += int(any(pred == reference for pred in ranked[:k]))
    return {
        k: {"n": n, "correct": tallies[k], "hit_rate": tallies[k] / n}
        for k in ks
    }


def score_predictions(
    preds: dict,
    references: dict[str, list[str]],
    vocabulary: frozenset[str],
) -> dict:
    missing = [rid for rid in references if rid not in preds["greedy"] or rid not in preds["beam_top1"]]
    if missing:
        raise TestEvaluationError(f"missing predictions for {len(missing)} reactions (e.g. {missing[:3]})")
    # Primary decode covers all ids; Fully-IV scores the pinned subset only.
    greedy = {rid: preds["greedy"][rid] for rid in references}
    beam_top1 = {rid: preds["beam_top1"][rid] for rid in references}
    beams = {rid: preds["beams"][rid] for rid in references}
    if any(rid not in beams for rid in references):
        raise TestEvaluationError("beam lists missing for one or more cohort reactions")

    greedy_summary = score_cohort(greedy, references, vocabulary)
    beam_summary = score_cohort(beam_top1, references, vocabulary)
    hits = hit_counts(beams, references)
    return {
        "n": greedy_summary.n,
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
        "beam_hit_at": {str(k): hits[k] for k in HIT_KS},
        "greedy_abstentions": sum(1 for v in greedy.values() if v is None),
        "beam_top1_abstentions": sum(1 for v in beam_top1.values() if v is None),
        "missing_predictions": 0,
    }


def per_reaction_records(
    reaction_ids: list[str],
    references: dict[str, list[str]],
    preds: dict,
) -> list[dict]:
    rows = []
    for rid in reaction_ids:
        ref = canonical_set_from_keys(references[rid])
        greedy = preds["greedy"][rid]
        beam_top1 = preds["beam_top1"][rid]
        beams = preds["beams"][rid]
        ranked = [frozenset(entry["canonical"]) for entry in beams if entry.get("canonical")]
        hit = {str(k): int(any(pred == ref for pred in ranked[:k])) for k in HIT_KS}
        rows.append(
            {
                "reaction_id": rid,
                "reference": sorted(ref),
                "greedy": _set_to_list(greedy),
                "beam_top1": _set_to_list(beam_top1),
                "beams": beams,
                "scores": {
                    "greedy_exact_match": exact_set_match(greedy, ref),
                    "beam_top1_exact_match": exact_set_match(beam_top1, ref),
                    "beam_hit_at": hit,
                },
            }
        )
    return rows


def mean_sd(values: list[float]) -> dict:
    if len(values) < 2:
        return {"mean": float(statistics.mean(values)), "sample_sd": None, "n_seeds": len(values), "values": values}
    return {
        "mean": float(statistics.mean(values)),
        "sample_sd": float(statistics.stdev(values)),
        "n_seeds": len(values),
        "values": values,
    }


def aggregate_seed_metrics(seed_rows: list[dict], cohort_key: str) -> dict:
    metrics = {
        "greedy_exact_match": [],
        "beam_top1_exact_match": [],
        **{f"beam_hit_at_{k}": [] for k in HIT_KS},
    }
    counts = {
        "greedy_exact_match": [],
        "beam_top1_exact_match": [],
        **{f"beam_hit_at_{k}": [] for k in HIT_KS},
    }
    n = None
    for row in seed_rows:
        cohort = row[cohort_key]
        if n is None:
            n = cohort["n"]
        elif cohort["n"] != n:
            raise TestEvaluationError(f"{cohort_key} n mismatch across seeds")
        metrics["greedy_exact_match"].append(cohort["greedy_exact_match"]["exact_match"])
        metrics["beam_top1_exact_match"].append(cohort["beam_top1_exact_match"]["exact_match"])
        counts["greedy_exact_match"].append(cohort["greedy_exact_match"]["correct"])
        counts["beam_top1_exact_match"].append(cohort["beam_top1_exact_match"]["correct"])
        for k in HIT_KS:
            metrics[f"beam_hit_at_{k}"].append(cohort["beam_hit_at"][str(k)]["hit_rate"])
            counts[f"beam_hit_at_{k}"].append(cohort["beam_hit_at"][str(k)]["correct"])
    return {
        "n": n,
        "percentages": {name: mean_sd([100.0 * v for v in vals]) for name, vals in metrics.items()},
        "rates": {name: mean_sd(vals) for name, vals in metrics.items()},
        "correct_counts": {
            name: {
                "values": vals,
                "mean": float(statistics.mean(vals)),
                "sample_sd": float(statistics.stdev(vals)) if len(vals) > 1 else None,
            }
            for name, vals in counts.items()
        },
    }


def serialize_predictions_for_json(preds: dict) -> dict:
    return {
        "greedy": {rid: _set_to_list(v) for rid, v in preds["greedy"].items()},
        "beam_top1": {rid: _set_to_list(v) for rid, v in preds["beam_top1"].items()},
        "beams": preds["beams"],
    }


def run_test_evaluation(config, device: torch.device, batch_size: int | None = None) -> dict:
    configure_determinism(config.determinism)
    check_environment(config, device)
    protocol = require_evaluation_protocol(config)
    selection = require_selection_complete(config)
    preflight = require_passed_evaluation_preflight(config)
    if list(protocol["decoding"].get("modes")) != list(DEFAULT_DECODING_RULES.as_dict()["modes"]):
        raise TestEvaluationError("frozen decoding modes do not match DEFAULT_DECODING_RULES")
    if protocol["decoding"]["beam_width"] != DEFAULT_DECODING_RULES.beam_width:
        raise TestEvaluationError("frozen beam_width does not match DEFAULT_DECODING_RULES")
    if protocol["decoding"]["max_total_length"] != DEFAULT_DECODING_RULES.max_total_length:
        raise TestEvaluationError("frozen max_total_length does not match DEFAULT_DECODING_RULES")
    if protocol["decoding"]["chemistry_reranking"] != DEFAULT_DECODING_RULES.chemistry_reranking:
        raise TestEvaluationError("frozen chemistry_reranking does not match DEFAULT_DECODING_RULES")

    out_root = test_evaluation_root(config)
    summary_path = test_summary_path(config)
    if summary_path.exists():
        raise TestEvaluationError(
            f"test evaluation already exists at {rel(summary_path)}; refuse to overwrite (exactly once)"
        )

    _log("loading pinned test cohorts / features")
    cohorts = load_pinned_test_cohorts(config)
    features = torch.tensor(cohorts["features"], dtype=torch.float32, device=device)
    reaction_ids = cohorts["reaction_ids"]
    label_keys = cohorts["label_keys"]
    vocabulary = cohorts["vocabulary"]
    bs = config.batching.validation_batch_size if batch_size is None else batch_size
    rules = DEFAULT_DECODING_RULES

    # Checkpoint hash checks against selection + protocol + disk.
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
        raise TestEvaluationError(f"checkpoint hash verification failed: {hash_checks}")

    seed_reports = []
    out_root.mkdir(parents=True, exist_ok=True)

    for entry in selection["seeds"]:
        seed = entry["seed"]
        _log(f"seed {seed}: loading checkpoint epoch {entry['selected_epoch']}")
        model = load_selected_model(config, entry, device)
        _log(f"seed {seed}: decode pass 1 (greedy + beam-{rules.beam_width})")
        pass1 = decode_split_predictions(model, features, reaction_ids, label_keys, rules, bs)
        _log(f"seed {seed}: decode pass 2 (determinism check)")
        pass2 = decode_split_predictions(model, features, reaction_ids, label_keys, rules, bs)
        if pass1["greedy"] != pass2["greedy"] or pass1["beams"] != pass2["beams"]:
            raise TestEvaluationError(f"seed {seed}: decoding is not deterministic on the primary test cohort")
        if set(pass1["greedy"]) != set(reaction_ids) or set(pass1["beam_top1"]) != set(reaction_ids):
            raise TestEvaluationError(f"seed {seed}: prediction ids do not cover the primary cohort")
        if any(rid not in pass1["beams"] for rid in reaction_ids):
            raise TestEvaluationError(f"seed {seed}: beam lists missing for primary reactions")

        primary_scores = score_predictions(pass1, cohorts["primary_references"], vocabulary)
        fully_iv_scores = score_predictions(pass1, cohorts["fully_iv_references"], vocabulary)
        if primary_scores["n"] != cohorts["primary_n"] or fully_iv_scores["n"] != cohorts["fully_iv_n"]:
            raise TestEvaluationError("scored cohort sizes do not match configured expectations")
        if primary_scores["missing_predictions"] or fully_iv_scores["missing_predictions"]:
            raise TestEvaluationError("missing predictions after scoring")

        seed_dir = out_root / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        primary_rows = per_reaction_records(reaction_ids, cohorts["primary_references"], pass1)
        fully_iv_rows = per_reaction_records(
            cohorts["fully_iv_reaction_ids"], cohorts["fully_iv_references"], pass1
        )
        seed_payload = {
            "format": TEST_FORMAT,
            "seed": seed,
            "selected_epoch": entry["selected_epoch"],
            "checkpoint_sha256": entry["checkpoint"]["sha256"],
            "deterministic_greedy": True,
            "deterministic_beam": True,
            "primary_test": primary_scores,
            "fully_iv": fully_iv_scores,
        }
        _atomic_readonly_write(seed_dir / "metrics.json", _canonical_json(seed_payload))
        _atomic_readonly_write(
            seed_dir / "primary_predictions.json",
            _canonical_json(
                {
                    "cohort": "primary_test",
                    "n": cohorts["primary_n"],
                    "reactions": primary_rows,
                }
            ),
        )
        _atomic_readonly_write(
            seed_dir / "fully_iv_predictions.json",
            _canonical_json(
                {
                    "cohort": "test_fully_iv_k300",
                    "n": cohorts["fully_iv_n"],
                    "reactions": fully_iv_rows,
                }
            ),
        )
        _atomic_readonly_write(
            seed_dir / "raw_predictions.json",
            _canonical_json(serialize_predictions_for_json(pass1)),
        )
        seed_reports.append(seed_payload)
        _log(
            f"seed {seed}: primary greedy_EM={primary_scores['greedy_exact_match']['exact_match']:.4f} "
            f"beam_top1_EM={primary_scores['beam_top1_exact_match']['exact_match']:.4f} | "
            f"Fully-IV greedy_EM={fully_iv_scores['greedy_exact_match']['exact_match']:.4f} "
            f"beam_top1_EM={fully_iv_scores['beam_top1_exact_match']['exact_match']:.4f}"
        )
        del model
        torch.cuda.empty_cache()

    summary = {
        "format": TEST_FORMAT,
        "status": "PASSED",
        "created_utc": utc_now(),
        "evaluation_protocol": {
            "path": rel(evaluation_protocol_path(config)),
            "sha256": sha256_path(evaluation_protocol_path(config)),
        },
        "evaluation_preflight": {
            "path": rel(evaluation_preflight_path(config)),
            "sha256": sha256_path(evaluation_preflight_path(config)),
            "status": preflight["status"],
        },
        "configuration": {"path": rel(config.source), "sha256": sha256_path(config.source)},
        "decoding_rules": rules.as_dict(),
        "scoring": {
            "implementation": "scripts/canonical_set_scoring.py",
            "rule": "native canonical-set exact match; no artificial OOV-zero rule; no chemistry reranking",
            "hit_at_ks": list(HIT_KS),
        },
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "checkpoint_hash_checks": hash_checks,
        "cohort_verification": {
            "primary_test_rows": cohorts["primary_n"],
            "fully_iv_rows": cohorts["fully_iv_n"],
            "primary_unique_reaction_ids": True,
            "fully_iv_unique_reaction_ids": True,
            "fully_iv_subset_of_primary": True,
            "artifact_sha256": cohorts["artifact_sha256"],
            "zero_missing_predictions": True,
            "deterministic_outputs": True,
        },
        "seeds": seed_reports,
        "aggregate": {
            "primary_test": aggregate_seed_metrics(seed_reports, "primary_test"),
            "fully_iv": aggregate_seed_metrics(seed_reports, "fully_iv"),
        },
        "notes": {
            "best_seed_selection": "not performed",
            "baselines": "not run",
            "chemistry_reranking": "disabled",
            "oov_scoring": "native; OOV-reference failures are capacity, not a special zeroing rule",
        },
    }
    _atomic_readonly_write(summary_path, _canonical_json(summary))
    return {"path": rel(summary_path), "summary": summary}


def _pct(rate: float) -> str:
    return f"{100.0 * rate:.2f}%"


def _print_cohort(title: str, cohort_key: str, seed_rows: list[dict], aggregate: dict) -> None:
    _log(f"\n=== {title} (N={aggregate['n']}) ===")
    for row in seed_rows:
        cohort = row[cohort_key]
        hits = ", ".join(
            f"Hit@{k}={cohort['beam_hit_at'][str(k)]['correct']}/{cohort['n']} "
            f"({_pct(cohort['beam_hit_at'][str(k)]['hit_rate'])})"
            for k in HIT_KS
        )
        g = cohort["greedy_exact_match"]
        b = cohort["beam_top1_exact_match"]
        _log(
            f"  seed {row['seed']}: greedy {g['correct']}/{g['n']} ({_pct(g['exact_match'])}); "
            f"beam_top1 {b['correct']}/{b['n']} ({_pct(b['exact_match'])}); {hits}"
        )
    _log("  mean ± sample SD over seeds (percentages):")
    for key, label in [
        ("greedy_exact_match", "greedy EM"),
        ("beam_top1_exact_match", "beam top-1 EM"),
        *((f"beam_hit_at_{k}", f"beam Hit@{k}") for k in HIT_KS),
    ]:
        stats = aggregate["percentages"][key]
        sd = "n/a" if stats["sample_sd"] is None else f"{stats['sample_sd']:.2f}"
        _log(f"    {label}: {stats['mean']:.2f} ± {sd}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpu", type=int, required=True, help="index within CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        print("CUDA_DEVICE_ORDER=PCI_BUS_ID is required", file=sys.stderr)
        return 3
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    config = load_config(args.config)
    if not torch.cuda.is_available():
        print("a CUDA GPU is required", file=sys.stderr)
        return 3
    if not 0 <= args.gpu < torch.cuda.device_count():
        print(f"gpu {args.gpu} is not visible", file=sys.stderr)
        return 3
    device = torch.device(f"cuda:{args.gpu}")
    try:
        configure_determinism(config.determinism)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3

    try:
        result = run_test_evaluation(config, device)
    except (EnvironmentMismatch, EvaluationProtocolError, TestEvaluationError, ScoringError) as exc:
        print(f"TEST EVALUATION FAILED: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"TEST EVALUATION FAILED: {exc}", file=sys.stderr)
        return 1

    summary = result["summary"]
    _log(f"PASSED: {result['path']}")
    _log(f"evaluation_protocol_sha256 {summary['evaluation_protocol']['sha256']}")
    _log(f"config_sha256 {summary['configuration']['sha256']}")
    _log("checkpoint hash checks:")
    for row in summary["checkpoint_hash_checks"]:
        _log(
            f"  seed {row['seed']}: epoch {row['selected_epoch']} "
            f"match={row['match']} sha256={row['disk_sha256']}"
        )
    _print_cohort("primary_test", "primary_test", summary["seeds"], summary["aggregate"]["primary_test"])
    _print_cohort("fully_iv", "fully_iv", summary["seeds"], summary["aggregate"]["fully_iv"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
