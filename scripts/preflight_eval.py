#!/usr/bin/env python3
"""Preflight the frozen evaluation protocol on validation data (never opens test artifacts).

Requires the evaluation protocol to already be frozen. Verifies:
  - checkpoint_selection.json covers seeds 0,42,123,456,789
  - every selected checkpoint sha256 matches the selection record and the file on disk
  - greedy and beam-10 decoding are deterministic across two passes on validation
  - the shared canonical-set scorer accepts finished predictions
  - no test artifact is opened

Writes <protocol_root>/evaluation/preflight/decoding_verification.json (once).
Does not run test evaluation.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.target_composition.access_guard import ArtifactAccessMonitor  # noqa: E402
from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.decoding import DEFAULT_DECODING_RULES  # noqa: E402
from src.target_composition.evaluation import run_evaluation_preflight  # noqa: E402
from src.target_composition.protocol import EnvironmentMismatch  # noqa: E402
from src.target_composition.training import configure_determinism  # noqa: E402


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

    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        try:
            report = run_evaluation_preflight(config, device, DEFAULT_DECODING_RULES)
        except EnvironmentMismatch as exc:
            print(f"environment mismatch: {exc}", file=sys.stderr)
            return 3
        except Exception as exc:
            print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
            return 1
    if monitor.violations:
        print(f"test artifacts were opened: {monitor.violations}", file=sys.stderr)
        return 2

    print(f"PASSED: {report['path']}")
    print(f"evaluation_protocol_sha256 {report['evaluation_protocol']['sha256']}")
    print(f"config_sha256 {report['configuration']['sha256']}")
    print(f"test_artifacts_opened {report['test_artifacts_opened']}")
    print("checkpoint hash checks:")
    for row in report["checkpoint_hash_checks"]:
        print(
            f"  seed {row['seed']}: epoch {row['selected_epoch']} "
            f"match={row['match']} sha256={row['disk_sha256']}"
        )
    print("validation determinism / EM (preflight only; not test):")
    for row in report["seeds"]:
        g = row["greedy_exact_match"]
        b = row["beam_top1_exact_match"]
        print(
            f"  seed {row['seed']}: greedy_EM={g['exact_match']:.4f} "
            f"({g['correct']}/{g['n']}) beam_top1_EM={b['exact_match']:.4f} "
            f"({b['correct']}/{b['n']}) abstain_g={row['greedy_abstentions']} "
            f"abstain_b={row['beam_top1_abstentions']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
