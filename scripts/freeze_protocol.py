#!/usr/bin/env python3
"""Freeze the K=300 target-composition training protocol (does not train).

Resolves every effective training value from the canonical configuration, the PASSED
preflight and the current training code, verifies the runtime against the pinned
environment, and writes (read-only, once):

    <protocol_root>/frozen/resolved_protocol.json
    <protocol_root>/frozen/resolved_protocol.json.sha256
    <protocol_root>/frozen/commands.sh

Re-running with identical inputs only verifies; different inputs are refused.

Run with CUDA_DEVICE_ORDER=PCI_BUS_ID and without CUDA_VISIBLE_DEVICES so that the
--gpu-assignment indices are physical PCI-ordered GPUs, each of which is checked
against the pinned device name.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.target_composition.access_guard import ArtifactAccessMonitor  # noqa: E402
from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.protocol import (  # noqa: E402
    EnvironmentMismatch,
    check_environment,
    commands_path,
    freeze_protocol,
    protocol_json_path,
)


def parse_assignment(raw: str) -> dict[int, int]:
    assignment = {}
    for item in raw.split(","):
        seed, _, gpu = item.partition(":")
        if not seed.strip().isdigit() or not gpu.strip().isdigit():
            raise argparse.ArgumentTypeError(f"expected seed:gpu pairs, got {item!r}")
        if int(seed) in assignment:
            raise argparse.ArgumentTypeError(f"seed {seed} assigned twice")
        assignment[int(seed)] = int(gpu)
    return assignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpu-assignment", type=parse_assignment, required=True,
                        help="seed:physical_gpu pairs, e.g. 0:0,42:2,123:3,456:4,789:5")
    args = parser.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise SystemExit("run with CUDA_DEVICE_ORDER=PCI_BUS_ID")
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is required to verify the pinned device")
    for seed, gpu in sorted(args.gpu_assignment.items()):
        if not 0 <= gpu < torch.cuda.device_count():
            raise SystemExit(f"seed {seed}: GPU {gpu} does not exist")
        check_environment(config, torch.device(f"cuda:{gpu}"))
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        sha, written = freeze_protocol(config, args.gpu_assignment)
    if monitor.violations:
        raise SystemExit(f"test artifacts were opened while freezing: {monitor.violations}")
    print(f"{'FROZEN' if written else 'VERIFIED (already frozen, identical)'}: {rel(protocol_json_path(config))}")
    print(f"sha256 {sha}")
    print(f"commands: {rel(commands_path(config))}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except EnvironmentMismatch as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(3)
