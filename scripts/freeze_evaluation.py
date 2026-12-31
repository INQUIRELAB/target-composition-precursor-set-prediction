#!/usr/bin/env python3
"""Freeze the K=300 target-composition evaluation protocol (does not open test data).

Resolves decoding rules, selected-checkpoint hashes, scorer identity and code hashes,
then writes (read-only, once):

    <protocol_root>/evaluation/frozen/resolved_evaluation_protocol.json
    <protocol_root>/evaluation/frozen/resolved_evaluation_protocol.json.sha256
    <protocol_root>/evaluation/frozen/commands.sh

Re-running with identical inputs only verifies; different inputs are refused.
Does not run decoding or test evaluation.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.target_composition.access_guard import ArtifactAccessMonitor  # noqa: E402
from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.decoding import DEFAULT_DECODING_RULES  # noqa: E402
from src.target_composition.evaluation import (  # noqa: E402
    evaluation_commands_path,
    evaluation_protocol_path,
    freeze_evaluation_protocol,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        sha, written = freeze_evaluation_protocol(config, DEFAULT_DECODING_RULES)
    if monitor.violations:
        print(f"test artifacts were opened while freezing: {monitor.violations}", file=sys.stderr)
        return 2
    print(f"{'FROZEN' if written else 'VERIFIED (already frozen, identical)'}: {rel(evaluation_protocol_path(config))}")
    print(f"sha256 {sha}")
    print(f"commands: {rel(evaluation_commands_path(config))}")
    print("decoding rules:")
    for key, value in DEFAULT_DECODING_RULES.as_dict().items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.exit(main())
