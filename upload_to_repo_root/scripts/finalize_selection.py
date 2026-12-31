#!/usr/bin/env python3
"""Verify all five seeds of the frozen protocol and record checkpoint selection.

Run only after every seed is COMPLETED. Writes (read-only, once)
<protocol_root>/selection/checkpoint_selection.json and its .sha256. Until this has
succeeded, `selection.require_selection_complete` keeps test artifacts locked.
This process itself never opens a test artifact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.target_composition.access_guard import ArtifactAccessMonitor  # noqa: E402
from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.protocol import verify_frozen_protocol  # noqa: E402
from src.target_composition.selection import SelectionIncomplete, finalize_selection, selection_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    config = load_config(parser.parse_args().config)
    with ArtifactAccessMonitor(config.test_artifacts) as monitor:
        _, protocol_sha = verify_frozen_protocol(config)
        try:
            record, written = finalize_selection(config)
        except SelectionIncomplete as exc:
            print(f"NOT FINALIZED: {exc}", file=sys.stderr)
            return 1
    if monitor.violations:
        print(f"test artifacts were opened: {monitor.violations}", file=sys.stderr)
        return 2
    print(f"{'FINALIZED' if written else 'VERIFIED'} under protocol {protocol_sha}: {rel(selection_path(config))}")
    for entry in record["seeds"]:
        print(f"  seed {entry['seed']}: epoch {entry['selected_epoch']} "
              f"val_loss {entry['selected_validation_loss']:.6f} ({entry['stop_reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
