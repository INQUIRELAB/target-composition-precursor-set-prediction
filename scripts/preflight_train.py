#!/usr/bin/env python3
"""Verify the frozen time_verified_canonical artifacts before any generator training.

Writes <output_root>/preflight/artifact_verification_config-<config sha256[:16]>.json
(once per configuration; a PASSED record is never overwritten) and exits non-zero if any check fails.
Test artifacts are checked by hash, parquet footer and .npy header only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.target_composition.config import DEFAULT_CONFIG, load_config, rel  # noqa: E402
from src.target_composition.protocol import preflight_path  # noqa: E402
from src.target_composition.verification import sha256_file, verify_frozen_artifacts  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load_config(args.config)
    report = verify_frozen_artifacts(config)

    out = preflight_path(config)
    if out.exists() and json.loads(out.read_text()).get("status") == "PASSED":
        # A PASSED record is pinned by the frozen protocol and is never overwritten,
        # but artifacts damaged since then must still fail this run.
        for failure in report.failures():
            print(f"FAIL {failure['check']}: expected {failure['expected']!r}, observed {failure['observed']!r}")
        print(f"{rel(out)} already exists for this configuration; PASSED preflight records are never overwritten")
        return 0 if report.passed else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "PASSED" if report.passed else "FAILED",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "config": {"path": rel(config.source), "sha256": sha256_file(config.source)},
        "code": {"path": rel(Path(__file__)), "sha256": sha256_file(Path(__file__))},
        "n_checks": len(report.checks),
        "n_failed": len(report.failures()),
        "checks": report.checks,
    }
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, out)
    for failure in report.failures():
        print(f"FAIL {failure['check']}: expected {failure['expected']!r}, observed {failure['observed']!r}")
    print(f"{payload['status']}: {payload['n_checks'] - payload['n_failed']}/{payload['n_checks']} checks -> {rel(out)}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
