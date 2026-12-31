#!/usr/bin/env python3
"""Recompute every released comparison from the per-reaction predictions.

Runs on CPU and exits non-zero if any input is altered or any result differs
from the expected values in analysis/expected/.
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "scoring"))
import common as C  # noqa: E402

ANALYSES = ("main_comparison", "reranking", "routes_novelty", "followup", "paired_stats")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=ANALYSES, default=list(ANALYSES))
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT, help="output directory (default: outputs/analysis)")
    args = ap.parse_args()
    ok = True
    for name in args.only:
        t0 = time.time()
        print(f"running {name} ...", flush=True)
        try:
            ok &= C.execute(name, importlib.import_module(name).compute, args.out)
        except C.CheckError as exc:
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            ok = False
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
