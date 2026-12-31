"""Shared loading, scoring and output helpers for the released predictions."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pyarrow.parquet as pq

sys.dont_write_bytecode = True
ANALYSIS = Path(__file__).resolve().parents[1]
ROOT = ANALYSIS.parent
SPLIT = ROOT / "artifacts" / "time_verified_canonical"
DEFAULT_OUT = ROOT / "outputs" / "analysis"
sys.path.insert(0, str(ROOT / "scripts"))

from canonical_set_scoring import (  # noqa: E402
    canonical_key_of_formula,
    canonical_set_from_keys,
    exact_set_match,
)
from chon_rule import elements_from_composition_key  # noqa: E402

SEEDS = (0, 42, 123, 456, 789)
STRATA = (
    "seen_target_seen_precursor_set",
    "seen_target_unseen_precursor_set",
    "unseen_target_seen_precursor_set",
    "unseen_target_unseen_precursor_set",
)
PSet = frozenset[str] | None


class CheckError(RuntimeError):
    """A released input or a recomputed value is inconsistent."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckError(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_set(keys) -> PSet:
    return None if keys is None else canonical_set_from_keys(keys)


_key = lru_cache(maxsize=None)(canonical_key_of_formula)


def from_formulas(formulas) -> PSet:
    """Cached equivalent of canonical_set_from_formulas."""
    keys = [_key(f) for f in formulas]
    return None if any(k is None for k in keys) else frozenset(keys)


def show(s: PSet) -> str:
    return "" if s is None else " + ".join(sorted(s))


# ------------------------------------------------------------------ statistics

def pct(c: float, n: int) -> float:
    return 100.0 * c / n if n else 0.0


def mean_sd(values) -> dict[str, Any]:
    values = [float(v) for v in values]
    return {"mean": statistics.fmean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n_runs": len(values), "values": values}


def agg(counts, n: int) -> dict[str, Any]:
    counts = [int(c) for c in counts]
    return {"n": n, "counts": counts, "mean_count": statistics.fmean(counts), "percent": mean_sd(pct(c, n) for c in counts)}


def fmt(block: dict[str, Any], digits: int = 2) -> str:
    b = block.get("percent", block)
    if b["n_runs"] == 1:
        return f"{b['mean']:.{digits}f}"
    return f"{b['mean']:.{digits}f} ± {b['sample_sd']:.{digits}f}"


# ------------------------------------------------------------------ data

@lru_cache(maxsize=None)
def manifest() -> dict:
    return json.loads((ANALYSIS / "manifest.json").read_text(encoding="utf-8"))


def read_jsonl(rel: str) -> list[dict]:
    path = ANALYSIS / rel
    check(path.is_file(), f"missing file analysis/{rel}")
    meta = manifest()["files"][rel]
    check(sha256_file(path) == meta["sha256"], f"sha256 mismatch for analysis/{rel}")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    check(len(rows) == meta["rows"], f"row count mismatch for analysis/{rel}")
    return rows


def read_split(name: str) -> list[tuple[str, str, frozenset[str]]]:
    path = SPLIT / f"{name}.parquet"
    check(sha256_file(path) == manifest()["inputs"][f"{name}.parquet"], f"sha256 mismatch for {path}")
    cols = ["reaction_id", "target_composition_key", "precursor_composition_keys"]
    t = pq.read_table(path, columns=cols).to_pydict()
    return [(str(r), str(g), canonical_set_from_keys(k)) for r, g, k in zip(*(t[c] for c in cols))]


def vocabulary(k: int) -> frozenset[str]:
    path = SPLIT / "vocabulary" / f"labels_k{k}.json"
    check(sha256_file(path) == manifest()["inputs"][f"vocabulary/labels_k{k}.json"], f"sha256 mismatch for {path}")
    return frozenset(e["composition_key"] for e in json.loads(path.read_text(encoding="utf-8"))["labels"])


@dataclass
class Data:
    ids: list[str]
    target: dict[str, str]
    ref: dict[str, frozenset[str]]
    earlier: dict[str, frozenset]  # target -> train ∪ validation precursor sets
    future: dict[str, frozenset]   # target -> test precursor sets
    group: dict[str, str]
    familiar: dict[str, bool]
    iv: dict[str, bool]
    iv150: dict[str, bool]
    system_seen: dict[str, bool]
    unique: list[str]              # first test reaction per target, in parquet order

    def cohorts(self) -> dict[str, list[str]]:
        return {"primary": self.ids, "fully_iv": [i for i in self.ids if self.iv[i]],
                "fully_iv_k150": [i for i in self.ids if self.iv150[i]]}


@lru_cache(maxsize=None)
def load_data() -> Data:
    """Rebuild strata and route inventories from the released splits and check them against strata/."""
    earlier: dict[str, set] = defaultdict(set)
    seen_sets: set = set()
    for name in ("train", "validation"):
        for _, t, s in read_split(name):
            earlier[t].add(s)
            seen_sets.add(s)
    systems = {elements_from_composition_key(t) for t in earlier}
    test = read_split("test")
    future: dict[str, set] = defaultdict(set)
    for _, t, s in test:
        future[t].add(s)
    v300, v150 = vocabulary(300), vocabulary(150)
    d = Data(ids=[r for r, _, _ in test], target={}, ref={}, earlier={}, future={t: frozenset(v) for t, v in future.items()},
             group={}, familiar={}, iv={}, iv150={}, system_seen={}, unique=[])
    strata = read_jsonl("strata/strata.jsonl.gz")
    check(len(strata) == len(test), "strata size mismatch")
    for (rid, t, s), row in zip(test, strata):
        fam, seen, first = t in earlier, s in seen_sets, t not in d.earlier
        g = f"{'seen' if fam else 'unseen'}_target_{'seen' if seen else 'unseen'}_precursor_set"
        d.earlier[t] = frozenset(earlier.get(t, ()))
        check(s not in d.earlier[t], f"{rid}: test route also occurs in train/validation")
        d.target[rid], d.ref[rid], d.group[rid], d.familiar[rid] = t, s, g, fam
        d.iv[rid], d.iv150[rid] = s <= v300, s <= v150
        d.system_seen[rid] = elements_from_composition_key(t) in systems
        if first:
            d.unique.append(rid)
        rebuilt = {"reaction_id": rid, "target": t, "group": g, "target_seen": fam, "precursor_set_seen": seen,
                   "n_earlier_routes": len(d.earlier[t]), "n_test_routes": len(d.future[t]),
                   "unique_target_representative": first}
        check(rebuilt == row, f"{rid}: rebuilt stratum differs from strata/strata.jsonl.gz")
    return d


@dataclass
class Run:
    seed: int | None
    top1: dict[str, PSet]
    cands: dict[str, list[PSet]] = field(default_factory=dict)
    greedy: dict[str, PSet] = field(default_factory=dict)
    rerank: dict[str, dict] = field(default_factory=dict)


def methods() -> dict[str, dict]:
    return manifest()["methods"]


def label(key: str) -> str:
    return methods()[key]["label"]


@lru_cache(maxsize=None)
def load_runs(key: str) -> tuple[Run, ...]:
    d = load_data()
    runs = []
    for meta in methods()[key]["runs"]:
        rows = read_jsonl(meta["file"])
        check([r["reaction_id"] for r in rows] == d.ids, f"{meta['file']}: reaction ids differ from test.parquet")
        run = Run(meta["seed"], {})
        for r in rows:
            rid = r["reaction_id"]
            run.top1[rid] = to_set(r["top1"])
            if "candidates" in r:
                run.cands[rid] = [to_set(c) for c in r["candidates"]]
            if "greedy" in r:
                run.greedy[rid] = to_set(r["greedy"])
            if "rerank" in r:
                run.rerank[rid] = {**r["rerank"], "selected": to_set(r["rerank"]["selected"])}
            if "raw_formulas" in r:
                parsed = [from_formulas(p) for p in r["raw_formulas"]]
                check(run.top1[rid] == (parsed[0] if parsed else None), f"{key} {rid}: top1 differs from raw formulas")
                check("candidates" not in r or run.cands[rid] == parsed, f"{key} {rid}: candidates differ from raw formulas")
        runs.append(run)
    return tuple(runs)


def by_seed(key: str) -> dict[int, Run]:
    return {r.seed: r for r in load_runs(key)}


# ------------------------------------------------------------------ scoring

def n_correct(preds: dict[str, PSet], ids, d: Data) -> int:
    return sum(exact_set_match(preds[i], d.ref[i]) for i in ids)


def distinct_valid(cands: list[PSet]) -> list[frozenset[str]]:
    """Drop invalid candidates and duplicates, keeping first-seen order."""
    return list(dict.fromkeys(c for c in cands if c is not None))


def first_rank(cands: list[PSet], ref) -> int | None:
    for k, c in enumerate(cands, 1):
        if c is not None and c == ref:
            return k
    return None


def hit_counts(run: Run, ids, d: Data, ks, distinct: bool = True) -> dict[int, int]:
    out = dict.fromkeys(ks, 0)
    for i in ids:
        k0 = first_rank(distinct_valid(run.cands[i]) if distinct else run.cands[i], d.ref[i])
        if k0 is not None:
            for k in ks:
                out[k] += k0 <= k
    return out


# ------------------------------------------------------------------ output

def table(header, rows) -> list[str]:
    return ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""]


def write_csv(path: Path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def compare(got, exp, path: str = "") -> list[str]:
    """Differences between two JSON trees; floats agree to a small tolerance."""
    if isinstance(exp, dict) and isinstance(got, dict):
        out = [f"{path}/{k}: missing" for k in exp.keys() - got.keys()]
        out += [f"{path}/{k}: unexpected" for k in got.keys() - exp.keys()]
        for k in exp.keys() & got.keys():
            out += compare(got[k], exp[k], f"{path}/{k}")
        return out
    if isinstance(exp, list) and isinstance(got, list):
        if len(exp) != len(got):
            return [f"{path}: length {len(got)} != {len(exp)}"]
        return [m for i, (g, e) in enumerate(zip(got, exp)) for m in compare(g, e, f"{path}[{i}]")]
    if isinstance(exp, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
        return [] if math.isclose(got, exp, rel_tol=1e-6, abs_tol=1e-8) else [f"{path}: {got} != {exp}"]
    return [] if got == exp else [f"{path}: {got!r} != {exp!r}"]


def execute(name: str, compute: Callable[[Path], tuple[dict, list[str]]], out_root: Path, verify: bool = True) -> bool:
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    result, report = compute(out)
    text = json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    (out / "results.json").write_text(text, encoding="utf-8")
    (out / "report.md").write_text("\n".join(report).rstrip() + "\n", encoding="utf-8")
    if not verify:
        return True
    expected = json.loads((ANALYSIS / "expected" / f"{name}.json").read_text(encoding="utf-8"))
    diffs = compare(json.loads(text), expected)
    for m in diffs[:20]:
        print(f"  MISMATCH {m}", file=sys.stderr)
    print(f"{'FAILED' if diffs else 'PASSED'} {name}: " + (f"{len(diffs)} differences" if diffs else "matches expected values") + f" -> {out / 'report.md'}")
    return not diffs


def cli(name: str, compute, doc: str) -> None:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default: outputs/analysis)")
    args = ap.parse_args()
    sys.exit(0 if execute(name, compute, args.out) else 1)
