#!/usr/bin/env python3
"""Elemental (C/H/O/N) reranking of saved candidate lists.

Re-applies the rule in chon_rule.py to the saved candidates, checks every decision
against the released one, and scores the prediction before and after reranking.
The rule never sees the reference. Invalid candidates are skipped, so for Mistral
the fallback is the first valid candidate.
"""

from collections import Counter

import common as C
from chon_rule import COMPATIBILITY_KS, compatibility_at_k, elements_from_composition_key, select_chon_compatible

METHODS = ("tc", "knn", "mistral_10")


def recompute(run, d):
    out = {}
    for i in d.ids:
        x = select_chon_compatible(run.cands[i], elements_from_composition_key(d.target[i]))
        got = {"selected": x.selected, "selected_rank": x.selected_rank, "fallback": x.fallback,
               "changed_from_top1": x.changed_from_top1, "n_valid_candidates": x.n_beams,
               "compatible_ranks": list(x.compatible_ranks)}
        C.check(got == run.rerank[i], f"{i}: recomputed reranking decision differs from the released one")
        out[i] = got
    return out


def score(run, dec, ids, d):
    before = [C.exact_set_match(run.top1[i], d.ref[i]) for i in ids]
    after = [C.exact_set_match(dec[i]["selected"], d.ref[i]) for i in ids]
    ranks = Counter(dec[i]["selected_rank"] for i in ids if not dec[i]["fallback"])
    fb = sum(dec[i]["fallback"] for i in ids)
    return {"before": sum(before), "after": sum(after), "selected": len(ids) - fb, "fallback": fb,
            "changed_from_top1": sum(dec[i]["changed_from_top1"] for i in ids),
            "wrong_to_correct": sum(a > b for a, b in zip(after, before)),
            "correct_to_wrong": sum(b > a for a, b in zip(after, before)),
            "selected_rank_distribution": {str(k): ranks[k] for k in COMPATIBILITY_KS},
            "compatibility_at_k": {str(k): sum(compatibility_at_k(dec[i]["compatible_ranks"], k) for i in ids) for k in COMPATIBILITY_KS}}


def compute(out):
    d = C.load_data()
    res, rows, csv_rows = {}, [], []
    cohorts = d.cohorts()
    for key in METHODS:
        runs = C.load_runs(key)
        decs = [recompute(r, d) for r in runs]
        res[key] = {}
        for coh in ("primary", "fully_iv"):
            ids = cohorts[coh]
            per = [score(r, x, ids, d) for r, x in zip(runs, decs)]
            b = {"before": C.agg([p["before"] for p in per], len(ids)), "after": C.agg([p["after"] for p in per], len(ids)),
                 "gain_pp": C.mean_sd(C.pct(p["after"] - p["before"], len(ids)) for p in per),
                 "per_run": {("run" if r.seed is None else str(r.seed)): p for r, p in zip(runs, per)}}
            res[key][coh] = b
            avg = lambda f: f"{sum(p[f] for p in per) / len(per):.1f}"
            rows.append([C.label(key), coh, len(ids), C.fmt(b["before"]), C.fmt(b["after"]), C.fmt(b["gain_pp"]),
                         avg("wrong_to_correct"), avg("correct_to_wrong"), avg("changed_from_top1"), avg("fallback")])
            for r, p in zip(runs, per):
                csv_rows.append([key, coh, "" if r.seed is None else r.seed, len(ids)] + [p[f] for f in FIELDS])
    C.write_csv(out / "per_run.csv", ["method", "cohort", "seed", "n", *FIELDS], csv_rows)
    report = ["# Elemental reranking", "", "Rule: E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}. "
              "Every recomputed decision matches the released one. Counts are means over runs.", ""]
    report += C.table(["Method", "Cohort", "N", "Before %", "After %", "Gain (pp)", "Wrong→correct", "Correct→wrong", "Changed", "Fallback"], rows)
    return res, report


FIELDS = ("before", "after", "selected", "fallback", "changed_from_top1", "wrong_to_correct", "correct_to_wrong")

if __name__ == "__main__":
    C.cli("reranking", compute, __doc__)
