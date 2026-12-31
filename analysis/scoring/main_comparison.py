#!/usr/bin/env python3
"""Exact match and Hit@k for TC and every baseline.

Top-1 exact match credits the single `top1` set of each reaction. A missing or
invalid prediction is a miss and stays in the denominator.

Hit@k follows the standardized shortlist comparison: invalid and duplicate
candidates are dropped before ranking. For Mistral, `hit_at_raw` in results.json
also keeps every candidate at its original position.
"""

import common as C

KS = (1, 3, 5, 10)
TC_KS = (2, 3, 4, 5, 10)
# Methods originally reported on the K=150 fully in-vocabulary subset.
K150_METHODS = ("composition_k150", "element_frequency", "anion_family_frequency", "knn", "retrieval_retro_k3", "retrieval_retro_k10", "mistral_10")
COHORTS = {"primary": "Primary test", "fully_iv": "K=300 fully in-vocabulary", "fully_iv_k150": "K=150 fully in-vocabulary"}


def compute(out):
    d = C.load_data()
    res = {"cohorts": {}, "tc_decoding": {}}
    report = ["# Main comparison", "", "Values in %. Seeded methods: mean ± sample SD over five seeds.", ""]
    csv_rows = []
    for coh, ids in d.cohorts().items():
        keys = K150_METHODS if coh == "fully_iv_k150" else list(C.methods())
        n = len(ids)
        block, rows = {}, []
        for key in keys:
            meta = C.methods()[key]
            runs = C.load_runs(key)
            b = {"top1": C.agg([C.n_correct(r.top1, ids, d) for r in runs], n),
                 "empty_or_invalid_top1": [sum(not r.top1[i] for i in ids) for r in runs]}
            metrics = {"top1": b["top1"]}
            if meta["ranked"]:
                for mode, distinct in (("hit_at", True), ("hit_at_raw", False))[:2 if key == "mistral_10" else 1]:
                    hc = [C.hit_counts(r, ids, d, KS, distinct) for r in runs]
                    b[mode] = {str(k): C.agg([h[k] for h in hc], n) for k in KS}
                    metrics.update({f"{mode}_{k}": v for k, v in b[mode].items()})
            block[key] = b
            rows.append([meta["label"], C.fmt(b["top1"])] + [C.fmt(b["hit_at"][str(k)]) if meta["ranked"] else "n/a" for k in KS])
            for m, v in metrics.items():
                for r, c, p in zip(runs, v["counts"], v["percent"]["values"]):
                    csv_rows.append([coh, key, "" if r.seed is None else r.seed, m, n, c, f"{p:.4f}"])
        res["cohorts"][coh] = block
        report += [f"## {COHORTS[coh]} (N={n:,})", ""] + C.table(["Method", "Top-1 exact match"] + [f"Hit@{k}" for k in KS], rows)
        if coh != "fully_iv_k150":
            runs = C.load_runs("tc")
            hc = [C.hit_counts(r, ids, d, TC_KS, False) for r in runs]
            res["tc_decoding"][coh] = {"greedy": C.agg([C.n_correct(r.greedy, ids, d) for r in runs], n),
                                       "beam_hit_at": {str(k): C.agg([h[k] for h in hc], n) for k in TC_KS}}
    report += ["Hit@k drops invalid and duplicate candidates before ranking. `mistral_1` is the single-candidate run; "
               "the top-1 of `mistral_10` is the first of ten candidates.", "", "## TC decoding", ""]
    report += C.table(["Metric"] + [COHORTS[c] for c in res["tc_decoding"]],
                      [["Greedy exact match"] + [C.fmt(v["greedy"]) for v in res["tc_decoding"].values()]] +
                      [[f"Beam Hit@{k}"] + [C.fmt(v["beam_hit_at"][str(k)]) for v in res["tc_decoding"].values()] for k in TC_KS])
    C.write_csv(out / "per_run.csv", ["cohort", "method", "seed", "metric", "n", "correct", "percent"], csv_rows)
    return res, report


if __name__ == "__main__":
    C.cli("main_comparison", compute, __doc__)
