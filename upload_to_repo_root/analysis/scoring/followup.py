#!/usr/bin/env python3
"""Follow-up analyses on vocabulary coverage, route ambiguity and candidate ranking.

coverage      Vocabulary coverage per novelty stratum and exact match on both denominators.
compatibility Unseen vs familiar targets on fully in-vocabulary references satisfying the elemental rule.
extension     How often top-1 returns an earlier route A when the reference is A + B.
non_nested    Familiar-target reactions whose reference neither contains nor is contained in an earlier route.
filtering     Hit@10 and top-1 after removing earlier routes from the saved beams.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Callable

import numpy as np

import common as C
from common import check, write_csv
from chon_rule import SACRIFICIAL_ELEMENTS, elements_from_composition_key as elems, is_chon_compatible

SEEDS = C.SEEDS
N_BOOT, BOOT_SEED = 10000, 0

STRATA = {
    "seen_target_seen_precursor_set": "Target seen / set seen",
    "seen_target_unseen_precursor_set": "Target seen / set unseen",
    "unseen_target_seen_precursor_set": "Target unseen / set seen",
    "unseen_target_unseen_precursor_set": "Target unseen / set unseen",
}
OUTCOMES = {
    "qualifying_parent_A": "Qualifying parent A",
    "other_earlier_route": "Different earlier route",
    "exact_reference": "Exact test reference",
    "none": "None of these",
}


def pct(c: float, n: int) -> float:
    return 100.0 * c / n if n else 0.0


def mean_sd(values: list[float]) -> dict[str, Any]:
    values = [float(v) for v in values]
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n_seeds": len(values),
        "values": values,
    }


def agg(counts: list[int], n: int) -> dict[str, Any]:
    return {"n": n, "count": mean_sd(counts), "percent": mean_sd([pct(c, n) for c in counts])}


def fmt(block: dict[str, Any], unit: str = "") -> str:
    return f"{block['mean']:.2f} ± {block['sample_sd']:.2f}{unit}"


def show(s: frozenset[str] | None) -> str:
    return "" if s is None else " + ".join(sorted(s))


def is_qualifying_parent(parent: frozenset[str], ref: frozenset[str], target: frozenset[str]) -> bool:
    """ref = A + B, where every compound in B adds a foreign non-CHON element and no target non-CHON element."""
    if not parent < ref:
        return False
    target_core = target - SACRIFICIAL_ELEMENTS
    for b in ref - parent:
        core = elems(b) - SACRIFICIAL_ELEMENTS
        if not core or core & target_core:
            return False
    return True


def outcome(pred, rec) -> str:
    if pred is None:
        return "none"
    if pred == rec["ref"]:
        return "exact_reference"
    if pred in rec["parents"]:
        return "qualifying_parent_A"
    if pred in rec["earlier"]:
        return "other_earlier_route"
    return "none"


def load_all():
    d = C.load_data()
    recs = {}
    for rid in d.ids:
        t, ref = d.target[rid], d.ref[rid]
        te, prev = elems(t), d.earlier[t]
        recs[rid] = {"target": t, "ref": ref, "group": d.group[rid], "familiar": d.familiar[rid], "iv": d.iv[rid],
                     "eq2": is_chon_compatible(te, ref), "earlier": prev,
                     "parents": frozenset(a for a in prev if is_qualifying_parent(a, ref, te)),
                     "nested": any(a <= ref or ref <= a for a in prev)}
    tc, ml = {}, {}
    for s, run in C.by_seed("tc").items():
        per = {}
        for rid, rec in recs.items():
            top1, ref = run.top1[rid], rec["ref"]
            beams = run.cands[rid][:10]
            kept = [b for b in beams if b not in rec["earlier"]]
            filt = kept[0] if kept else None
            per[rid] = {"top1": top1, "hit1": top1 == ref, "hit10": ref in beams, "chon": run.rerank[rid]["selected"] == ref,
                        "filtered": filt, "hit_filtered": filt is not None and filt == ref,
                        "n_removed": len(beams) - len(kept), "outcome": outcome(top1, rec)}
        tc[s] = per
    ml = {s: r.top1 for s, r in C.by_seed("multilabel").items()}
    return recs, tc, ml, C.load_runs("element_frequency")[0].top1


def score(ids, tc, key="hit1") -> dict[str, Any]:
    return agg([sum(tc[s][k][key] for k in ids) for s in SEEDS], len(ids))


def boot_draws(ids, recs, tc, rng) -> np.ndarray:
    """Target-cluster bootstrap of the seed-averaged top-1 accuracy (%)."""
    clusters: dict[str, list[float]] = {}
    for k in ids:
        c = clusters.setdefault(recs[k]["target"], [0.0, 0.0])
        c[0] += sum(tc[s][k]["hit1"] for s in SEEDS) / len(SEEDS)
        c[1] += 1
    arr = np.array([clusters[t] for t in sorted(clusters)])
    out = np.empty(N_BOOT)
    for i in range(0, N_BOOT, 500):
        idx = rng.integers(0, len(arr), size=(500, len(arr)))
        sums = arr[idx].sum(axis=1)
        out[i:i + 500] = 100.0 * sums[:, 0] / sums[:, 1]
    return out


def ci(draws: np.ndarray) -> list[float]:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def contrast(unseen, familiar, recs, tc, rng) -> dict[str, Any]:
    u, f = score(unseen, tc), score(familiar, tc)
    bu, bf = boot_draws(unseen, recs, tc, rng), boot_draws(familiar, recs, tc, rng)
    u["ci95"], f["ci95"] = ci(bu), ci(bf)
    u["n_targets"] = len({recs[k]["target"] for k in unseen})
    f["n_targets"] = len({recs[k]["target"] for k in familiar})
    return {
        "unseen": u,
        "familiar": f,
        "gap_pp": mean_sd([a - b for a, b in zip(u["percent"]["values"], f["percent"]["values"])]),
        "gap_ci95": ci(bu - bf),
    }




def coverage(recs, tc, ml, ef) -> dict[str, Any]:
    out = {}
    for g, label in STRATA.items():
        ids = [k for k, r in recs.items() if r["group"] == g]
        iv = [k for k in ids if recs[k]["iv"]]
        block = {"label": label, "n_total": len(ids), "n_fully_iv": len(iv), "fully_iv_percent": pct(len(iv), len(ids))}
        for name, sub in (("full_cohort", ids), ("fully_iv", iv)):
            n_ef = sum(ef[k] == recs[k]["ref"] for k in sub)
            block[name] = {
                "tc_k300_beam_top1": score(sub, tc),
                "tc_k300_chon_reranked": score(sub, tc, "chon"),
                "multi_label_k300": agg([sum(ml[s][k] == recs[k]["ref"] for k in sub) for s in SEEDS], len(sub)),
                "element_frequency": {"n": len(sub), "correct": n_ef, "percent": pct(n_ef, len(sub))},
            }
        out[g] = block
    return out


def compatibility(recs, tc, rng) -> dict[str, Any]:
    def pick(fam, cond: Callable = lambda r: True):
        return [k for k, r in recs.items() if r["iv"] and r["familiar"] == fam and cond(r)]

    res = {
        "fully_iv_all": contrast(pick(False), pick(True), recs, tc, rng),
        "fully_iv_eq2_compatible": contrast(pick(False, lambda r: r["eq2"]), pick(True, lambda r: r["eq2"]), recs, tc, rng),
        "fully_iv_eq2_incompatible": contrast(pick(False, lambda r: not r["eq2"]), pick(True, lambda r: not r["eq2"]), recs, tc, rng),
    }
    g0, g1 = res["fully_iv_all"]["gap_pp"]["values"], res["fully_iv_eq2_compatible"]["gap_pp"]["values"]
    res["gap_reduction_pp"] = mean_sd([a - b for a, b in zip(g0, g1)])
    res["gap_retained_percent"] = pct(statistics.fmean(g1), statistics.fmean(g0))
    res["eq2_share_percent"] = {s: pct(res["fully_iv_eq2_compatible"][s]["n"], res["fully_iv_all"][s]["n"]) for s in ("unseen", "familiar")}
    return res


def crosstab(ids, recs, tc) -> dict[str, Any]:
    rows = {
        "qualifying_extension": [k for k in ids if recs[k]["parents"]],
        "not_qualifying": [k for k in ids if not recs[k]["parents"]],
        "all": list(ids),
    }
    table = {}
    for name, sub in rows.items():
        table[name] = {"n": len(sub), "cells": {o: agg([sum(tc[s][k]["outcome"] == o for k in sub) for s in SEEDS], len(sub)) for o in OUTCOMES}}
        for i in range(len(SEEDS)):
            check(sum(c["count"]["values"][i] for c in table[name]["cells"].values()) == len(sub), "crosstab partition")

    def cnt(row, o):
        return table[row]["cells"][o]["count"]["values"]

    parent = cnt("qualifying_extension", "qualifying_parent_A")
    other_q = cnt("qualifying_extension", "other_earlier_route")
    non_q = cnt("not_qualifying", "other_earlier_route")
    total = [a + b + c for a, b, c in zip(parent, other_q, non_q)]

    def part(vals):
        return {
            "count": mean_sd(vals),
            "percent_of_cohort": mean_sd([pct(v, len(ids)) for v in vals]),
            "percent_of_earlier_route_matches": mean_sd([pct(v, t) for v, t in zip(vals, total)]),
        }

    q_any = [a + b for a, b in zip(parent, other_q)]
    return {
        "n": len(ids),
        "qualifying_share_percent": pct(len(rows["qualifying_extension"]), len(ids)),
        "table": table,
        "earlier_route_decomposition": {
            "all_earlier_route_matches": part(total),
            "qualifying_row_any_earlier_route": part(q_any),
            "qualifying_row_parent_A": part(parent),
            "qualifying_row_other_earlier_route": part(other_q),
            "not_qualifying_row_earlier_route": part(non_q),
        },
    }


def extension(recs, tc) -> dict[str, Any]:
    fam = [k for k, r in recs.items() if r["familiar"]]
    res = {"full_familiar": crosstab(fam, recs, tc), "fully_iv_familiar": crosstab([k for k in fam if recs[k]["iv"]], recs, tc)}
    return res


def non_nested(recs, tc, rng) -> dict[str, Any]:
    base = [k for k, r in recs.items() if r["familiar"] and r["iv"] and r["eq2"]]
    nn = [k for k in base if not recs[k]["nested"]]
    nested = [k for k in base if recs[k]["nested"]]
    unseen = [k for k, r in recs.items() if not r["familiar"] and r["iv"] and r["eq2"]]
    return {
        "non_nested": score(nn, tc),
        "nested_complement": score(nested, tc),
        "contrast_vs_unseen_iv_eq2": contrast(unseen, nn, recs, tc, rng),
    }


def filtering(recs, tc) -> dict[str, Any]:
    fam = [k for k, r in recs.items() if r["familiar"]]
    res = {}
    for name, ids in (("full_familiar", fam), ("fully_iv_familiar", [k for k in fam if recs[k]["iv"]])):
        b = {
            "n": len(ids),
            "original_top1": score(ids, tc),
            "hit_at_10": score(ids, tc, "hit10"),
            "filtered_top1": score(ids, tc, "hit_filtered"),
            "no_candidate_remaining": agg([sum(tc[s][k]["filtered"] is None for k in ids) for s in SEEDS], len(ids)),
            "original_top1_removed": agg([sum(tc[s][k]["top1"] in recs[k]["earlier"] for k in ids) for s in SEEDS], len(ids)),
            "mean_candidates_removed": mean_sd([statistics.fmean(tc[s][k]["n_removed"] for k in ids) for s in SEEDS]),
        }
        b["filtered_minus_original_pp"] = mean_sd([f - o for f, o in zip(b["filtered_top1"]["percent"]["values"], b["original_top1"]["percent"]["values"])])
        b["filtered_share_of_hit10_percent"] = mean_sd([pct(f, h) for f, h in zip(b["filtered_top1"]["count"]["values"], b["hit_at_10"]["count"]["values"])])
        res[name] = b
    return res


def ms(block) -> list[Any]:
    return [round(block["mean"], 4), round(block["sample_sd"], 4)]


def fci(c) -> str:
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


COHORTS = {"full_familiar": "Full familiar-target cohort", "fully_iv_familiar": "Fully in-vocabulary familiar-target subset"}
CONTRASTS = {
    "fully_iv_all": "Fully in-vocabulary (original)",
    "fully_iv_eq2_compatible": "Fully in-vocabulary + Eq. 2 compatible",
    "fully_iv_eq2_incompatible": "Fully in-vocabulary + Eq. 2 incompatible (context)",
}
ROWS = {"qualifying_extension": "Qualifying extension (A+B)", "not_qualifying": "Not a qualifying extension", "all": "All"}
DECOMP = {
    "all_earlier_route_matches": "All earlier-route matches",
    "qualifying_row_any_earlier_route": "In qualifying extensions, any earlier route",
    "qualifying_row_parent_A": "In qualifying extensions, parent A",
    "qualifying_row_other_earlier_route": "In qualifying extensions, different earlier route",
    "not_qualifying_row_earlier_route": "Outside qualifying extensions",
}
FILTERING = {
    "original_top1": "Original top-1",
    "hit_at_10": "Hit@10",
    "filtered_top1": "Top-1 after removing earlier routes",
    "no_candidate_remaining": "No candidate remaining (counted as miss)",
    "original_top1_removed": "Original top-1 was an earlier route",
}


def write_outputs(out: Path, res: dict[str, Any], recs, tc) -> list[str]:
    a, b, c, d, e = (res[k] for k in ("coverage", "compatibility", "extension", "non_nested", "filtering"))
    L = [
        "# Follow-up novelty and route analyses", "",
        "- Frozen predictions only; no retraining or re-decoding.",
        f"- Values are mean ± sample SD over seeds {list(SEEDS)}. Exact match is single-reference.",
        "- Familiar target: canonical target composition present in train ∪ validation. Earlier routes: all train ∪ validation precursor sets for that target.",
        "- Fully in-vocabulary: every reference precursor is in the frozen K=300 vocabulary.",
        "- Eq. 2: E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}.",
        f"- 95% CIs: target-cluster percentile bootstrap ({N_BOOT:,} replicates, seed {BOOT_SEED}) of the seed-averaged accuracy; unseen and familiar clusters resampled independently.",
        "", "## Vocabulary coverage by novelty stratum", "",
        "| Stratum | Total N | Fully-IV N | Fully-IV % | TC top-1 % (full) | TC top-1 % (fully-IV) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rows = []
    methods = {"tc_k300_beam_top1": "TC top-1", "tc_k300_chon_reranked": "TC + Eq. 2 rerank", "multi_label_k300": "Multi-label", "element_frequency": "Element frequency"}
    for g, s in a.items():
        L.append(f"| {s['label']} | {s['n_total']} | {s['n_fully_iv']} | {s['fully_iv_percent']:.2f} | {fmt(s['full_cohort']['tc_k300_beam_top1']['percent'])} | {fmt(s['fully_iv']['tc_k300_beam_top1']['percent'])} |")
        for m in methods:
            r = [g, s["n_total"], s["n_fully_iv"], round(s["fully_iv_percent"], 4), m]
            for coh in ("full_cohort", "fully_iv"):
                x = s[coh][m]
                r += [round(x["percent"], 4), "", x["correct"]] if m == "element_frequency" else ms(x["percent"]) + [round(x["count"]["mean"], 2)]
            rows.append(r)
    write_csv(out / "coverage.csv", ["stratum", "n_total", "n_fully_iv", "fully_iv_percent", "method",
              "full_em_mean", "full_em_sd", "full_mean_correct", "iv_em_mean", "iv_em_sd", "iv_mean_correct"], rows)
    L += ["", "Other methods on the same two denominators (full / fully-IV, %):", "",
          "| Stratum | " + " | ".join(list(methods.values())[1:]) + " |", "|---|---:|---:|---:|"]
    for s in a.values():
        cells = [f"{fmt(s['full_cohort'][m]['percent'])} / {fmt(s['fully_iv'][m]['percent'])}" for m in ("tc_k300_chon_reranked", "multi_label_k300")]
        cells.append(f"{s['full_cohort']['element_frequency']['percent']:.2f} / {s['fully_iv']['element_frequency']['percent']:.2f}")
        L.append(f"| {s['label']} | " + " | ".join(cells) + " |")

    L += ["", "## Unseen vs familiar on Eq. 2-compatible references", "",
          f"Eq. 2-compatible share of fully-IV references: unseen {b['eq2_share_percent']['unseen']:.1f}%, familiar {b['eq2_share_percent']['familiar']:.1f}%.", "",
          "| Subset | Unseen N | Unseen top-1 % | Familiar N | Familiar top-1 % | Gap (pp) | Gap 95% CI |", "|---|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for k, label in list(CONTRASTS.items()) + [("non_nested", "Non-nested familiar vs Eq. 2-compatible unseen")]:
        x = d["contrast_vs_unseen_iv_eq2"] if k == "non_nested" else b[k]
        u, f = x["unseen"], x["familiar"]
        rows.append([k, u["n"], *ms(u["percent"]), *[round(v, 4) for v in u["ci95"]], f["n"], *ms(f["percent"]),
                     *[round(v, 4) for v in f["ci95"]], *ms(x["gap_pp"]), *[round(v, 4) for v in x["gap_ci95"]]])
        if k != "non_nested":
            L.append(f"| {label} | {u['n']} | {fmt(u['percent'])} | {f['n']} | {fmt(f['percent'])} | {fmt(x['gap_pp'])} | {fci(x['gap_ci95'])} |")
    cols = ["subset"] + [f"{p}_{q}" for p in ("unseen", "familiar") for q in ("n", "em_mean", "em_sd", "ci_lo", "ci_hi")] + ["gap_mean", "gap_sd", "gap_ci_lo", "gap_ci_hi"]
    write_csv(out / "contrasts.csv", cols, rows)
    L += ["", f"Gap reduction: {fmt(b['gap_reduction_pp'])} pp; {b['gap_retained_percent']:.1f}% of the original gap remains."]

    L += ["", "## Earlier route A vs new reference A+B", "",
          "An earlier route A is a qualifying parent when A is a strict subset of the reference and every added compound in B = reference − A contains at least one non-C/H/O/N element absent from the target and none of the target's non-C/H/O/N elements. A reaction is a qualifying extension if at least one such A exists. \"None of these\" includes predictions matching another test-period route for the same target.",
          "Cells: mean count (mean ± SD row %)."]
    rows = []
    for k, label in COHORTS.items():
        x = c[k]
        L += ["", f"### {label} (N={x['n']}; {x['qualifying_share_percent']:.1f}% qualifying)", "",
              "| Row | N | " + " | ".join(OUTCOMES.values()) + " |", "|---|---:|" + "---:|" * len(OUTCOMES)]
        for rk, rl in ROWS.items():
            r = x["table"][rk]
            L.append(f"| {rl} | {r['n']} | " + " | ".join(f"{v['count']['mean']:.1f} ({fmt(v['percent'])}%)" for v in r["cells"].values()) + " |")
            for o, v in r["cells"].items():
                rows.append([k, rk, r["n"], o, *ms(v["count"]), *ms(v["percent"]), *v["count"]["values"]])
        L += ["", "| Earlier-route matches | Mean count | % of cohort | % of earlier-route matches |", "|---|---:|---:|---:|"]
        for dk, dl in DECOMP.items():
            v = x["earlier_route_decomposition"][dk]
            L.append(f"| {dl} | {v['count']['mean']:.1f} | {fmt(v['percent_of_cohort'])} | {fmt(v['percent_of_earlier_route_matches'])} |")
    write_csv(out / "extension_crosstab.csv", ["cohort", "row", "row_n", "outcome", "count_mean", "count_sd", "row_pct_mean", "row_pct_sd"] + [f"count_seed{s}" for s in SEEDS], rows)

    x = d["contrast_vs_unseen_iv_eq2"]
    L += ["", "## Non-nested familiar routes", "",
          "Fully in-vocabulary, Eq. 2-compatible familiar-target reactions whose reference is neither a subset nor a superset of any earlier set for the same target.", "",
          "| Subset | N | TC top-1 % | Mean correct |", "|---|---:|---:|---:|",
          f"| Non-nested | {d['non_nested']['n']} | {fmt(d['non_nested']['percent'])} | {d['non_nested']['count']['mean']:.1f} |",
          f"| Nested complement (context) | {d['nested_complement']['n']} | {fmt(d['nested_complement']['percent'])} | {d['nested_complement']['count']['mean']:.1f} |",
          "", f"Non-nested: {x['familiar']['n_targets']} unique targets, 95% CI {fci(x['familiar']['ci95'])}. Gap to Eq. 2-compatible fully-IV unseen targets: {fmt(x['gap_pp'])} pp, 95% CI {fci(x['gap_ci95'])}."]

    L += ["", "## Candidate coverage vs ranking (familiar targets)", "",
          "The saved top-10 beams are kept fixed. Filtering removes every candidate equal to an earlier route for the target and takes the highest-ranked remainder. Reactions with no remainder stay in the denominator as misses. Hit@10 measures coverage under the current decoding settings only."]
    rows = []
    for k, label in COHORTS.items():
        x = e[k]
        L += ["", f"### {label} (N={x['n']})", "", "| Metric | % | Mean count |", "|---|---:|---:|"]
        for mk, ml_ in FILTERING.items():
            v = x[mk]
            L.append(f"| {ml_} | {fmt(v['percent'])} | {v['count']['mean']:.1f} |")
            rows.append([k, x["n"], mk, *ms(v["percent"]), round(v["count"]["mean"], 2), *v["count"]["values"]])
        L += ["", f"Change from filtering: {fmt(x['filtered_minus_original_pp'])} pp. Filtered top-1 recovers {fmt(x['filtered_share_of_hit10_percent'])}% of Hit@10 hits. Mean candidates removed per reaction: {fmt(x['mean_candidates_removed'])}."]
    write_csv(out / "filtering.csv", ["cohort", "n", "metric", "pct_mean", "pct_sd", "count_mean"] + [f"count_seed{s}" for s in SEEDS], rows)

    rows = []
    for rid, r in recs.items():
        for s in SEEDS:
            p = tc[s][rid]
            rows.append([rid, s, r["target"], show(r["ref"]), r["group"], int(r["familiar"]), int(r["iv"]), int(r["eq2"]),
                         len(r["earlier"]), int(r["nested"]), int(bool(r["parents"])),
                         " ; ".join(sorted(show(q) for q in r["parents"])), show(p["top1"]), p["outcome"],
                         int(p["hit1"]), int(p["hit10"]), p["n_removed"], show(p["filtered"]), int(p["hit_filtered"])])
    write_csv(out / "per_reaction.csv", ["reaction_id", "seed", "target", "reference", "stratum", "familiar", "fully_iv", "eq2_compatible",
              "n_earlier_routes", "nested", "qualifying_extension", "qualifying_parents", "top1", "outcome",
              "hit1", "hit10", "n_candidates_removed", "filtered_top1", "filtered_hit1"], rows)
    return L


def compute(out: Path):
    recs, tc, ml, ef = load_all()
    rng = np.random.default_rng(BOOT_SEED)
    res = {"bootstrap": {"replicates": N_BOOT, "seed": BOOT_SEED, "unit": "target_composition_key"},
           "coverage": coverage(recs, tc, ml, ef), "compatibility": compatibility(recs, tc, rng),
           "extension": extension(recs, tc), "non_nested": non_nested(recs, tc, rng), "filtering": filtering(recs, tc)}
    return res, write_outputs(out, res, recs, tc)


if __name__ == "__main__":
    C.cli("followup", compute, __doc__)
