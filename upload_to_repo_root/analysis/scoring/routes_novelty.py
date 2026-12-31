#!/usr/bin/env python3
"""Earlier-route statistics, novelty strata, route multiplicity and multi-reference scoring.

Earlier routes are the distinct precursor sets recorded for the same target in
train ∪ validation. Test routes are the distinct sets for that target in test.
"""

import common as C

BUCKETS = ("match_test_route", "match_earlier_route_only", "match_neither")
EARLIER_EDGES = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, None))
TEST_EDGES = ((1, 1), (2, 2), (3, 3), (4, 5), (6, None))
# Methods whose shortlists were scored under the multi-reference metric.
MULTIREF_HIT_KS = {"tc": (5, 10), "mistral_10": (3, 5, 10)}
REPLAY_METHODS = ("tc", "multilabel")
STRATA_METHODS = ("tc", "multilabel", "element_frequency", "mistral_10")
MULTIREF_METHODS = tuple(k for k in C.methods() if k != "mistral_1")


def edge_label(lo, hi):
    return f"{lo}+" if hi is None else str(lo) if lo == hi else f"{lo}-{hi}"


def classify(pred, t, d):
    if pred is not None and pred in d.future[t]:
        return BUCKETS[0]
    if pred is not None and pred in d.earlier[t]:
        return BUCKETS[1]
    return BUCKETS[2]


def reranked(run):
    return {i: x["selected"] for i, x in run.rerank.items()}


def top1_block(key, ids, d):
    return C.agg([C.n_correct(r.top1, ids, d) for r in C.load_runs(key)], len(ids))


def tc_block(ids, d):
    runs = C.load_runs("tc")
    hc = [C.hit_counts(r, ids, d, (5, 10), False) for r in runs]
    return {"n": len(ids), "top1": top1_block("tc", ids, d),
            "reranked": C.agg([C.n_correct(reranked(r), ids, d) for r in runs], len(ids)),
            "hit_at_5": C.agg([h[5] for h in hc], len(ids)), "hit_at_10": C.agg([h[10] for h in hc], len(ids))}


def multiref(preds, ids, d):
    return sum(preds[i] is not None and preds[i] in d.future[d.target[i]] for i in ids)


def compute(out):
    d = C.load_data()
    fam = [i for i in d.ids if d.familiar[i]]
    unseen = [i for i in d.ids if not d.familiar[i]]
    res, report, csv_rows = {}, ["# Earlier routes, novelty and multi-reference scoring", ""], []

    # Earlier-route replay
    res["earlier_route_replay"] = {}
    rows = []
    for key in REPLAY_METHODS:
        runs = C.load_runs(key)
        cls = [[classify(r.top1[i], d.target[i], d) for i in fam] for r in runs]
        b = {k: C.agg([c.count(k) for c in cls], len(fam)) for k in BUCKETS}
        res["earlier_route_replay"][key] = b
        rows.append([C.label(key)] + [f"{C.fmt(b[k])} ({b[k]['mean_count']:.1f})" for k in BUCKETS])
        for r, c in zip(runs, cls):
            csv_rows += [[key, r.seed, i, d.target[i], C.show(d.ref[i]), C.show(r.top1[i]), x] for i, x in zip(fam, c)]
    C.write_csv(out / "earlier_route_per_reaction.csv", ["method", "seed", "reaction_id", "target", "reference", "top1", "outcome"], csv_rows)
    report += [f"## Earlier-route replay on familiar targets (N={len(fam):,})", "",
               "Each top-1 falls in one bucket: matches any test route for the target, otherwise matches an earlier route, otherwise neither. Cells: % (mean count).", ""]
    report += C.table(["Method", "Test route", "Earlier route only", "Neither"], rows)

    # Strata
    groups = {"unseen_target": unseen, "familiar_target": fam, **{g: [i for i in d.ids if d.group[i] == g] for g in C.STRATA}}
    res["strata"] = {g: {"tc": tc_block(ids, d), "methods": {k: top1_block(k, ids, d) for k in STRATA_METHODS}} for g, ids in groups.items()}
    report += ["## Top-1 exact match by novelty stratum (%)", "",
               "A precursor set is 'seen' if the exact set occurs with any target in train ∪ validation.", ""]
    report += C.table(["Method"] + [f"{g} (N={len(v)})" for g, v in groups.items()],
                      [[C.label(k)] + [C.fmt(res["strata"][g]["methods"][k]) for g in groups] for k in STRATA_METHODS])
    tc_head = ["Group", "N", "TC top-1", "TC reranked", "TC Hit@5", "TC Hit@10"]
    tc_row = lambda g, b: [g, b["n"]] + [C.fmt(b[m]) for m in ("top1", "reranked", "hit_at_5", "hit_at_10")]
    report += C.table(tc_head, [tc_row(g, res["strata"][g]["tc"]) for g in groups])

    # Chemical-system novelty
    res["chemical_system"] = {}
    rows = []
    for name, flag in (("known_element_system", True), ("unseen_element_system", False)):
        ids = [i for i in unseen if d.system_seen[i] == flag]
        b = {"n": len(ids), "n_targets": len({d.target[i] for i in ids}),
             **{k: top1_block(k, ids, d) for k in ("tc", "multilabel", "element_frequency")}}
        res["chemical_system"][name] = b
        rows.append([name, b["n"], b["n_targets"]] + [C.fmt(b[k]) for k in ("tc", "multilabel", "element_frequency")])
    report += [f"## Chemical-system novelty among unseen targets (N={len(unseen):,})", ""]
    report += C.table(["Group", "N", "Unique targets", "TC", "Multi-label", "Element frequency"], rows)

    # Multiplicity
    for name, pool, edges in (("earlier_route_multiplicity", d.earlier, EARLIER_EDGES), ("test_route_multiplicity", d.future, TEST_EDGES)):
        res[name] = {edge_label(lo, hi): tc_block([i for i in d.ids if len(pool[d.target[i]]) >= lo and (hi is None or len(pool[d.target[i]]) <= hi)], d)
                     for lo, hi in edges}
        report += [f"## TC by {name.replace('_', ' ')}", ""] + C.table(tc_head, [tc_row(g, b) for g, b in res[name].items()])

    # Multi-reference
    res["multireference"] = {}
    for level, ids in (("reaction_level", d.ids), ("unique_target", d.unique)):
        blk = {}
        for key in MULTIREF_METHODS:
            runs = C.load_runs(key)
            b = {"top1": C.agg([multiref(r.top1, ids, d) for r in runs], len(ids))}
            if runs[0].rerank:
                b["reranked"] = C.agg([multiref(reranked(r), ids, d) for r in runs], len(ids))
            for k in MULTIREF_HIT_KS.get(key, ()):
                b[f"hit_at_{k}"] = C.agg([sum(any(c is not None and c in d.future[d.target[i]] for c in r.cands[i][:k]) for i in ids) for r in runs], len(ids))
            if key == "tc":
                b["earlier_only_not_credited"] = C.agg([sum(classify(r.top1[i], d.target[i], d) == BUCKETS[1] for i in ids) for r in runs], len(ids))
            blk[key] = b
        res["multireference"][level] = blk
    mr = res["multireference"]
    report += ["## Multi-reference top-1 (%)", "",
               "A prediction is correct if it equals any test route for the same target. Earlier routes never count. "
               "Unique-target scoring uses the first test reaction per target.", ""]
    rows = []
    for key in MULTIREF_METHODS:
        for m, suffix in (("top1", ""), ("reranked", " + reranking")):
            if m in mr["reaction_level"][key]:
                rows.append([C.label(key) + suffix] + [C.fmt(mr[l][key][m]) for l in mr])
    report += C.table(["Method", f"Reaction level (N={len(d.ids):,})", f"Unique target (N={len(d.unique):,})"], rows)
    return res, report


if __name__ == "__main__":
    C.cli("routes_novelty", compute, __doc__)
