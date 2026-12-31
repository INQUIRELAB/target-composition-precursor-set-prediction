#!/usr/bin/env python3
"""Paired comparison of TC top-1 against the multi-label baseline.

For each matched seed and cohort: win/loss/tie counts, exact two-sided McNemar
test with Holm correction across the five seeds, and 95% paired bootstrap
intervals (10,000 replicates) resampling reactions or whole targets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

import common as C

N_BOOT = 10_000
BOOTSTRAP_BASE_SEED = 20261126
ALPHA = 0.05


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Two-sided exact binomial test at p=0.5 (same value as scipy.stats.binomtest)."""
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1))
    return min(1.0, (2 * tail) / (2 ** n))


def exact_mcnemar(tc: np.ndarray, other: np.ndarray) -> dict[str, Any]:
    tc_i = np.asarray(tc, dtype=np.int8)
    o_i = np.asarray(other, dtype=np.int8)
    if tc_i.shape != o_i.shape:
        raise RuntimeError("paired vectors length mismatch")
    tc_win = int(np.sum((tc_i == 1) & (o_i == 0)))
    other_win = int(np.sum((tc_i == 0) & (o_i == 1)))
    n_disc = tc_win + other_win
    if n_disc == 0:
        p_value = 1.0
    else:
        p_value = exact_binomial_two_sided(tc_win, n_disc)
    return {
        "tc_correct_multilabel_wrong": tc_win,
        "multilabel_correct_tc_wrong": other_win,
        "n_discordant": n_disc,
        "p_value_two_sided": p_value,
        "method": "exact_binomial_mcnemar",
    }


def paired_counts(tc: np.ndarray, other: np.ndarray) -> dict[str, Any]:
    tc_i = np.asarray(tc, dtype=np.int8)
    o_i = np.asarray(other, dtype=np.int8)
    tc_win = int(np.sum((tc_i == 1) & (o_i == 0)))
    other_win = int(np.sum((tc_i == 0) & (o_i == 1)))
    tie_both = int(np.sum((tc_i == 1) & (o_i == 1)))
    tie_neither = int(np.sum((tc_i == 0) & (o_i == 0)))
    return {
        "tc_win": tc_win,
        "multilabel_win": other_win,
        "tie_both_correct": tie_both,
        "tie_both_incorrect": tie_neither,
        "tie_total": tie_both + tie_neither,
        "net_tc_minus_multilabel": tc_win - other_win,
    }


def reaction_bootstrap_ci(
    diff: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, Any]:
    n = int(diff.shape[0])
    if n == 0:
        return {
            "n_boot": n_boot,
            "ci95_lower_pp": float("nan"),
            "ci95_upper_pp": float("nan"),
            "mean_diff_pp": float("nan"),
        }
    chunk = 2000
    means = np.empty(n_boot, dtype=np.float64)
    filled = 0
    while filled < n_boot:
        take = min(chunk, n_boot - filled)
        idx = rng.integers(0, n, size=(take, n), dtype=np.int64)
        means[filled : filled + take] = diff[idx].mean(axis=1)
        filled += take
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_boot": n_boot,
        "ci95_lower_pp": float(100.0 * lo),
        "ci95_upper_pp": float(100.0 * hi),
        "mean_diff_pp": float(100.0 * diff.mean()),
    }


def cluster_bootstrap_ci(
    diff: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if diff.shape[0] == 0:
        return {
            "n_boot": n_boot,
            "n_clusters": 0,
            "ci95_lower_pp": float("nan"),
            "ci95_upper_pp": float("nan"),
            "mean_diff_pp": float("nan"),
        }
    labels, inverse = np.unique(cluster_ids, return_inverse=True)
    n_clusters = int(labels.shape[0])
    sums = np.zeros(n_clusters, dtype=np.float64)
    counts = np.zeros(n_clusters, dtype=np.float64)
    np.add.at(sums, inverse, diff.astype(np.float64))
    np.add.at(counts, inverse, 1.0)
    drawn = rng.integers(0, n_clusters, size=(n_boot, n_clusters), dtype=np.int64)
    boot_sums = sums[drawn].sum(axis=1)
    boot_counts = counts[drawn].sum(axis=1)
    means = boot_sums / boot_counts
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n_boot": n_boot,
        "n_clusters": n_clusters,
        "ci95_lower_pp": float(100.0 * lo),
        "ci95_upper_pp": float(100.0 * hi),
        "mean_diff_pp": float(100.0 * diff.mean()),
    }


def compare_vectors(
    tc: np.ndarray,
    ml: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    reaction_rng: np.random.Generator,
    cluster_rng: np.random.Generator,
) -> dict[str, Any]:
    n = int(tc.shape[0])
    tc_acc = float(tc.mean()) if n else float("nan")
    ml_acc = float(ml.mean()) if n else float("nan")
    diff = tc.astype(np.float64) - ml.astype(np.float64)
    delta = float(diff.mean()) if n else float("nan")
    return {
        "n": n,
        "tc_accuracy_pct": 100.0 * tc_acc,
        "multilabel_accuracy_pct": 100.0 * ml_acc,
        "accuracy_diff_pp": 100.0 * delta,
        "tc_correct": int(tc.sum()),
        "multilabel_correct": int(ml.sum()),
        "paired_win_loss_tie": paired_counts(tc, ml),
        "mcnemar_exact_two_sided": exact_mcnemar(tc, ml),
        "reaction_level_bootstrap_95ci": reaction_bootstrap_ci(diff, N_BOOT, reaction_rng),
        "target_cluster_bootstrap_95ci": cluster_bootstrap_ci(
            diff, cluster_ids, N_BOOT, cluster_rng
        ),
    }


def mean_sd(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_seeds": int(arr.size),
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p_values[idx]
        running = max(running, candidate)
        adjusted[idx] = min(1.0, running)
    return adjusted


def build_report(result: dict[str, Any]) -> str:
    lines: list[str] = [
        "# TC K=300 vs multi-label baseline — paired statistical comparison",
        "",
        f"- Comparison: TC beam Top-1 vs multi-label top-m̂ (matched seeds)",
        f"- Bootstrap replicates: `{result['bootstrap']['n_boot']}`",
        f"- Bootstrap base seed: `{result['bootstrap']['base_seed']}`",
        "",
        "Difference is **TC − multi-label** (positive ⇒ TC higher). "
        "Holm correction is applied across the five matched seeds within each cohort.",
        "",
    ]
    for cohort_key, cohort_block in result["cohorts"].items():
        lines.append(f"## {cohort_block['label']} (N={cohort_block['n']})")
        lines.append("")
        lines.append(
            f"Unique targets in cohort (cluster bootstrap): "
            f"{cohort_block['n_unique_targets']}"
        )
        lines.append("")
        lines.append(
            "| Seed | TC % | Multi-label % | Δ pp | TC win | ML win | Tie | "
            "McNemar p | Holm p | React. CI | Cluster CI |"
        )
        lines.append(
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
        )
        for seed_row in cohort_block["per_seed"]:
            s = seed_row["seed"]
            c = seed_row["comparison"]
            wl = c["paired_win_loss_tie"]
            rci = c["reaction_level_bootstrap_95ci"]
            cci = c["target_cluster_bootstrap_95ci"]
            lines.append(
                f"| {s} | {c['tc_accuracy_pct']:.4f} | {c['multilabel_accuracy_pct']:.4f} | "
                f"{c['accuracy_diff_pp']:+.4f} | {wl['tc_win']} | {wl['multilabel_win']} | "
                f"{wl['tie_total']} | "
                f"{c['mcnemar_exact_two_sided']['p_value_two_sided']:.4g} | "
                f"{seed_row['holm_adjusted_p']:.4g} | "
                f"[{rci['ci95_lower_pp']:+.4f}, {rci['ci95_upper_pp']:+.4f}] | "
                f"[{cci['ci95_lower_pp']:+.4f}, {cci['ci95_upper_pp']:+.4f}] |"
            )
        agg = cohort_block["across_seeds"]
        lines.append(
            f"| mean±SD | "
            f"{agg['tc_accuracy_pct']['mean']:.4f}±{agg['tc_accuracy_pct']['sd']:.4f} | "
            f"{agg['multilabel_accuracy_pct']['mean']:.4f}±{agg['multilabel_accuracy_pct']['sd']:.4f} | "
            f"{agg['accuracy_diff_pp']['mean']:+.4f}±{agg['accuracy_diff_pp']['sd']:.4f} | "
            f"— | — | — | — | — | — | — |"
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def compute(out):
    d = C.load_data()
    cohorts = {"primary": ("Primary test", d.ids), "k300_fully_iv": ("K=300 Fully-IV", d.cohorts()["fully_iv"])}
    cohorts.update({g: (g, [i for i in d.ids if d.group[i] == g]) for g in C.STRATA})
    pos = {i: j for j, i in enumerate(d.ids)}
    vec = lambda run: np.array([C.exact_set_match(run.top1[i], d.ref[i]) for i in d.ids], dtype=np.int8)
    tc = {s: vec(r) for s, r in C.by_seed("tc").items()}
    ml = {s: vec(r) for s, r in C.by_seed("multilabel").items()}
    result = {"bootstrap": {"n_boot": N_BOOT, "base_seed": BOOTSTRAP_BASE_SEED}, "alpha": ALPHA, "cohorts": {}}
    csv_rows = []
    for ci, (key, (lab, ids)) in enumerate(cohorts.items()):
        idx = np.array([pos[i] for i in ids], dtype=np.int64)
        clusters = np.array([d.target[i] for i in ids], dtype=object)
        rows = []
        for si, s in enumerate(C.SEEDS):
            off = BOOTSTRAP_BASE_SEED + 1_000_000 * si + 10_000 * ci
            rows.append({"seed": s, "comparison": compare_vectors(
                tc[s][idx], ml[s][idx], clusters,
                reaction_rng=np.random.default_rng(off), cluster_rng=np.random.default_rng(off + 50_000_000))})
        for r, p in zip(rows, holm_adjust([r["comparison"]["mcnemar_exact_two_sided"]["p_value_two_sided"] for r in rows])):
            r["holm_adjusted_p"] = float(p)
            c = r["comparison"]
            w = c["paired_win_loss_tie"]
            csv_rows.append([key, len(ids), r["seed"], c["tc_accuracy_pct"], c["multilabel_accuracy_pct"], c["accuracy_diff_pp"],
                             w["tc_win"], w["multilabel_win"], w["tie_total"], c["mcnemar_exact_two_sided"]["p_value_two_sided"], p,
                             *[c[b][e] for b in ("reaction_level_bootstrap_95ci", "target_cluster_bootstrap_95ci") for e in ("ci95_lower_pp", "ci95_upper_pp")]])
        result["cohorts"][key] = {"label": lab, "n": len(ids), "n_unique_targets": len(set(clusters.tolist())), "per_seed": rows,
                                  "across_seeds": {m: mean_sd([r["comparison"][m] for r in rows])
                                                   for m in ("tc_accuracy_pct", "multilabel_accuracy_pct", "accuracy_diff_pp")}}
    C.write_csv(out / "per_seed.csv", ["cohort", "n", "seed", "tc_pct", "multilabel_pct", "diff_pp", "tc_win", "multilabel_win", "tie",
                                       "mcnemar_p", "holm_p", "reaction_ci_lo", "reaction_ci_hi", "cluster_ci_lo", "cluster_ci_hi"], csv_rows)
    return result, build_report(result).splitlines()


if __name__ == "__main__":
    C.cli("paired_stats", compute, __doc__)
