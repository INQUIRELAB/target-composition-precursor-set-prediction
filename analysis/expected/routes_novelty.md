# Earlier routes, novelty and multi-reference scoring

## Earlier-route replay on familiar targets (N=2,271)

Each top-1 falls in one bucket: matches any test route for the target, otherwise matches an earlier route, otherwise neither. Cells: % (mean count).

| Method | Test route | Earlier route only | Neither |
|---|---|---|---|
| TC (K=300) | 4.76 ± 0.38 (108.0) | 73.23 ± 0.60 (1663.0) | 22.02 ± 0.55 (500.0) |
| Multi-label (K=300) | 2.32 ± 0.28 (52.6) | 38.96 ± 2.11 (884.8) | 58.72 ± 1.96 (1333.6) |

## Top-1 exact match by novelty stratum (%)

A precursor set is 'seen' if the exact set occurs with any target in train ∪ validation.

| Method | unseen_target (N=3797) | familiar_target (N=2271) | seen_target_seen_precursor_set (N=353) | seen_target_unseen_precursor_set (N=1918) | unseen_target_seen_precursor_set (N=1328) | unseen_target_unseen_precursor_set (N=2469) |
|---|---|---|---|---|---|---|
| TC (K=300) | 44.28 ± 0.69 | 3.76 ± 0.30 | 15.30 ± 1.22 | 1.64 ± 0.22 | 76.63 ± 0.92 | 26.88 ± 0.65 |
| Multi-label (K=300) | 38.25 ± 0.81 | 1.96 ± 0.19 | 7.59 ± 0.68 | 0.93 ± 0.10 | 63.01 ± 0.94 | 24.93 ± 0.79 |
| Element frequency | 17.67 | 3.30 | 10.20 | 2.03 | 25.90 | 13.24 |
| Mistral (ten candidates) | 22.18 | 5.11 | 16.43 | 3.02 | 28.77 | 18.63 |

| Group | N | TC top-1 | TC reranked | TC Hit@5 | TC Hit@10 |
|---|---|---|---|---|---|
| unseen_target | 3797 | 44.28 ± 0.69 | 54.47 ± 0.45 | 59.35 ± 0.57 | 63.33 ± 0.43 |
| familiar_target | 2271 | 3.76 ± 0.30 | 4.66 ± 0.13 | 12.63 ± 0.23 | 17.88 ± 0.42 |
| seen_target_seen_precursor_set | 353 | 15.30 ± 1.22 | 16.03 ± 0.59 | 39.32 ± 1.61 | 49.75 ± 1.75 |
| seen_target_unseen_precursor_set | 1918 | 1.64 ± 0.22 | 2.57 ± 0.11 | 7.72 ± 0.10 | 12.01 ± 0.22 |
| unseen_target_seen_precursor_set | 1328 | 76.63 ± 0.92 | 82.15 ± 0.60 | 89.74 ± 0.37 | 91.60 ± 0.32 |
| unseen_target_unseen_precursor_set | 2469 | 26.88 ± 0.65 | 39.59 ± 0.55 | 43.01 ± 0.75 | 48.12 ± 0.65 |

## Chemical-system novelty among unseen targets (N=3,797)

| Group | N | Unique targets | TC | Multi-label | Element frequency |
|---|---|---|---|---|---|
| known_element_system | 1759 | 1692 | 58.15 ± 0.71 | 46.86 ± 0.65 | 19.95 |
| unseen_element_system | 2038 | 1974 | 32.31 ± 0.78 | 30.81 ± 1.01 | 15.70 |

## TC by earlier route multiplicity

| Group | N | TC top-1 | TC reranked | TC Hit@5 | TC Hit@10 |
|---|---|---|---|---|---|
| 0 | 3797 | 44.28 ± 0.69 | 54.47 ± 0.45 | 59.35 ± 0.57 | 63.33 ± 0.43 |
| 1 | 551 | 10.27 ± 0.86 | 11.83 ± 0.49 | 26.03 ± 0.54 | 33.14 ± 1.29 |
| 2 | 292 | 5.14 ± 0.59 | 6.64 ± 0.19 | 18.42 ± 0.66 | 25.96 ± 1.07 |
| 3-5 | 444 | 2.30 ± 0.29 | 2.88 ± 0.10 | 11.76 ± 0.51 | 17.12 ± 1.02 |
| 6-10 | 338 | 0.83 ± 0.39 | 2.01 ± 0.25 | 7.87 ± 0.74 | 13.55 ± 0.85 |
| 11+ | 646 | 0.12 ± 0.17 | 0.25 ± 0.08 | 1.67 ± 0.20 | 3.99 ± 0.43 |

## TC by test route multiplicity

| Group | N | TC top-1 | TC reranked | TC Hit@5 | TC Hit@10 |
|---|---|---|---|---|---|
| 1 | 4437 | 38.91 ± 0.61 | 47.75 ± 0.37 | 53.91 ± 0.57 | 58.44 ± 0.57 |
| 2 | 628 | 4.71 ± 0.51 | 6.50 ± 0.21 | 14.81 ± 0.55 | 19.75 ± 0.59 |
| 3 | 351 | 2.05 ± 0.37 | 2.79 ± 0.13 | 8.95 ± 0.52 | 13.50 ± 0.62 |
| 4-5 | 306 | 0.98 ± 0.33 | 1.63 ± 0.00 | 6.34 ± 0.79 | 12.16 ± 0.99 |
| 6+ | 346 | 0.06 ± 0.13 | 0.00 ± 0.00 | 1.39 ± 0.24 | 2.60 ± 0.29 |

## Multi-reference top-1 (%)

A prediction is correct if it equals any test route for the same target. Earlier routes never count. Unique-target scoring uses the first test reaction per target.

| Method | Reaction level (N=6,068) | Unique target (N=4,981) |
|---|---|---|
| TC (K=300) | 30.02 ± 0.47 | 35.47 ± 0.58 |
| TC (K=300) + reranking | 37.09 ± 0.31 | 43.65 ± 0.35 |
| Multi-label (K=300) | 25.04 ± 0.47 | 30.05 ± 0.56 |
| Composition model (K=150) | 29.37 ± 0.28 | 34.59 ± 0.31 |
| Element frequency | 13.17 | 14.98 |
| Anion-family frequency | 8.67 | 9.96 |
| k-NN | 10.04 | 12.07 |
| k-NN + reranking | 14.58 | 17.33 |
| Retrieval-Retro (K=3) | 2.70 ± 0.65 | 2.95 ± 0.70 |
| Retrieval-Retro (K=10) | 2.52 ± 0.20 | 2.71 ± 0.24 |
| Mistral (ten candidates) | 16.89 | 19.23 |
| Mistral (ten candidates) + reranking | 17.02 | 19.27 |
