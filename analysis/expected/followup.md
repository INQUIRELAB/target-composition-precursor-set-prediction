# Follow-up novelty and route analyses

- Frozen predictions only; no retraining or re-decoding.
- Values are mean ± sample SD over seeds [0, 42, 123, 456, 789]. Exact match is single-reference.
- Familiar target: canonical target composition present in train ∪ validation. Earlier routes: all train ∪ validation precursor sets for that target.
- Fully in-vocabulary: every reference precursor is in the frozen K=300 vocabulary.
- Eq. 2: E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}.
- 95% CIs: target-cluster percentile bootstrap (10,000 replicates, seed 0) of the seed-averaged accuracy; unseen and familiar clusters resampled independently.

## Vocabulary coverage by novelty stratum

| Stratum | Total N | Fully-IV N | Fully-IV % | TC top-1 % (full) | TC top-1 % (fully-IV) |
|---|---:|---:|---:|---:|---:|
| Target seen / set seen | 353 | 336 | 95.18 | 15.30 ± 1.22 | 16.07 ± 1.28 |
| Target seen / set unseen | 1918 | 1284 | 66.94 | 1.64 ± 0.22 | 2.45 ± 0.32 |
| Target unseen / set seen | 1328 | 1287 | 96.91 | 76.63 ± 0.92 | 79.07 ± 0.94 |
| Target unseen / set unseen | 2469 | 1906 | 77.20 | 26.88 ± 0.65 | 34.82 ± 0.84 |

Other methods on the same two denominators (full / fully-IV, %):

| Stratum | TC + Eq. 2 rerank | Multi-label | Element frequency |
|---|---:|---:|---:|
| Target seen / set seen | 16.03 ± 0.59 / 16.85 ± 0.62 | 7.59 ± 0.68 / 7.98 ± 0.71 | 10.20 / 10.71 |
| Target seen / set unseen | 2.57 ± 0.11 / 3.83 ± 0.16 | 0.93 ± 0.10 / 1.39 ± 0.15 | 2.03 / 3.04 |
| Target unseen / set seen | 82.15 ± 0.60 / 84.77 ± 0.62 | 63.01 ± 0.94 / 65.02 ± 0.97 | 25.90 / 26.73 |
| Target unseen / set unseen | 39.59 ± 0.55 / 51.28 ± 0.71 | 24.93 ± 0.79 / 32.29 ± 1.02 | 13.24 / 17.10 |

## Unseen vs familiar on Eq. 2-compatible references

Eq. 2-compatible share of fully-IV references: unseen 86.6%, familiar 21.6%.

| Subset | Unseen N | Unseen top-1 % | Familiar N | Familiar top-1 % | Gap (pp) | Gap 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| Fully in-vocabulary (original) | 3193 | 52.65 ± 0.82 | 1620 | 5.27 ± 0.42 | 47.38 ± 0.81 | [45.41, 49.29] |
| Fully in-vocabulary + Eq. 2 compatible | 2766 | 60.48 ± 0.93 | 350 | 22.97 ± 1.73 | 37.51 ± 1.66 | [33.24, 41.84] |
| Fully in-vocabulary + Eq. 2 incompatible (context) | 427 | 1.92 ± 0.20 | 1270 | 0.39 ± 0.11 | 1.53 ± 0.18 | [0.54, 2.65] |

Gap reduction: 9.87 ± 1.28 pp; 79.2% of the original gap remains.

## Earlier route A vs new reference A+B

An earlier route A is a qualifying parent when A is a strict subset of the reference and every added compound in B = reference − A contains at least one non-C/H/O/N element absent from the target and none of the target's non-C/H/O/N elements. A reaction is a qualifying extension if at least one such A exists. "None of these" includes predictions matching another test-period route for the same target.
Cells: mean count (mean ± SD row %).

### Full familiar-target cohort (N=2271; 41.6% qualifying)

| Row | N | Qualifying parent A | Different earlier route | Exact test reference | None of these |
|---|---:|---:|---:|---:|---:|
| Qualifying extension (A+B) | 944 | 602.2 (63.79 ± 2.79%) | 250.0 (26.48 ± 2.39%) | 1.8 (0.19 ± 0.16%) | 90.0 (9.53 ± 0.97%) |
| Not a qualifying extension | 1327 | 0.0 (0.00 ± 0.00%) | 810.8 (61.10 ± 0.96%) | 83.6 (6.30 ± 0.50%) | 432.6 (32.60 ± 0.75%) |
| All | 2271 | 602.2 (26.52 ± 1.16%) | 1060.8 (46.71 ± 1.18%) | 85.4 (3.76 ± 0.30%) | 522.6 (23.01 ± 0.58%) |

| Earlier-route matches | Mean count | % of cohort | % of earlier-route matches |
|---|---:|---:|---:|
| All earlier-route matches | 1663.0 | 73.23 ± 0.60 | 100.00 ± 0.00 |
| In qualifying extensions, any earlier route | 852.2 | 37.53 ± 0.44 | 51.25 ± 0.55 |
| In qualifying extensions, parent A | 602.2 | 26.52 ± 1.16 | 36.21 ± 1.55 |
| In qualifying extensions, different earlier route | 250.0 | 11.01 ± 0.99 | 15.03 ± 1.37 |
| Outside qualifying extensions | 810.8 | 35.70 ± 0.56 | 48.75 ± 0.55 |

### Fully in-vocabulary familiar-target subset (N=1620; 52.0% qualifying)

| Row | N | Qualifying parent A | Different earlier route | Exact test reference | None of these |
|---|---:|---:|---:|---:|---:|
| Qualifying extension (A+B) | 843 | 565.4 (67.07 ± 3.16%) | 205.4 (24.37 ± 2.59%) | 1.8 (0.21 ± 0.18%) | 70.4 (8.35 ± 1.08%) |
| Not a qualifying extension | 777 | 0.0 (0.00 ± 0.00%) | 411.4 (52.95 ± 1.70%) | 83.6 (10.76 ± 0.86%) | 282.0 (36.29 ± 1.48%) |
| All | 1620 | 565.4 (34.90 ± 1.65%) | 616.8 (38.07 ± 1.65%) | 85.4 (5.27 ± 0.42%) | 352.4 (21.75 ± 0.90%) |

| Earlier-route matches | Mean count | % of cohort | % of earlier-route matches |
|---|---:|---:|---:|
| All earlier-route matches | 1182.2 | 72.98 ± 0.87 | 100.00 ± 0.00 |
| In qualifying extensions, any earlier route | 770.8 | 47.58 ± 0.60 | 65.20 ± 0.85 |
| In qualifying extensions, parent A | 565.4 | 34.90 ± 1.65 | 47.83 ± 2.18 |
| In qualifying extensions, different earlier route | 205.4 | 12.68 ± 1.35 | 17.38 ± 1.89 |
| Outside qualifying extensions | 411.4 | 25.40 ± 0.81 | 34.80 ± 0.85 |

## Non-nested familiar routes

Fully in-vocabulary, Eq. 2-compatible familiar-target reactions whose reference is neither a subset nor a superset of any earlier set for the same target.

| Subset | N | TC top-1 % | Mean correct |
|---|---:|---:|---:|
| Non-nested | 271 | 18.97 ± 1.66 | 51.4 |
| Nested complement (context) | 79 | 36.71 ± 4.29 | 29.0 |

Non-nested: 260 unique targets, 95% CI [14.89, 23.17]. Gap to Eq. 2-compatible fully-IV unseen targets: 41.52 ± 1.70 pp, 95% CI [36.99, 45.90].

## Candidate coverage vs ranking (familiar targets)

The saved top-10 beams are kept fixed. Filtering removes every candidate equal to an earlier route for the target and takes the highest-ranked remainder. Reactions with no remainder stay in the denominator as misses. Hit@10 measures coverage under the current decoding settings only.

### Full familiar-target cohort (N=2271)

| Metric | % | Mean count |
|---|---:|---:|
| Original top-1 | 3.76 ± 0.30 | 85.4 |
| Hit@10 | 17.88 ± 0.42 | 406.0 |
| Top-1 after removing earlier routes | 7.42 ± 0.28 | 168.4 |
| No candidate remaining (counted as miss) | 1.94 ± 0.84 | 44.0 |
| Original top-1 was an earlier route | 73.23 ± 0.60 | 1663.0 |

Change from filtering: 3.65 ± 0.16 pp. Filtered top-1 recovers 41.48 ± 1.22% of Hit@10 hits. Mean candidates removed per reaction: 3.05 ± 0.07.

### Fully in-vocabulary familiar-target subset (N=1620)

| Metric | % | Mean count |
|---|---:|---:|
| Original top-1 | 5.27 ± 0.42 | 85.4 |
| Hit@10 | 25.06 ± 0.59 | 406.0 |
| Top-1 after removing earlier routes | 10.40 ± 0.40 | 168.4 |
| No candidate remaining (counted as miss) | 1.62 ± 0.73 | 26.2 |
| Original top-1 was an earlier route | 72.98 ± 0.87 | 1182.2 |

Change from filtering: 5.12 ± 0.22 pp. Filtered top-1 recovers 41.48 ± 1.22% of Hit@10 hits. Mean candidates removed per reaction: 2.98 ± 0.07.
