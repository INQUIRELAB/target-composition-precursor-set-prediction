# Per-reaction predictions and scoring

This folder accompanies the paper *Same Target, Different Precursors: Benchmarking
Precursor-Set Prediction in Inorganic Solid-State Synthesis*. It holds the saved
predictions for every test reaction (N = 6,068) and the scripts that score them.
Everything runs on a CPU in about a minute. No GPU, PyTorch or retraining is needed.

Section, table and figure numbers refer to the paper. Numbers starting with **S**
refer to its Supporting Information.

- [Quick start](#quick-start)
- [Where to find each result in the paper](#where-to-find-each-result-in-the-paper)
- [Results you can derive yourself](#results-you-can-derive-yourself)
- [Results outside this release](#results-outside-this-release)
- [Methods and their names](#methods-and-their-names)
- [Terms used in the paper and in the code](#terms-used-in-the-paper-and-in-the-code)
- [File format](#file-format)
- [Scoring rules](#scoring-rules)
- [Additional analyses](#additional-analyses)
- [Provenance](#provenance)

## Quick start

Keep this folder inside the repository, because the scripts read the splits in
`artifacts/time_verified_canonical/` and the scoring code in `scripts/`. From the
repository root, with Python 3.11 or newer:

```bash
pip install -r analysis/requirements.txt
python analysis/run_all.py
```

Each analysis writes `report.md`, `results.json` and CSV tables to
`outputs/analysis/<name>/`. The command compares every recomputed value with
`expected/<name>.json` and prints `ALL CHECKS PASSED` when all of them agree. It
exits non-zero on any difference.

You can read the results without running anything: `expected/<name>.md` is a copy
of each report, and `expected/<name>.json` has the full-precision values, per-seed
counts and a few results that the reports leave out.

To run one analysis, use `python analysis/run_all.py --only reranking` or call its
script directly, for example `python analysis/scoring/reranking.py`. Add
`--out <folder>` to write somewhere else.

| Script in `scoring/` | What it computes | Main paper results |
|---|---|---|
| `main_comparison.py` | Exact match and Hit@k for every method | Table 1, Figure 4b, Tables S2 and S4 |
| `paired_stats.py` | Paired comparison of TC and the multi-label model | Figure 4a, Table S3 |
| `reranking.py` | Elemental selection (eq 2) on the saved shortlists | Figure 5a–b, Table S5 |
| `routes_novelty.py` | Novelty groups, earlier routes, multi-reference scoring | Figure 3c, Tables S7, S9, S10, S12, Figure S1 |
| `followup.py` | Unseen versus familiar targets and further route analyses | Figure 3a |

## Where to find each result in the paper

The "Report" column links to the readable output. The scripts produce the numbers
behind the figures; plotting code is not included.

### Main text

| In the paper | Result | Report | Where to look |
|---|---|---|---|
| Table 1 | Exact match and Hit@5/10 of the main methods | [`main_comparison`](expected/main_comparison.md), [`reranking`](expected/reranking.md) | See [Rebuilding Table 1](#rebuilding-table-1) |
| Figure 3a | Unseen vs familiar targets, fully in-vocabulary: 52.65% vs 5.27% | [`followup`](expected/followup.md) | "Unseen vs familiar on Eq. 2-compatible references", row "Fully in-vocabulary (original)" |
| Figure 3c | Four novelty groups on the full test set | [`routes_novelty`](expected/routes_novelty.md) | "Top-1 exact match by novelty stratum" |
| Figure 4a | TC minus multi-label per seed, mean +4.45 points | [`paired_stats`](expected/paired_stats.md) | "Primary test", columns "Δ pp" and "Cluster CI" |
| Figure 4b | Hit@1, 3, 5, 10 for TC, Mistral and nearest neighbors | [`main_comparison`](expected/main_comparison.md) | "Primary test" |
| Figure 5a | Exact matches gained and lost per seed | `reranking` | `per_run.csv`, columns `wrong_to_correct` and `correct_to_wrong` (also `tc.primary.per_run` in the JSON) |
| Figure 5b | TC before and after elemental selection: 29.11% → 35.83% | [`reranking`](expected/reranking.md) | TC `primary` row; per-seed values in `per_run.csv` |

### Supporting Information

| In the paper | Result | Report | Where to look |
|---|---|---|---|
| Table S2 | Adapted Retrieval-Retro with 3 and 10 neighbors | [`main_comparison`](expected/main_comparison.md) | "Primary test", rows "Retrieval-Retro (K=3)" and "(K=10)" |
| Table S3 | Paired outcomes per seed | [`paired_stats`](expected/paired_stats.md) | "Primary test". The paper's interval is "Cluster CI" |
| Table S4 | TC greedy decoding and Hit@2–10 | [`main_comparison`](expected/main_comparison.md) | "TC decoding"; beam top-1 is in the first two tables |
| Section S4 | Multi-label on the fully in-vocabulary subset (31.10%) | [`main_comparison`](expected/main_comparison.md), [`paired_stats`](expected/paired_stats.md) | "K=300 fully in-vocabulary" and "K=300 Fully-IV" |
| Table S5 | Elemental selection per seed | `reranking` | `per_run.csv` or `tc.primary.per_run` in the JSON. "Corrected" is `wrong_to_correct`, "Displaced" is `correct_to_wrong` |
| Section S5 | Fully in-vocabulary, nearest-neighbor and Mistral results after selection | [`reranking`](expected/reranking.md) | Rows TC `fully_iv`, k-NN `primary`, Mistral `primary`. Mistral counts (958 → 960) are in the JSON |
| Table S7 | Four novelty groups | [`routes_novelty`](expected/routes_novelty.md) | "Top-1 exact match by novelty stratum". "TC + selection" is the "TC reranked" column |
| Section S6 | Bounds on the effect of vocabulary coverage | `routes_novelty` | Mean hit counts (1,017.6, 31.4, 663.6) are `strata.<group>.methods.tc.mean_count` in the JSON |
| Table S9 | Earlier-route replay on 2,271 familiar-target reactions | [`routes_novelty`](expected/routes_novelty.md) | "Earlier-route replay on familiar targets"; one row per reaction in `earlier_route_per_reaction.csv` |
| Table S10 | Seen vs unseen elemental systems | [`routes_novelty`](expected/routes_novelty.md) | "Chemical-system novelty among unseen targets" |
| Table S11, first row | Overall gap of 47.38 points | [`followup`](expected/followup.md) | Row "Fully in-vocabulary (original)". See below for the other rows |
| Table S12 | Multi-reference scoring | [`routes_novelty`](expected/routes_novelty.md) | "Multi-reference top-1". TC Hit@5 and Hit@10 are only in the JSON, under `multireference.<level>.tc.hit_at_5` and `hit_at_10` |
| Figure S1a | Accuracy by number of earlier routes | [`routes_novelty`](expected/routes_novelty.md) | "TC by earlier route multiplicity", column "TC top-1" |
| Figure S1b | Single-reference vs multi-reference | `main_comparison`, `routes_novelty` | TC values in "Primary test", and `multireference.reaction_level.tc` in the JSON |

Three numbers quoted in the text follow directly from these outputs:

- **17.2 points from top-1 to Hit@10** (Section 3.3): `cohorts.primary.tc` in
  `main_comparison.json`, Hit@10 minus top-1.
- **3.43 points from previously seen sets** (Section 3.3): in `routes_novelty.json`,
  take TC minus multi-label `mean_count` for the two `_seen_precursor_set` groups
  and divide by 6,068.
- **4.98 and 5.42 point multi-reference gaps** (Section S6): TC minus multi-label in
  the multi-reference table.

### Rebuilding Table 1

All rows use the full test set (N = 6,068).

| Table 1 row | Single-set exact match | Hit@5 and Hit@10 |
|---|---|---|
| TC (beam) | `main_comparison`, "TC (K=300)" | Same row |
| TC + elemental selection | `reranking`, TC `primary`, "After %" | Not applicable |
| Direct multi-label | `main_comparison`, "Multi-label (K=300)" | Not applicable |
| Mistral Small 3.1 (24B) | `main_comparison`, "Mistral (single candidate)" | `main_comparison`, "Mistral (ten candidates)" |
| Element frequency | `main_comparison`, "Element frequency" | Not applicable |
| Composition nearest neighbors | `main_comparison`, "k-NN" | Same row |

## Results you can derive yourself

The released files contain everything needed for the results below, but no script
computes them. Sections S5–S7 give the definitions. The
[example at the end of this section](#working-with-the-data-in-python) shows how to
load the data.

| In the paper | Result | Inputs |
|---|---|---|
| Table S6, Figure 5c | Error categories | `top1` of `tc`, `multilabel` and `mistral_10`; `rerank.selected` of `tc` and `knn`; element helpers in `chon_rule.py` |
| Figure 5d, Section S5 | Element coverage and recovery of reference precursors | `top1` and `rerank.selected` of `tc` |
| Sections 3.4 and S5 | Three illustrative cases | `tc/seed0.jsonl.gz`: `rxn_008947135d19a263` (corrected), `rxn_2ed4d96bbdd26c91` (displaced), `rxn_000998ff0b6b1617` (compatible but wrong) |
| Table S8 | Distance to the closest earlier target | `target_composition_key` in the three splits; `top1` of `tc` and `element_frequency` |
| Figure 3b, Table S11 | Gap by set size and precursor frequency | Fully in-vocabulary reactions; `train_reaction_frequency` in `vocabulary/labels_k300.json` |
| Table S13 | Accuracy by publication year | `earliest_publication_year` in `test.parquet` |
| Figure S3, Section S7 | Agreement across the five seeds | `top1` of all five `tc` files. Break ties in favor of the earliest seed in the order 0, 42, 123, 456, 789. Choosing the threshold needs validation predictions, which are not released |

## Results outside this release

These need data or runs that are not part of the repository:

- Counts from before deduplication (Sections 3.1 and S1). The release starts from
  the final splits.
- The Retrieval-Retro sensitivity run with formation energies (Section S3).
- The vocabulary-size sweep (Figure S2, Section S7).
- Inference timing (Table S14, Section S8).

Figures 1 and 2 are schematics. The LaAlO3 routes in them are literature examples
and are not model predictions.

## Methods and their names

Files are in `predictions/<folder>/`. Seeded methods have one file per seed
(`seed0.jsonl.gz`, and likewise for 42, 123, 456 and 789). The others have a single
`predictions.jsonl.gz`. Section S2 describes TC and Section S3 describes the
comparators.

| Folder | Name in the paper | Name in the reports | Output per reaction |
|---|---|---|---|
| `tc` | TC (beam), target-composition generator | TC (K=300) | Top-1, 10 beams with scores, greedy output, elemental selection |
| `multilabel` | Direct multi-label | Multi-label (K=300) | One set |
| `element_frequency` | Element frequency | Element frequency | One set |
| `knn` | Composition nearest neighbors (NN) | k-NN | Up to 10 sets, elemental selection |
| `mistral_1` | Mistral Small 3.1 (24B), one-set prompt | Mistral (single candidate) | One set, original formulas |
| `mistral_10` | Mistral shortlist, ten-set prompt | Mistral (ten candidates) | Up to 10 sets, original formulas, elemental selection |
| `retrieval_retro_k3`, `retrieval_retro_k10` | Adapted Retrieval-Retro, 3 or 10 neighbors | Retrieval-Retro (K=3), (K=10) | Top-1 and 10 sets |
| `composition_k150` | Composition-only sequence model (K = 150) | Composition model (K=150) | One set (greedy) |
| `anion_family_frequency` | Anion-family frequency | Anion-family frequency | One set |

A few details that are easy to mix up:

- **Mistral was prompted twice.** The single-set score in Table 1 (15.94%) comes
  from `mistral_1`. The shortlist scores in Table 1 and Figure 4b, and every Mistral
  result in Section S5 and Tables S6, S12 and S13, come from `mistral_10`, whose
  first candidate scores 15.79%.
- **K in the Retrieval-Retro labels counts neighbors.** Both runs use a
  150-precursor vocabulary and the zero-formation-energy variant.
- **`composition_k150`** is the separately trained model called arm A in
  Section S3. It is a different model from the K = 150 TC run in Figure S2.
- **`anion_family_frequency`** works like element frequency but prefers training
  precursors whose anion family matches the target. In the paper it appears only
  in Table S12, as does `composition_k150`.

`manifest.json` describes each method and records file hashes and, where available,
the hashes of the checkpoints used. `prompts/` holds the Mistral prompts, the two
fixed few-shot examples and the parsing rules.

## Terms used in the paper and in the code

| Paper | Code and reports |
|---|---|
| Single-set exact match (Task A) | Top-1, `top1` |
| Ranked shortlist (Task B), Hit@k | `candidates`, `hit_at` |
| Elemental selection, eq 2 | Reranking, `rerank`, `chon_rule.py`, "Eq. 2" |
| Full test cohort (N = 6,068) | `primary` |
| Fully in-vocabulary subset (N = 4,813) | `fully_iv`, Fully-IV |
| Familiar or seen target | `familiar_target`, `seen_target_*`, `target_seen` |
| Four novelty groups | For example `seen_target_unseen_precursor_set` |
| Seen elemental system | `known_element_system` |
| Historical precursor sets, earlier routes | Earlier routes, `earlier` |
| Test-period routes, future-route references | Test routes, `future` |
| Target level (N = 4,981) | Unique target, `unique_target` |
| Corrected / displaced (Table S5) | `wrong_to_correct` / `correct_to_wrong` |

## File format

### Predictions

Each file is gzip-compressed JSON Lines with one object per test reaction, in the
same order as `test.parquet`.

| Field | Meaning |
|---|---|
| `reaction_id` | Joins to `artifacts/time_verified_canonical/test.parquet`, which holds the target and reference |
| `top1` | The single predicted set |
| `candidates` | Ranked sets, best first |
| `scores` | Beam scores aligned with `candidates` (TC). Each is the summed log probability of eq 1 |
| `greedy` | Greedy decoding output (TC) |
| `raw_formulas`, `parse_status` | Formulas as generated and the parser outcome (Mistral) |
| `rerank` | Decision of the elemental rule: `selected`, `selected_rank`, `fallback`, `changed_from_top1`, `n_valid_candidates`, `compatible_ranks` |

A set is a sorted list of canonical composition keys, so `["Ba:1|O:1", "O:2|Ti:1"]`
means BaO + TiO2. `null` marks a missing or unparseable prediction. To show
readable formulas, `vocabulary/labels_k300.json` maps each of the 300 labels to a
`reduced_formula`, and the splits pair `precursor_composition_keys` with
`precursor_formulas`.

```python
import gzip, json
with gzip.open("analysis/predictions/tc/seed0.jsonl.gz", "rt") as f:
    rows = [json.loads(line) for line in f]
```

### Novelty groups

`strata/strata.jsonl.gz` has one row per test reaction:

| Field | Meaning |
|---|---|
| `reaction_id`, `target` | Reaction and its canonical target key |
| `group` | One of the four novelty groups in Table S7 |
| `target_seen` | The target occurs in training or validation |
| `precursor_set_seen` | The exact reference set occurs for any target in training or validation |
| `n_earlier_routes` | Number of distinct earlier sets for this target |
| `n_test_routes` | Number of distinct test-period sets for this target |
| `unique_target_representative` | This row is used for target-level scoring |

### Working with the data in Python

Run this from the repository root to reuse the loaders. It recomputes Figure 3a
for seed 0.

```python
import sys
sys.path.insert(0, "analysis/scoring")
import common as C

d = C.load_data()                  # targets, references, groups, route lists
run = C.by_seed("tc")[0]           # run.top1, run.cands, run.rerank

iv = d.cohorts()["fully_iv"]
for name, familiar in [("unseen", False), ("familiar", True)]:
    ids = [i for i in iv if d.familiar[i] == familiar]
    print(name, len(ids), f"{100 * C.n_correct(run.top1, ids, d) / len(ids):.2f}%")
```

`d.target[i]` and `d.ref[i]` give the target and reference of reaction `i`.
`run.rerank[i]["selected"]` is the set chosen by elemental selection. For methods
without seeds, use `C.load_runs("knn")[0]`.

## Scoring rules

- **Exact match** (Task A, Section 2.3). A prediction is correct when its canonical
  set equals the reference set (`scripts/canonical_set_scoring.py`). Missing and
  invalid predictions count as misses, and every reaction stays in the denominator.
  A correct set containing precursors outside the vocabulary still gets credit.
- **Hit@k** (Task B). In `main_comparison.py`, invalid and duplicate candidates are
  removed before ranking. For Mistral, results that keep the original positions are
  also stored under `hit_at_raw`.
- **Fully in-vocabulary** (Table S1). Every reference precursor is in the K = 300
  vocabulary (N = 4,813).
- **Elemental selection** (eq 2, Section S5). A candidate is compatible when
  E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}. The highest-ranked compatible
  candidate is chosen. If none qualifies, the first valid candidate is kept.
  Invalid candidates are skipped and ranks count valid candidates only.
- **Paired comparison** (Section S4). For each seed, an exact two-sided McNemar test
  with Holm correction across the five seeds, and 95% intervals from 10,000
  bootstrap resamples of targets. The paper reports these target-cluster intervals.
- **Earlier routes and novelty groups** (Section S6). Earlier routes are the
  distinct precursor sets for the same target in the full training and validation
  splits. The scripts rebuild them and the four novelty groups from those splits
  and check the result against `strata/strata.jsonl.gz`.
- **Earlier-route replay** (Table S9). On the 2,271 familiar-target reactions, a
  top-1 is assigned to the first matching outcome: any test route for the target,
  an earlier route, or neither.
- **Multi-reference** (Table S12). A prediction is correct if it matches any test
  route for the same target. Earlier routes get no credit. Target-level scoring
  (N = 4,981) uses the first test reaction for each target.
- **Spread.** Seeded results are the mean ± sample SD over five seeds. Bootstrap
  seeds are fixed in the scripts.

## Additional analyses

The scripts also report results that the paper does not include:

- **Further route analyses** in [`followup`](expected/followup.md), which defines
  each one: vocabulary coverage per novelty group, unseen vs familiar targets on
  elementally compatible references, earlier route A vs reference A+B, non-nested
  routes, and top-1 after removing earlier routes. `per_reaction.csv` lists these
  labels for every test reaction and seed.
- **Extra rows and subsets** in the other reports, such as single-reference scores
  for `composition_k150` and `anion_family_frequency`, fully in-vocabulary scores
  for the remaining baselines, a K = 150 fully in-vocabulary subset (N = 4,121),
  reaction-level bootstrap intervals, and accuracy by number of test routes.

## Provenance

Predictions were converted from the frozen outputs of the original runs. The
frequency, nearest-neighbor and K = 150 predictions were regenerated
deterministically from the frozen protocols and checkpoints. Retrieval-Retro sets
were decoded from saved label probabilities: the set size is the number of labels
above 0.5 (at least 1) and sets are ranked by the product of their probabilities.
Checkpoints and training code for the baselines are outside the scope of this
release.
