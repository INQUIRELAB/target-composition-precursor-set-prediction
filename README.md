# Target-Composition Precursor-Set Prediction

Code, data and predictions for the paper **Same Target, Different Precursors:
Benchmarking Precursor-Set Prediction in Inorganic Solid-State Synthesis** by
Gourab Datta, Sarah Sharif and Yaser Banad.

Given the formula of an inorganic solid, which starting compounds (precursors)
would be used to make it? The paper studies this on a chronological benchmark of
literature-reported reactions. Its main model, the **target-composition generator
(TC)**, reads only the target composition and returns a ranked list of precursor
sets.

The benchmark keeps each distinct target and precursor-set pair in the period when
it was first reported. A test reaction therefore involves either an unseen target
or a familiar target made with a different precursor set. The paper compares these
two cases, examines whether predictions repeat earlier routes, and tests which
errors a simple elemental check can fix.

## Start here

| If you want to | Go to | You need |
|---|---|---|
| Check the paper's results from saved predictions | [Check the results](#check-the-papers-results-without-retraining) | CPU, about a minute |
| Find the code behind a table or figure | [Guide to the paper](#guide-to-the-paper) | |
| Use the benchmark for your own model | [Dataset and split](#dataset-and-split) | A Parquet reader |
| Retrain TC from scratch | [What you will reproduce](#what-you-will-reproduce) | NVIDIA GPU, about 3 h per seed |

| Included | Not included |
|---|---|
| Frozen chronological splits, target features and vocabularies | Pretrained `.pt` checkpoints (retrain from scratch) |
| Code to train, select and evaluate TC | Code that builds the splits and features from the source corpora |
| Predictions for every test reaction, for TC and the comparators | Training code and checkpoints for the comparators |
| Scoring scripts for the main comparisons | Figures and plotting code |

## Check the paper's results without retraining

[`analysis/`](analysis/README.md) contains the saved per-reaction predictions and
the scoring scripts. With Python 3.11 or newer:

```bash
git clone https://github.com/INQUIRELAB/target-composition-precursor-set-prediction.git
cd target-composition-precursor-set-prediction
pip install -r analysis/requirements.txt
python analysis/run_all.py
```

Results are written to `outputs/analysis/`, and the command ends with
`ALL CHECKS PASSED` when they match the expected values. To browse the results
without running anything, open the files in [`analysis/expected/`](analysis/expected/).

## Guide to the paper

Numbers starting with **S** refer to the Supporting Information. The
[full mapping in `analysis/README.md`](analysis/README.md#where-to-find-each-result-in-the-paper)
gives the exact report section, column or JSON key for each result.

| In the paper | Content | In this repository |
|---|---|---|
| Sections 2.1, 3.1, S1; Table S1 | Corpus and chronological split | `artifacts/time_verified_canonical/*.parquet` |
| Sections 2.2, S2; eq 1 | TC model, training and beam search | `configs/`, `src/target_composition/`, `scripts/` |
| Section 2.2, eq 2 | Elemental selection rule | `analysis/scoring/chon_rule.py` |
| Sections 2.3, S3 | Comparators and scoring | `scripts/canonical_set_scoring.py`, `analysis/predictions/`, `analysis/prompts/` |
| Table 1; Figure 4b; Tables S2, S4 | Exact match and Hit@k | `analysis/scoring/main_comparison.py` |
| Section 3.3; Figure 4a; Table S3 | TC versus the multi-label model | `analysis/scoring/paired_stats.py` |
| Section 3.4; Figure 5a–b; Table S5 | Effect of elemental selection | `analysis/scoring/reranking.py` |
| Section 3.2; Figure 3c; Tables S7, S9, S10, S12; Figure S1 | Novelty groups, earlier routes, multi-reference scoring | `analysis/scoring/routes_novelty.py` |
| Figure 3a | Unseen versus familiar targets | `analysis/scoring/followup.py` |
| Figures 3b, 5c–d, S3; Tables S6, S8, S11, S13 | Further analyses | [Derivable from the released predictions](analysis/README.md#results-you-can-derive-yourself) |
| Figure S2; Table S14 | Vocabulary sweep and timing | [Outside this release](analysis/README.md#results-outside-this-release) |

### Key terms

- **Route:** the set of precursors reported for a target. Amounts and conditions
  are not part of it.
- **Exact match:** the predicted set equals the reported set exactly.
- **Hit@k:** the reported set is among the first k predictions.
- **K = 300:** the number of precursor compounds TC can output.
- **Fully in-vocabulary (Fully-IV):** reactions whose reported precursors are all
  in that vocabulary.
- **Familiar target:** a target composition that already occurs in training or
  validation. Otherwise the target is **unseen**.
- **Elemental selection:** choosing the highest-ranked candidate that supplies
  every target element and adds nothing else except C, H, O or N. The code calls
  this reranking.

---

# Retraining TC

The sections from here to [Troubleshooting](#troubleshooting) cover retraining TC
from scratch and scoring its predictions before elemental selection.

## Contents

1. [What you will reproduce](#what-you-will-reproduce)
2. [Hardware and software](#hardware-and-software)
3. [Install](#install)
4. [Repository layout](#repository-layout)
5. [Quick start (full retrain)](#quick-start-full-retrain)
6. [Step-by-step guide](#step-by-step-guide)
7. [Monitoring, resume, and recovery](#monitoring-resume-and-recovery)
8. [Where results are written](#where-results-are-written)
9. [Expected metrics](#expected-metrics)
10. [Model and training protocol](#model-and-training-protocol)
11. [Dataset and split](#dataset-and-split)
12. [Troubleshooting](#troubleshooting)
13. [Citation and acknowledgments](#citation-and-acknowledgments)
14. [License](#license)

---

## What you will reproduce

This workflow reproduces the TC (beam) row of Table 1 and all of Table S4.

1. Train five independent seeds `{0, 42, 123, 456, 789}` under a frozen protocol.
2. Select, per seed, the earliest validation-loss-improving checkpoint.
3. Decode the test set with **greedy** and **beam width 10** (no chemistry reranking).
4. Score **canonical-set exact match** and **Hit@{2,3,4,5,10}** on:
   - Primary test cohort **N = 6,068**
   - Fully in-vocabulary (Fully-IV) K=300 subset **N = 4,813**

Reference numbers from Table S4 (five-seed mean ± sample SD, full test set):

| Metric | Mean ± SD (%) |
|---|---|
| Beam top-1 exact match | **29.11 ± 0.47** |
| Beam Hit@10 | **46.32 ± 0.38** |
| Greedy exact match | 28.35 ± 0.32 |

Bit-identical loss curves need a matching CUDA/driver stack. On another GPU,
metric agreement within sampling noise is the expected public target.

---

## Hardware and software

**Required**

- Linux
- NVIDIA GPU with a working CUDA build of PyTorch
- Python **3.11+** (paper run used 3.13.9)
- ~**3 GB** free disk for a clone; plan **≥ 3 GB** more under `outputs/` for five
  full seeds (~380 MB each) plus evaluation artifacts

**Recommended**

- ≥ **8 GB** GPU memory (model is ~100 M parameters; batch size 32, fp32, no AMP)
- A recent CUDA toolkit matching your driver (paper: CUDA 12.8 / torch 2.8.0+cu128)

**Paper-run wall time** (RTX 5090, one seed per GPU, early stopping):

| Seed | Epochs run | Best epoch | Wall time |
|---|---|---|---|
| 0 | 95 | 80 | ~3.1 h |
| 42 | 117 | 102 | ~3.1 h |
| 123 | 104 | 89 | ~2.8 h |
| 456 | 94 | 79 | ~2.5 h |
| 789 | 100 | 85 | ~2.7 h |

On a single GPU, train seeds **sequentially** (~12–16 h total on a high-end card;
longer on older GPUs). Parallel multi-GPU training is supported via the freeze-time
GPU assignment.

The YAML `environment` block records the paper machine. On other hardware the
trainer **logs** mismatches and continues; it does **not** hard-fail on GPU name
or Python patch version. Determinism flags (`CUBLAS_WORKSPACE_CONFIG`, etc.) still apply.

---

## Install

```bash
git clone https://github.com/INQUIRELAB/target-composition-precursor-set-prediction.git
cd target-composition-precursor-set-prediction

python -m venv .venv
source .venv/bin/activate
pip install -U pip

# 1) Install a CUDA torch wheel that matches your driver, e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu128
# (or cu124 / cu121 — see https://pytorch.org/get-started/locally/)

# 2) Remaining dependencies
pip install -r requirements.txt
```

Confirm CUDA is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

All commands below assume you are in the **package root** with the venv activated.

---

## Repository layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   └── time_verified_canonical.yaml   # sole supported experiment config
├── artifacts/time_verified_canonical/ # frozen inputs (do not edit)
│   ├── train.parquet / validation.parquet / test.parquet
│   ├── split_manifest.json
│   ├── vocabulary/labels_k{150,300}.json
│   ├── modeling_k300/generator_{train,validation}.parquet
│   ├── features_k300/{train,validation,test}_*.npy + scaler
│   │                          # train features ship as train_target_features.zip
│   │                          # feature_manifest.json lists the 264 features
│   └── evaluation_k300/               # in- and out-of-vocabulary subsets, scoring policy
├── scripts/                           # CLI entry points (run these)
│   ├── preflight_train.py
│   ├── freeze_protocol.py
│   ├── train.py
│   ├── finalize_selection.py
│   ├── freeze_evaluation.py
│   ├── preflight_eval.py
│   ├── evaluate.py
│   ├── formula_classifier.py          # formula parsing and canonical keys
│   └── canonical_set_scoring.py       # exact-match scoring
├── src/target_composition/            # library (imported by scripts)
│   ├── model.py                       # TC architecture
│   ├── decoding.py                    # greedy and beam search
│   └── ...
├── analysis/                          # released predictions + CPU scoring scripts
└── outputs/                           # created at runtime
```

Do not rename or move files under `artifacts/`; nested SHA-256 manifests must
match byte-for-byte. Leave `train_target_features.zip` where it is: the code reads
the `.npy` inside it directly and checks the same hash. An extracted `.npy` also works.

---

## Quick start (full retrain)

One-GPU reproduction from a clean checkout:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python scripts/preflight_train.py

python scripts/freeze_protocol.py \
  --gpu-assignment 0:0,42:0,123:0,456:0,789:0

for seed in 0 42 123 456 789; do
  CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode full --seed "$seed" --gpu 0
done

python scripts/finalize_selection.py

CUDA_VISIBLE_DEVICES=0 python scripts/freeze_evaluation.py
CUDA_VISIBLE_DEVICES=0 python scripts/preflight_eval.py --gpu 0
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --gpu 0
```

Primary numbers land in:

`outputs/target_composition_k300/protocol_v1/evaluation/test/summary.json`

---

## Step-by-step guide

Set these env vars in every training / decoding shell:

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

### 1. Verify frozen artifacts

```bash
python scripts/preflight_train.py
```

Checks hashes, parquet footers, and `.npy` headers for every pinned input.
Test files are probed by hash/header only (contents stay locked until evaluation
is unlocked). Exits non-zero on any failure. Writes a one-shot record under
`outputs/target_composition_k300/preflight/`.

### 2. Freeze the training protocol

This resolves every effective hyperparameter from the YAML + code + preflight,
then writes a **read-only** protocol once:

```bash
python scripts/freeze_protocol.py \
  --gpu-assignment 0:0,42:0,123:0,456:0,789:0
```

`--gpu-assignment` maps `seed:physical_gpu` under `CUDA_DEVICE_ORDER=PCI_BUS_ID`
**without** `CUDA_VISIBLE_DEVICES` set during the freeze call.

| Setup | Example assignment |
|---|---|
| Single GPU | `0:0,42:0,123:0,456:0,789:0` |
| Five GPUs | `0:0,42:1,123:2,456:3,789:4` |

Outputs:

- `outputs/target_composition_k300/protocol_v1/frozen/resolved_protocol.json`
- `resolved_protocol.json.sha256`
- `commands.sh` — copy-paste start/resume lines for each seed

Re-running with identical inputs only verifies. Changing the YAML, training code,
or preflight after a successful freeze makes later `train.py` refuse to run until
you start a fresh output tree (or restore the matching code/config).

### 3. Optional engineering smoke test

Fast bitwise self-check on tiny row slices. **Not** a scientific result; writes
no checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode smoke --gpu 0
```

### 4. Train all five seeds

**Sequential (one GPU):**

```bash
for seed in 0 42 123 456 789; do
  CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode full --seed "$seed" --gpu 0
done
```

**Parallel (match the freeze assignment):** for each seed, set
`CUDA_VISIBLE_DEVICES` to that seed’s physical GPU and pass `--gpu 0` (index
inside the visible device list). Prefer the lines in
`outputs/.../frozen/commands.sh`.

Each seed creates:

```text
outputs/target_composition_k300/protocol_v1/runs/seed<SEED>/
  manifest.json
  progress.json
  sessions.jsonl
  log.txt
  state_epochNNN.pt      # latest full resume state (replaced each epoch)
  best_epochNNN.pt       # best weights so far (validation loss)
```

A finished seed has `"status": "COMPLETED"` in `progress.json` and `manifest.json`.

Training never opens test artifacts. Exit codes from `train.py`:

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Unexpected interrupt; last committed epoch is resumable |
| 2 | Terminal protocol failure (`FAILED.json` written) |
| 3 | Refused before training (nothing under the run dir changed) |

### 5. Finalize checkpoint selection

Only after every seed has finished with status `COMPLETED`:

```bash
python scripts/finalize_selection.py
```

Writes once:

`outputs/target_composition_k300/protocol_v1/selection/checkpoint_selection.json`

Rule: per seed, the **earliest** epoch that improved the running-best validation
loss by more than `min_delta` (`1e-4`). Until this succeeds, test evaluation stays locked.

### 6. Freeze evaluation + validation preflight

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/freeze_evaluation.py

CUDA_VISIBLE_DEVICES=0 python scripts/preflight_eval.py --gpu 0
```

Locks decoding rules (greedy + beam-10, max length 15, no chemistry rerank),
re-checks every selected checkpoint hash, and verifies deterministic decoding on
**validation** only.

### 7. Primary test evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py --gpu 0
```

Decodes all five selected checkpoints and writes:

```text
outputs/target_composition_k300/protocol_v1/evaluation/test/
  summary.json           # five-seed means + per-seed metrics
  seed<SEED>/
    metrics.json
    primary_predictions.json     # per-reaction predictions, full test set
    fully_iv_predictions.json    # the same for the Fully-IV subset
    raw_predictions.json
```

Reports greedy exact match (EM), beam top-1 EM, and beam Hit@{2,3,4,5,10} for the
primary and Fully-IV cohorts. These are the rows of Table S4.

---

## Monitoring, resume, and recovery

**Watch a live run**

```bash
tail -f outputs/target_composition_k300/protocol_v1/runs/seed0/log.txt
```

Look for lines like `epoch N: train=... val=...` and a final `COMPLETED ...`.

**Resume after kill / power loss / exit code 1**

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode resume --seed 0 --gpu 0
```

Resumes from the last **committed** epoch (bit-identical optimizer / scheduler /
RNG restore when the stack supports it).

**Quarantine a failed run**

Only after the trainer has written `FAILED.json` (exit code 2) with
`"category": "corrupt_resume_state"`. Other terminal failures cannot be quarantined.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode quarantine --seed 0 --gpu 0
# then start clean under the same frozen protocol:
CUDA_VISIBLE_DEVICES=0 python scripts/train.py --mode full --seed 0 --gpu 0
```

This moves the failed directory under `protocol_v1/quarantine/` so `full` can
recreate `runs/seed0`. Interrupted-but-healthy runs (exit code 1) should use
`--mode resume`, not quarantine.

**Do not** edit files under a run directory by hand. Do not delete
`resolved_protocol.json` after training has started.

---

## Where results are written

```text
outputs/target_composition_k300/
  preflight/                         # artifact verification record
  protocol_v1/
    frozen/resolved_protocol.json    # training protocol lock
    frozen/commands.sh
    runs/seed{0,42,123,456,789}/     # checkpoints + logs (~380 MB each)
    selection/checkpoint_selection.json
    evaluation/
      frozen/                        # decoding protocol lock
      preflight/decoding_verification.json
      test/summary.json              # ← primary numbers to report
```

`outputs/` is created locally and is not part of the repository. Checkpoints are intentionally not shipped on GitHub.

---

## Expected metrics

From the paper's five-seed run (Table S4), without elemental selection. Values are
mean ± sample SD in percent.

| Metric | Full test set (N = 6,068) | Fully-IV (N = 4,813) |
|---|---|---|
| Greedy exact match | 28.35 ± 0.32 | 35.74 ± 0.40 |
| Beam top-1 exact match | 29.11 ± 0.47 | 36.70 ± 0.60 |
| Beam Hit@2 | 35.18 ± 0.32 | 44.35 ± 0.40 |
| Beam Hit@3 | 38.25 ± 0.36 | 48.22 ± 0.45 |
| Beam Hit@4 | 40.38 ± 0.45 | 50.91 ± 0.57 |
| Beam Hit@5 | 41.87 ± 0.42 | 52.78 ± 0.53 |
| Beam Hit@10 | 46.32 ± 0.38 | 58.40 ± 0.48 |

Compare your `evaluation/test/summary.json` against these. Small deviations on a
different GPU/driver are normal; large gaps usually mean a failed seed, wrong
checkpoint selection, or a modified config/code after freeze.

Checkpoints selected in the paper run (Section S2). Your early-stopping epochs may
differ slightly with non-identical numerics; selection still follows the same rule
on *your* curves.

| Seed | 0 | 42 | 123 | 456 | 789 |
|---|---|---|---|---|---|
| Selected epoch | 80 | 102 | 89 | 79 | 85 |
| Validation loss | 0.8756 | 0.8708 | 0.8606 | 0.8630 | 0.8850 |

---

## Model and training protocol

Section 2.2 and Section S2 describe the model. All values are explicit in
`configs/time_verified_canonical.yaml`. Summary:

| Item | Value |
|---|---|
| Input | 264 standardized composition features of the target (see below) |
| Architecture | Transformer encoder–decoder, d_model 768, 12 heads, 6+6 layers, FFN 3072 |
| Layers | ReLU, post-layer normalization, fixed sinusoidal decoder positions |
| Conditioning | The projected input becomes one encoder memory token |
| Dropout | 0.3 (attention, FFN, residuals, positional encoding) |
| Parameters | 99,907,119 |
| Vocabulary | 300 most frequent training precursors; PAD = 300, SOS = 301, EOS = 302 |
| Sequence | `SOS` + ascending label indices + `EOS`, max length 15 (up to 13 precursors) |
| Loss | Focal γ = 2.0, mean over non-PAD target tokens including EOS |
| Optimizer | AdamW, lr 3e-5, betas (0.9, 0.999), weight decay 0.01, batch 32 |
| Gradient clipping | L2 norm 1.0 |
| Schedule | ReduceLROnPlateau on val loss (factor 0.5, patience 5, minimum lr 1e-7) |
| Stopping | Early stop patience 15, min_delta 1e-4, max 120 epochs |
| Decoding | Beam width 10, strictly ascending labels, summed log probability (eq 1), no length penalty |
| Precision | fp32, no TF32, no mixed precision, deterministic algorithms on |
| Seeds | 0, 42, 123, 456, 789 |

The 264 input features come from four [matminer](https://github.com/hackingmaterials/matminer)
featurizers, in this order: `ElementProperty` with the Magpie preset (132),
`Stoichiometry` (6), `ElementFraction` (118) and `ValenceOrbital` (8).
`features_k300/feature_manifest.json` lists their names and settings.

Changing any training hyperparameter or the training code changes the resolved
protocol hash; the trainer will refuse to continue against a mismatched freeze.

---

## Dataset and split

The benchmark combines the text-mined solid-state synthesis records of
[Kononova et al. (2019)](https://doi.org/10.1038/s41597-019-0224-1) and
[Lee et al. (2025)](https://doi.org/10.1038/s41597-025-06222-y). Publication years
were verified against Crossref. Each distinct pair of target and precursor set is
kept once, in the period of its earliest report (Section 2.1, Section S1). The same
target can therefore appear in several splits, but only with different precursor
sets.

Counts from Table S1:

| Split | Years | All reactions | Fully-IV (K = 300) | Not fully IV |
|---|---|---|---|---|
| Train | 1947–2019 | 38,265 | 30,239 | 8,026 |
| Validation | 2020 | 2,257 | 1,764 | 493 |
| Test | 2021–2024 | 6,068 | 4,813 | 1,255 |

TC is trained and selected on the Fully-IV subsets (`modeling_k300/`) and evaluated
on all 6,068 test reactions. One record with argon as its target was removed from
the test set as an extraction error.

### Columns

`train.parquet`, `validation.parquet` and `test.parquet` share these columns:

| Column | Meaning |
|---|---|
| `reaction_id` | Unique identifier, used to join predictions |
| `reaction_set_key` | Target key and precursor keys combined |
| `target_formula`, `precursor_formulas` | Readable reduced formulas |
| `target_composition_key`, `precursor_composition_keys` | Canonical keys used for scoring, for example `O:2\|Ti:1` for TiO2 |
| `earliest_publication_year` | Year of the earliest report |
| `representative_doi` | DOI of that report |
| `representative_source`, `representative_sample_id` | Source corpus (`kononova2019` or `lee2025`) and record |

### Vocabulary and features

- `vocabulary/labels_k300.json` holds the 300 most frequent precursors in the full
  training split. The cutoff is 30 training reactions, and the vocabulary covers
  91.45% of training precursor occurrences.
- `vocabulary/labels_k150.json` holds the first 150 of the same ranking. It is used
  by some comparators. `vocabulary_manifest.json` was written for this K = 150
  list, so it records `"primary_k": 150` even though TC uses K = 300.
- `features_k300/` holds the feature matrices, their row-aligned reaction ids and
  the scaler fitted on training data. Train and validation features cover only the
  Fully-IV subsets; test features cover all 6,068 reactions.

Integrity is enforced by the manifest SHA-256 digests listed in the YAML.

### Using the benchmark for your own model

To compare with Table 1, train and tune on the training and validation splits,
predict for every `reaction_id` in `test.parquet`, and score with
`scripts/canonical_set_scoring.py`. Keep all 6,068 reactions in the denominator and
count missing predictions as misses (Section 2.3).

---

## Troubleshooting

| Symptom | What to do |
|---|---|
| `torch.cuda.is_available()` is False | Install a CUDA wheel that matches your driver; CPU training is unsupported. |
| Preflight hash failure | Re-clone / restore `artifacts/`; do not edit parquet/npy/json under that tree. |
| `missing artifact: ...train_target_features.npy` | Make sure `train_target_features.zip` is in `features_k300/` and that you have the latest code. |
| `no frozen protocol` | Run `scripts/freeze_protocol.py` before `train.py` / `finalize_selection.py`. |
| Train refuses: protocol mismatch | You changed YAML or `src/` after freezing. Restore the matching code, or delete `outputs/target_composition_k300` and re-freeze (you will lose runs). |
| `already exists; use --mode resume` on `--mode full` | Use `--mode resume`, or `quarantine` then `full` if the run is corrupt. |
| `checkpoint selection is not finalized` | Finish all five seeds, then `finalize_selection.py`, before eval freeze. |
| Out of memory | Free other GPU processes; 8 GB+ is typically enough at batch 32. Do not silently change batch size if you want a protocol-matched reproduction (that changes the freeze hash). |
| Deterministic-algorithm errors | Keep `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Some older GPUs may warn; prefer a recent CUDA stack. |
| Metrics far from 29% / 46% | Confirm all five seeds `COMPLETED`, selection finalized, and you did not alter decoding (beam 10, max length 15). Check `summary.json` per-seed rows for a failed decode. |

Config override (advanced): every script accepts `--config path/to.yaml`. The
default is `configs/time_verified_canonical.yaml`. Keep the file inside the
repository and pass the same flag to every step. A custom config is a
**different** experiment and will not match the paper protocol hash.

---

## Citation and acknowledgments

If you use this code or benchmark, please cite:

> Gourab Datta, Sarah Sharif, and Yaser Banad. *Same Target, Different Precursors:
> Benchmarking Precursor-Set Prediction in Inorganic Solid-State Synthesis.*

Please also cite the source corpora by Kononova et al. and Lee et al. linked in
[Dataset and split](#dataset-and-split).

This material is based upon work supported by the Air Force Office of Scientific
Research under award number FA9550-25-1-0322.

---

## License

MIT — see [LICENSE](LICENSE).
