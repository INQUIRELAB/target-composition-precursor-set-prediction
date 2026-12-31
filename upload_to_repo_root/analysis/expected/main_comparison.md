# Main comparison

Values in %. Seeded methods: mean ± sample SD over five seeds.

## Primary test (N=6,068)

| Method | Top-1 exact match | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---|---|---|---|---|
| TC (K=300) | 29.11 ± 0.47 | 29.11 ± 0.47 | 38.25 ± 0.36 | 41.87 ± 0.42 | 46.32 ± 0.38 |
| Multi-label (K=300) | 24.67 ± 0.46 | n/a | n/a | n/a | n/a |
| Composition model (K=150) | 28.39 ± 0.26 | n/a | n/a | n/a | n/a |
| Element frequency | 12.29 | n/a | n/a | n/a | n/a |
| Anion-family frequency | 8.17 | n/a | n/a | n/a | n/a |
| k-NN | 9.90 | 9.90 | 14.16 | 16.17 | 18.16 |
| Retrieval-Retro (K=3) | 2.42 ± 0.57 | 2.42 ± 0.57 | 2.66 ± 0.63 | 2.75 ± 0.66 | 2.89 ± 0.75 |
| Retrieval-Retro (K=10) | 2.22 ± 0.20 | 2.22 ± 0.20 | 2.45 ± 0.19 | 2.56 ± 0.17 | 2.67 ± 0.18 |
| Mistral (ten candidates) | 15.79 | 15.79 | 18.36 | 19.63 | 21.18 |
| Mistral (single candidate) | 15.94 | n/a | n/a | n/a | n/a |

## K=300 fully in-vocabulary (N=4,813)

| Method | Top-1 exact match | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---|---|---|---|---|
| TC (K=300) | 36.70 ± 0.60 | 36.70 ± 0.60 | 48.22 ± 0.45 | 52.78 ± 0.53 | 58.40 ± 0.48 |
| Multi-label (K=300) | 31.10 ± 0.58 | n/a | n/a | n/a | n/a |
| Composition model (K=150) | 35.80 ± 0.32 | n/a | n/a | n/a | n/a |
| Element frequency | 15.48 | n/a | n/a | n/a | n/a |
| Anion-family frequency | 9.97 | n/a | n/a | n/a | n/a |
| k-NN | 12.13 | 12.13 | 17.39 | 19.86 | 22.34 |
| Retrieval-Retro (K=3) | 3.05 ± 0.72 | 3.05 ± 0.72 | 3.36 ± 0.79 | 3.47 ± 0.84 | 3.64 ± 0.95 |
| Retrieval-Retro (K=10) | 2.80 ± 0.25 | 2.80 ± 0.25 | 3.09 ± 0.24 | 3.23 ± 0.21 | 3.37 ± 0.22 |
| Mistral (ten candidates) | 19.61 | 19.61 | 22.65 | 24.12 | 25.89 |
| Mistral (single candidate) | 19.49 | n/a | n/a | n/a | n/a |

## K=150 fully in-vocabulary (N=4,121)

| Method | Top-1 exact match | Hit@1 | Hit@3 | Hit@5 | Hit@10 |
|---|---|---|---|---|---|
| Composition model (K=150) | 41.81 ± 0.38 | n/a | n/a | n/a | n/a |
| Element frequency | 17.74 | n/a | n/a | n/a | n/a |
| Anion-family frequency | 11.11 | n/a | n/a | n/a | n/a |
| k-NN | 13.61 | 13.61 | 19.44 | 22.20 | 24.85 |
| Retrieval-Retro (K=3) | 3.56 ± 0.84 | 3.56 ± 0.84 | 3.92 ± 0.92 | 4.05 ± 0.98 | 4.25 ± 1.11 |
| Retrieval-Retro (K=10) | 3.27 ± 0.29 | 3.27 ± 0.29 | 3.61 ± 0.28 | 3.77 ± 0.25 | 3.93 ± 0.26 |
| Mistral (ten candidates) | 22.13 | 22.13 | 24.78 | 26.13 | 27.83 |

Hit@k drops invalid and duplicate candidates before ranking. `mistral_1` is the single-candidate run; the top-1 of `mistral_10` is the first of ten candidates.

## TC decoding

| Metric | Primary test | K=300 fully in-vocabulary |
|---|---|---|
| Greedy exact match | 28.35 ± 0.32 | 35.74 ± 0.40 |
| Beam Hit@2 | 35.18 ± 0.32 | 44.35 ± 0.40 |
| Beam Hit@3 | 38.25 ± 0.36 | 48.22 ± 0.45 |
| Beam Hit@4 | 40.38 ± 0.45 | 50.91 ± 0.57 |
| Beam Hit@5 | 41.87 ± 0.42 | 52.78 ± 0.53 |
| Beam Hit@10 | 46.32 ± 0.38 | 58.40 ± 0.48 |
