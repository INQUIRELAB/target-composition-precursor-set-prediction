# Elemental reranking

Rule: E_target ⊆ E_precursors ⊆ E_target ∪ {C, H, O, N}. Every recomputed decision matches the released one. Counts are means over runs.

| Method | Cohort | N | Before % | After % | Gain (pp) | Wrong→correct | Correct→wrong | Changed | Fallback |
|---|---|---|---|---|---|---|---|---|---|
| TC (K=300) | primary | 6068 | 29.11 ± 0.47 | 35.83 ± 0.29 | 6.72 ± 0.30 | 419.4 | 11.8 | 1180.8 | 645.2 |
| TC (K=300) | fully_iv | 4813 | 36.70 ± 0.60 | 45.17 ± 0.36 | 8.47 ± 0.38 | 419.4 | 11.8 | 963.2 | 367.0 |
| k-NN | primary | 6068 | 9.90 | 14.22 | 4.32 | 264.0 | 2.0 | 1003.0 | 2750.0 |
| k-NN | fully_iv | 4813 | 12.13 | 17.54 | 5.40 | 262.0 | 2.0 | 808.0 | 2217.0 |
| Mistral (ten candidates) | primary | 6068 | 15.79 | 15.82 | 0.03 | 2.0 | 0.0 | 31.0 | 65.0 |
| Mistral (ten candidates) | fully_iv | 4813 | 19.61 | 19.63 | 0.02 | 1.0 | 0.0 | 15.0 | 41.0 |
