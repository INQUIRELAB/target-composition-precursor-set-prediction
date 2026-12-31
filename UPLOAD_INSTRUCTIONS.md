# How to upload this add-on

Upload the **contents** of `upload_to_repo_root/` to the root of the existing
GitHub repository, keeping the folder layout. There are 65 files, about 11 MB in
total, and the largest is 1.1 MB. That fits GitHub's browser upload limits
(25 MiB per file, 100 files at a time).

## Browser upload

1. Open the repository on GitHub and choose **Add file → Upload files**.
2. Drag in `analysis`, `scripts`, `src` and `README.md` from inside
   `upload_to_repo_root/`.
3. Commit. Files with the same path replace the old ones.

## Git upload

```bash
git clone https://github.com/INQUIRELAB/target-composition-precursor-set-prediction.git
cd target-composition-precursor-set-prediction
cp -r /path/to/github_addon_upload/upload_to_repo_root/. .
python analysis/run_all.py
git rm -r --cached --ignore-unmatch scripts/__pycache__ src/__pycache__ src/target_composition/__pycache__
git add analysis scripts src README.md
git commit -m "Release per-reaction predictions and scoring scripts; fix loading of zipped features"
git push
```

## What is new

`analysis/` holds the per-reaction predictions, the scoring scripts and the
expected results. `python analysis/run_all.py` recomputes everything on a CPU in
under a minute. `analysis/README.md` maps each table and figure in the paper to
the script and output that produce it.

## What is replaced

Replace all of these together. `code_fixes.diff` shows every code change.

| File | Fix |
|---|---|
| `src/target_composition/data.py` | Reads `train_target_features.npy` directly from the shipped `.zip` and still checks the original hash |
| `src/target_composition/verification.py` | Lets preflight check the zipped features, which previously crashed with `FileNotFoundError` |
| `src/target_composition/access_guard.py` | Extends the test-data guard to zipped `.npy` files |
| `scripts/finalize_selection.py`, `scripts/freeze_evaluation.py` | Accept `--config`, as the README already promised |
| `src/target_composition/protocol.py` | Keeps `--config` in generated commands, quotes paths with spaces, repairs a cut-off comment |
| `src/target_composition/evaluation.py` | Same command fixes, and adds the missing `evaluate.py` command |
| `scripts/preflight_train.py` | Reports newly damaged artifacts even after an earlier pass, and allows a retry after a failed record |
| `scripts/evaluate.py` | No longer fails at the end of evaluation when a custom config has a single seed |
| `README.md` | Introduces the paper, adds the analysis quick start and a guide to the paper, and corrects the nonexistent `COMPLETED.json`, the quarantine rule and other stale notes |

Keep `train_target_features.zip` in the repository. Anyone who froze a training
protocol with the old code will need to start a fresh `outputs/` folder, because
the protocol records hashes of these files.

The `__pycache__` folders in the repository are leftover build files and can be deleted.
