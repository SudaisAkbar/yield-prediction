# 04 Features and explainability

Exploration of the team table, new features, and explanations of the best model (SHAP).
Steps 1-5 (exploration, encoding, new features, testing them in a model) are done. SHAP and the
error analysis are still to do.

## How to run

From the repo root, after `01_data_split/build_dataset.py`, with the virtual environment active
(`source .venv/Scripts/activate`, otherwise Jupyter may start the wrong Python):

```bash
python tests/test_features.py                                                  # 9 checks of src/features.py
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/01_explore.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/02_features.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/03_feature_test.ipynb --ExecutePreprocessor.timeout=-1
```

Or open the notebooks in Jupyter or VS Code and run all cells. `01` and `02` use 10% of the herds
(`load_train(herd_fraction=0.1)`, seed 0) and take about a minute each. `02_features.ipynb` also
needs the provider's `data/test_features.parquet` and writes the `history_*.parquet` files that
`03` needs.

`03_feature_test.ipynb` trains LightGBM and XGBoost on the herd folds. With `RUN_FULL = False` it
only runs the 10% sample (about 6 min). With `RUN_FULL = True` it also trains on all herds: about
30 min on a 14-thread laptop CPU and about 7 GB of free RAM. Saved predictions are reused on the
next run.

The XGBoost part needs a GPU, so we ran it on Google Colab:

1. Upload the repo, without `.venv` and `.git`, to `My Drive/yield-prediction/`. It needs
   `data/processed/` with `train_long.parquet`, `test_long.parquet` and `history_train.parquet`.
2. Open `04_features_explain/03_feature_test.ipynb` from Drive in Google Colab.
3. Runtime -> Change runtime type -> T4 GPU.
4. Runtime -> Run all, and allow access to Drive. It should print `GPU: True`.
5. When it finishes, download `04_features_explain/results/feature_test_scores_xgb.csv` into the
   same folder in the repo.

If Colab disconnects, run all again. Finished folds are saved in `results/folds/` and skipped.
Without a GPU the XGBoost part is skipped.

## What it makes

| File | What it is |
| --- | --- |
| `01_explore.ipynb` | step 1: target distributions, missing values, categorical columns |
| `02_features.ipynb` | steps 2-3: breed groups, new features, first check of their signal |
| `03_feature_test.ipynb` | steps 4-5: `lgbm_l1` and `xgb_l1` with the new features vs the same models in `model_scores.csv` |
| `src/features.py` | `add_features()`, `test_day_history()`, `group_breeds()`, `NEW_FEATURES`, `MODEL_FEATURES` |
| `tests/test_features.py` | checks of `src/features.py` on made-up numbers |
| `results/targets_distribution.png` | histograms of milk, fat % and protein % |
| `results/targets_by_period.png` | median of each target by future period (the lactation curve) |
| `results/missing_by_row_type.png` | share of missing values per feature, calving-day rows vs later rows |
| `results/milk_vs_peak.png` | future change in milk by `milk_vs_peak` |
| `results/feature_test_scores.csv` | scores of `lgbm_l1_new_features` on all herds, same columns as `model_scores.csv` |
| `results/feature_test_scores_sample.csv` | scores of both models on the 10% sample |
| `results/feature_test_scores_xgb.csv` | scores of `xgb_l1_new_features` on all herds (run on Colab) |
| `results/pred_*.parquet` | not in git: out-of-fold predictions of each run |
| `data/processed/history_train.parquet` | not in git: test-day changes for every training snapshot |
| `data/processed/history_test.parquet` | not in git: the same for every test snapshot |

The first three plots are `01_explore.ipynb`'s outputs, saved as files.

## How to use the new features

```python
import pandas as pd
from src.data import load_test, load_train
from src.features import MODEL_CATEGORICAL, MODEL_FEATURES, add_features

history = pd.read_parquet("data/processed/history_train.parquet")
train = add_features(load_train(), history)
test = add_features(load_test(), pd.read_parquet("data/processed/history_test.parquet"))

X = train[MODEL_FEATURES]   # instead of FEATURES (and MODEL_CATEGORICAL instead of CATEGORICAL)
```

- `MODEL_FEATURES` is `FEATURES` with `breed_group` instead of `breed`, plus the other new
  features. `FEATURES` itself is unchanged, so code that uses it works as before.
- `add_features()` keeps the rows and the index, so `evaluate()` works as before.
- It raises an error if a row has no snapshot in `history`. For test, the history must come from
  `data/test_features.parquet`, because `test_long` keeps only each lactation's last snapshot.

## New features

| Feature | Meaning |
| --- | --- |
| `breed_group` | EHF, EPK, EK, or `other` for every other breed (also breeds seen only in test) |
| `td_milk_change`, `td_fat_change`, `td_protein_change` | change since the previous test day, missing on the calving day and the first test day |
| `milk_vs_peak` | current test-day milk / highest test-day milk so far. Below 1 means past the peak |
| `days_to_period_mid` | days from the snapshot to the middle of the future period |

Days in milk (`dim`) and the last test-day values (`td_milk_kg`, ...) are already in the table,
so they were not added again. Calving season is already an ordered category and stays as it is.

## Findings

Steps 1-3 use the 10% sample: 20 herds, 9,558 lactations, 574,232 rows. Steps 4-5 use all herds.

### Step 1: exploration

1. **Targets.** Milk ranges from 2.6 to 77.4 kg/day (median 32.2). Fat median 3.93%, protein
   median 3.47%. No 0 kg rows in this sample, but the full table has some (see `01_data_split/README.md`).
2. **The lactation curve matters.** Median milk peaks in period 2 (38.7 kg/day) and falls to
   27.3 kg/day in period 10. Fat and protein do the opposite: lowest in periods 2-3, highest at
   the end. So `period` is a key input, and the same cow needs different predictions per period.
3. **Missing values follow three rules, and each rule already has a flag:**
   - Calving-day rows: every test-day column is missing (`is_calving_day = 1`). On later rows they
     are almost never missing, except `days_since_last_mpr` (20%): it is missing exactly on each
     lactation's first test day, which has no earlier test day.
   - First lactation: the `prev_*` columns are missing for every parity-1 cow and for no older cow
     (`has_prev_lact`).
   - Breeding value: `spav` is missing for 72% of rows, exactly where `has_ebv = 0`.

   No new missing-value flags are needed.
4. **One breed dominates.** EHF is 83% of lactations, EPK 13%, and the other 8 breeds have 3 to 244
   lactations each. EHF and EPK give the most milk in period 1 (36.9 and 34.2 kg/day), the small
   breeds 20 to 32 kg/day. The test set also has 2 breeds that never appear in training.
5. **Calving season looks weak.** The four seasons have similar counts (2,249 to 2,521 lactations)
   and similar period-1 milk (35.5 to 36.8 kg/day). `calving_month` carries the same information.
6. **Lactation stage per row:** early 29%, mid 24%, peak 23%, calving day 17%, late 7%.

The small breeds' numbers come from very few lactations, so treat them as rough.

### Steps 2-3: encoding and new features

1. **Breed groups match in train and test.** EHF 83% / 86%, EPK 13% / 13%, EK 2.6% / 0.4%,
   other 1.3% / 0.2% of lactations (train sample / test). The two test-only breeds (AU, HST) fall
   into `other`.
2. **The change features are missing more often in test.** On later rows, `td_milk_change` is
   missing for 20% of training rows but 41% of test rows, because test snapshots are earlier in
   the lactation (more first test days).
3. **First signal (Spearman correlation on later rows, with the future change in milk = target
   minus the current test day):**
   - `days_to_period_mid` -0.43: the further ahead the period, the more milk drops.
   - `td_milk_change` -0.27: a jump since the last test day is often partly undone later, so the
     last test day alone overstates the trend.
   - `milk_vs_peak` -0.15: cows at or near their peak drop the most (median -3.2 to -3.3 kg/day),
     cows far below their peak drop little (median -0.4 to +0.2 kg/day).
   - `td_fat_change` 0.12, `td_protein_change` 0.05: weak.

Correlation is only a first look. Steps 4-5 test the features in a model.

### Steps 4-5: do the new features help?

The two best models from `03_models`, `lgbm_l1` and `xgb_l1`, trained again with the same settings
and the new features, on all 199 herds and the same 5 herd folds. They are compared with the same
models in `03_models/results/model_scores.csv` on the same 885,604 test_like rows (the row counts
are checked in the notebook). `lgbm_l1` ran on a laptop and `xgb_l1` on Google Colab. MEDAE:

| Target | `lgbm_l1` | with new features | Change | `xgb_l1` | with new features | Change |
| --- | --- | --- | --- | --- | --- | --- |
| milk_kg (kg/day) | 3.119 | 3.089 | -1.0% | 3.101 | 3.060 | -1.3% |
| fat_pct (percentage points) | 0.298 | 0.293 | -1.7% | 0.297 | 0.291 | -2.2% |
| protein_pct (percentage points) | 0.117 | 0.115 | -1.3% | 0.116 | 0.115 | -1.3% |

1. **Small but consistent.** Both models get better on every target and every subset (calving day,
   later snapshots, first lactation, older cows). The only exceptions are on the calving day, where
   fat and protein move by less than 0.3%, which is no real change.
2. **The gain is on later snapshots:** milk -1.7% / -2.5%, fat -3.2% / -4.1%, protein -2.5% / -2.8%
   (`lgbm_l1` / `xgb_l1`). On the calving day nothing changes, as expected, because the change
   features and `milk_vs_peak` need test days.
3. **New best model.** `xgb_l1` with the new features is now the best model for milk (3.060) and
   fat (0.291), and ties `lgbm_l1` with the new features on protein (0.115).
4. **Same result on one machine.** `lgbm_l1` in `model_scores.csv` may have been trained on a
   GPU. On the 10% sample, with both models trained on the same computer, the change is in the
   same direction: milk -1.6%, fat -4.5%, protein -2.2%.
5. **The gain is smaller than the uncertainty of each score.** The 95% intervals overlap, for
   example milk for `xgb_l1`: 2.978-3.135 with the new features, 3.023-3.184 without. Both models
   are scored on the same rows, so a direct check of the difference would be sharper, but it needs
   the prediction files from `03_models` (on Drive, not in the repo).

**Decision: keep all the new features.** They were tested together, not one at a time, because
each full run takes about 30 minutes.

## Next

- SHAP and feature importance on the best model (step 6).
- Error analysis by parity, period, calving day vs later, and herd (step 7).
