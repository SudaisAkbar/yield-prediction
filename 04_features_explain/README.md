# 04 Features and explainability

Exploration of the team table, new features, and explanations of the best model (SHAP).
Steps 1-8 (exploration, encoding, new features, testing them in a model, SHAP, error analysis,
final model on the 2025 test set) are done, all on data v2.

## How to run

From the repo root, after `01_data_split/build_dataset.py`, with the virtual environment active
(`source .venv/Scripts/activate`, otherwise Jupyter may start the wrong Python):

```bash
python tests/test_features.py                                                  # 9 checks of src/features.py
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/01_explore.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/02_features.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/03_feature_test.ipynb --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/04_shap.ipynb --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/05_errors.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_features_explain/06_final.ipynb --ExecutePreprocessor.timeout=-1
```

Or open the notebooks in Jupyter or VS Code and run all cells. `01` and `02` use 10% of the herds
(`load_train(herd_fraction=0.1)`, seed 0) and take about a minute each. `02_features.ipynb` also
needs the provider's `data/test_features_v2.parquet` and writes the `history_*.parquet` files that
`03` needs.

`03_feature_test.ipynb` trains the team's best model (`best` from `03_models`) on the year split:
fit on calvings 2021-2023, score on the 2024 `eval_snapshot` rows. `RUN_SAMPLE` trains it with
and without the new features on 10% of the herds (about 5-10 min). `RUN_FULL` trains it with the
new features on all herds: about 30-45 min on a 14-thread laptop CPU and about 6 GB of free RAM.
CPU only, no GPU needed. Saved predictions are reused on the next run.

`04_shap.ipynb` trains `best` with the new features on all herds once (about 30-35 min, 6 GB of free
RAM) and saves the three models in `results/models/` (not in git); later runs load them. It
checks that they give the same predictions as `03`'s full run (needs
`results/pred_best_new_features_full.parquet`), then computes SHAP values for 20,000 random 2024
eval rows (about 20 min).

`05_errors.ipynb` splits the errors of the same model by group. It only reads the predictions of
`03`'s full run (`results/pred_best_new_features_full.parquet`), trains nothing, and takes about
a minute.

`06_final.ipynb` trains the final model (`best` with the new features) on all calvings 2021-2024
and scores it once on the 2025 test set: about 40 min and 8 GB of free RAM. It saves the three
models in `results/models/final_*.txt` (not in git); later runs load them.

## What it makes

| File | What it is |
| --- | --- |
| `01_explore.ipynb` | step 1: target distributions, missing values, categorical columns |
| `02_features.ipynb` | steps 2-3: breed groups, new features, first check of their signal |
| `03_feature_test.ipynb` | steps 4-5: `best` with the new features vs `best` in `model_scores.csv` |
| `04_shap.ipynb` | step 6: SHAP values of `best` with the new features |
| `05_errors.ipynb` | step 7: errors by test days seen, period, parity, breed group, milk level and herd |
| `06_final.ipynb` | step 8: final model on 2021-2024, scored on the 2025 test set |
| `src/features.py` | `add_features()`, `test_day_history()`, `group_breeds()`, `NEW_FEATURES`, `MODEL_FEATURES` |
| `tests/test_features.py` | checks of `src/features.py` on made-up numbers |
| `results/targets_distribution.png` | histograms of milk, fat % and protein % |
| `results/targets_by_period.png` | median of each target by future period (the lactation curve) |
| `results/missing_by_row_type.png` | share of missing values per feature, calving-day rows vs later rows |
| `results/milk_vs_peak.png` | future change in milk by `milk_vs_peak` |
| `results/feature_test_scores.csv` | scores of `best_new_features` on all herds, same columns as `model_scores.csv` |
| `results/feature_test_scores_sample.csv` | scores of `best` and `best_new_features` on the 10% sample |
| `results/pred_*.parquet` | not in git: predictions for the 2024 eval rows of each run |
| `results/shap_importance.csv` | mean \|SHAP\| and rank of every input, per target and subset (all, calving_day, later) |
| `results/shap_importance.png` | the 15 most important inputs per target, new features in orange |
| `results/shap_summary_{target}.png` | SHAP summary plot per target: effect and value of each input, row by row |
| `results/models/` | not in git: the three trained models of `best` with the new features |
| `results/error_breakdown.csv` | MEDAE per target and median bias, per group of each breakdown |
| `results/error_breakdown.png` | FPCM MEDAE and bias by test days seen, period, parity and true milk level |
| `results/error_by_herd.csv` | FPCM MEDAE and bias per herd, with herd size and herd average milk |
| `results/final_test_scores.csv` | scores of the final model on the 2025 test set |
| `results/error_by_herd.png` | spread of the herds' FPCM MEDAE, and MEDAE against herd size |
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
  `data/test_features_v2.parquet`, because `test_long` keeps only each lactation's last snapshot.

## New features

| Feature | Meaning |
| --- | --- |
| `breed_group` | EHF, EPK, EK, or `other` for every other breed (also any breed not seen in training) |
| `td_milk_change`, `td_fat_change`, `td_protein_change` | change since the previous test day, missing on the calving day and the first test day |
| `milk_vs_peak` | current test-day milk / highest test-day milk so far. Below 1 means past the peak |
| `days_to_period_mid` | days from the snapshot to the middle of the future period |

Days in milk (`dim`) and the last test-day values (`td_milk_kg`, ...) are already in the table,
so they were not added again. Calving season is already an ordered category and stays as it is.

## Findings

Steps 1-3 use a 10% sample of herds (20 herds). Steps 4-7 use models trained on all 200 herds.

### Step 1: exploration

Data v2 sample: 20 herds, 13,890 lactations, 836,968 rows.

1. **Targets.** Milk ranges from 0.5 to 80.1 kg/day (median 31.3). Fat median 3.99%, protein
   median 3.47%. No 0 kg rows in this sample, but the full table has some (see `01_data_split/README.md`).
2. **The lactation curve matters.** Median milk peaks in period 2 (37.3 kg/day) and falls to
   26.8 kg/day in period 10. Fat and protein do the opposite: lowest in periods 2-3, highest at
   the end. So `period` is a key input, and the same cow needs different predictions per period.
3. **Missing values follow three rules, and each rule already has a flag:**
   - Calving-day rows: every test-day column is missing (`is_calving_day = 1`). On later rows they
     are almost never missing, except `days_since_last_mpr` (20%): it is missing exactly on each
     lactation's first test day, which has no earlier test day.
   - First lactation: the `prev_*` columns are missing for every parity-1 cow and for no older cow
     (`has_prev_lact`).
   - Breeding value: `spav` is missing for 42% of rows, exactly where `has_ebv = 0`.

   No new missing-value flags are needed.
4. **One breed dominates.** EHF is 83% of lactations, EPK 16%, and the other 8 breeds have 1 to 91
   lactations each. In period 1, EHF gives 35.4 kg/day and EPK 32.4; the small breeds range from
   14.5 to 42.2 kg/day. Every breed in the 2025 test set also appears in training.
5. **Calving season looks weak.** The four seasons have 2,860 to 3,813 lactations each and
   similar period-1 milk (34.4 to 35.5 kg/day). `calving_month` carries the same information.
6. **Lactation stage per row:** early 29%, mid 24%, peak 23%, calving day 17%, late 7%.

The small breeds' numbers come from very few lactations, so treat them as rough.

### Steps 2-3: encoding and new features

Data v2: train sample = 20 herds of the 2021-2024 calvings (836,968 rows), test = the 2025
calvings (284,743 rows).

1. **Breed groups match in train and test.** EHF 83% / 90%, EPK 16% / 9%, EK 0.7% / 0.6%,
   other 0.4% / 0.4% of lactations (train sample / test). Every other breed falls into `other`.
2. **The change features are missing more often in test.** On later rows, `td_milk_change` is
   missing for 20% of training rows but 40% of test rows, because test snapshots are earlier in
   the lactation (more first test days).
3. **First signal (Spearman correlation on later rows, with the future change in milk = target
   minus the current test day):**
   - `days_to_period_mid` -0.40: the further ahead the period, the more milk drops.
   - `td_milk_change` -0.31: a jump since the last test day is often partly undone later, so the
     last test day alone overstates the trend.
   - `milk_vs_peak` -0.17: cows at or near their peak drop the most (median -3.2 to -3.3 kg/day),
     cows far below their peak drop little (median -0.1 to +0.5 kg/day).
   - `td_fat_change` 0.11, `td_protein_change` 0.07: weak.

Correlation is only a first look. Steps 4-5 test the features in a model.

### Steps 4-5: do the new features help?

The team's best model, `best` from `03_models` (LightGBM, L1 loss, tuned settings and rounds),
trained again with the new features: fit on the 2021-2023 calvings of all 200 herds, scored on
the same 350,443 rows of 2024 `eval_snapshot` rows as `best` in
`03_models/results/model_scores.csv` (the row counts are checked in the notebook). Same settings and seed; only the feature list
differs. MEDAE:

| Target | `best` | with new features | Change | Later snapshots only |
| --- | --- | --- | --- | --- |
| FPCM (kg/day) | 2.913 | 2.883 | -1.0% | -2.2% |
| milk_kg (kg/day) | 3.023 | 2.986 | -1.2% | -2.0% |
| fat_pct (percentage points) | 0.288 | 0.283 | -1.7% | -3.5% |
| protein_pct (percentage points) | 0.110 | 0.109 | -1.4% | -2.8% |

1. **Better on every target**, for first-lactation and older cows alike (-0.8% to -2.0%).
2. **The gain is on later snapshots.** On the calving day nothing changes (+0.1% to +0.4%), as
   expected, because the change features and `milk_vs_peak` need test days.
3. **Same result in a smaller test.** On the 10% sample, with both models trained on the same
   herds, the change is in the same direction: FPCM -2.0%, milk -1.7%, fat -2.3%, protein -4.3%.
4. **The gain is smaller than the uncertainty of each score.** The 95% intervals overlap, for
   example FPCM: 2.795-2.977 with the new features, 2.828-3.002 without.
5. **Against the partner's benchmark** (FPCM MEDAE, calving day / later snapshots: 3.847 / 2.566),
   `best` with the new features gets 3.841 / 2.509, with the same FPCM formula. Ours are on 2024
   rows, not the 2025 test, so this is a rough comparison.

**Decision: keep all the new features.** They were tested together, not one at a time, because
each full run takes 30-45 minutes.

### Step 6: SHAP, what drives the best model

`best` with the new features, SHAP values from LightGBM (exact TreeSHAP) for 20,000 random 2024
eval rows. The saved models give the same predictions as the feature test (largest difference
4e-6 kg/day), and the SHAP values add up to each prediction. Importance = mean |SHAP|, in each
target's own unit.

Top 5 inputs per target, all rows:

| Rank | milk_kg | fat_pct | protein_pct |
| --- | --- | --- | --- |
| 1 | `td_milk_kg` (2.90 kg) | `td_fat_pct` | `prev_milk_305` |
| 2 | `period` (1.85) | `prev_milk_305` | `td_protein_pct` |
| 3 | `prev_milk_305` (1.71) | `prev_fat_305` | `prev_protein_305` |
| 4 | `herd_avg_milk_305` (1.27) | `period` | `days_to_period_mid` |
| 5 | `days_to_period_mid` (1.24) | `days_to_period_mid` | `period` |

1. **The last test day drives each target.** On later snapshots the latest value of the same
   target ranks first for all three (`td_milk_kg`, `td_fat_pct`, `td_protein_pct`).
2. **On the calving day the previous lactation takes over.** `prev_milk_305` ranks first for all
   three targets, followed by `prev_fat_305` / `prev_protein_305`, `period` and the herd average.
   This is the information the baselines already use, which fits why the model gains little
   there (section 1 of `03_models/README.md`).
3. **Where we are in the lactation matters a lot:** `period` and `days_to_period_mid` are in the
   top 5 and `dim` in the top 8 for every target (the lactation curve).
4. **The previous lactation's milk matters for fat and protein too.** `prev_milk_305` is second
   for fat and first for protein, ahead of the previous lactation's own fat and protein yields.
5. **The new features are used.** `days_to_period_mid` is 4th-5th for every target. Each change
   feature ranks high for its own target on later rows (`td_milk_change` 7th for milk,
   `td_fat_change` 8th for fat, `td_protein_change` 9th for protein) and low for the others.
   `milk_vs_peak` ranks 10th for milk on later rows. `breed_group` ranks 13th-27th.

SHAP shows what the model uses, not what causes milk yield. Inputs that carry the same
information (e.g. `dim`, `dim_start`, `days_to_period_mid`) share the credit between them.

### Step 7: where the model goes wrong

`best` with the new features on the 350,443 2024 eval rows. Error = prediction - truth; bias =
median error (below 0: predicted too low). FPCM MEDAE overall 2.883 kg/day, bias -0.20 kg/day.

| Test days seen | 0 (calving day) | 1 | 3 | 6 | 9 |
| --- | --- | --- | --- | --- | --- |
| FPCM MEDAE (kg/day) | 3.84 | 3.10 | 2.66 | 2.03 | 0.80 |

1. **Each test day makes the prediction better.** The error falls from 3.8 kg/day on the calving
   day to 0.8 kg/day after 9 test days, when most of the lactation is already known. Calving-day
   rows are 29% of the eval rows but 41% of the rows with a milk error above 10 kg/day.
2. **The model predicts too low, more so further ahead.** The FPCM bias goes from 0 in periods 1-3
   to -0.5 kg/day in periods 8 and 10. This is the yearly rise in milk that `03_models` found:
   the model only sees 2021-2023. (MEDAE by period zigzags because each period mixes snapshots
   with different numbers of test days.)
3. **Older cows are harder.** FPCM MEDAE 2.45 (first lactation), 2.94 (second), 3.23 (third),
   3.36 kg/day (fourth and later).
4. **Predictions are pulled to the middle.** The 20% of rows with the lowest true milk are
   predicted 3.4 kg/day too high, the highest 20% 3.4 kg/day too low. The L1 loss and the
   features cannot tell in advance which cows will have an unusually good or bad period.
5. **Herds differ a lot.** Herd FPCM MEDAE ranges from 0.9 to 6.2 kg/day (10% of herds below 1.9,
   10% above 3.5). Larger and higher-yielding herds have larger errors (Spearman 0.42 and 0.51),
   partly because errors grow with the milk level. 8 of the 10 hardest herds are predicted
   too low (bias -1.1 to -4.0 kg/day): their milk rose faster than the model expected.
6. **Breed groups:** EK and `other` have lower milk errors (1.9 and 2.4 kg/day vs 3.0 for EHF) but
   higher fat and protein errors; both have few rows (2,140 and 1,453).
7. **Large errors are common:** 31.5% of rows miss milk by more than 5 kg/day, 9.5% by more than
   10, 3.1% by more than 15.

**Ideas this points to:** a herd trend feature (how fast the herd's milk rose in earlier years)
or a year correction for the under-prediction; training on 2021-2024 for the final model, which
also brings it a year closer to the 2025 test.

### Step 8: final model on the 2025 test set

`best` with the new features, same settings, refit on all calvings 2021-2024 (12,127,156 rows) and
scored on the 2025 test set (284,743 rows, 200 herds). MEDAE, 95% herd CI in brackets:

| | FPCM | milk_kg | fat_pct | protein_pct |
| --- | --- | --- | --- | --- |
| 2025 test | **2.914** (2.812-3.005) | 3.002 | 0.295 | 0.114 |
| 2024 (steps 4-5) | 2.883 | 2.986 | 0.283 | 0.109 |

Against the partner's benchmark (FPCM, calving day / later snapshots: 3.847 / 2.566) the final
model gets 3.987 / 2.501: better after test days on every target, 4-6% worse on the calving day.

## Next

- Check the gain directly: both models are scored on the same rows, so comparing their errors
  row by row would give a sharper answer than the overlapping intervals. This needs `best`'s
  prediction file from `03_models` (not in the repo).
