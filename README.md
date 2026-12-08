# Prediction of milk production of dairy cows

Machine learning project with EPJ (Estonian milk recording). For each cow, predict the mean daily milk yield (kg/day), fat % and protein % of every future ~30-day period of her 305-day lactation, from the day she calves and again after each test day. Metric: median absolute error (MEDAE) of FPCM (fat-protein corrected milk, which combines the three targets), plus MEDAE per target.

> **Data v2 (since 20 Nov 2026).** The partner changed the split to calving year: train = calvings 2021-2024, test = calvings 2025 (with targets), same 200 herds. `01_data_split/` is rebuilt for v2: validation is now train on 2021-2023, score on 2024 (see `01_data_split/README.md`). Sections 2-5 are redone on v2.

Team: Muhammad Sudais Akbar, Shadu Mady, Ayesha Ateeq Burney, Nav Prabhat Rayal.

## Repo layout

| Folder | Owner | What |
| --- | --- | --- |
| `src/` | shared | `columns.py` (feature and target lists), `data.py` (loaders), `fpcm.py` (FPCM metric), `evaluation.py` (scoring, CIs, test-like snapshots) |
| `01_data_split/` | Sudais | builds the team table, year split and evaluation snapshots, data dictionary |
| `02_evaluation_baselines/` | Shadu | MEDAE/MAE, confidence intervals, baselines |
| `03_models/` | Ayesha | linear regression, Random Forest, LightGBM, XGBoost |
| `04_features_explain/` | Nav | EDA, feature engineering, SHAP, error analysis |
| `data/` | not in git | raw files from the provider + `processed/` tables |

## Setup

Python 3.11-3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Put the provider's files in `data/` (see `data/README.md`), then build the tables once:

```bash
python 01_data_split/build_dataset.py
python 01_data_split/check_dataset.py
```

Run every script from the repo root so `from src... import ...` works. In a notebook inside a task folder, add the repo root first:

```python
import sys; sys.path.insert(0, "..")
from src.data import load_train
```

## Shared rules

- One row = one cow snapshot x one future period (1-10). Targets: `milk_kg`, `fat_pct`, `protein_pct`.
- Never use cow or herd IDs as raw features. Split by calving year: fit on `split == "train"` (2021-2023), score on `split == "valid"` (2024) and `eval_snapshot` rows; the 2025 test set only for the final score.
- Use `src.columns.FEATURES`; do not pick feature columns by hand.
- Keep column names and file formats stable so the next person's code runs on your output unchanged.
- One folder per task, each with a short README of what you made and how to run it.
- Data files are never committed (GitHub rejects files over 100 MB).

## Approach

Details, commands and all numbers are in each step's README; this is the overview.

### 1. Data and split (`01_data_split/`)

**v2 (current):** `train_long` has 12,128,280 rows (calvings 2021-2024, 202,150 lactations, 200 herds); `test_long` has 284,743 rows (calvings 2025, 41,540 lactations, one snapshot each, with targets). Validation: train 2021-2023, valid 2024, scored on `eval_snapshot` rows, which copy the test's design (one snapshot per lactation after 0, 1, 3, 6 or 9 test days, 20% each). 47 checks pass, including the partner's leakage rules. Details: `01_data_split/README.md`.

**v1 (earlier version, no longer used):**

The provider's features (one row per cow snapshot: calving day or a test day) are joined to the targets (one row per lactation x future period). Only periods that have not ended at the snapshot are kept, so the table holds exactly what can be predicted at that moment: **7,677,097 rows** (snapshot x period, 1-10) from 199 training herds, with `milk_kg`, `fat_pct` and `protein_pct` on every row. The test table (102,319 rows, 50 herds) matches `sample_submission.csv` row for row.

**Herd folds.** The 199 training herds are split into **5 folds** (`folds.csv`): every herd in exactly one fold, folds balanced by number of lactations (39-40 herds, ~25,600 lactations, ~1.53 M rows each; seed 42).

- **Why by herd:** the test herds never appear in training. Cows of one herd share management, feeding and genetics, so a split by cow or by row would let a model learn a herd's level from its other cows and score better than it will on new herds. Splitting by herd measures what the test measures: prediction for unseen herds.
- **Why 5 folds:** about 40 herds per fold is enough for a stable held-out score, and training on 4/5 of the herds keeps each model close to one trained on all data. Every training row is predicted exactly once, by a model that never saw its herd (**out-of-fold** predictions), so all 7.7 M rows can be scored.
- **Why the same folds for everyone:** baselines and models are scored on identical out-of-fold rows, so their differences come from the method, not from the split.

### 2. Evaluation and baselines (`02_evaluation_baselines/`)

**Metric:** median absolute error (MEDAE) per target, plus MAE, overall and per subset (calving day vs later snapshots, first vs older lactations, period 1-10). 95% confidence intervals come from resampling **herds** (1000 bootstrap samples), because herds, not rows, are the independent units.

**Test-like rows.** Every method is fitted on calvings 2021-2023 and scored on the 2024 `eval_snapshot` rows (350,443 rows, one snapshot per lactation, picked like the test set). Scores on all rows look better than the test result.

**Baselines** (rules, no machine learning): the current test day's values, the herd average, the previous lactation, and combinations of them. The best one, **`combined_scaled`** (current test day when there is one, otherwise herd or previous-lactation values scaled per period), sets the bar:

| Target | `combined_scaled` MEDAE (95% CI) | Goal for models (-10%) |
| --- | --- | --- |
| FPCM (kg/day) | 3.947 (3.826-4.074) | < 3.552 |
| milk_kg (kg/day) | 4.338 (4.209-4.458) | < 3.904 |
| fat_pct | 0.379 (0.367-0.390) | < 0.341 |
| protein_pct | 0.162 (0.159-0.165) | < 0.146 |

Calving day is the hard case for milk (4.835 vs 4.071 kg/day with test days). Details: `02_evaluation_baselines/README.md`.

### 3. Models (`03_models/`)

Data v2: every model is fitted once on calvings 2021-2023 and scored on the 2024 calvings' `eval_snapshot` rows (350,443 rows) with the same `evaluate()` as the baselines. One estimator per target. Details, settings and how to retrain: `03_models/README.md`.

| Model | What | Why |
| --- | --- | --- |
| `linear` | least squares; numeric features median-imputed and standardised, categoricals one-hot | the simplest learned model: checks the pipeline end to end |
| `lgbm_l1`, `lgbm_huber` | LightGBM gradient boosting, 300 rounds | gradient-boosted trees are the strongest standard method for large tabular data: interactions (e.g. parity x period), missing values (calving-day rows) and categoricals handled natively |
| `xgb_l1` | XGBoost gradient boosting, 500 rounds | the same family in a second library |
| `best` | `lgbm_l1` tuned on 2024: learning rate 0.05, 127 leaves, min 200 rows per leaf, rounds by early stopping (milk 1735, fat 1073, protein 2067) | the hand-over model for step 4 |
| `best_xgb` | `xgb_l1` tuned the same way: learning rate 0.05, depth 8, rounds by early stopping (milk 1344, fat 1075, protein 1930) | checks that tuned LightGBM is not beaten by tuned XGBoost |

**Why L1 and Huber.** The metric is a *median* absolute error. **L1** fits the conditional median, so it aims directly at MEDAE (on v1 it beat L2 in both libraries, so L2 was dropped). **Huber** is squared for small errors and absolute for large ones; its threshold is set per target to about the baseline's error (milk 4.5, fat 0.4, protein 0.17).

### 4. Results

MEDAE on the 2024 `eval_snapshot` rows (95% CI by resampling herds); full table: `03_models/results/model_scores.csv`.

| Model | FPCM | milk_kg | fat_pct | protein_pct | FPCM vs `combined_scaled` |
| --- | --- | --- | --- | --- | --- |
| **best** | **2.913** (2.828-3.002) | **3.023** | **0.288** | **0.110** | -26.2% |
| best_xgb | 2.896* (2.813-2.982) | 3.017 | 0.289 | 0.110 | -26.8% |
| xgb_l1 | 2.906* (2.820-2.998) | 3.030 | 0.289 | 0.111 | -26.5% |
| lgbm_l1 | 2.927* | 3.053 | 0.290 | 0.112 | -26.0% |
| lgbm_huber | 2.947* | 3.074 | 0.293 | 0.114 | -25.5% |
| linear | 3.796* | 4.147 | 0.351 | 0.145 | -4.0% |
| `combined_scaled` | 3.947 | 4.338 | 0.379 | 0.162 | |

\* FPCM with the old formula (before 6 Dec 2026), compared with the old baseline 3.956. Only `best` was rescored with the partner's formula; milk, fat and protein do not depend on it.

- Every tree model beats the -10% goal on all four scores (FPCM < 3.552). The top models' CIs overlap; tuning gained about 1%, and `best`'s 2024 score is slightly optimistic because it was tuned on the same rows.
- **Tuned LightGBM vs tuned XGBoost:** the two best untuned models were both tuned. They tie on FPCM (2.895 vs 2.896 on the old formula; paired herd-bootstrap CI of the difference -0.010 to +0.014), and no target differs in practice (fat: LightGBM better by 0.001). LightGBM is kept because it is lowest on FPCM and trains twice as fast (`03_models/README.md`, section 3).
- Calving day stays the hard case: FPCM 3.83 for `best` (baseline 4.51) vs 2.56 on later snapshots (baseline 3.66). A separate calving-day model did not help (it tied `best` on the old formula).
- Milk rises every year; `best` predicts 2024 milk slightly too low (median -0.25 kg/day, up to -0.5 kg/day in period 10).

### 5. Features (`04_features_explain/`)

**Exploration.** Missing values follow three rules that the provider's flags already mark: no test-day values on the calving day (`is_calving_day`), no previous lactation for first-lactation cows (`has_prev_lact`), no breeding value for 42% of rows (`has_ebv`). Missing values are therefore kept as they are, and no new flags were needed. EHF is the main breed (83% of lactations, EPK 16%).

**New features** (`src/features.py`, tested in `tests/test_features.py`):

| Feature | What | Why |
| --- | --- | --- |
| `breed_group` | EHF, EPK, EK or `other`, replaces `breed` | the small breeds have too few lactations to learn from; any breed not seen in training also goes to `other` |
| `td_milk_change`, `td_fat_change`, `td_protein_change` | change since the previous test day | a jump since the last test day is often partly undone later |
| `milk_vs_peak` | current test-day milk / highest test-day milk so far | cows at or near their peak drop the most in the coming months |
| `days_to_period_mid` | days from the snapshot to the middle of the future period | the further ahead the period, the more milk drops |

To use them in a model, call `add_features()` and train on `src.features.MODEL_FEATURES` instead of `FEATURES`. `FEATURES` itself is unchanged (details in `04_features_explain/README.md`).

**Result.** `best` from section 4, retrained with the same settings and the new features (fit on 2021-2023), and scored on the same 2024 `eval_snapshot` rows. MEDAE, 95% herd CI in brackets:

| Model | FPCM | milk_kg | fat_pct | protein_pct |
| --- | --- | --- | --- | --- |
| `best` | 2.913 (2.828-3.002) | 3.023 | 0.288 | 0.110 |
| `best` + new features | **2.883** (2.795-2.977) | **2.986** | **0.283** | **0.109** |

- The new features improve every target by 1.0 to 1.7%.
- The gain comes from later snapshots (FPCM -2.2%, fat -3.5%). The calving day does not change, because the new features need test days.
- The gain is small and the 95% CIs overlap, but it points the same way for every target and subset, and in a smaller test on 10% of the herds.

**What drives the model (SHAP, `04_shap.ipynb`).** On later snapshots the last test-day value of each target is the most important input; on the calving day the previous lactation's 305-day milk is. The lactation stage (`period`, `days_to_period_mid`, `dim`) is in the top 8 for every target. Each new change feature ranks 7th-9th for its own target on later snapshots (details in `04_features_explain/README.md`).

**Where it goes wrong (`05_errors.ipynb`).** FPCM MEDAE falls from 3.84 kg/day on the calving day to 0.80 after 9 test days. The model predicts too low, more so further ahead (FPCM bias down to -0.5 kg/day in the last periods), which matches the yearly rise in milk. Older cows are harder (2.45 kg/day in first lactation, 3.36 from the fourth). Herds range from 0.9 to 6.2 kg/day, and the hardest herds are mostly predicted too low.

### 6. Final model and 2025 test (`04_features_explain/06_final.ipynb`)

The final model is `best` + new features from section 5, with the same settings, refit on all calvings 2021-2024 (12,127,156 rows) and scored once on the 2025 test set (284,743 rows, 41,540 lactations, 200 herds). MEDAE, 95% herd CI in brackets; full table: `04_features_explain/results/final_test_scores.csv`.

| | FPCM | milk_kg | fat_pct | protein_pct |
| --- | --- | --- | --- | --- |
| 2025 test | **2.914** (2.812-3.005) | 3.002 | 0.295 | 0.114 |
| 2024 practice run (section 5) | 2.883 | 2.986 | 0.283 | 0.109 |

Compared with the partner's benchmark (MEDAE):

| Target | Calving day: ours / partner | Later snapshots: ours / partner |
| --- | --- | --- |
| FPCM | 3.987 / 3.847 (+3.6%) | **2.501** / 2.566 (-2.5%) |
| milk_kg | 4.302 / 4.073 (+5.6%) | **2.528** / 2.538 (-0.4%) |
| fat_pct | 0.379 / 0.365 (+3.7%) | **0.262** / 0.263 (-0.4%) |
| protein_pct | 0.155 / 0.146 (+5.8%) | **0.098** / 0.099 (-0.6%) |

- The 2025 score is close to the 2024 one, so the model holds up on a new year.
- After test days the model beats the partner on every target. On the calving day it is 4-6% worse.

