# Prediction of milk production of dairy cows

Machine learning project with EPJ (Estonian milk recording). For each cow, predict the mean daily milk yield (kg/day), fat % and protein % of every future ~30-day period of her 305-day lactation, from the day she calves and again after each test day. Metric: median absolute error (MEDAE) of FPCM (fat-protein corrected milk, which combines the three targets), plus MEDAE per target.

> **Data v2 (since 20 Nov 2026).** The partner changed the split to calving year: train = calvings 2021-2024, test = calvings 2025 (with targets), same 200 herds. `01_data_split/` is rebuilt for v2: validation is now train on 2021-2023, score on 2024 (see `01_data_split/README.md`). The results in sections 2-5 below are still the **v1** results (herd folds) and are being redone on v2.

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

**v1 (used for the results below):**

The provider's features (one row per cow snapshot: calving day or a test day) are joined to the targets (one row per lactation x future period). Only periods that have not ended at the snapshot are kept, so the table holds exactly what can be predicted at that moment: **7,677,097 rows** (snapshot x period, 1-10) from 199 training herds, with `milk_kg`, `fat_pct` and `protein_pct` on every row. The test table (102,319 rows, 50 herds) matches `sample_submission.csv` row for row.

**Herd folds.** The 199 training herds are split into **5 folds** (`folds.csv`): every herd in exactly one fold, folds balanced by number of lactations (39-40 herds, ~25,600 lactations, ~1.53 M rows each; seed 42).

- **Why by herd:** the test herds never appear in training. Cows of one herd share management, feeding and genetics, so a split by cow or by row would let a model learn a herd's level from its other cows and score better than it will on new herds. Splitting by herd measures what the test measures: prediction for unseen herds.
- **Why 5 folds:** about 40 herds per fold is enough for a stable held-out score, and training on 4/5 of the herds keeps each model close to one trained on all data. Every training row is predicted exactly once, by a model that never saw its herd (**out-of-fold** predictions), so all 7.7 M rows can be scored.
- **Why the same folds for everyone:** baselines and models are scored on identical out-of-fold rows, so their differences come from the method, not from the split.

### 2. Evaluation and baselines (`02_evaluation_baselines/`)

**Metric:** median absolute error (MEDAE) per target, plus MAE, overall and per subset (calving day vs later snapshots, first vs older lactations, period 1-10). 95% confidence intervals come from resampling **herds** (1000 bootstrap samples), because herds, not rows, are the independent units.

**Test-like set.** Test snapshots are earlier in the lactation than training ones (20% calving days vs 10%; median 82 vs 127 days in milk), and scores on all training rows look too good. The main score therefore uses one snapshot per training lactation, matched to the test set's days in milk (885,604 rows), picked once on the full table so every method is scored on the same rows.

**Baselines** (rules, no machine learning): the current test day's values, the herd average, the previous lactation, and combinations of them. The best one, **`combined_scaled`** (current test day when there is one, otherwise herd or previous-lactation values scaled per period), sets the bar:

| Target | `combined_scaled` MEDAE (test-like) | Goal for models (-10%) |
| --- | --- | --- |
| milk_kg (kg/day) | 4.461 | < 4.015 |
| fat_pct | 0.390 | < 0.351 |
| protein_pct | 0.170 | < 0.153 |

### 3. Models (`03_models/`)

Eight models, one estimator per target, trained on the 5 herd folds with fixed settings (no hyperparameter search) and scored out-of-fold with the same `evaluate()` and test-like rows as the baselines:

| Model | What | Why |
| --- | --- | --- |
| `linear` | least squares; numeric features median-imputed and standardised, categoricals one-hot (all fitted on the training folds) | the simplest learned model: checks the pipeline end to end and shows how much a straight-line combination of the features already gains over the rules |
| `random_forest` | bagged trees (80 trees, depth 12; XGBoost's random forest mode on GPU) | a robust non-linear ensemble that needs little tuning; the bagging reference for the boosted models |
| `lgbm_l2`, `lgbm_l1`, `lgbm_huber` | LightGBM gradient boosting, 300 rounds | gradient-boosted trees are the strongest standard method for large tabular data: they model interactions (e.g. parity x period), handle missing values natively (calving-day rows have no test-day values) and categorical columns directly, and scale to 7.7 M rows |
| `xgb_l2`, `xgb_l1`, `xgb_huber` | XGBoost gradient boosting, 500 rounds, on GPU | the same family in a second library, to check that the result does not depend on one implementation |

**Why three losses.** The metric is a *median* absolute error. **L1** (absolute error) fits the conditional median, so it is aimed directly at MEDAE; **L2** (squared error) fits the mean and is the standard choice; **Huber** is squared for small errors and absolute for large ones, so outliers (real zero-milk days, unusual cows) pull it less than L2. Huber's threshold is set per target to about the baseline's error (milk 4.5, fat 0.4, protein 0.17), because one threshold on milk's scale would make it behave like L2 for fat and protein.

### 4. Results

Test-like MEDAE, out-of-fold on all 199 herds (95% CI by resampling herds); full table: `03_models/results/model_scores.csv`.

| Model | milk_kg | fat_pct | protein_pct | vs `combined_scaled` (milk / fat / protein) |
| --- | --- | --- | --- | --- |
| **xgb_l1** | **3.101** (3.023-3.184) | **0.297** (0.287-0.308) | **0.116** (0.114-0.119) | -30.5% / -23.7% / -31.8% |
| lgbm_l1 | 3.119 | 0.298 | 0.117 | -30.1% / -23.7% / -31.5% |
| lgbm_huber | 3.134 | 0.302 | 0.119 | -29.8% / -22.7% / -30.4% |
| xgb_l2 | 3.154 | 0.303 | 0.118 | -29.3% / -22.3% / -30.5% |
| xgb_huber | 3.169 | 0.298 | 0.117 | -29.0% / -23.5% / -31.6% |
| lgbm_l2 | 3.178 | 0.306 | 0.120 | -28.8% / -21.5% / -29.9% |
| random_forest | 3.239 | 0.321 | 0.132 | -27.4% / -17.6% / -22.8% |
| linear | 4.151 | 0.357 | 0.149 | -6.9% / -8.3% / -12.5% |

- Every boosted model and the random forest beat the -10% goal on all three targets by a wide margin; the linear model only reaches it for protein.
- L1 beats L2 in both libraries, as expected for a median-based metric. The top models' CIs overlap, so `xgb_l1`, `lgbm_l1` and the Huber models are statistically close; the clear gaps are boosting vs random forest vs linear.
- Calving day stays the hard case: milk MEDAE 4.30 for `xgb_l1` (baseline 4.97) vs 2.64 on later snapshots (baseline 4.17).

### 5. Features (`04_features_explain/`)

**Exploration.** Missing values follow three rules that the provider's flags already mark: no test-day values on the calving day (`is_calving_day`), no previous lactation for first-lactation cows (`has_prev_lact`), no breeding value for 72% of rows (`has_ebv`). Missing values are therefore kept as they are, and no new flags were needed. EHF is the main breed (83% of lactations, EPK 13%).

**New features** (`src/features.py`, tested in `tests/test_features.py`):

| Feature | What | Why |
| --- | --- | --- |
| `breed_group` | EHF, EPK, EK or `other`, replaces `breed` | the small breeds have too few lactations to learn from, and the test set has breeds never seen in training |
| `td_milk_change`, `td_fat_change`, `td_protein_change` | change since the previous test day | a jump since the last test day is often partly undone later |
| `milk_vs_peak` | current test-day milk / highest test-day milk so far | cows at or near their peak drop the most in the coming months |
| `days_to_period_mid` | days from the snapshot to the middle of the future period | the further ahead the period, the more milk drops |

To use them in a model, call `add_features()` and train on `src.features.MODEL_FEATURES` instead of `FEATURES`. `FEATURES` itself is unchanged (details in `04_features_explain/README.md`).

**Result.** The two best models from section 3, `lgbm_l1` and `xgb_l1`, retrained with the same settings and the new features on the same folds, and scored on the same test-like rows:

| Model | milk_kg | fat_pct | protein_pct |
| --- | --- | --- | --- |
| `lgbm_l1` | 3.119 | 0.298 | 0.117 |
| `lgbm_l1` + new features | 3.089 (3.013-3.167) | 0.293 (0.283-0.303) | 0.115 (0.113-0.118) |
| `xgb_l1` | 3.101 | 0.297 | 0.116 |
| `xgb_l1` + new features | **3.060** (2.978-3.135) | **0.291** (0.281-0.300) | **0.115** (0.113-0.117) |

- With the new features, `xgb_l1` is the best model for milk and fat, and ties `lgbm_l1` on protein. Both models improve by about 1 to 2% on every target.
- The gain comes from later snapshots (milk -1.7% for `lgbm_l1`, -2.5% for `xgb_l1`). The calving day does not change, because the new features need test days.
- The gain is small and the 95% CIs overlap, but it points the same way for both models and all three targets.
