# 01 Data and split

Builds the team tables from the provider's **v2** files. Everyone else starts from these outputs.

## What changed in v2 (partner's email, 10 Nov 2026)

| | v1 (until 20 Nov) | v2 (now) |
| --- | --- | --- |
| Train / test | 199 herds / 50 other herds | calvings **2021-2024** / calvings **2025**, same 200 herds |
| Test targets | hidden | included: we score the test set ourselves |
| Our validation | 5 herd folds (`folds.csv`, deleted) | train on **2021-2023**, validate on **2024** (`split` column) |
| Main metric | MEDAE per target | **MEDAE of FPCM** (`src/fpcm.py`), plus MEDAE per target |

Why validate on 2024: the test is the next year's calvings, so the model must predict the future; training on earlier years and validating on 2024 copies that. It also follows the partner's leakage rules by construction (checked in `check_dataset.py`): no lactation is in two sets, and lactation n+1, whose `prev_*` columns hold lactation n's results, always calves after n, so it is never in train while n is in valid or test.

## How to run

From the repo root, with the v2 files in `data/` (see `data/README.md`):

```bash
python 01_data_split/build_dataset.py   # about 1 min; writes the tables and the dictionary
python 01_data_split/check_dataset.py   # about 30 s; 47 checks, exit code 1 if any FAIL
python -m src.fpcm                      # self-check of the FPCM formula
```

The build is deterministic (seed 42). It needs about 8 GB of free RAM.

## What it makes

| File | In git? | What it is |
| --- | --- | --- |
| `data/processed/train_long.parquet` | no (264 MB) | 12,128,280 rows x 58 columns: one row per snapshot x future period, calvings 2021-2024 |
| `data/processed/test_long.parquet` | no (16 MB) | 284,743 rows x 54 columns: calvings 2025, one snapshot per lactation, **with targets** |
| `01_data_split/data_dictionary.md` | yes | every column: provider name, role, dtype, missing share, meaning |
| `01_data_split/reports/data_checks.md` | yes | results of all checks + facts for the team |
| `01_data_split/reports/build_report.md` | yes | row counts per calving year |
| `src/columns.py` | yes | `FEATURES`, `TARGETS`, `IDS`, `SPLIT_INFO`, `REFERENCE` lists |
| `src/data.py` | yes | `load_train()`, `load_test()` |
| `src/fpcm.py` | yes | `fpcm()`, `fpcm_medae()` |

## How to use it

```python
from src.data import load_train, load_test
from src.columns import FEATURES, TARGETS
from src.fpcm import fpcm_medae

train = load_train()                          # 2021-2024, column split = "train" (2021-23) / "valid" (2024)
tr, va = train[train.split == "train"], train[train.split == "valid"]
model.fit(tr[FEATURES], tr[TARGETS])          # (one model per target, as before)

va_eval = va[va.eval_snapshot]                # score on these rows: one snapshot per lactation, like the test
pred = ...                                    # DataFrame with TARGETS columns, index = va_eval.index
print(fpcm_medae(va_eval[TARGETS], pred))     # the partner's metric

final = load_train(valid_year=None)           # all of 2021-2024 as "train" for the final model
test = load_test()                            # predict and score: fpcm_medae(test[TARGETS], test_pred)

small = load_train(herd_fraction=0.1)         # 20 random herds, for quick tries
```

Rules:
- Use `FEATURES` for models; never add IDs, dates, `SPLIT_INFO` or `REFERENCE` columns.
- Score on `eval_snapshot` rows. Scores on all rows look better than the test result.
- Missing values are NaN on purpose. LightGBM and XGBoost handle them; do not fill with 0.
- `CATEGORICAL` columns are pandas `category` with identical categories in train and test.
- The test set is for the final score only. Choose models and settings on 2024, then test once.

## Evaluation snapshots (`eval_snapshot`)

The provider's test set has one snapshot per lactation, taken after **0, 1, 3, 6 or 9 observed test days, 20% of lactations each**. `eval_snapshot` copies this in every training year: each lactation gets one of the five strata (equal shares, seed 42) and its snapshot with that many test days is marked. Result: 20% calving days and median 82 days in milk in the eval rows, vs 20% and 80 in the test.

## What was done to the provider data

- Train: joined `train_features_v2` (one row per snapshot) to `train_targets_v2` (one row per lactation x period) on `lact_id`; kept periods with `dim_end > dim`. Identical to the provider's `train_v2.csv.gz` (checked, max difference 0).
- Test: one row per row of `test_targets_v2`, with the features of the snapshot (`snapshot_dim`), which is the last row of each truncated test lactation. `observed_test_days` and `days` are dropped (same as `n_td_observed` and the period's `days`).
- Added `calving_year` and `eval_snapshot` (`SPLIT_INFO`, never features).
- Renamed 5 columns: `is_day0` -> `is_calving_day`, `interval` -> `period`, `target_milk_kg_day` -> `milk_kg`, `target_fat_pct` -> `fat_pct`, `target_protein_pct` -> `protein_pct`.
- Dropped 4 future columns: `cum_milk_kg`, `cum_fat_kg`, `cum_protein_kg`, `interval_end_date`. Kept 4 for evaluation only (`REFERENCE`, train only): `days_extrapolated`, `fat_pct_known`, `protein_pct_known`, `lactation_status`.
- dtypes: decimals `float32` (targets `float64`), small integers `int8`/`int16`, integers with missing values `float32`, text `category`.

## Things the next people need to know

1. **Your code that uses `fold` or `folds.csv` breaks on purpose.** Replace the 5-fold loop with one fit on `split == "train"` and scoring on `split == "valid"` & `eval_snapshot`. The files that still use folds (the unit tests in `tests/` pass unchanged):

   | File | Owner | Change |
   | --- | --- | --- |
   | `src/evaluation.py` | Shadu | `test_like_snapshots()` is no longer needed: score on `eval_snapshot` rows instead. Add FPCM MEDAE (`src.fpcm.fpcm_medae`) to `evaluate()` |
   | `02_evaluation_baselines/baselines.py`, `run_baselines.py` | Shadu | `fit()` on `split == "train"`, `predict()` on `split == "valid"`, no fold loop |
   | `03_models/train_models.ipynb` | Ayesha | `out_of_fold()` / `*_fold()` become one fit on train and one prediction on valid |
   | `04_features_explain/03_feature_test.ipynb` | Nav | `xgb_out_of_fold()` the same way |

   ```python
   from src.data import load_train
   from src.columns import FEATURES, TARGETS
   df = load_train(columns=FEATURES + TARGETS + ["dim"])
   tr = df[df.split == "train"]                      # fit here (2021-2023)
   va = df[(df.split == "valid") & df.eval_snapshot] # score here (2024, test-like)
   ```
2. **Herds are shared now.** All 200 herds are in train and test, and 27,478 test cows also have an earlier lactation in train. Herd-level features from earlier years are now allowed and probably useful (e.g. the herd's mean milk in the previous year). The raw `herd_id` number is still not a feature.
3. **Milk rises every year:** mean target 32.4 (2021), 33.2, 35.1, 36.2 (2024), 36.6 kg/day (2025 test). A model trained on old years tends to predict too low; the 2024 validation shows this, a random split would hide it.
4. **Size.** 12.1 M rows (v1: 7.7 M). The full table needs about 3 GB of RAM; use `columns=` or `herd_fraction=` on 8 GB laptops.
5. **Missing targets.** 1,095 `fat_pct` and 849 `protein_pct` in train, 18 each in test. Skip them when scoring (`fpcm_medae` does).
6. **FPCM coefficients** in `src/fpcm.py` follow the partner's slides (CRV, slide 10; Gislon et al. 2020): milk x (0.2534 + 0.1226 x fat% + 0.0776 x protein%). Until 6 Dec 2026 the code used the CVB formula (0.337 + 0.116 x fat% + 0.06 x protein%).
7. The provider's `columns.csv` missing shares are off for some columns (e.g. `spav`). Use `data_dictionary.md`.
