# 01 Data and split (Sudais)

Builds the team table and the herd folds from the provider's raw files. Everyone else starts from these outputs.

## How to run

From the repo root, with the raw files in `data/` (see `data/README.md`):

```bash
python 01_data_split/build_dataset.py   # about 30 s; writes the tables, folds, dictionary
python 01_data_split/check_dataset.py   # about 30 s; 39 checks, exit code 1 if any FAIL
```

The build is deterministic: same input files give the same tables and the same `folds.csv` (seed 42), with pandas 2.2 or 3.0.
It needs about 5 GB of free RAM.

## What it makes

| File | In git? | What it is |
| --- | --- | --- |
| `data/processed/train_long.parquet` | no (165 MB) | 7,677,097 rows x 56 columns: one row per snapshot x future period |
| `data/processed/test_long.parquet` | no (3 MB) | 102,319 rows x 49 columns: exactly the rows of `sample_submission.csv` |
| `01_data_split/folds.csv` | yes | `herd_id, fold`: 199 herds, 5 folds, every herd in exactly one fold |
| `01_data_split/data_dictionary.md` | yes | every column: provider name, role, dtype, missing share, meaning |
| `01_data_split/reports/data_checks.md` | yes | results of all checks + facts for the team |
| `01_data_split/reports/build_report.md` | yes | row counts and fold sizes |
| `src/columns.py` | yes | official `FEATURES`, `TARGETS`, `IDS`, `REFERENCE` lists |
| `src/data.py` | yes | `load_train()`, `load_test()`, `load_folds()` |

## How to use it (Shadu, Ayesha, Nav)

```python
from src.data import load_train, load_test
from src.columns import FEATURES, TARGETS, CATEGORICAL

train = load_train()                    # full table + 'fold' column (0-4)
train = load_train(herd_fraction=0.1)   # 20 random herds, for quick tests
test = load_test()

X, y = train[FEATURES], train[TARGETS]
val = train["fold"] == 0                # validate on fold 0, train on the rest
```

Rules:
- Use `FEATURES` for models; never add IDs, dates or `REFERENCE` columns.
- Missing values are NaN on purpose. LightGBM and XGBoost handle them; do not fill with 0.
- `CATEGORICAL` columns are pandas `category` with identical categories in train and test.

## What was done to the provider data

- Joined `train_features` (one row per snapshot) to `train_targets` (one row per lactation x period) on `lact_id` and kept periods with `dim_end > dim`.
- Renamed 5 columns, everything else keeps the provider's name: `is_day0` -> `is_calving_day`, `interval` -> `period`, `target_milk_kg_day` -> `milk_kg`, `target_fat_pct` -> `fat_pct`, `target_protein_pct` -> `protein_pct`. For the submission, rename back with `src.columns.SUBMISSION_NAMES`.
- Dropped 4 future columns from the targets file: `cum_milk_kg`, `cum_fat_kg`, `cum_protein_kg`, `interval_end_date`.
- Kept 4 future columns for evaluation only (`REFERENCE`): `days_extrapolated`, `fat_pct_known`, `protein_pct_known`, `lactation_status`.
- `has_prev_lact` and `has_ebv` (has a breeding value) already exist in the provider data, so no new flags were added.
- dtypes: decimals `float32` (targets stay `float64`), small integers `int8`/`int16`, integer columns with missing values `float32`, text `category`.
- Test: each test lactation has 1-10 rows up to its snapshot; the snapshot is the row with the highest `dim`.

## Verified (see `reports/data_checks.md`)

- Row, lactation and herd counts match the provider README.
- No herd in both train and test; no herd in two folds.
- The table has exactly the same (snapshot, period) rows and target values as the provider's `train.csv.gz` (max difference 7e-15).
- `test_long` matches `sample_submission.csv` row for row, and its periods are exactly the not-ended periods at each snapshot.
- Calving-day rows have no test-day values; `has_prev_lact = 0` always means no previous lactation; `n_inseminations` is 0 on every calving day (no future leakage).

## Things the next people need to know

1. **Size.** 7,677,097 rows, not ~2.5 million: the README's 7,677,097 counts rows, and each row has all three targets. Our project plan says "roughly 2.5 million per target"; that is wrong. The full table needs 1.7 GB in RAM and ~4.3 GB while loading. Use `columns=` or `herd_fraction=` on 8 GB laptops.
2. **Test snapshots are earlier than train snapshots.** Calving-day share: train 10%, test 20%. Median days in milk: train 127, test 82. Scores on all training snapshots will look better than the test result. Shadu: evaluate on one snapshot per lactation matched to the test distribution (quantiles in the report).
3. **Missing targets.** 476 `fat_pct` and 362 `protein_pct` targets are NaN (milk has none). Skip them when scoring.
4. **Zero milk is real.** `milk_kg` ranges 0-92.9 kg/day (median 35.1); `fat_pct` 1.5-9.0; `protein_pct` 1.07-6.94.
5. **The provider's `columns.csv` is wrong about missing values** for 7 columns. Example: `herd_avg_milk_305` is missing in 0.2% of our rows, not 11.3%. Use `data_dictionary.md`. Train and test have similar missing shares.
6. **`has_prev_lact` is exactly `parity >= 2`** in this data: no first-lactation cow has a previous lactation and every older cow has one.
7. **Breeds:** test has more `EPK` (13% vs 9% of lactations) and 2 breeds never seen in training (`AU`, `HST`; 3 lactations).
8. **Folds are balanced:** 39-40 herds, ~25,600 lactations and ~1.53 M rows per fold; first-lactation share 0.33-0.37.
