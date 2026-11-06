# 02 Evaluation and baselines (Shadu)

The team's scoring function and the simple baselines every model must beat.

## How to run

From the repo root, after `01_data_split/build_dataset.py`:

```bash
python tests/test_evaluation.py                          # 6 checks of the scoring function
python tests/test_baselines.py                           # 7 checks of the baselines
python 02_evaluation_baselines/run_baselines.py          # scores all baselines, ~10 min, ~4 GB RAM
python 02_evaluation_baselines/run_baselines.py --herd-fraction 0.1 --no-ci   # quick try, seconds, saves nothing
```

## What it makes

| File | What it is |
| --- | --- |
| `src/evaluation.py` | `evaluate()`, `herd_bootstrap_ci()`, `test_like_snapshots()` |
| `02_evaluation_baselines/baselines.py` | the baselines, `fit()` and `predict()` |
| `02_evaluation_baselines/run_baselines.py` | scores every baseline on the 5 herd folds |
| `02_evaluation_baselines/results/baseline_scores.csv` | all scores: `baseline, eval_set, target, subset, n, coverage, medae, mae, ci_low, ci_high` |
| `02_evaluation_baselines/results/reference_numbers.md` | best baseline per target and the milk reference numbers for the project plan |

## How to score a model (Ayesha, Nav)

```python
import pandas as pd
from src.columns import FEATURES, TARGETS
from src.evaluation import evaluate, test_like_snapshots
from src.data import load_test

# pred: DataFrame with the TARGETS columns and the same index as `val`
pred = pd.DataFrame(model.predict(val[FEATURES]), columns=TARGETS, index=val.index)
scores = evaluate(val[TARGETS], pred, val)                # MEDAE + MAE per target and subset
scores = evaluate(val[TARGETS], pred, val, ci=True)       # + 95% CI by resampling herds

# Score on test-like snapshots too: test snapshots are earlier in the lactation than training ones.
# Pick them once on the full training table, as run_baselines.py does, so the rows are the same
# as in baseline_scores.csv. (Picking them per fold or on a herd sample gives other rows.)
test = load_test(columns=["lact_id", "dim"])
tl_index = test_like_snapshots(train, test).index           # train = load_train(), all herds
tl = val[val.index.isin(tl_index)]
scores_tl = evaluate(tl[TARGETS], pred.loc[tl.index], tl, ci=True)
```

To compare with the baselines, collect the out-of-fold predictions of all 5 folds and score them together on the `tl_index` rows, the same way `run_baselines.py` does.

- `val` (the `meta` argument) needs `herd_id`, `is_calving_day`, `parity`, `period`.
- Subsets: `all`, `calving_day`, `later`, `first_lact` (parity 1), `older`, `period_1` ... `period_10`.
- Missing targets are skipped. A missing prediction raises an error: the submission counts missing rows as unpredicted, so a model must predict every row.
- Report the `test_like` numbers as the main result; they are the ones comparable with the test score. Save model results with the same columns as `baseline_scores.csv` so they can be compared directly.

## Baselines

| Name | Prediction |
| --- | --- |
| `last_test_day` (A) | the current test day's milk, fat % and protein %, for every future period (none on calving day) |
| `herd_average` | `herd_avg_milk_305 / 305`, `herd_avg_fat_pct`, `herd_avg_protein_pct` |
| `previous_lactation` | `prev_milk_305 / 305`; fat and protein milk-weighted: `prev_fat_305 / prev_milk_305 x 100` (none for first lactation) |
| `calving` (B) | first lactation: herd average; older cows: previous lactation, else herd average |
| `combined` | A where there is a test-day value, else B |
| `combined_scaled` | like `combined`, but B is multiplied by the median ratio target / B per (first lactation yes/no, period), learned on the training folds |

The combined baselines fall back to the training median when nothing else is known, so they predict every row. Everything learned (scale factors, fallback) is fitted on the other 4 folds only.

## Results

Test-matched set, out-of-fold, 95% CI by resampling herds (full table: `results/baseline_scores.csv`, summary: `results/reference_numbers.md`). `combined_scaled` is the best of the baselines that predict every row, for all three targets:

| Target | MEDAE `combined_scaled` | Target for models (-10%) |
| --- | --- | --- |
| milk_kg (kg/day) | 4.461 (4.353-4.565) | < 4.015 |
| fat_pct (percentage points) | 0.390 (0.380-0.400) | < 0.351 |
| protein_pct (percentage points) | 0.170 (0.168-0.174) | < 0.153 |

Milk reference numbers for the project plan: calving day 4.966 kg/day (4.803-5.130), with test days 4.170 kg/day (4.052-4.292).

For fat, `previous_lactation` scored better (0.385) but only covers older cows (67% of rows). On later snapshots it also beats the current test day (0.382 vs 0.397): a single test day's fat % is noisy, so the previous lactation is a useful signal for fat.

## Things the next people need to know

1. **Beat `combined_scaled`**, by at least 10% MEDAE on the `test_like` set.
2. **Scores on all training rows look too good**: milk 4.09 on all rows vs 4.46 on test-like rows for the same baseline.
3. **Calving day is the hard case**: no test-day information, and the calving-day share is twice as large in the test set (20% vs 10%).
4. **After a lactation's last test day, the provider's target curve is flat at that test day's value** (provider README). So when the snapshot is the lactation's last test day, `last_test_day` has zero error on the periods after it. This comes from how the targets were built, not from real skill. The reference column `days_extrapolated` shows how many days of each period were filled in this way.
5. A few `prev_milk_305` values are 0; the baselines treat them as missing.
