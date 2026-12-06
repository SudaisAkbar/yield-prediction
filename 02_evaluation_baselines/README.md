# 02 Evaluation and baselines

The team's scoring function and the simple baselines every model must beat (data v2: fit on calvings 2021-2023, score on 2024).

## How to run

From the repo root, after `01_data_split/build_dataset.py`:

```bash
python -m pytest tests                                   # all unit tests (evaluation, baselines, features)
python 02_evaluation_baselines/run_baselines.py          # scores all baselines, ~9 min, ~3 GB RAM
python 02_evaluation_baselines/run_baselines.py --herd-fraction 0.1 --no-ci   # quick try, seconds, saves nothing
```

## What it makes

| File | What it is |
| --- | --- |
| `src/evaluation.py` | `evaluate()`: FPCM and per-target MEDAE/MAE, subsets, `herd_bootstrap_ci()` |
| `02_evaluation_baselines/baselines.py` | the baselines, `fit()` and `predict()` |
| `02_evaluation_baselines/run_baselines.py` | fits on 2021-2023, scores every baseline on the 2024 `eval_snapshot` rows |
| `02_evaluation_baselines/results/baseline_scores.csv` | all scores: `baseline, eval_set, target, subset, n, coverage, medae, mae, ci_low, ci_high` |
| `02_evaluation_baselines/results/reference_numbers.md` | best baseline per target: the bar models must beat |

## How to score a model (Ayesha, Nav)

```python
import pandas as pd
from src.columns import FEATURES, TARGETS
from src.data import load_train
from src.evaluation import evaluate

df = load_train(columns=FEATURES + TARGETS)
tr = df[df.split == "train"]                               # fit here (2021-2023)
va = df[(df.split == "valid") & df.eval_snapshot]          # score here (2024, test-like)

# pred: DataFrame with the TARGETS columns and the same index as `va`
pred = pd.DataFrame({t: models[t].predict(va[FEATURES]) for t in TARGETS}, index=va.index)
scores = evaluate(va[TARGETS], pred, va)                   # FPCM + each target, every subset
scores = evaluate(va[TARGETS], pred, va, ci=True)          # + 95% CI by resampling herds (a few min)
```

- The result has one row per `target` and `subset`. `target` is `fpcm` (the partner's main score, from `src/fpcm.py`) followed by `milk_kg`, `fat_pct` and `protein_pct`. FPCM is only added when all three targets are passed.
- Subsets: `all`, `calving_day`, `later`, `first_lact` (parity 1), `older`, `period_1` ... `period_10`.
- `va` (the `meta` argument) needs `herd_id`, `is_calving_day`, `parity`, `period`. `load_train()` always includes `herd_id` and `period`, and the other two are in `FEATURES`.
- Missing targets are skipped. A missing prediction raises an error: a model must predict every row.
- Score only on `eval_snapshot` rows of 2024, as above. Scores on all rows look better than the test result.
- Save model results with the same columns as `baseline_scores.csv` so they can be compared directly.
- `test_like_snapshots()` was removed: `eval_snapshot` replaces it.

## Baselines

| Name | Prediction |
| --- | --- |
| `last_test_day` (A) | the current test day's milk, fat % and protein %, for every future period (none on calving day) |
| `herd_average` | `herd_avg_milk_305 / 305`, `herd_avg_fat_pct`, `herd_avg_protein_pct` |
| `previous_lactation` | `prev_milk_305 / 305`; fat and protein milk-weighted: `prev_fat_305 / prev_milk_305 x 100` (none for first lactation) |
| `calving` (B) | first lactation: herd average; older cows: previous lactation, else herd average |
| `combined` | A where there is a test-day value, else B |
| `combined_scaled` | like `combined`, but B is multiplied by the median ratio target / B per (first lactation yes/no, period), learned on 2021-2023 |

The combined baselines fall back to the 2021-2023 median when nothing else is known, so they predict every row. Everything learned (scale factors, fallback) comes from 2021-2023 only.

## Results on 2024

Fit on 2021-2023, scored on the 350,443 `eval_snapshot` rows of the 2024 calvings (200 herds). MEDAE, 95% CI by resampling herds in brackets. Full table: `results/baseline_scores.csv`. FPCM uses the partner's formula from `src/fpcm.py` (Gislon et al. 2020); with the CVB formula used until 6 Dec 2026, `combined_scaled` scored 3.956.

| Baseline | FPCM (kg/day) | Milk (kg/day) | Fat (% points) | Protein (% points) | Rows covered |
| --- | --- | --- | --- | --- | --- |
| `last_test_day` | 3.636 | 4.071 | 0.383 | 0.170 | 70% (no calving days) |
| `herd_average` | 5.250 | 6.029 | 0.432 | 0.220 | 100% |
| `previous_lactation` | 6.428 | 7.101 | 0.384 | 0.193 | 67% (no first lactations) |
| `calving` | 5.505 | 6.157 | 0.389 | 0.197 | 100% |
| `combined` | 4.260 | 4.743 | 0.385 | 0.178 | 100% |
| **`combined_scaled`** | **3.947** (3.826-4.074) | **4.338** (4.209-4.458) | **0.379** (0.367-0.390) | **0.162** (0.159-0.165) | 100% |

**`combined_scaled` is the bar.** Models must beat it by at least 10%:

| Target | Best baseline | Bar for models |
| --- | --- | --- |
| FPCM | 3.947 kg/day | **< 3.552** |
| Milk | 4.338 kg/day | < 3.904 |
| Fat | 0.379 % points | < 0.341 |
| Protein | 0.162 % points | < 0.146 |

`last_test_day` has lower numbers than `combined_scaled` but only covers the 70% of rows that have a test day, so it is not comparable.

Calving day vs later snapshots, `combined_scaled`:

| Target | Calving day | With test days |
| --- | --- | --- |
| FPCM (kg/day) | 4.510 (4.359-4.673) | 3.658 (3.543-3.773) |
| Milk (kg/day) | 4.835 (4.660-4.992) | 4.071 (3.950-4.200) |
| Fat (% points) | 0.371 (0.358-0.383) | 0.384 (0.372-0.395) |
| Protein (% points) | 0.151 (0.148-0.155) | 0.170 (0.166-0.173) |

## Things the next people need to know

1. **Beat `combined_scaled` by at least 10% on FPCM**, on the 2024 `eval_snapshot` rows (FPCM < 3.552 kg/day).
2. **Calving day is the hard case for milk** (4.84 vs 4.07 kg/day), and 20% of the eval and test snapshots are calving days (more of the rows, since a calving-day snapshot has all 10 periods ahead).
3. **For fat and protein it is the other way around**: calving day scores better than later snapshots. On later snapshots the baseline copies one test day's fat % and protein %, which is noisy; the scaled herd or previous-lactation value is steadier.
4. **Bias on 2024 milk (median of prediction minus truth):** -0.36 kg/day on calving days (too low, as expected with milk rising every year) and +1.20 kg/day on later snapshots (too high: carrying the last test day forward ignores that milk falls after the lactation peak). A model should learn both.
5. **After a lactation's last test day, the provider's target curve is flat at that test day's value** (provider README). So when the snapshot is the lactation's last test day, `last_test_day` has zero error on the periods after it. This comes from how the targets were built, not from real skill. The reference column `days_extrapolated` shows how many days of each period were filled in this way.
6. A few `prev_milk_305` values are 0; the baselines treat them as missing.
