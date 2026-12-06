# 03 Models

Models on data v2: fit on calvings 2021-2023 (`split == "train"`), score on the 2024 calvings'
`eval_snapshot` rows (350,443 rows), with the same `src.evaluation.evaluate()` as the baselines.

**Best model: `best` = LightGBM, L1 loss, tuned** (settings below). FPCM MEDAE **2.913 kg/day**
(95% CI 2.828-3.002), 26.2% below `combined_scaled` (3.947); the goal was < 3.552.
The two best untuned models, `xgb_l1` and `lgbm_l1`, were both tuned; tuned LightGBM came out
level with tuned XGBoost on FPCM (2.895 vs 2.896, old formula) and is kept because it trains
twice as fast (section 3).

**FPCM formula changed on 6 Dec 2026.** `src/fpcm.py` now uses the partner's formula (Gislon et
al. 2020) instead of the CVB formula. `best` was retrained with the same settings and rescored
(milk, fat and protein came out identical); its FPCM went from 2.895 to 2.913. All other FPCM
numbers in this README and in `results/tuning.csv` (other models, tuning, sections 3 and 4) are
still on the old formula. Milk, fat and protein numbers do not depend on it. The FPCM ties
between `best`, `best_xgb` and `best_split` (within 0.002) were not rechecked.

## 1. Results on 2024

MEDAE on all 350,443 eval rows, 95% herd-bootstrap CI in brackets. Full table (every subset):
`results/model_scores.csv`.

| Model | FPCM (kg/day) | Milk (kg/day) | Fat (% points) | Protein (% points) |
| --- | --- | --- | --- | --- |
| **`best`** (tuned `lgbm_l1`) | **2.913** (2.828-3.002)* | 3.023 (2.932-3.112) | **0.288** (0.278-0.296) | 0.110 (0.108-0.113) |
| `best_xgb` (tuned `xgb_l1`) | 2.896 (2.813-2.982) | 3.017 (2.927-3.112) | 0.289 (0.279-0.299) | 0.110 (0.108-0.113) |
| `best_split` (calving-day model + later model) | 2.895 (2.809-3.002) | 3.015 | 0.288 | 0.110 |
| `xgb_l1` | 2.906 (2.820-2.998) | 3.030 | 0.289 | 0.111 |
| `lgbm_l1` | 2.927 (2.837-3.018) | 3.053 | 0.290 | 0.112 |
| `lgbm_huber` | 2.947 (2.854-3.043) | 3.074 | 0.293 | 0.114 |
| `linear` | 3.796 (3.691-3.901) | 4.147 | 0.351 | 0.145 |
| `combined_scaled` (baseline) | 3.947* | 4.338 | 0.379 | 0.162 |
| Goal (-10%) | < 3.552* | < 3.904 | < 0.341 | < 0.146 |

\* New FPCM formula. The other FPCM values in this table use the old formula (see the note at
the top); with it, `best` was 2.895 (2.808-2.989), the baseline 3.956 and the goal < 3.560.

- All tree models beat the goal on every target by 23-32%. `linear` beats the baseline but not
  the goal for FPCM, milk and fat.
- Tuning gained about 1% on FPCM for both libraries (`lgbm_l1` 2.927 -> 2.895, `xgb_l1`
  2.906 -> 2.896). After tuning the two are tied (section 3); `best` is kept because it is
  lowest on FPCM, the main score, and retrains about twice as fast on CPU.
- The tuned models' rounds and settings were picked on the same 2024 rows they are scored on,
  so their 2024 scores are slightly optimistic. The 2025 test (step 4) gives the honest number.

Calving day vs later snapshots (`best`, MEDAE; baseline `combined_scaled` in brackets):

| Target | Calving day | With test days |
| --- | --- | --- |
| FPCM | 3.834 (4.510, -15%) | 2.564 (3.658, -30%) |
| Milk | 4.090 (4.835, -15%) | 2.605 (4.071, -36%) |
| Fat | 0.357 (0.371, -4%) | 0.261 (0.384, -32%) |
| Protein | 0.140 (0.151, -7%) | 0.098 (0.170, -42%) |

Calving day stays the hard case: with no test day the model has only herd and previous-lactation
values, which the baseline already uses well, so fat and protein gain under 10% there.

## 2. Best model and its settings

LightGBM, `objective = "regression_l1"`, one model per target, on `src.columns.FEATURES`:

| Setting | Value |
| --- | --- |
| learning_rate | 0.05 |
| num_leaves | 127 |
| min_data_in_leaf | 200 |
| bagging_fraction / bagging_freq | 0.8 / 1 |
| feature_fraction | 0.8 |
| max_bin | 63 |
| seed | 0 |
| rounds | milk_kg 1735, fat_pct 1073, protein_pct 2067 |

Rounds come from early stopping (L1 on the 2024 eval rows, patience 100, max 3000). For the
final model on 2021-2024 (step 4) keep these rounds; with ~33% more training rows, 10% more
rounds would also be reasonable, but there is no data left to check it on without the test.

**Tuning** (`results/tuning.csv`, each setting with early stopping per target):

| Model | Setting | FPCM | Milk | Fat | Protein | Rounds (milk / fat / protein) | Minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lgbm_l1` | lr 0.05, **127 leaves**, min_data_in_leaf **200** | **2.8948** | 3.0234 | 0.2877 | 0.1103 | 1735 / 1073 / 2067 | 46 |
| `lgbm_l1` | lr 0.05, 255 leaves, min_data_in_leaf 200 | 2.8966 | 3.0216 | 0.2879 | 0.1105 | 1033 / 663 / 1232 | 30 |
| `lgbm_l1` | lr 0.05, 63 leaves, min_data_in_leaf 100 | 2.9021 | 3.0224 | 0.2880 | 0.1104 | 2242 / 1281 / 2709 | 55 |
| `xgb_l1` | lr 0.05, max_depth 8, min_child_weight 20 | 2.8961 | 3.0168 | 0.2889 | 0.1101 | 1344 / 1075 / 1930 | 99 |
| `xgb_l1` | lr 0.05, max_depth 10, min_child_weight 50 | 2.8964 | 3.0186 | 0.2880 | 0.1101 | 673 / 550 / 1074 | 89 |

The grids were kept small (the notebook's `TUNE_GRID` and `XGB_TUNE_GRID`) because one setting
takes 30-55 min for LightGBM and 90-100 min for XGBoost on an 8-core CPU. Within each library
the results are almost flat, so more tuning is unlikely to pay off.

## 3. Tuned LightGBM vs tuned XGBoost: LightGBM kept

Untuned, `xgb_l1` was the best model (FPCM 2.906 vs 2.927 for `lgbm_l1`), but its untuned
settings also trained longer (500 rounds at learning rate 0.05 vs 300 at 0.08), so the gap said
little about which library is better. To compare them fairly, both were tuned the same way:
early stopping per target on the 2024 eval rows, a few tree sizes, the best setting by FPCM.
Tuned XGBoost is `best_xgb` (its early-stopped predictions, no refit).

`best_xgb` minus `best` (negative = XGBoost better), MEDAE on the 350,443 eval rows, with a
paired 95% CI that resamples herds (the same herds for both models in each draw):

| Target | `best` (LightGBM) | `best_xgb` (XGBoost) | Difference | 95% CI | Verdict |
| --- | --- | --- | --- | --- | --- |
| FPCM | **2.8948** | 2.8961 | +0.0013 | -0.0095 to +0.0138 | no clear difference |
| Milk | 3.0234 | **3.0168** | -0.0066 | -0.0162 to +0.0070 | no clear difference |
| Fat | **0.2877** | 0.2889 | +0.0012 | +0.0002 to +0.0019 | LightGBM better (but tiny) |
| Protein | 0.1103 | **0.1101** | -0.0002 | -0.0006 to +0.0003 | no clear difference |

- On calving day `best_xgb` is a little lower on FPCM (3.802 vs 3.819); on later snapshots
  `best` is (2.542 vs 2.552). Over all 60 target x subset rows, `best` is lower in 36 for MEDAE,
  `best_xgb` in 38 for MAE: neither wins consistently.
- **LightGBM is kept** (again, as before tuning XGBoost): it is lowest on FPCM, the main
  score, it is the only model with a clear (if tiny) win on any target (fat), and it trains in
  about half the time, which matters for step 4 (feature tests, SHAP, the final fit on
  2021-2024). Tuned XGBoost is an equally good alternative if a second model is wanted.

## 4. Separate calving-day model: not kept

`best_split` fits the `best` settings once on calving-day rows and once on later snapshots.
It ties `best` on FPCM (2.895 vs 2.895) and is slightly worse on calving day (3.831 vs 3.819),
so one model for all rows is kept.

## 5. Year trend

Milk rises every year (mean true milk on the eval snapshots: 2021 32.7, 2022 33.6,
2023 35.5, 2024 36.5 kg/day), and the model only sees 2021-2023. On 2024, `best` predicts milk
slightly too low: mean error (prediction - truth) -0.20 kg/day, median -0.25 kg/day
(calving day -0.41, later -0.22). The bias grows with the horizon, from about 0 in periods 1-3
to -0.5 kg/day (median) in period 10. It is small next to the MEDAE (3.0 kg/day), so no
correction was made. Herd features from earlier years (step 4) may capture part of the trend.

## 6. How to run

`03_models/train_models.ipynb`, from the repo root (it changes to it if opened in `03_models/`),
after `01_data_split/build_dataset.py`. Run all; models, tuning settings, `best` and
`best_split`, `best_xgb` whose files exist are skipped, so a stopped run continues where it was.
To run only the `xgb_l1` tuning section, run the cells down to the `def score` cell, then that section
(see the note at its heading).

Tested locally on Python 3.14 (`.venv`, `pip install -r requirements.txt`; behind the office
proxy add `--proxy <host:port>`), Windows, 8 cores, 32 GB RAM, CPU only:

| Step | Time |
| --- | --- |
| `linear` | ~1 min |
| `xgb_l1` | ~25 min |
| `lgbm_l1`, `lgbm_huber` | ~7-11 min each |
| scoring with CIs | ~1-2 min per model |
| tuning | LightGBM 30-55 min, XGBoost 90-100 min per setting |
| `best` / `best_split` | ~55 / ~50 min (incl. scoring) |

Config cell:

| Setting | Meaning |
| --- | --- |
| `HERD_FRACTION` | `None` = full data; `0.1` = smoke test (~15 min), saved to `results/sample/` |
| `USE_CI`, `CI_ALL_ONLY` | herd-bootstrap CIs; only for subset `all` (fast) |
| `MODELS` | models to train: `linear`, `xgb_l1`, `lgbm_l1`, `lgbm_huber` (also `xgb_l2`, `xgb_huber`, `random_forest`, `lgbm_l2`) |
| `RUN_TUNING` | `False` = stop after scoring (tuning, `best_split` and the trend check use `best`) |
| `RUN_XGB_TUNING` | in the `xgb_l1` tuning cell; `False` = skip tuning `xgb_l1` |
| `PREPARE`, `FEATURE_LIST`, `CATEGORICAL_LIST`, `RESULTS_NAME` | retrain with other features, see below |

On Colab: copy the repo (with `data/processed/*.parquet`) to `My Drive/yield-prediction/`,
Runtime -> GPU, Run all. XGBoost then trains on CUDA and LightGBM uses its GPU mode if it passes
the check in the setup cell.

### Retrain with a feature list (Nav)

Set in the config cell, then Run all. Results go to `results/<RESULTS_NAME>/`, so the default
results are not overwritten:

```python
from src.features import MODEL_CATEGORICAL, MODEL_FEATURES, add_features, test_day_history
PREPARE = lambda df: add_features(df, history)   # any function df -> df that adds the columns
FEATURE_LIST, CATEGORICAL_LIST = MODEL_FEATURES, MODEL_CATEGORICAL
RESULTS_NAME = "new_features"
MODELS = []            # skip the untuned models
```

To train only the tuned model with the new features, call
`fit_predict_lgbm("lgbm_l1", TR, VA, BEST_OVERRIDE, BEST_ROUNDS)` with
`BEST_OVERRIDE = dict(learning_rate=0.05, num_leaves=127, min_data_in_leaf=200)` and
`BEST_ROUNDS = {"milk_kg": 1735, "fat_pct": 1073, "protein_pct": 2067}`, then `score()` it.
Or keep `RUN_TUNING = True` with `MODELS = ["lgbm_l1"]` to retune on the new features.

## 7. Output files

| File | What |
| --- | --- |
| `results/model_scores.csv` | one row per model x target x subset; same columns as `baseline_scores.csv` with `model` instead of `baseline`, plus `herd_fraction` (empty = full data). `eval_set = valid_2024_eval_snapshot`, `target` = `fpcm`, `milk_kg`, `fat_pct`, `protein_pct`; CIs only for subset `all` |
| `results/tuning.csv` | one row per tried setting (`model` = `lgbm_l1` or `xgb_l1`): FPCM and per-target MEDAE, best rounds, minutes |
| `results/pred_{model}.parquet` | predictions for the 350,443 2024 eval rows: `lact_id, dim, period, herd_id` + `milk_kg, fat_pct, protein_pct` (float32). Not in git (`*.parquet`); rebuild with the notebook |

To score saved predictions again, or on another subset:

```python
import pandas as pd
from src.columns import TARGETS
from src.data import load_train
from src.evaluation import META_COLUMNS, evaluate

df = load_train(columns=TARGETS + META_COLUMNS + ["dim"])
va = df[(df.split == "valid") & df.eval_snapshot]
pred = pd.read_parquet("03_models/results/pred_best.parquet")
m = va.merge(pred, on=["lact_id", "dim", "period"], suffixes=("", "_pred"))
y_pred = m[[f"{t}_pred" for t in TARGETS]].set_axis(TARGETS, axis=1)
print(evaluate(m[TARGETS], y_pred, m))
```
