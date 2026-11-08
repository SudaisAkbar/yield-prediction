# 03 Models (Ayesha)

How to use the three outputs of this step: the training notebook, the model results table and
the saved predictions.

## 1. Training code: `03_models/train_models.ipynb`

The notebook trains every model on the 5 herd folds, scores the out-of-fold predictions with
`src.evaluation.evaluate()` and writes the results. It runs on Colab or locally (see
**Run locally**).

Models: `linear`, `random_forest`, `lgbm_l2`, `lgbm_l1`, `lgbm_huber`, `xgb_l2`, `xgb_l1`,
`xgb_huber` (one estimator per target, fixed settings). XGBoost and the random forest (XGBoost's
random forest mode) train on the GPU when there is one; the linear model is a fast least-squares
solve on CPU. LightGBM uses, in this order, whichever first passes a quick training check: a CUDA
build of LightGBM, pip LightGBM's OpenCL GPU mode, CPU.

**Copy to Google Drive** as `My Drive/yield-prediction/`, keeping the repo layout:

```
My Drive/yield-prediction/
  requirements.txt
  src/__init__.py
  src/columns.py
  src/data.py
  src/evaluation.py
  01_data_split/folds.csv
  02_evaluation_baselines/results/baseline_scores.csv
  03_models/train_models.ipynb
  data/processed/train_long.parquet   (~165 MB)
  data/processed/test_long.parquet    (~3 MB)
```

**Run**

1. Open `03_models/train_models.ipynb` with Google Colaboratory.
2. Runtime -> Change runtime type -> GPU (T4).
3. In the config cell, keep exactly one session block active (the others are wrapped in `"""`):

   | Block | `HERD_FRACTION` | `USE_CI` | `MODELS` | Results folder |
   | --- | --- | --- | --- | --- |
   | Sample run (smoke test) | `0.1` | `False` | all | `03_models/results/sample/` |
   | Session 1 | `None` | `False` | linear, XGBoost, random forest | `03_models/results/` |
   | Session 2 | `None` | `False` | the three LightGBM models | `03_models/results/` |
   | Session 3 | `None` | `True` | all (already trained, so only scored) | `03_models/results/` |

   Only full-table results (`HERD_FRACTION = None`) are comparable with `baseline_scores.csv`.
   The full run is split into sessions to fit Colab's runtime limits; Session 3 writes the final
   `model_scores.csv` with CIs for all models.
4. Runtime -> Run all.
5. The setup cell prints which device each library uses, e.g.
   `GPU: True | XGBoost on cuda | LightGBM on gpu`. `LightGBM on cpu` still works, but on Colab's
   2 CPU cores the three LightGBM models are then much slower.

**CUDA build of LightGBM** (`LGBM_CUDA = True` in the setup cell). The first run compiles it for
the T4 and saves it to `yield-prediction/wheels/` on Drive (no output until it finishes); later
sessions install it from there in seconds. Compiling needs the CUDA compiler but no GPU, so it can
be done on a CPU runtime to save GPU allowance. The check first trains with one Dataset per fold
(labels swapped per target), then with a new Dataset per target; if both fail, it prints the error
and falls back to pip LightGBM's GPU mode. On Colab's T4 the CUDA build has so far crashed in the
check (exit -11), so the full run used the OpenCL GPU mode and the laptop CPU. To rebuild, delete
`wheels/`; to skip CUDA, set `LGBM_CUDA = False`.

Other settings:

- `CI_ALL_ONLY = True`: herd-bootstrap CIs only for subset `all`. CIs for every subset take
  roughly 20-45 min for all models (one CPU core); this makes the first full pass much faster.
- `RF_HERD_FRACTION = 0.1`: use if the random forest runs out of memory on the full table. Its rows
  in the results table then have `herd_fraction = 0.1` and are not comparable.
- `MODELS`: which models to train and score. Keep the XGBoost models (and `random_forest`)
  next to each other, and the LightGBM models next to each other: models of one library share
  each fold's training data, which is built only once.

**If Colab disconnects**, open the notebook again and Run all. Each fold's predictions are saved
in `results/folds/` as soon as the fold finishes, and each model's predictions as soon as the
model finishes; saved models and folds are skipped, so a disconnect loses at most one fold. The
fold files are deleted once their model is saved. To retrain a model, delete its
`pred_{model}.parquet` and any `folds/{model}_fold*.npy`.

**Run locally.** The notebook skips the Drive mount outside Colab and works from the repo root
(`pip install -r requirements.txt`; the data files in `data/processed/`). Without an NVIDIA GPU
everything trains on CPU: on an 8-thread laptop with 32 GB RAM a LightGBM fold took about 5 min
(faster than Colab's T4 in OpenCL mode); the XGBoost models and random forest are much slower on
CPU than on Colab's GPU. To continue a Colab run locally, first copy Drive's
`03_models/results/` (the `pred_*.parquet` files and `folds/`) into the repo. Run from the repo
root:

```
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace 03_models/train_models.ipynb --ExecutePreprocessor.timeout=-1
```

This prints nothing until the notebook finishes; progress shows as new files in
`03_models/results/folds/`. The cell outputs are written into the notebook at the end.

## 2. Model results table: `03_models/results/model_scores.csv`

One row per model x eval set x target x subset. Same columns as
`02_evaluation_baselines/results/baseline_scores.csv`, with `model` instead of `baseline`, plus
`herd_fraction`.

| Column | Meaning |
| --- | --- |
| `model` | model name |
| `herd_fraction` | empty = full table; a number = trained and scored on that share of herds (not comparable) |
| `eval_set` | `all` (every training row) or `test_like` (one snapshot per lactation, matched to the test set's days in milk) |
| `target` | `milk_kg`, `fat_pct`, `protein_pct` |
| `subset` | `all`, `calving_day`, `later`, `first_lact`, `older`, `period_1` ... `period_10` |
| `n` | rows scored (rows with a missing target are skipped) |
| `coverage` | share of rows with a prediction (always 1.0) |
| `medae`, `mae` | median / mean absolute error, in the target's unit |
| `ci_low`, `ci_high` | 95% CI of `medae` by resampling herds (`test_like` only) |

The main number is `eval_set == "test_like"`, `subset == "all"`, empty `herd_fraction`. Compare
it with `combined_scaled` in `baseline_scores.csv`; the goal is at least 10% lower MEDAE
(milk_kg < 4.015, fat_pct < 0.351, protein_pct < 0.153).

```python
import pandas as pd

scores = pd.read_csv("03_models/results/model_scores.csv")
main = scores[(scores["eval_set"] == "test_like") & (scores["subset"] == "all")
              & scores["herd_fraction"].isna()]
print(main.pivot(index="model", columns="target", values="medae").round(3))

# one model and target, all subsets
print(scores.query("model == 'lgbm_l1' and target == 'milk_kg' and eval_set == 'test_like'"))
```

## 3. Saved predictions: `03_models/results/pred_{model}.parquet`

Out-of-fold predictions for every training row: each row was predicted by the model fitted on
the other 4 folds. The files are not in git (`*.parquet` is gitignored); get them from Drive.

| Column | Meaning |
| --- | --- |
| `lact_id`, `dim`, `period` | the row key: lactation, snapshot (days in milk), future period |
| `herd_id`, `fold` | herd and its fold |
| `milk_kg`, `fat_pct`, `protein_pct` | predictions (float32) |

Rows are in the same order as `load_train()` with the same `herd_fraction`; join on
`lact_id, dim, period` to be safe. To score them again or on another subset:

```python
import pandas as pd
from src.columns import TARGETS
from src.data import load_test, load_train
from src.evaluation import META_COLUMNS, evaluate, test_like_snapshots

train = load_train(columns=TARGETS + META_COLUMNS + ["dim"])
pred = pd.read_parquet("03_models/results/pred_lgbm_l1.parquet")
df = train.merge(pred, on=["lact_id", "dim", "period"], suffixes=("", "_pred"))

tl = df.index.isin(test_like_snapshots(df, load_test(columns=["lact_id", "dim"])).index)
y_pred = df.loc[tl, [f"{t}_pred" for t in TARGETS]].set_axis(TARGETS, axis=1)
print(evaluate(df.loc[tl, TARGETS], y_pred, df.loc[tl]))
```
