# Prediction of milk production of dairy cows

Machine learning project with EPJ (Estonian milk recording). For each cow, predict the mean daily milk yield (kg/day), fat % and protein % of every future ~30-day period of her 305-day lactation, from the day she calves and again after each test day. Metric: median absolute error (MEDAE).

Team: Muhammad Sudais Akbar, Shadu Mady, Ayesha Ateeq Burney, Nav Prabhat Rayal.

## Repo layout

| Folder | Owner | What |
| --- | --- | --- |
| `src/` | shared | `columns.py` (feature and target lists), `data.py` (loaders). Shadu's evaluation module goes here too. |
| `01_data_split/` | Sudais | builds the team table, herd folds, data dictionary |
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
- Never use cow or herd IDs as features; split by herd only (`folds.csv`).
- Use `src.columns.FEATURES`; do not pick feature columns by hand.
- Keep column names and file formats stable so the next person's code runs on your output unchanged.
- One folder per task, each with a short README of what you made and how to run it.
- Data files are never committed (GitHub rejects files over 100 MB).
