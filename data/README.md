# data/

Not in git. Download these files from the course Drive folder "Yield Prediction ML" into this folder, with exactly these names:

| File | Size |
| --- | --- |
| `train_features.parquet` | 55.4 MB |
| `train_targets.parquet` | 65.1 MB |
| `test_features.parquet` | 4.4 MB |
| `sample_submission.csv` | 1.9 MB |
| `columns.csv` | 6 KB |
| `train.csv.gz` | 108.8 MB (only needed for one check in `check_dataset.py`) |

If the browser saves a file as `sample_submission (1).csv`, rename it.

Then run `python 01_data_split/build_dataset.py` from the repo root. It writes `data/processed/train_long.parquet` and `data/processed/test_long.parquet`.
