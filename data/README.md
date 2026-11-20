# data/

Not in git. Download these files from the partner's Drive folder into this folder, with exactly these names (data v2, shared 10 Nov 2026):

| File | Size |
| --- | --- |
| `train_features_v2.parquet` | 87.0 MB |
| `train_targets_v2.parquet` | 101.3 MB |
| `test_features_v2.parquet` | 11.6 MB |
| `test_targets_v2.parquet` | 7.9 MB |
| `columns.csv` | 6 KB |
| `train_v2.csv.gz` | 171.9 MB (only needed for one check in `check_dataset.py`) |

If the browser saves a file as `train_features_v2 (1).parquet`, rename it. The v1 files (no `_v2`) are no longer used.

Then run `python 01_data_split/build_dataset.py` from the repo root. It writes `data/processed/train_long.parquet` and `data/processed/test_long.parquet`.
