"""Loaders for the team table. Use these so everyone reads the data the same way.

    from src.data import load_train, load_test
    from src.columns import FEATURES, TARGETS

    train = load_train()                          # full table + 'fold' column (needs ~4.5 GB RAM peak)
    train = load_train(herd_fraction=0.1)         # 10% of herds, for quick experiments
    train = load_train(columns=FEATURES + TARGETS)  # only the columns you need (less RAM)
    test = load_test()                            # one row per (lact_id, period) to predict

Both files are produced by 01_data_split/build_dataset.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
FOLDS_FILE = REPO_ROOT / "01_data_split" / "folds.csv"


def load_folds(path=FOLDS_FILE):
    """herd_id -> fold (0..n_folds-1). Every training herd is in exactly one fold."""
    return pd.read_csv(path, dtype={"herd_id": "int64", "fold": "int8"})


def load_train(path=PROCESSED / "train_long.parquet", columns=None, herd_fraction=None, seed=0,
               folds_path=FOLDS_FILE):
    """Training table: one row per snapshot x future period, plus a 'fold' column.

    columns:        load only these columns (lact_id, herd_id, period are always added).
    herd_fraction:  load only this share of herds (e.g. 0.1), chosen at random with `seed`,
                    so whole herds stay together.
    """
    folds = load_folds(folds_path)
    if columns is not None:
        keep = ["lact_id", "herd_id", "period"]
        columns = keep + [c for c in columns if c not in keep]
    filters = None
    if herd_fraction is not None:
        rng = np.random.default_rng(seed)
        n = max(1, round(len(folds) * herd_fraction))
        herds = rng.choice(folds["herd_id"].to_numpy(), size=n, replace=False)
        filters = [("herd_id", "in", [int(h) for h in herds])]
    df = pd.read_parquet(path, columns=columns, filters=filters)
    df["fold"] = df["herd_id"].map(folds.set_index("herd_id")["fold"])
    if df["fold"].isna().any():
        raise ValueError("Some training herds have no fold. Rebuild folds.csv.")
    df["fold"] = df["fold"].astype("int8")
    return df


def load_test(path=PROCESSED / "test_long.parquet", columns=None):
    """Test table: one row per (lact_id, period) listed in sample_submission.csv."""
    return pd.read_parquet(path, columns=columns)
