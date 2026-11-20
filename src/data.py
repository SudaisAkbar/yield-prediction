"""Loaders for the team table (data v2). Use these so everyone reads the data the same way.

    from src.data import load_train, load_test
    from src.columns import FEATURES, TARGETS

    train = load_train()                     # calvings 2021-2024, 'split': train (2021-23) / valid (2024)
    tr, va = train[train.split == "train"], train[train.split == "valid"]
    va_eval = va[va.eval_snapshot]            # score here: one snapshot per lactation, like the test

    full = load_train(valid_year=None)       # all of 2021-2024 as 'train', for the final model
    test = load_test()                       # calvings 2025, one snapshot per lactation, with targets

    train = load_train(herd_fraction=0.1)    # 10% of herds, for quick experiments
    train = load_train(columns=FEATURES + TARGETS)   # only the columns you need (less RAM)

Why split by calving year: the provider's test set is the 2025 calvings, so the model must
predict the future. Validating on 2024 with training on earlier years copies that. It also
follows the partner's leakage rules automatically: no lactation is in two sets, and lactation
n+1 (which carries lactation n's results in its prev_* columns) always calves later than n,
so it can never be in train while n is in valid.

Both files are produced by 01_data_split/build_dataset.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
VALID_YEAR = 2024
ALWAYS = ["lact_id", "herd_id", "period", "calving_year", "eval_snapshot"]


def load_train(path=PROCESSED / "train_long.parquet", columns=None, valid_year=VALID_YEAR,
               herd_fraction=None, seed=0):
    """Training table: one row per snapshot x future period, plus a 'split' column.

    valid_year:     calvings in this year are 'valid', earlier years 'train', later years
                    are dropped. None = every row is 'train' (fit the final model on 2021-2024).
    columns:        load only these columns (the ALWAYS columns are always added).
    herd_fraction:  load only this share of herds (e.g. 0.1), chosen at random with `seed`.
    """
    if columns is not None:
        columns = ALWAYS + [c for c in columns if c not in ALWAYS]
    filters = []
    if valid_year is not None:
        filters.append(("calving_year", "<=", int(valid_year)))
    if herd_fraction is not None:
        herds = np.sort(pq.read_table(path, columns=["herd_id"])["herd_id"].unique().to_numpy())
        rng = np.random.default_rng(seed)
        n = max(1, round(len(herds) * herd_fraction))
        filters.append(("herd_id", "in", [int(h) for h in rng.choice(herds, size=n, replace=False)]))
    df = pd.read_parquet(path, columns=columns, filters=filters or None)
    if valid_year is None:
        split = np.full(len(df), "train", dtype=object)
    else:
        split = np.where(df["calving_year"].to_numpy() == valid_year, "valid", "train")
    df["split"] = pd.Categorical(split, categories=["train", "valid"])
    return df


def load_test(path=PROCESSED / "test_long.parquet", columns=None):
    """Test table (calvings 2025): one row per (lact_id, period) to predict, with targets."""
    return pd.read_parquet(path, columns=columns)
