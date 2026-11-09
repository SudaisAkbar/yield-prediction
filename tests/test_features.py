"""Small checks of src/features.py on made-up numbers.

Run from the repo root:  python tests/test_features.py   (or: python -m pytest tests)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.columns import CATEGORICAL, FEATURES
from src.features import (BREED_GROUPS, MODEL_CATEGORICAL, MODEL_FEATURES, NEW_CATEGORICAL,
                          NEW_FEATURES, add_features, group_breeds)
from src.features import test_day_history as day_history  # renamed so pytest won't collect it


def make_snapshots():
    """Two lactations, rows shuffled and repeated (one row per future period, as in the table).

    Lactation 1: calving day, test days at dim 30 (20 kg) and 60 (26 kg, fat missing).
    Lactation 2: calving day, one test day at dim 35 (30 kg).
    """
    rows = [
        (1, 60, 26.0, np.nan, 3.3),
        (2, 0, np.nan, np.nan, np.nan),
        (1, 0, np.nan, np.nan, np.nan),
        (1, 30, 20.0, 4.0, 3.1),
        (2, 35, 30.0, 3.8, 3.2),
        (1, 30, 20.0, 4.0, 3.1),
        (1, 60, 26.0, np.nan, 3.3),
    ]
    return pd.DataFrame(rows, columns=["lact_id", "dim", "td_milk_kg", "td_fat_pct",
                                       "td_protein_pct"])


def history_row(history, lact_id, dim):
    return history[(history["lact_id"] == lact_id) & (history["dim"] == dim)].iloc[0]


def test_group_breeds():
    breed = pd.Series(["EHF", "EPK", "EK", "LI", "AU", None], index=[5, 6, 7, 8, 9, 10])
    grouped = group_breeds(breed)
    assert list(grouped.cat.categories) == BREED_GROUPS
    assert list(grouped.iloc[:5]) == ["EHF", "EPK", "EK", "other", "other"]  # AU: test-only
    assert pd.isna(grouped.iloc[5])
    assert list(grouped.index) == [5, 6, 7, 8, 9, 10]


def test_group_breeds_empty():
    grouped = group_breeds(pd.Series([], dtype="object"))
    assert len(grouped) == 0 and list(grouped.cat.categories) == BREED_GROUPS


def test_history_changes():
    history = day_history(make_snapshots())
    assert len(history) == 5                                  # one row per (lact_id, dim)
    second = history_row(history, 1, 60)
    assert np.isclose(second["td_milk_change"], 6.0)          # 26 - 20
    assert np.isclose(second["td_protein_change"], 0.2)       # 3.3 - 3.1
    assert np.isnan(second["td_fat_change"])                  # fat missing on this test day


def test_history_missing_without_previous_test_day():
    history = day_history(make_snapshots())
    for lact_id, dim in [(1, 0), (2, 0), (1, 30), (2, 35)]:  # calving days and first test days
        row = history_row(history, lact_id, dim)
        assert row[["td_milk_change", "td_fat_change", "td_protein_change"]].isna().all()


def test_history_empty():
    history = day_history(make_snapshots().iloc[:0])
    assert len(history) == 0 and "td_milk_change" in history.columns


def make_rows():
    return pd.DataFrame({
        "lact_id": [1, 1, 2],
        "dim": [60, 0, 35],
        "breed": ["EHF", "EHF", "LI"],
        "td_milk_kg": [26.0, np.nan, 0.0],
        "peak_milk_observed": [32.5, np.nan, 0.0],
        "dim_start": [61, 0, 61],
        "dim_end": [92, 30, 92],
    }, index=[10, 11, 12])


def test_add_features():
    out = add_features(make_rows(), day_history(make_snapshots()))
    assert list(out.index) == [10, 11, 12] and len(out) == 3
    assert all(c in out.columns for c in NEW_FEATURES)
    assert np.isclose(out.loc[10, "td_milk_change"], 6.0)
    assert np.isclose(out.loc[10, "milk_vs_peak"], 0.8)        # 26 / 32.5
    assert np.isclose(out.loc[10, "days_to_period_mid"], 16.5)  # (61 + 92) / 2 - 60
    assert out.loc[12, "breed_group"] == "other"


def test_add_features_missing_values():
    out = add_features(make_rows(), day_history(make_snapshots()))
    assert np.isnan(out.loc[11, "milk_vs_peak"])               # calving day: no test day yet
    assert np.isnan(out.loc[12, "milk_vs_peak"])               # peak 0 kg: no ratio
    assert np.isclose(out.loc[11, "days_to_period_mid"], 15.0)  # period 1 on the calving day


def test_add_features_rejects_missing_snapshot():
    rows = make_rows()
    rows.loc[12, "dim"] = 99                                   # not in the history
    try:
        add_features(rows, day_history(make_snapshots()))
    except ValueError as err:
        assert "1 rows have no snapshot" in str(err)
    else:
        raise AssertionError("expected a ValueError")


def test_model_feature_lists():
    assert "breed" not in MODEL_FEATURES and "breed" not in MODEL_CATEGORICAL
    assert set(MODEL_FEATURES) == (set(FEATURES) - {"breed"}) | set(NEW_FEATURES)
    assert set(MODEL_CATEGORICAL) == (set(CATEGORICAL) - {"breed"}) | set(NEW_CATEGORICAL)
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))      # no column twice
    assert set(MODEL_CATEGORICAL) <= set(MODEL_FEATURES)
    assert "breed" in FEATURES                                   # the team list is unchanged


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
