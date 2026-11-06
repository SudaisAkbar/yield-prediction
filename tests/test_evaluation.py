"""Small checks of src/evaluation.py on made-up numbers.

Run from the repo root:  python tests/test_evaluation.py   (or: python -m pytest tests)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.evaluation import _weighted_median, evaluate, herd_bootstrap_ci
from src.evaluation import test_like_snapshots as pick_test_like  # renamed so pytest won't collect it


def make_meta(n=4):
    return pd.DataFrame({
        "herd_id": [1, 1, 2, 2][:n],
        "is_calving_day": [1, 0, 0, 0][:n],
        "parity": [1, 1, 2, 3][:n],
        "period": [1, 2, 1, 2][:n],
    })


def test_medae_and_mae():
    y_true = pd.DataFrame({"milk_kg": [10.0, 20.0, 30.0, 40.0]})
    y_pred = pd.DataFrame({"milk_kg": [10.0, 20.0, 30.0, 46.0]})  # errors 0, 0, 0, 6
    res = evaluate(y_true, y_pred, make_meta(), breakdowns=False)
    row = res.iloc[0]
    assert row["subset"] == "all" and row["n"] == 4
    assert row["medae"] == 0.0 and row["mae"] == 1.5


def test_breakdowns():
    y_true = pd.DataFrame({"milk_kg": [10.0, 20.0, 30.0, 40.0]})
    y_pred = pd.DataFrame({"milk_kg": [11.0, 22.0, 33.0, 44.0]})  # errors 1, 2, 3, 4
    res = evaluate(y_true, y_pred, make_meta()).set_index("subset")
    assert res.loc["calving_day", "n"] == 1 and res.loc["calving_day", "medae"] == 1.0
    assert res.loc["later", "medae"] == 3.0          # errors 2, 3, 4
    assert res.loc["first_lact", "medae"] == 1.5     # errors 1, 2
    assert res.loc["older", "medae"] == 3.5          # errors 3, 4
    assert res.loc["period_1", "mae"] == 2.0         # errors 1, 3
    assert res.loc["period_2", "mae"] == 3.0         # errors 2, 4


def test_missing_target_skipped_and_missing_pred_rejected():
    y_true = pd.DataFrame({"fat_pct": [4.0, np.nan, 4.0, 4.0]})
    y_pred = pd.DataFrame({"fat_pct": [4.0, np.nan, 4.5, 5.0]})  # NaN pred only where target NaN
    res = evaluate(y_true, y_pred, make_meta(), breakdowns=False)
    assert res.iloc[0]["n"] == 3 and res.iloc[0]["medae"] == 0.5

    y_pred.loc[0, "fat_pct"] = np.nan
    try:
        evaluate(y_true, y_pred, make_meta(), breakdowns=False)
    except ValueError:
        pass
    else:
        raise AssertionError("a missing prediction should raise")


def test_weighted_median():
    values = np.array([1.0, 2.0, 3.0, 10.0])
    for w in ([1, 1, 1, 1], [2, 0, 1, 3], [0, 0, 0, 5], [3, 1, 0, 0]):
        expected = np.median(np.repeat(values, w))
        assert _weighted_median(values, np.array(w)) == expected, w


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    herd = np.repeat(np.arange(50), 40)
    err = np.abs(rng.normal(size=len(herd)) + rng.normal(size=50)[herd])
    low, high = herd_bootstrap_ci(err, herd, n_boot=300)
    assert low < np.median(err) < high

    same = np.ones(len(herd))  # every herd identical -> no uncertainty
    assert herd_bootstrap_ci(same, herd, n_boot=50) == (1.0, 1.0)


def test_test_like_snapshots():
    # 400 lactations with snapshots every 30 days; test snapshots are mostly calving days.
    lact = np.repeat(np.arange(400), 10)
    dim = np.tile(np.arange(0, 300, 30), 400)
    train = pd.DataFrame({"lact_id": lact, "dim": dim}).loc[lambda d: d.index.repeat(2)]
    test = pd.DataFrame({"lact_id": np.arange(1000), "dim": [0] * 500 + [100] * 500})
    sub = pick_test_like(train, test)
    per_lact = sub.drop_duplicates(["lact_id", "dim"]).groupby("lact_id").size()
    assert (per_lact == 1).all()                      # one snapshot per lactation
    assert len(sub) == 2 * len(per_lact)              # all rows of that snapshot kept
    snap_dims = sub.drop_duplicates("lact_id")["dim"]
    assert set(snap_dims) <= {0, 120}                 # only bins that exist in test (91-120 holds 100)
    assert 0.4 < (snap_dims == 0).mean() < 0.6        # ~50% calving day, as in test


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
