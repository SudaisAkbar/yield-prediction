"""Small checks of src/evaluation.py on made-up numbers.

Run from the repo root:  python -m pytest tests   (or: python tests/test_evaluation.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.evaluation import _weighted_median, evaluate, herd_bootstrap_ci
from src.fpcm import FPCM_A, FPCM_B, FPCM_C, fpcm_medae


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


# With fat 4.0 % and protein 3.5 %, FPCM = milk x K (K = 1.0154 with the partner's formula)
K = FPCM_A + FPCM_B * 4.0 + FPCM_C * 3.5
FPCM_TRUE = pd.DataFrame({"milk_kg": [30.0, 30.0, 30.0, 30.0], "fat_pct": [4.0] * 4,
                          "protein_pct": [3.5] * 4})
FPCM_PRED = FPCM_TRUE.assign(milk_kg=[30.0, 31.0, 32.0, 36.0])  # milk off by 0, 1, 2, 6


def test_fpcm_added_first():
    res = evaluate(FPCM_TRUE, FPCM_PRED, make_meta(), breakdowns=False)
    assert list(res["target"]) == ["fpcm", "milk_kg", "fat_pct", "protein_pct"]
    fp = res.iloc[0]                                  # FPCM errors 0, 1K, 2K, 6K
    assert np.isclose(fp["medae"], 1.5 * K) and np.isclose(fp["mae"], 2.25 * K)


def test_fpcm_matches_fpcm_medae():
    rng = np.random.default_rng(0)
    y_true = pd.DataFrame({"milk_kg": rng.uniform(10, 50, 200), "fat_pct": rng.uniform(3, 5, 200),
                           "protein_pct": rng.uniform(3, 4, 200)})
    y_pred = y_true + rng.normal(0, 0.5, size=y_true.shape)
    y_true.loc[[3, 7], "fat_pct"] = np.nan            # missing fat target -> row skipped for FPCM
    meta = pd.DataFrame({"herd_id": 1, "is_calving_day": 0, "parity": 1, "period": 1},
                        index=y_true.index)
    res = evaluate(y_true, y_pred, meta, breakdowns=False).set_index("target")
    assert res.loc["fpcm", "n"] == 198
    assert np.isclose(res.loc["fpcm", "medae"], fpcm_medae(y_true, y_pred))


def test_no_fpcm_without_all_three_targets():
    res = evaluate(FPCM_TRUE[["milk_kg", "fat_pct"]], FPCM_PRED[["milk_kg", "fat_pct"]],
                   make_meta(), breakdowns=False)
    assert "fpcm" not in set(res["target"])


def test_fpcm_ci():
    res = evaluate(FPCM_TRUE, FPCM_PRED, make_meta(), breakdowns=False, ci=True, n_boot=200)
    fp = res.iloc[0]
    assert fp["ci_low"] <= fp["medae"] <= fp["ci_high"]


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


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
