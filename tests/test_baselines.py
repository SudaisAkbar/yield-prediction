"""Small checks of 02_evaluation_baselines/baselines.py on made-up rows.

Run from the repo root:  python tests/test_baselines.py   (or: python -m pytest tests)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_evaluation_baselines"))

import numpy as np
import pandas as pd

import baselines as bl
import run_baselines as rb

nan = np.nan

# Herd: 9150 kg / 305 = 30 kg/day, 4.0 % fat, 3.5 % protein.
# Previous lactation: 12200 kg / 305 = 40 kg/day, 488 kg fat = 4.0 %, 427 kg protein = 3.5 %.
ROWS = pd.DataFrame({
    #               0 heifer   1 heifer  2 cow      3 cow      4 cow,     5 cow,
    #               calving    test day  calving    test day   no prev    nothing known
    "is_calving_day": [1,      0,        1,         0,         1,         1],
    "parity":         [1,      1,        2,         2,         3,         2],
    "period":         [1,      3,        1,         4,         2,         1],
    "td_milk_kg":     [nan,    25.0,     nan,       35.0,      nan,       nan],
    "td_fat_pct":     [nan,    4.2,      nan,       nan,       nan,       nan],
    "td_protein_pct": [nan,    3.3,      nan,       3.1,       nan,       nan],
    "herd_avg_milk_305":    [9150.0, 9150.0, 9150.0, 9150.0, 9150.0, nan],
    "herd_avg_fat_pct":     [4.0,    4.0,    4.0,    4.0,    4.0,    nan],
    "herd_avg_protein_pct": [3.5,    3.5,    3.5,    3.5,    3.5,    nan],
    "prev_milk_305":    [nan, nan, 12200.0, 12200.0, nan, nan],
    "prev_fat_305":     [nan, nan, 488.0,   488.0,   nan, nan],
    "prev_protein_305": [nan, nan, 427.0,   427.0,   nan, nan],
    "milk_kg":     [28.0, 26.0, 41.0, 34.0, 31.0, 33.0],
    "fat_pct":     [4.1,  4.2,  4.0,  4.3,  3.9,  4.0],
    "protein_pct": [3.4,  3.3,  3.5,  3.2,  3.4,  3.3],
})


def close(a, b):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


def test_last_test_day():
    p = bl.last_test_day(ROWS)
    assert close(p["milk_kg"], [nan, 25, nan, 35, nan, nan])
    assert close(p["fat_pct"], [nan, 4.2, nan, nan, nan, nan])


def test_herd_and_previous_lactation():
    h = bl.herd_average(ROWS)
    assert close(h["milk_kg"], [30, 30, 30, 30, 30, nan])
    p = bl.previous_lactation(ROWS)
    assert close(p.loc[2], [40.0, 4.0, 3.5])
    assert p.loc[0].isna().all()


def test_previous_lactation_zero_milk_is_missing():
    rows = ROWS.copy()
    rows.loc[2, "prev_milk_305"] = 0.0
    assert bl.previous_lactation(rows).loc[2].isna().all()


def test_calving():
    p = bl.calving(ROWS)
    assert close(p.loc[0], [30, 4.0, 3.5])   # heifer -> herd
    assert close(p.loc[2], [40, 4.0, 3.5])   # cow -> previous lactation
    assert close(p.loc[4], [30, 4.0, 3.5])   # cow without previous lactation -> herd
    assert p.loc[5].isna().all()             # nothing known


def test_combined():
    p = bl.combined(ROWS)
    assert close(p.loc[1], [25, 4.2, 3.3])   # test day wins
    assert close(p.loc[3], [35, 4.0, 3.1])   # missing test-day fat -> previous lactation
    assert close(p.loc[2], [40, 4.0, 3.5])   # calving day -> B
    params = bl.fit(ROWS)
    p = bl.combined(ROWS, params)
    assert not p.isna().any().any()          # the fallback fills every row
    assert close(p.loc[5], ROWS[["milk_kg", "fat_pct", "protein_pct"]].median())


def test_fit_and_scaling():
    # Heifers on calving day produce 0.9 x the herd average in period 1.
    rows = pd.concat([ROWS.loc[[0]]] * 3, ignore_index=True)
    rows["milk_kg"] = [27.0, 27.0, 30.0]      # ratios 0.9, 0.9, 1.0 -> median 0.9
    params = bl.fit(rows)
    assert close(params["factors"]["milk_kg"].loc[(True, 1)], 0.9)
    p = bl.calving_scaled(ROWS, params)
    assert close(p.loc[0, "milk_kg"], 27.0)  # scaled
    assert close(p.loc[2, "milk_kg"], 40.0)  # no factor for (cow, period 1) -> unchanged


def test_predict_registry():
    params = bl.fit(ROWS)
    for name in bl.BASELINES:
        p = bl.predict(name, ROWS, params)
        assert list(p.columns) == ["milk_kg", "fat_pct", "protein_pct"]
        assert p.index.equals(ROWS.index)


def year_split_table():
    """ROWS as training years (milk + 100) plus the 'nothing known' cow (row 5) as valid."""
    train = ROWS.assign(milk_kg=ROWS["milk_kg"] + 100, split="train", eval_snapshot=True)
    valid = ROWS.loc[[5, 5]].assign(split="valid", eval_snapshot=[True, False])
    return pd.concat([train, valid], ignore_index=True).assign(herd_id=1)


def test_score_baselines_fits_on_train_scores_valid_eval_rows():
    res = rb.score_baselines(year_split_table(), ci=False)
    comb = res[(res["baseline"] == "combined") & (res["subset"] == "all")].set_index("target")
    # Only the one valid eval_snapshot row is scored ...
    assert (comb["n"] == 1).all()
    # ... and its fallback comes from the training rows: median of 128, 126, 141, 134, 131, 133
    assert close(comb.loc["milk_kg", "mae"], abs(33.0 - 132.0))


def test_score_baselines_fpcm_first_and_coverage():
    res = rb.score_baselines(year_split_table(), ci=False)
    comb = res[(res["baseline"] == "combined") & (res["subset"] == "all")]
    assert list(comb["target"]) == ["fpcm", "milk_kg", "fat_pct", "protein_pct"]
    assert (comb["coverage"] == 1.0).all()
    # last_test_day has no value on a calving-day row, so it scores nothing here
    assert res[res["baseline"] == "last_test_day"].empty
    assert list(res.columns) == rb.SCORE_COLUMNS


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
