"""Baselines for milk_kg, fat_pct and protein_pct: simple rules every model must beat.

    last_test_day       A: carry the current test day's value forward to every future period
    herd_average        the herd's average (milk: herd_avg_milk_305 / 305)
    previous_lactation  the cow's previous lactation (milk: prev_milk_305 / 305,
                        fat/protein: milk-weighted, prev_fat_305 / prev_milk_305 x 100)
    calving             B: first lactation -> herd average, older cows -> previous lactation
                        (herd average if the previous lactation is missing)
    combined            A where the cow has a test-day value, else B
    combined_scaled     like combined, but B is multiplied by a factor per
                        (first lactation yes/no, period) learned on the training years, which
                        corrects for the lactation curve and for heifers producing less than the
                        herd average

Every function takes the team table (or part of it) and returns a DataFrame with the TARGETS
columns and the same index. NaN means the baseline has no value for that row.
`fit(train)` learns the scale factors and a fallback (training median per target) used by the
combined baselines, so they predict every row. Fit only on split == "train" (2021-2023).

    from baselines import fit, predict
    params = fit(df[df.split == "train"])
    pred = predict("combined", df[(df.split == "valid") & df.eval_snapshot], params)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.columns import TARGETS  # noqa: E402

DAYS_305 = 305
TD_COLUMNS = {"milk_kg": "td_milk_kg", "fat_pct": "td_fat_pct", "protein_pct": "td_protein_pct"}

# Columns the baselines read; load only these (+ TARGETS and evaluation meta) to save RAM.
INPUT_COLUMNS = [
    "is_calving_day", "parity", "period",
    "td_milk_kg", "td_fat_pct", "td_protein_pct",
    "herd_avg_milk_305", "herd_avg_fat_pct", "herd_avg_protein_pct",
    "prev_milk_305", "prev_fat_305", "prev_protein_305",
]


def _frame(df, values):
    return pd.DataFrame({t: np.asarray(values[t], dtype="float64") for t in TARGETS},
                        index=df.index)


def last_test_day(df):
    """A: the current test day's milk, fat % and protein %. NaN on calving-day rows."""
    return _frame(df, {t: df[c] for t, c in TD_COLUMNS.items()})


def herd_average(df):
    """The herd's 305-day average as kg/day, and the herd's milk-weighted fat and protein %."""
    return _frame(df, {
        "milk_kg": df["herd_avg_milk_305"].astype("float64") / DAYS_305,
        "fat_pct": df["herd_avg_fat_pct"],
        "protein_pct": df["herd_avg_protein_pct"],
    })


def previous_lactation(df):
    """The previous lactation as kg/day and milk-weighted %. NaN for first-lactation cows."""
    milk = df["prev_milk_305"].astype("float64")
    milk = milk.where(milk > 0)  # a few 0 values; they would divide by zero
    return _frame(df, {
        "milk_kg": milk / DAYS_305,
        "fat_pct": df["prev_fat_305"].astype("float64") / milk * 100,
        "protein_pct": df["prev_protein_305"].astype("float64") / milk * 100,
    })


def calving(df):
    """B: herd average for first-lactation cows, previous lactation for older cows."""
    herd = herd_average(df)
    out = previous_lactation(df)
    first = (df["parity"] == 1).to_numpy()
    out.loc[first] = herd.loc[first]
    return out.fillna(herd)


def _scale_keys(df):
    return pd.MultiIndex.from_arrays([(df["parity"] == 1).to_numpy(), df["period"].to_numpy()],
                                     names=["first_lact", "period"])


def calving_scaled(df, params):
    """B multiplied by the factor learned in fit() for (first lactation yes/no, period)."""
    out = calving(df)
    keys = _scale_keys(df)
    for t in TARGETS:
        factor = params["factors"][t].reindex(keys).to_numpy(dtype="float64")
        out[t] = out[t].to_numpy() * np.where(np.isnan(factor), 1.0, factor)
    return out


def combined(df, params=None):
    """A where there is a test-day value, else B; then the fallback if params are given."""
    out = last_test_day(df).fillna(calving(df))
    return out.fillna(params["fallback"]) if params is not None else out


def combined_scaled(df, params):
    """A where there is a test-day value, else scaled B, then the fallback."""
    out = last_test_day(df).fillna(calving_scaled(df, params))
    return out.fillna(params["fallback"])


def fit(train):
    """Learn from training rows only: B's scale factors and a fallback per target.

    factors[target]: median of target / B on calving-day rows, per (first_lact, period).
    fallback:        median of each target, for rows where no baseline has a value.
    """
    calving_rows = train[train["is_calving_day"] == 1]
    b = calving(calving_rows)
    keys = _scale_keys(calving_rows)
    factors = {}
    for t in TARGETS:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = calving_rows[t].to_numpy(dtype="float64") / b[t].to_numpy()
        ratio[~np.isfinite(ratio)] = np.nan
        factors[t] = pd.Series(ratio, index=keys).groupby(level=["first_lact", "period"]).median()
    return {"factors": factors, "fallback": train[TARGETS].median()}


# name -> (function, needs params). The ones that need params use fit() on the training years.
BASELINES = {
    "last_test_day": (last_test_day, False),
    "herd_average": (herd_average, False),
    "previous_lactation": (previous_lactation, False),
    "calving": (calving, False),
    "combined": (combined, True),
    "combined_scaled": (combined_scaled, True),
}


def predict(name, df, params=None):
    """Predictions of baseline `name` for the rows of df (DataFrame with TARGETS columns)."""
    func, needs_params = BASELINES[name]
    return func(df, params) if needs_params else func(df)
