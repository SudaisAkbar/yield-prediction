"""Evaluation for the whole team: FPCM and per-target MEDAE/MAE, breakdowns, herd-bootstrap CIs.

    from src.data import load_train
    from src.evaluation import evaluate
    from src.columns import TARGETS

    df = load_train()
    va = df[(df.split == "valid") & df.eval_snapshot]   # score only on these rows (2024, test-like)
    scores = evaluate(va[TARGETS], pred, va)            # pred: DataFrame with TARGETS, index = va.index
    scores = evaluate(va[TARGETS], pred, va, ci=True)   # + 95% CI by resampling herds

`meta` only needs the columns in META_COLUMNS (any extra columns are ignored), so passing
the whole table is fine.

Result: one row per (target, subset) with the columns in RESULT_COLUMNS.
Targets: fpcm (the partner's main score, see src/fpcm.py) when all three targets are given,
then milk_kg, fat_pct, protein_pct.
Subsets: all, calving_day, later, first_lact, older, period_1 ... period_10.

Rules:
- Rows with a missing target are skipped (for fpcm: a missing fat or protein target).
- A missing prediction where the target is known is an error: fill it, or evaluate on a
  subset (e.g. only later snapshots for a "last test day" baseline).
- Score on eval_snapshot rows: one snapshot per lactation, picked like the test set. Scores
  on all rows look better than the test result.
"""
import numpy as np
import pandas as pd

from src.columns import TARGETS
from src.fpcm import fpcm

META_COLUMNS = ["herd_id", "is_calving_day", "parity", "period"]
RESULT_COLUMNS = ["target", "subset", "n", "medae", "mae", "ci_low", "ci_high"]
FPCM = "fpcm"


def subset_masks(meta):
    """Boolean row masks for each breakdown, keyed by subset name."""
    calving = meta["is_calving_day"].to_numpy() == 1
    first = meta["parity"].to_numpy() == 1
    period = meta["period"].to_numpy()
    masks = {
        "all": np.ones(len(meta), dtype=bool),
        "calving_day": calving,
        "later": ~calving,
        "first_lact": first,
        "older": ~first,
    }
    for p in np.unique(period):
        masks[f"period_{int(p)}"] = period == p
    return masks


def _weighted_median(sorted_values, weights):
    """Median of `sorted_values` where value i is repeated weights[i] times (integer weights)."""
    cs = np.cumsum(weights)
    total = cs[-1]
    if total == 0:
        return np.nan
    lo = np.searchsorted(cs, (total + 1) // 2)  # rank ceil(total / 2), 1-based
    hi = np.searchsorted(cs, total // 2 + 1)    # rank floor(total / 2) + 1
    return (sorted_values[lo] + sorted_values[hi]) / 2


def herd_bootstrap_ci(abs_err, herd, n_boot=1000, seed=42, level=0.95):
    """CI of the median absolute error, resampling whole herds with replacement.

    Herds, not rows, are resampled because the cows of one herd are correlated; resampling
    rows would give intervals that are far too narrow.
    """
    abs_err = np.asarray(abs_err, dtype=float)
    order = np.argsort(abs_err, kind="stable")
    values = abs_err[order]
    codes, uniques = pd.factorize(np.asarray(herd)[order])
    n_herds = len(uniques)
    rng = np.random.default_rng(seed)
    p = np.full(n_herds, 1 / n_herds)
    medians = np.empty(n_boot)
    for b in range(n_boot):
        herd_count = rng.multinomial(n_herds, p)  # how often each herd is drawn
        medians[b] = _weighted_median(values, herd_count[codes])
    alpha = (1 - level) / 2
    low, high = np.nanquantile(medians, [alpha, 1 - alpha])
    return low, high


def evaluate(y_true, y_pred, meta, targets=None, breakdowns=True, ci=False, n_boot=1000,
             seed=42, level=0.95):
    """MEDAE and MAE of FPCM and of each target, per subset.

    y_true:     DataFrame with target columns (e.g. df[TARGETS], or just df[["milk_kg"]]).
    y_pred:     DataFrame with the same target columns, or an array in the same column order.
    meta:       DataFrame with META_COLUMNS, same rows in the same order.
    breakdowns: False -> only the 'all' subset.
    ci:         True -> add a `level` CI of MEDAE by resampling herds.
    FPCM is added (as the first target) when milk_kg, fat_pct and protein_pct are all given.
    """
    if targets is None:
        targets = [t for t in TARGETS if t in y_true.columns]
    if not isinstance(y_pred, pd.DataFrame):
        y_pred = pd.DataFrame(np.asarray(y_pred).reshape(len(y_true), -1), columns=targets)
    if not len(y_true) == len(y_pred) == len(meta):
        raise ValueError(f"Row counts differ: y_true {len(y_true)}, y_pred {len(y_pred)}, "
                         f"meta {len(meta)}")
    needed = (META_COLUMNS[1:] if breakdowns else []) + (["herd_id"] if ci else [])
    missing = [c for c in needed if c not in meta.columns]
    if missing:
        raise ValueError(f"meta is missing columns: {missing}")

    truth = {t: y_true[t].to_numpy(dtype=float) for t in targets}
    pred = {t: y_pred[t].to_numpy(dtype=float) for t in targets}
    if all(t in targets for t in TARGETS):
        truth = {FPCM: fpcm(*(truth[t] for t in TARGETS)), **truth}
        pred = {FPCM: fpcm(*(pred[t] for t in TARGETS)), **pred}

    masks = subset_masks(meta) if breakdowns else {"all": np.ones(len(meta), dtype=bool)}
    herd = meta["herd_id"].to_numpy() if ci else None

    rows = []
    for t in truth:
        known = ~np.isnan(truth[t])
        n_bad = int(np.isnan(pred[t][known]).sum())
        if n_bad:
            raise ValueError(f"{t}: {n_bad} predictions are missing where the target is known. "
                             "Fill them or evaluate on a subset.")
        abs_err = np.abs(truth[t] - pred[t])
        for name, mask in masks.items():
            m = mask & known
            n = int(m.sum())
            if n == 0:
                continue
            err = abs_err[m]
            ci_low = ci_high = np.nan
            if ci:
                ci_low, ci_high = herd_bootstrap_ci(err, herd[m], n_boot=n_boot, seed=seed,
                                                    level=level)
            rows.append([t, name, n, float(np.median(err)), float(err.mean()), ci_low, ci_high])
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
