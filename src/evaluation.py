"""Evaluation for the whole team: MEDAE/MAE per target, breakdowns, herd-bootstrap CIs.

    from src.evaluation import evaluate, test_like_snapshots
    from src.columns import TARGETS

    scores = evaluate(df[TARGETS], preds, df)            # preds: DataFrame with the same target columns
    scores = evaluate(df[TARGETS], preds, df, ci=True)   # + 95% CI by resampling herds

`meta` only needs the columns in META_COLUMNS (any extra columns are ignored), so passing
the whole table is fine.

Result: one row per (target, subset) with the columns in RESULT_COLUMNS.
Subsets: all, calving_day, later, first_lact, older, period_1 ... period_10.

Rules:
- Rows with a missing target (476 fat_pct, 362 protein_pct) are skipped.
- A missing prediction where the target is known is an error: fill it, or evaluate on a
  subset (e.g. only later snapshots for a "last test day" baseline).
- The test set's snapshots are earlier in the lactation than the training snapshots.
  Score on test_like_snapshots(train, test) for numbers comparable to the test result.
"""
import numpy as np
import pandas as pd

from src.columns import TARGETS

META_COLUMNS = ["herd_id", "is_calving_day", "parity", "period"]
RESULT_COLUMNS = ["target", "subset", "n", "medae", "mae", "ci_low", "ci_high"]

# Days-in-milk bins for test_like_snapshots: calving day on its own, then 30-day bins.
DIM_BINS = [-0.5, 0.5] + list(np.arange(30.5, 331, 30))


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
    """MEDAE and MAE per target and subset.

    y_true:     DataFrame with target columns (e.g. df[TARGETS], or just df[["milk_kg"]]).
    y_pred:     DataFrame with the same target columns, or an array in the same column order.
    meta:       DataFrame with META_COLUMNS, same rows in the same order.
    breakdowns: False -> only the 'all' subset.
    ci:         True -> add a `level` CI of MEDAE by resampling herds (slow on the full table;
                about a minute per target and subset at 7.7 M rows and n_boot=1000).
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

    masks = subset_masks(meta) if breakdowns else {"all": np.ones(len(meta), dtype=bool)}
    herd = meta["herd_id"].to_numpy() if ci else None

    rows = []
    for t in targets:
        truth = y_true[t].to_numpy(dtype=float)
        pred = y_pred[t].to_numpy(dtype=float)
        known = ~np.isnan(truth)
        n_bad = int(np.isnan(pred[known]).sum())
        if n_bad:
            raise ValueError(f"{t}: {n_bad} predictions are missing where the target is known. "
                             "Fill them or evaluate on a subset.")
        abs_err = np.abs(truth - pred)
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


def test_like_snapshots(train, test, bins=DIM_BINS, seed=42):
    """Rows of `train` for one snapshot per lactation, matched to the test set's DIM distribution.

    Test snapshots are earlier than train snapshots (calving day 20% vs 10%, median DIM 82 vs
    127), so scores on all training rows look better than the test result. Each training
    snapshot gets weight test_share(bin) / train_share(bin), and one snapshot per lactation is
    drawn with probability proportional to its weight. All future periods of the chosen
    snapshot are kept, as in the test set.

    train: needs lact_id and dim (e.g. load_train() or a fold of it).
    test:  needs lact_id and dim (e.g. load_test(columns=["lact_id", "dim"])).
    """
    test_snaps = test[["lact_id", "dim"]].drop_duplicates("lact_id")
    snaps = train[["lact_id", "dim"]].drop_duplicates().reset_index(drop=True)
    n_bins = len(bins) - 1
    test_bin = pd.cut(test_snaps["dim"], bins, labels=False)
    train_bin = pd.cut(snaps["dim"], bins, labels=False)
    if test_bin.isna().any() or train_bin.isna().any():
        raise ValueError("Some dim values fall outside `bins`.")
    test_share = np.bincount(test_bin.astype(int), minlength=n_bins) / len(test_bin)
    train_share = np.bincount(train_bin.astype(int), minlength=n_bins) / len(train_bin)
    ratio = np.divide(test_share, train_share, out=np.zeros(n_bins), where=train_share > 0)
    weight = ratio[train_bin.astype(int).to_numpy()]

    # Weighted draw of one snapshot per lactation: the smallest Exp(1) / weight wins with
    # probability proportional to weight.
    rng = np.random.default_rng(seed)
    with np.errstate(divide="ignore"):
        snaps["_key"] = rng.exponential(size=len(snaps)) / weight
    chosen = snaps.loc[snaps.groupby("lact_id")["_key"].idxmin()]
    chosen = chosen[np.isfinite(chosen["_key"])]

    keep = pd.MultiIndex.from_frame(train[["lact_id", "dim"]]).isin(
        pd.MultiIndex.from_frame(chosen[["lact_id", "dim"]]))
    return train[keep]
