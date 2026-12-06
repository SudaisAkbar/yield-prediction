"""New features for the team table: breed groups, changes between test days, and a few ratios.

    from src.features import NEW_FEATURES, add_features, test_day_history

    history = test_day_history(snapshots)   # one row per (lact_id, dim)
    df = add_features(df, history)          # adds the NEW_FEATURES columns, same rows and index

`snapshots` must hold every snapshot of each lactation up to the one being predicted:
- train: the team table itself (load_train), all its snapshots are there.
- test: the provider's data/test_features_v2.parquet. test_long keeps only the last snapshot of
  each lactation, so the test day before it is missing there.

To train with the new features, use MODEL_FEATURES and MODEL_CATEGORICAL instead of
FEATURES and CATEGORICAL: `breed_group` replaces `breed`, the other new columns are added.
"""
import pandas as pd

from src.columns import CATEGORICAL, FEATURES

# Breeds with enough lactations to learn from; every other breed, including breeds that only
# appear in the test set, becomes "other".
BREED_KEEP = ["EHF", "EPK", "EK"]
BREED_GROUPS = BREED_KEEP + ["other"]

TD_CHANGES = {
    "td_milk_kg": "td_milk_change",
    "td_fat_pct": "td_fat_change",
    "td_protein_pct": "td_protein_change",
}

NEW_FEATURES = ["breed_group", *TD_CHANGES.values(), "milk_vs_peak", "days_to_period_mid"]
NEW_CATEGORICAL = ["breed_group"]

# Feature lists for a model with the new features. FEATURES itself stays unchanged, because the
# new columns only exist after add_features().
MODEL_FEATURES = [c for c in FEATURES if c != "breed"] + NEW_FEATURES
MODEL_CATEGORICAL = [c for c in CATEGORICAL if c != "breed"] + NEW_CATEGORICAL


def group_breeds(breed):
    """Breed as a category with the fixed groups BREED_GROUPS. Missing stays missing."""
    values = breed.astype("object")
    grouped = values.where(values.isin(BREED_KEEP) | values.isna(), "other")
    return pd.Series(pd.Categorical(grouped, categories=BREED_GROUPS), index=breed.index)


def test_day_history(snapshots):
    """Change of milk, fat % and protein % since the previous test day, per snapshot.

    Missing on the calving day and on the first test day (no earlier test day), and wherever
    one of the two test-day values is missing.
    """
    cols = ["lact_id", "dim", *TD_CHANGES]
    snaps = (snapshots[cols].drop_duplicates(["lact_id", "dim"])
             .sort_values(["lact_id", "dim"]).reset_index(drop=True))
    previous = snaps.groupby("lact_id")[list(TD_CHANGES)].shift(1)
    history = snaps[["lact_id", "dim"]].copy()
    for td, change in TD_CHANGES.items():
        history[change] = (snaps[td].astype("float64") - previous[td]).astype("float32")
    return history


def add_features(df, history):
    """Return `df` with the NEW_FEATURES columns added. Rows and index are unchanged.

    df:      team table rows (needs lact_id, dim, breed, td_milk_kg, peak_milk_observed,
             dim_start, dim_end).
    history: output of test_day_history() covering every (lact_id, dim) in df.
    """
    keys = pd.MultiIndex.from_frame(history[["lact_id", "dim"]].astype("int64"))
    rows = pd.MultiIndex.from_frame(df[["lact_id", "dim"]].astype("int64"))
    n_missing = int((~rows.isin(keys)).sum())
    if n_missing:
        raise ValueError(f"{n_missing} rows have no snapshot in `history`. "
                         "Build it from all snapshots (for test: data/test_features_v2.parquet).")

    changes = history.set_index(keys).drop(columns=["lact_id", "dim"]).reindex(rows)
    out = df.copy()
    for col in changes.columns:
        out[col] = changes[col].to_numpy()

    out["breed_group"] = group_breeds(out["breed"])
    peak = out["peak_milk_observed"].astype("float64")
    ratio = out["td_milk_kg"].astype("float64") / peak.where(peak > 0)
    out["milk_vs_peak"] = ratio.astype("float32")
    mid = (out["dim_start"].astype("float64") + out["dim_end"].astype("float64")) / 2
    out["days_to_period_mid"] = (mid - out["dim"].astype("float64")).astype("float32")
    return out
