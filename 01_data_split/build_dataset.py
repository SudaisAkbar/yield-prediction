"""Build the team tables from the provider's raw files (data v2: split by calving year).

Inputs  (data/):           train_features_v2.parquet, train_targets_v2.parquet,
                           test_features_v2.parquet, test_targets_v2.parquet, columns.csv
Outputs (data/processed/): train_long.parquet (calvings 2021-2024, with targets)
                           test_long.parquet  (calvings 2025, with targets)
Outputs (01_data_split/):  data_dictionary.md, reports/build_report.md

Run from the repo root:
    python 01_data_split/build_dataset.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.columns import (  # noqa: E402
    CATEGORICAL, DATES, DROPPED_LEAKS, FEATURES, IDS, REFERENCE, RENAMES, SPLIT_INFO, TARGETS,
)

HERE = Path(__file__).resolve().parent
RAW_TARGETS = ["target_milk_kg_day", "target_fat_pct", "target_protein_pct"]

# The provider's test set has one snapshot per lactation, taken after 0, 1, 3, 6 or 9 observed
# test days, 20% of lactations each. eval_snapshot copies this design on the training data.
TEST_STRATA = [0, 1, 3, 6, 9]


# ---------------------------------------------------------------- loading + dtypes

def compact_dtypes(df, keep_float64=()):
    """Smallest safe dtypes. Missing values stay missing (nullable ints become float32)."""
    out = {}
    for col in df.columns:
        s = df[col]
        if col in IDS:
            out[col] = s.astype("int64")
        elif col in DATES or pd.api.types.is_datetime64_any_dtype(s):
            out[col] = s
        elif col in keep_float64:
            out[col] = s.astype("float64")
        elif isinstance(s.dtype, pd.CategoricalDtype):
            out[col] = s
        elif pd.api.types.is_bool_dtype(s):
            out[col] = s.astype("float32") if s.isna().any() else s.astype("bool")
        elif pd.api.types.is_integer_dtype(s):
            if s.isna().any():
                out[col] = s.astype("float32")
            else:
                out[col] = pd.to_numeric(s.astype("int64"), downcast="integer")
        elif pd.api.types.is_float_dtype(s):
            out[col] = s.astype("float32")
        else:  # text columns (breed, lactation_status, ...)
            out[col] = s.astype("category")
    return pd.DataFrame(out, index=df.index)


def align_categories(train, test, cols):
    """Give each categorical column the same categories (same codes) in train and test."""
    for col in cols:
        tr, te = train[col], test[col]
        ordered = isinstance(tr.dtype, pd.CategoricalDtype) and tr.cat.ordered
        if ordered:
            cats = list(tr.cat.categories)
            cats += [c for c in pd.unique(te.dropna()) if c not in cats]
        else:
            cats = sorted(set(tr.dropna().astype(str)) | set(te.dropna().astype(str)))
        dtype = pd.CategoricalDtype(cats, ordered=ordered)
        for df in (train, test):
            before = df[col].isna().sum()
            vals = df[col].astype("object")
            if not ordered:
                vals = vals.where(vals.isna(), vals.astype(str))
            df[col] = pd.Categorical(vals, dtype=dtype)
            if df[col].isna().sum() != before:
                raise ValueError(f"Category alignment created missing values in {col}")
    return train, test


# ---------------------------------------------------------------- evaluation snapshots

def pick_eval_snapshots(feat, seed, strata=TEST_STRATA):
    """One snapshot per lactation, chosen like the provider's test set.

    Per calving year, every lactation gets one stratum k (observed test days), with equal
    shares per stratum, and its snapshot with n_td_observed == k is picked. Strata are filled
    from the largest k down, because fewer lactations reach 9 test days than 1. A lactation
    that fits no stratum that still needs lactations is left out.
    Returns a DataFrame with lact_id, dim.
    """
    rng = np.random.default_rng(seed)
    have = feat[["lact_id", "n_td_observed", "dim"]]
    year = feat.drop_duplicates("lact_id").set_index("lact_id")["calving_date"].dt.year
    picked = []
    for y in sorted(year.unique()):
        lacts = year.index[year == y].to_numpy()
        lacts = lacts[rng.permutation(len(lacts))]
        quota = len(lacts) // len(strata)
        used = set()
        for k in sorted(strata, reverse=True):
            eligible = set(have.loc[have["n_td_observed"] == k, "lact_id"])
            chosen = [lact for lact in lacts if lact in eligible and lact not in used][:quota]
            used.update(chosen)
            picked.append(have[(have["n_td_observed"] == k) & have["lact_id"].isin(chosen)])
    out = pd.concat(picked)[["lact_id", "dim"]]
    if out["lact_id"].duplicated().any():
        raise ValueError("A lactation got two evaluation snapshots")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- reshape

def period_bounds(tgt):
    """interval -> dim_start, dim_end, days. Must be identical for every lactation."""
    g = tgt.groupby("interval")[["dim_start", "dim_end", "days"]]
    if (g.nunique() > 1).any().any():
        raise ValueError("Interval boundaries differ between lactations")
    return g.first().reset_index()


def build_train_long(feat, tgt):
    """One row per snapshot x future period whose dim_end is after the snapshot's dim."""
    snap = pd.DataFrame({
        "lact_id": feat["lact_id"].to_numpy(),
        "dim": feat["dim"].to_numpy(),
        "snap_row": np.arange(len(feat), dtype=np.int64),
    })
    keys = pd.DataFrame({
        "lact_id": tgt["lact_id"].to_numpy(),
        "dim_end": tgt["dim_end"].to_numpy(),
        "tgt_row": np.arange(len(tgt), dtype=np.int64),
    })
    pairs = snap.merge(keys, on="lact_id", how="inner")
    pairs = pairs[pairs["dim_end"] > pairs["dim"]]
    left = feat.iloc[pairs["snap_row"].to_numpy()].reset_index(drop=True)
    right = tgt.drop(columns=["lact_id"]).iloc[pairs["tgt_row"].to_numpy()].reset_index(drop=True)
    return pd.concat([left, right], axis=1)


def build_test_long(test, test_tgt, bounds):
    """One row per (lact_id, interval) in the provider's test targets, with the features of
    the lactation's snapshot (snapshot_dim). The test lactations are truncated at their
    snapshot, so it is also the lactation's row with the highest dim.
    """
    keys = test_tgt.rename(columns={"snapshot_dim": "dim"}).drop(columns=["observed_test_days", "days"])
    rows = keys.merge(test, on=["lact_id", "dim"], how="left", validate="many_to_one")
    if rows["herd_id"].isna().any():
        raise ValueError("test targets have snapshots that are not in test_features")
    return rows.merge(bounds, on="interval", how="left", validate="many_to_one")


def unify_dtypes(train_long, test_long):
    """Same dtype for every shared column, so a model sees identical inputs in train and test."""
    for col in test_long.columns:
        if col not in train_long.columns:
            continue
        a, b = train_long[col], test_long[col]
        if str(a.dtype) == str(b.dtype) or isinstance(a.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_datetime64_any_dtype(a):
            test_long[col] = b.astype(a.dtype)
        elif pd.api.types.is_integer_dtype(a) and pd.api.types.is_integer_dtype(b):
            t = np.promote_types(a.dtype, b.dtype)
            train_long[col], test_long[col] = a.astype(t), b.astype(t)
        elif pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            train_long[col], test_long[col] = a.astype("float32"), b.astype("float32")
        else:
            raise TypeError(f"Cannot unify dtypes of {col}: {a.dtype} vs {b.dtype}")
    return train_long, test_long


def order_columns(df, with_reference):
    cols = IDS + [c for c in DATES if c in df.columns] + SPLIT_INFO + FEATURES + TARGETS
    if with_reference:
        cols += REFERENCE
    unknown = [c for c in df.columns if c not in cols]
    missing = [c for c in cols if c not in df.columns]
    if unknown or missing:
        raise ValueError(f"Unexpected columns: {unknown}; missing columns: {missing}. "
                         "Update src/columns.py and the data dictionary first.")
    return df[cols]


# ---------------------------------------------------------------- data dictionary

def role_of(col):
    for name, group in [("identifier", IDS), ("date", DATES), ("split", SPLIT_INFO),
                        ("feature", FEATURES), ("target", TARGETS), ("reference", REFERENCE)]:
        if col in group:
            return name
    return "?"


def write_dictionary(train_long, provider_cols, path):
    inverse = {v: k for k, v in RENAMES.items()}
    defs = provider_cols.drop_duplicates("column").set_index("column")["definition"]
    extra = {
        "milk_kg": "mean daily milk yield in the period (kg/day)",
        "fat_pct": "milk-weighted fat % in the period (fat kg / milk kg x 100)",
        "protein_pct": "milk-weighted protein % in the period",
        "calving_year": "year of calving_date: 2021-2024 in train, 2025 in test",
        "eval_snapshot": "True on the one snapshot per lactation chosen like the test set "
                         "(0, 1, 3, 6 or 9 test days observed, 20% each); always True in test",
    }
    day0 = train_long["is_calving_day"] == 1
    lines = [
        "# Data dictionary: train_long.parquet / test_long.parquet (data v2)",
        "",
        "One row = one cow snapshot x one future period (1-10) that has not ended at the snapshot.",
        "`test_long.parquet` has the same columns except the reference columns (it has targets).",
        "",
        "Roles: **feature** = allowed in models (`src.columns.FEATURES`); **target** = what we "
        "predict; **identifier** / **date** / **split** = never features; **reference** = future "
        "information for evaluation only, never features.",
        "",
        "Missing values are kept as missing (NaN), never filled with 0.",
        "",
        "| Column | Provider name | Role | dtype | Missing (all rows) | Missing (calving-day rows) | Meaning |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for col in train_long.columns:
        src = inverse.get(col, col)
        meaning = extra.get(col, defs.get(src, ""))
        s = train_long[col]
        lines.append(
            f"| `{col}` | `{src}` | {role_of(col)} | {s.dtype} | {s.isna().mean():.4f} | "
            f"{s[day0].isna().mean():.4f} | {meaning} |"
        )
    lines += ["", "Columns dropped from the provider's targets file because they are future "
              "information: " + ", ".join(f"`{c}`" for c in DROPPED_LEAKS) + "."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- main

def md_rows(t):
    t = t.reset_index()
    return (["| " + " | ".join(map(str, t.columns)) + " |", "| " + " | ".join("---" for _ in t.columns) + " |"]
            + ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)])


def per_year(df):
    g = df.groupby("calving_year")
    t = g.agg(lactations=("lact_id", "nunique"), herds=("herd_id", "nunique"), rows=("lact_id", "size"))
    e = df[df["eval_snapshot"]]
    t["eval_lactations"] = e.groupby("calving_year")["lact_id"].nunique()
    t["eval_rows"] = e.groupby("calving_year").size()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (HERE / "reports").mkdir(exist_ok=True)

    print("Loading raw files ...")
    feat = pd.read_parquet(args.data_dir / "train_features_v2.parquet")
    tgt = pd.read_parquet(args.data_dir / "train_targets_v2.parquet")
    test = pd.read_parquet(args.data_dir / "test_features_v2.parquet")
    test_tgt = pd.read_parquet(args.data_dir / "test_targets_v2.parquet")
    provider_cols = pd.read_csv(args.data_dir / "columns.csv")

    report = ["# Build report (data v2)", ""]

    def log(line):
        print(line)
        report.append(f"- {line}")

    for name, df in [("train_features_v2", feat), ("test_features_v2", test)]:
        years = df.drop_duplicates("lact_id")["calving_date"].dt.year.value_counts().sort_index()
        log(f"{name}: {len(df):,} rows, {df['lact_id'].nunique():,} lactations, "
            f"{df['herd_id'].nunique()} herds; lactations by calving year: "
            + ", ".join(f"{y}: {n:,}" for y, n in years.items()))
    log(f"train_targets_v2: {len(tgt):,} rows, {tgt['lact_id'].nunique():,} lactations")
    log(f"test_targets_v2: {len(test_tgt):,} rows, {test_tgt['lact_id'].nunique():,} lactations")

    print("Setting dtypes ...")
    feat = compact_dtypes(feat)
    test = compact_dtypes(test)
    tgt = compact_dtypes(tgt, keep_float64=RAW_TARGETS)
    test_tgt = compact_dtypes(test_tgt, keep_float64=RAW_TARGETS)
    feat, test = align_categories(feat, test, CATEGORICAL)

    print("Picking evaluation snapshots ...")
    ev = pick_eval_snapshots(feat, args.seed)
    ev["eval_snapshot"] = True

    print("Reshaping train to snapshot x future period ...")
    bounds = period_bounds(tgt)
    train_long = build_train_long(feat, tgt)
    del feat, tgt
    train_long = train_long.drop(columns=[c for c in DROPPED_LEAKS if c in train_long.columns])
    train_long = train_long.merge(ev, on=["lact_id", "dim"], how="left")
    train_long["eval_snapshot"] = train_long["eval_snapshot"].fillna(False).astype(bool)
    train_long["calving_year"] = train_long["calving_date"].dt.year.astype("int16")
    train_long = order_columns(train_long.rename(columns=RENAMES), with_reference=True)
    train_long = train_long.sort_values(["lact_id", "dim", "period"]).reset_index(drop=True)
    log(f"train_long: {len(train_long):,} rows x {train_long.shape[1]} columns")

    print("Building test table ...")
    test_long = build_test_long(test, test_tgt, bounds)
    test_long["eval_snapshot"] = True
    test_long["calving_year"] = test_long["calving_date"].dt.year.astype("int16")
    test_long = order_columns(test_long.rename(columns=RENAMES), with_reference=False)
    test_long = test_long.sort_values(["lact_id", "period"]).reset_index(drop=True)
    train_long, test_long = unify_dtypes(train_long, test_long)
    log(f"test_long: {len(test_long):,} rows x {test_long.shape[1]} columns")

    t = pd.concat([per_year(train_long).assign(table="train_long"),
                   per_year(test_long).assign(table="test_long")])
    report += ["", "## By calving year", "",
               "Default split (`load_train()`): train = 2021-2023, valid = 2024. Test = 2025.", ""]
    report += md_rows(t)

    print("Saving ...")
    train_long.to_parquet(args.out_dir / "train_long.parquet", index=False)
    test_long.to_parquet(args.out_dir / "test_long.parquet", index=False)
    write_dictionary(train_long, provider_cols, HERE / "data_dictionary.md")
    (HERE / "reports" / "build_report.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    print("Done. Now run: python 01_data_split/check_dataset.py")


if __name__ == "__main__":
    main()
