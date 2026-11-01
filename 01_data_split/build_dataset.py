"""Build the team tables from the provider's raw files.

Inputs  (data/):           train_features.parquet, train_targets.parquet,
                           test_features.parquet, sample_submission.csv, columns.csv
Outputs (data/processed/): train_long.parquet, test_long.parquet
Outputs (01_data_split/):  folds.csv, data_dictionary.md, reports/build_report.md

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
    CATEGORICAL, DATES, DROPPED_LEAKS, FEATURES, IDS, REFERENCE, RENAMES, TARGETS,
)

HERE = Path(__file__).resolve().parent
RAW_TARGETS = ["target_milk_kg_day", "target_fat_pct", "target_protein_pct"]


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


# ---------------------------------------------------------------- folds

def make_folds(feat, n_folds, seed):
    """Each herd in exactly one fold; folds balanced by number of lactations.

    Herds are shuffled with the seed (tie-break), then assigned largest first to
    the fold with the fewest lactations so far.
    """
    lact_per_herd = feat.groupby("herd_id")["lact_id"].nunique()
    rng = np.random.default_rng(seed)
    shuffled = lact_per_herd.iloc[rng.permutation(len(lact_per_herd))]
    ordered = shuffled.sort_values(ascending=False, kind="stable")
    totals = np.zeros(n_folds, dtype=np.int64)
    assignment = {}
    for herd, n in ordered.items():
        f = int(np.argmin(totals))
        assignment[herd] = f
        totals[f] += n
    folds = pd.DataFrame({"herd_id": list(assignment), "fold": list(assignment.values())})
    folds["herd_id"] = folds["herd_id"].astype("int64")
    folds["fold"] = folds["fold"].astype("int8")
    return folds.sort_values("herd_id").reset_index(drop=True)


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


def build_test_long(test, sub, bounds):
    """One row per (lact_id, interval) in sample_submission, from each lactation's snapshot row.

    The snapshot is the row with the highest dim of the lactation (the test lactations are
    truncated at their snapshot).
    """
    snap = test.sort_values(["lact_id", "dim"]).groupby("lact_id", as_index=False).tail(1)
    rows = sub[["lact_id", "interval"]].merge(snap, on="lact_id", how="left", validate="many_to_one")
    if rows["dim"].isna().any():
        raise ValueError("sample_submission has lactations that are not in test_features")
    rows = rows.merge(bounds, on="interval", how="left", validate="many_to_one")
    return rows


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


def order_columns(df, with_targets):
    cols = IDS + [c for c in DATES if c in df.columns] + FEATURES
    if with_targets:
        cols += TARGETS + REFERENCE
    unknown = [c for c in df.columns if c not in cols]
    missing = [c for c in cols if c not in df.columns]
    if unknown or missing:
        raise ValueError(f"Unexpected columns: {unknown}; missing columns: {missing}. "
                         "Update src/columns.py and the data dictionary first.")
    return df[cols]


# ---------------------------------------------------------------- data dictionary

def role_of(col):
    for name, group in [("identifier", IDS), ("date", DATES), ("feature", FEATURES),
                        ("target", TARGETS), ("reference", REFERENCE)]:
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
    }
    day0 = train_long["is_calving_day"] == 1
    lines = [
        "# Data dictionary: train_long.parquet / test_long.parquet",
        "",
        "One row = one cow snapshot x one future period (1-10) that has not ended at the snapshot.",
        "`test_long.parquet` has the same columns except targets and reference columns.",
        "",
        "Roles: **feature** = allowed in models (`src.columns.FEATURES`); **target** = what we "
        "predict; **identifier** / **date** = never features; **reference** = future information "
        "for evaluation only, never features.",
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

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (HERE / "reports").mkdir(exist_ok=True)

    print("Loading raw files ...")
    feat = pd.read_parquet(args.data_dir / "train_features.parquet")
    tgt = pd.read_parquet(args.data_dir / "train_targets.parquet")
    test = pd.read_parquet(args.data_dir / "test_features.parquet")
    sub = pd.read_csv(args.data_dir / "sample_submission.csv",
                      usecols=["lact_id", "interval"], dtype={"lact_id": "int64", "interval": "int64"})
    provider_cols = pd.read_csv(args.data_dir / "columns.csv")

    report = ["# Build report", ""]

    def log(line):
        print(line)
        report.append(f"- {line}")

    log(f"train_features: {len(feat):,} rows, {feat['lact_id'].nunique():,} lactations, "
        f"{feat['herd_id'].nunique()} herds")
    log(f"train_targets: {len(tgt):,} rows, {tgt['lact_id'].nunique():,} lactations")
    log(f"test_features: {len(test):,} rows, {test['lact_id'].nunique():,} lactations, "
        f"{test['herd_id'].nunique()} herds")
    log(f"sample_submission: {len(sub):,} rows, {sub['lact_id'].nunique():,} lactations")

    print("Setting dtypes ...")
    feat = compact_dtypes(feat)
    test = compact_dtypes(test)
    tgt = compact_dtypes(tgt, keep_float64=RAW_TARGETS)
    feat, test = align_categories(feat, test, CATEGORICAL)

    print("Making herd folds ...")
    folds = make_folds(feat, args.n_folds, args.seed)
    folds.to_csv(HERE / "folds.csv", index=False, lineterminator="\n")
    per_fold = (feat.merge(folds, on="herd_id")
                .groupby("fold").agg(herds=("herd_id", "nunique"), lactations=("lact_id", "nunique"),
                                     snapshots=("lact_id", "size")))
    log(f"folds.csv: {len(folds)} herds in {args.n_folds} folds (seed {args.seed})")

    print("Reshaping train to snapshot x future period ...")
    bounds = period_bounds(tgt)
    train_long = build_train_long(feat, tgt)
    train_long = train_long.drop(columns=[c for c in DROPPED_LEAKS if c in train_long.columns])
    train_long = train_long.rename(columns=RENAMES)
    train_long = order_columns(train_long, with_targets=True)
    train_long = train_long.sort_values(["lact_id", "dim", "period"]).reset_index(drop=True)
    log(f"train_long: {len(train_long):,} rows x {train_long.shape[1]} columns")

    print("Building test table ...")
    test_long = build_test_long(test, sub, bounds).rename(columns=RENAMES)
    test_long = order_columns(test_long, with_targets=False)
    test_long = test_long.sort_values(["lact_id", "period"]).reset_index(drop=True)
    train_long, test_long = unify_dtypes(train_long, test_long)
    log(f"test_long: {len(test_long):,} rows x {test_long.shape[1]} columns")

    rows_per_fold = train_long.merge(folds, on="herd_id").groupby("fold").size().rename("rows")
    per_fold = per_fold.join(rows_per_fold)
    t = per_fold.reset_index()
    report += ["", "## Folds", "", "| " + " | ".join(t.columns) + " |",
               "| " + " | ".join("---" for _ in t.columns) + " |"]
    report += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]

    print("Saving ...")
    train_long.to_parquet(args.out_dir / "train_long.parquet", index=False)
    test_long.to_parquet(args.out_dir / "test_long.parquet", index=False)
    write_dictionary(train_long, provider_cols, HERE / "data_dictionary.md")
    (HERE / "reports" / "build_report.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    print("Done. Now run: python 01_data_split/check_dataset.py")


if __name__ == "__main__":
    main()
