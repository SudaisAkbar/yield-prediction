"""Check the tables made by build_dataset.py. Run after the build, from the repo root:

    python 01_data_split/check_dataset.py

Writes 01_data_split/reports/data_checks.md and exits with code 1 if any check FAILs.
WARN = worth knowing, not wrong by itself. SKIP = input file not found.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.columns import (  # noqa: E402
    CATEGORICAL, DATES, DROPPED_LEAKS, FEATURES, IDS, REFERENCE, TARGETS,
)
from src.data import load_folds  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = REPO_ROOT / "data"
PROCESSED = RAW / "processed"

# Numbers stated in the provider's README.
EXPECTED = {"train_features_rows": 1_254_277, "train_targets_rows": 1_280_120,
            "test_rows": 72_064, "train_herds": 199, "test_herds": 50}

results = []


def check(name, ok, detail="", level="FAIL"):
    status = "PASS" if ok else level
    results.append((status, name, detail))
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))


def md_table(df):
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def main():
    feat = pd.read_parquet(RAW / "train_features.parquet")
    tgt = pd.read_parquet(RAW / "train_targets.parquet")
    test = pd.read_parquet(RAW / "test_features.parquet")
    sub = pd.read_csv(RAW / "sample_submission.csv")
    provider_cols = pd.read_csv(RAW / "columns.csv")
    # The full train table needs several GB of RAM, so only the columns the checks use are loaded.
    train_path = PROCESSED / "train_long.parquet"
    train = pd.read_parquet(train_path, columns=["lact_id", "herd_id", "dim", "dim_end", "period",
                                                 "parity"] + TARGETS)
    train_cols = pq.read_schema(train_path).names
    train_sample = pq.ParquetFile(train_path).read_row_group(0).to_pandas()  # for dtypes only
    test_long = pd.read_parquet(PROCESSED / "test_long.parquet")
    folds = load_folds()
    extra = []

    # 1. Raw files match the provider's README
    check("train_features rows = README", len(feat) == EXPECTED["train_features_rows"],
          f"{len(feat):,}", level="WARN")
    check("train_targets rows = README", len(tgt) == EXPECTED["train_targets_rows"],
          f"{len(tgt):,}", level="WARN")
    check("test_features rows = README", len(test) == EXPECTED["test_rows"], f"{len(test):,}", level="WARN")
    check("train herds = 199", feat["herd_id"].nunique() == EXPECTED["train_herds"],
          f"{feat['herd_id'].nunique()}", level="WARN")
    check("test herds = 50", test["herd_id"].nunique() == EXPECTED["test_herds"],
          f"{test['herd_id'].nunique()}", level="WARN")

    # 2. Herd split between train and test
    overlap = set(feat["herd_id"]) & set(test["herd_id"])
    check("no herd in both train and test", not overlap, f"{len(overlap)} shared herds")

    # 3. Folds
    fold_herds = folds["herd_id"]
    check("each herd in exactly one fold", fold_herds.is_unique, f"{fold_herds.duplicated().sum()} duplicates")
    check("every train herd has a fold", set(feat["herd_id"]) == set(fold_herds),
          f"{len(set(feat['herd_id']) - set(fold_herds))} herds without fold")
    check("no test herd in the folds", not (set(fold_herds) & set(test["herd_id"])))
    lact_fold = feat[["lact_id", "herd_id"]].drop_duplicates().merge(folds, on="herd_id")
    check("each lactation in exactly one fold", lact_fold.groupby("lact_id")["fold"].nunique().max() == 1)

    # 4. Keys
    check("(lact_id, dim) unique in train_features", not feat.duplicated(["lact_id", "dim"]).any(),
          f"{feat.duplicated(['lact_id', 'dim']).sum()} duplicates")
    n_tgt = tgt.groupby("lact_id").size()
    check("every train lactation has 10 target rows", (n_tgt == 10).all(),
          f"{(n_tgt != 10).sum()} lactations differ")
    check("every feature lactation has targets", set(feat["lact_id"]) <= set(tgt["lact_id"]))

    # 5. Reshape
    check("train_long: every period ends after the snapshot", (train["dim_end"] > train["dim"]).all())
    check("train_long: no duplicate (lact_id, dim, period)",
          not train.duplicated(["lact_id", "dim", "period"]).any())
    n_snap = train[["lact_id", "dim"]].drop_duplicates().shape[0]
    check("train_long: every snapshot kept (has at least one future period)", n_snap == len(feat),
          f"{n_snap:,} of {len(feat):,}")
    expected_rows = (feat[["lact_id", "dim"]]
                     .merge(tgt[["lact_id", "dim_end"]], on="lact_id")
                     .query("dim_end > dim").shape[0])
    check("train_long: row count = snapshot x not-ended periods", len(train) == expected_rows,
          f"{len(train):,} vs {expected_rows:,}")
    check("train_long: no leak columns", not (set(DROPPED_LEAKS) & set(train_cols)))

    csv_path = RAW / "train.csv.gz"
    if csv_path.exists():
        print("Cross-checking against train.csv.gz (takes a minute) ...")
        raw_names = {"milk_kg": "target_milk_kg_day", "fat_pct": "target_fat_pct",
                     "protein_pct": "target_protein_pct"}
        wide_cols = [f"{raw_names[t]}_i{i}" for t in TARGETS for i in range(1, 11)]
        wide = pd.read_csv(csv_path, usecols=["lact_id", "dim"] + wide_cols,
                           dtype={c: "float64" for c in wide_cols})
        only_ours = only_csv = n_csv = 0
        max_diff = {t: 0.0 for t in TARGETS}
        same_na = {t: True for t in TARGETS}
        for i in range(1, 11):  # one period at a time to keep memory low
            p = wide[["lact_id", "dim"] + [f"{raw_names[t]}_i{i}" for t in TARGETS]]
            p.columns = ["lact_id", "dim"] + TARGETS
            p = p[p["milk_kg"].notna()]
            n_csv += len(p)
            ours = train.loc[train["period"] == i, ["lact_id", "dim"] + TARGETS]
            m = ours.merge(p, on=["lact_id", "dim"], how="outer", suffixes=("", "_csv"), indicator=True)
            only_ours += int((m["_merge"] == "left_only").sum())
            only_csv += int((m["_merge"] == "right_only").sum())
            both = m[m["_merge"] == "both"]
            for t in TARGETS:
                d = (both[t] - both[f"{t}_csv"]).abs().max()
                max_diff[t] = max(max_diff[t], 0.0 if pd.isna(d) else float(d))
                same_na[t] &= bool((both[t].isna() == both[f"{t}_csv"].isna()).all())
        del wide
        check("same (snapshot, period) rows as provider's train.csv.gz", only_ours == 0 and only_csv == 0,
              f"{only_ours:,} only in ours, {only_csv:,} only in csv, {n_csv:,} in csv")
        for t in TARGETS:
            check(f"{t} values equal to train.csv.gz", max_diff[t] < 1e-6 and same_na[t],
                  f"max abs diff {max_diff[t]:.2e}, same missing pattern: {same_na[t]}")
    else:
        check("cross-check against train.csv.gz", False, "train.csv.gz not found", level="SKIP")

    # 6. Missing values. The provider's columns.csv gives missing_share (non-calving rows) and
    # missing_share_day0 (calving rows); for some columns these do not match the delivered files.
    pc = provider_cols[provider_cols["table"] == "features"].drop_duplicates("column").set_index("column")
    day0 = feat["is_day0"] == 1
    worst = []
    for col in pc.index:
        if col in feat.columns:
            d = max(abs(feat.loc[~day0, col].isna().mean() - float(pc.loc[col, "missing_share"])),
                    abs(feat.loc[day0, col].isna().mean() - float(pc.loc[col, "missing_share_day0"])))
            if d > 0.005:
                worst.append(f"{col} (off by {d:.3f})")
    check("missing shares match provider's columns.csv (+/-0.005); our data_dictionary.md uses "
          "shares computed from the files", not worst, ", ".join(worst), level="WARN")
    test_snap = test.sort_values("dim").groupby("lact_id").tail(1)
    shift = []
    for col in ["prev_milk_305", "prev_peak_milk", "herd_avg_milk_305", "herd_avg_fat_pct", "spav"]:
        d = abs(feat[col].isna().mean() - test_snap[col].isna().mean())
        if d > 0.02:
            shift.append(f"{col} ({d:.3f})")
    check("train and test have similar missing shares (+/-0.02)", not shift, ", ".join(shift), level="WARN")
    check("targets: no missing milk", train["milk_kg"].notna().all(), f"{train['milk_kg'].isna().sum()}")
    check("targets: missing fat/protein rare", train[["fat_pct", "protein_pct"]].isna().mean().max() < 0.01,
          f"fat {train['fat_pct'].isna().sum():,}, protein {train['protein_pct'].isna().sum():,} rows",
          level="WARN")

    # 7. Structural missingness and flags
    day0 = feat["is_day0"] == 1
    td_cols = ["td_milk_kg", "td_fat_pct", "td_protein_pct", "cum_milk_to_date", "mean_td_milk_kg"]
    check("calving-day rows have no test-day values", feat.loc[day0, td_cols].isna().all().all())
    check("has_prev_lact = 0 means prev_milk_305 missing",
          feat.loc[feat["has_prev_lact"] == 0, "prev_milk_305"].isna().all())
    check("has_ebv = 0 means spav missing", feat.loc[feat["has_ebv"] == 0, "spav"].isna().all())
    older_no_prev = ((feat["parity"] >= 2) & (feat["has_prev_lact"] == 0)).mean()
    first_with_prev = ((feat["parity"] == 1) & (feat["has_prev_lact"] == 1)).mean()
    check("first-lactation cows have no previous lactation", first_with_prev == 0,
          f"{first_with_prev:.4f} of rows", level="WARN")
    check("older cows usually have a previous lactation", older_no_prev < 0.05,
          f"{older_no_prev:.4f} of rows are parity >= 2 without previous lactation", level="WARN")
    ins0 = (feat.loc[day0, "n_inseminations"] > 0).mean()
    check("n_inseminations is 0 on calving day (else it may count future inseminations)", ins0 == 0,
          f"{ins0:.4f} of calving-day rows have > 0", level="WARN")

    # 8. Features
    check("all FEATURES present in train and test",
          set(FEATURES) <= set(train_cols) and set(FEATURES) <= set(test_long.columns))
    check("FEATURES exclude IDs, dates, targets, reference",
          not set(FEATURES) & set(IDS + DATES + TARGETS + REFERENCE + DROPPED_LEAKS))
    bad = [c for c in FEATURES if str(train_sample[c].dtype) != str(test_long[c].dtype)]
    check("same dtypes in train and test for every feature", not bad, ", ".join(bad))
    bad_cat = [c for c in CATEGORICAL
               if list(train_sample[c].cat.categories) != list(test_long[c].cat.categories)]
    check("same categories in train and test", not bad_cat, ", ".join(bad_cat))

    # 9. Test table vs sample_submission
    keys_sub = set(map(tuple, sub[["lact_id", "interval"]].to_numpy()))
    keys_ours = set(map(tuple, test_long[["lact_id", "period"]].to_numpy()))
    check("test_long rows = sample_submission rows", keys_sub == keys_ours,
          f"{len(keys_ours ^ keys_sub):,} differ; {len(test_long):,} rows")
    check("test_long: every period ends after the snapshot", (test_long["dim_end"] > test_long["dim"]).all())
    snap = test.sort_values("dim").groupby("lact_id").tail(1)
    rule = snap[["lact_id", "dim"]].merge(tgt[["interval", "dim_end"]].drop_duplicates(), how="cross")
    rule_n = rule[rule["dim_end"] > rule["dim"]].groupby("lact_id").size()
    sub_n = sub.groupby("lact_id").size()
    agree = rule_n.reindex(sub_n.index).eq(sub_n).mean()
    check("sample_submission periods = not-ended periods at the last test row", agree == 1,
          f"{agree:.4f} of lactations agree", level="WARN")
    rows_per_lact = test.groupby("lact_id").size()

    # 10. Facts for the team
    extra += ["## Facts for the team", ""]
    extra.append(f"- Test rows per lactation: min {rows_per_lact.min()}, median "
                 f"{rows_per_lact.median():.0f}, max {rows_per_lact.max()}")
    extra.append(f"- Calving-day share of snapshots: train {feat['is_day0'].mean():.3f}, "
                 f"test {snap['is_day0'].mean():.3f}")
    q = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    dims = pd.DataFrame({"train snapshots": feat["dim"].quantile(q).values,
                         "test snapshots": snap["dim"].quantile(q).values}, index=[f"q{int(x*100)}" for x in q])
    extra += ["", "Days in milk at the snapshot (quantiles):", "", md_table(dims.round(0).astype(int)), ""]
    tstats = train[TARGETS].describe(percentiles=[0.01, 0.5, 0.99]).T.round(2)
    extra += ["Targets in train_long:", "", md_table(tstats), ""]
    parity = pd.crosstab(feat["parity"].clip(upper=4), feat["has_prev_lact"])
    parity.index = [("4+" if p == 4 else str(p)) for p in parity.index]
    extra += ["Snapshots by parity (4 = 4+) and has_prev_lact:", "", md_table(parity), ""]
    per_fold = (train.merge(folds, on="herd_id").groupby("fold")
                .agg(herds=("herd_id", "nunique"), lactations=("lact_id", "nunique"), rows=("lact_id", "size"),
                     first_lact_share=("parity", lambda s: round(float((s == 1).mean()), 3)),
                     mean_milk=("milk_kg", lambda s: round(float(s.mean()), 2))))
    extra += ["Folds:", "", md_table(per_fold), ""]

    # Report
    n_fail = sum(r[0] == "FAIL" for r in results)
    n_warn = sum(r[0] == "WARN" for r in results)
    lines = ["# Data checks", "", f"{len(results)} checks: {n_fail} FAIL, {n_warn} WARN.", "",
             "| Status | Check | Detail |", "| --- | --- | --- |"]
    lines += [f"| {s} | {n} | {d} |" for s, n, d in results]
    lines += [""] + extra
    out = HERE / "reports" / "data_checks.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\n{n_fail} FAIL, {n_warn} WARN. Report: {out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
