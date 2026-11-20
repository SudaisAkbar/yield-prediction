"""Check the tables made by build_dataset.py (data v2). Run after the build, from the repo root:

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
    CATEGORICAL, DATES, DROPPED_LEAKS, FEATURES, IDS, REFERENCE, SPLIT_INFO, TARGETS,
)
from src.data import VALID_YEAR  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = REPO_ROOT / "data"
PROCESSED = RAW / "processed"
STRATA = [0, 1, 3, 6, 9]

# Sizes of the provider's v2 files (measured 2026-11-20), to notice a changed delivery.
EXPECTED = {"train_features_v2": 1_987_464, "train_targets_v2": 2_021_500,
            "test_features_v2": 199_263, "test_targets_v2": 284_743}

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


def later_lactation_leaks(earlier, later):
    """Cows with a lactation in `later` set whose parity is higher than one in `earlier` set.

    Partner's rule: lactation n+1 must never be in train while lactation n is in valid/test,
    because n+1's prev_* columns hold n's results. Here `earlier` = valid/test lactations,
    `later` = train lactations; returns the number of such cows.
    """
    m = earlier[["id", "parity"]].merge(later[["id", "parity"]], on="id", suffixes=("_eval", "_train"))
    return int(m.loc[m["parity_train"] > m["parity_eval"], "id"].nunique())


def main():
    feat = pd.read_parquet(RAW / "train_features_v2.parquet")
    tgt = pd.read_parquet(RAW / "train_targets_v2.parquet")
    test = pd.read_parquet(RAW / "test_features_v2.parquet")
    test_tgt = pd.read_parquet(RAW / "test_targets_v2.parquet")
    provider_cols = pd.read_csv(RAW / "columns.csv")
    # The full train table needs several GB of RAM, so only the columns the checks use are loaded.
    train_path = PROCESSED / "train_long.parquet"
    train = pd.read_parquet(train_path, columns=["lact_id", "herd_id", "dim", "dim_end", "period", "parity",
                                                 "n_td_observed", "calving_year", "eval_snapshot"] + TARGETS)
    train_cols = pq.read_schema(train_path).names
    train_sample = pq.ParquetFile(train_path).read_row_group(0).to_pandas()  # for dtypes only
    test_long = pd.read_parquet(PROCESSED / "test_long.parquet")
    extra = []

    # 1. Raw files
    for name, df in [("train_features_v2", feat), ("train_targets_v2", tgt),
                     ("test_features_v2", test), ("test_targets_v2", test_tgt)]:
        check(f"{name} rows = {EXPECTED[name]:,}", len(df) == EXPECTED[name], f"{len(df):,}", level="WARN")
    tr_years = set(feat["calving_date"].dt.year)
    te_years = set(test["calving_date"].dt.year)
    check("train calvings are 2021-2024", tr_years <= {2021, 2022, 2023, 2024}, str(sorted(tr_years)))
    check("test calvings are 2025", te_years == {2025}, str(sorted(te_years)))

    # 2. Split rules (partner, 10 Nov): no lactation in two sets; lactation n+1 never in train
    #    while lactation n is in valid/test.
    tr_l = feat.drop_duplicates("lact_id")[["lact_id", "id", "parity", "calving_date"]]
    te_l = test.drop_duplicates("lact_id")[["lact_id", "id", "parity"]]
    check("no lactation in both train and test", not set(tr_l["lact_id"]) & set(te_l["lact_id"]))
    n = later_lactation_leaks(te_l, tr_l)
    check("test: no cow has a later lactation in train", n == 0, f"{n} cows")
    va = tr_l[tr_l["calving_date"].dt.year == VALID_YEAR]
    fit = tr_l[tr_l["calving_date"].dt.year < VALID_YEAR]
    n = later_lactation_leaks(va, fit)
    check(f"valid ({VALID_YEAR}): no cow has a later lactation in train (< {VALID_YEAR})", n == 0, f"{n} cows")
    check("lact_id = id * 100 + parity", (tr_l["lact_id"] == tr_l["id"] * 100 + tr_l["parity"]).all())
    shared_herds = set(feat["herd_id"]) & set(test["herd_id"])
    shared_cows = set(feat["id"]) & set(test["id"])
    check("train and test share herds and cows (expected in v2: split by year, not by herd)",
          True, f"{len(shared_herds)} herds, {len(shared_cows):,} cows in both", level="WARN")

    # 3. Keys
    check("(lact_id, dim) unique in train_features", not feat.duplicated(["lact_id", "dim"]).any(),
          f"{feat.duplicated(['lact_id', 'dim']).sum()} duplicates")
    n_tgt = tgt.groupby("lact_id").size()
    check("every train lactation has 10 target rows", (n_tgt == 10).all(),
          f"{(n_tgt != 10).sum()} lactations differ")
    check("every feature lactation has targets", set(feat["lact_id"]) <= set(tgt["lact_id"]))

    # 4. Reshape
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
    check("no leak columns", not (set(DROPPED_LEAKS) & (set(train_cols) | set(test_long.columns))))
    check("calving_year matches calving_date",
          (train_sample["calving_year"] == train_sample["calving_date"].dt.year).all()
          and (test_long["calving_year"] == test_long["calving_date"].dt.year).all())

    csv_path = RAW / "train_v2.csv.gz"
    if csv_path.exists():
        print("Cross-checking against train_v2.csv.gz (takes a minute) ...")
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
        check("same (snapshot, period) rows as provider's train_v2.csv.gz", only_ours == 0 and only_csv == 0,
              f"{only_ours:,} only in ours, {only_csv:,} only in csv, {n_csv:,} in csv")
        for t in TARGETS:
            check(f"{t} values equal to train_v2.csv.gz", max_diff[t] < 1e-6 and same_na[t],
                  f"max abs diff {max_diff[t]:.2e}, same missing pattern: {same_na[t]}")
    else:
        check("cross-check against train_v2.csv.gz", False, "train_v2.csv.gz not found", level="SKIP")

    # 5. Missing values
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
    for name, df in [("train_long", train), ("test_long", test_long)]:
        check(f"{name}: no missing milk", df["milk_kg"].notna().all(), f"{df['milk_kg'].isna().sum()}")
        check(f"{name}: missing fat/protein rare", df[["fat_pct", "protein_pct"]].isna().mean().max() < 0.01,
              f"fat {df['fat_pct'].isna().sum():,}, protein {df['protein_pct'].isna().sum():,} rows", level="WARN")

    # 6. Structural missingness and flags
    td_cols = ["td_milk_kg", "td_fat_pct", "td_protein_pct", "cum_milk_to_date", "mean_td_milk_kg"]
    check("calving-day rows have no test-day values", feat.loc[day0, td_cols].isna().all().all())
    check("has_prev_lact = 0 means prev_milk_305 missing",
          feat.loc[feat["has_prev_lact"] == 0, "prev_milk_305"].isna().all())
    check("has_ebv = 0 means spav missing", feat.loc[feat["has_ebv"] == 0, "spav"].isna().all())
    first_with_prev = ((feat["parity"] == 1) & (feat["has_prev_lact"] == 1)).mean()
    older_no_prev = ((feat["parity"] >= 2) & (feat["has_prev_lact"] == 0)).mean()
    check("first-lactation cows have no previous lactation", first_with_prev == 0,
          f"{first_with_prev:.4f} of rows", level="WARN")
    check("older cows usually have a previous lactation", older_no_prev < 0.05,
          f"{older_no_prev:.4f} of rows are parity >= 2 without previous lactation", level="WARN")
    ins0 = (feat.loc[day0, "n_inseminations"] > 0).mean()
    check("n_inseminations is 0 on calving day (else it may count future inseminations)", ins0 == 0,
          f"{ins0:.4f} of calving-day rows have > 0", level="WARN")

    # 7. Features
    check("all FEATURES present in train and test",
          set(FEATURES) <= set(train_cols) and set(FEATURES) <= set(test_long.columns))
    check("FEATURES exclude IDs, dates, split info, targets, reference",
          not set(FEATURES) & set(IDS + DATES + SPLIT_INFO + TARGETS + REFERENCE + DROPPED_LEAKS))
    bad = [c for c in FEATURES + TARGETS if str(train_sample[c].dtype) != str(test_long[c].dtype)]
    check("same dtypes in train and test for every feature and target", not bad, ", ".join(bad))
    bad_cat = [c for c in CATEGORICAL
               if list(train_sample[c].cat.categories) != list(test_long[c].cat.categories)]
    check("same categories in train and test", not bad_cat, ", ".join(bad_cat))

    # 8. Test table
    keys_raw = set(map(tuple, test_tgt[["lact_id", "interval"]].to_numpy()))
    keys_ours = set(map(tuple, test_long[["lact_id", "period"]].to_numpy()))
    check("test_long rows = test_targets_v2 rows", keys_raw == keys_ours and len(test_long) == len(test_tgt),
          f"{len(keys_ours ^ keys_raw):,} differ; {len(test_long):,} rows")
    check("test_long: every period ends after the snapshot", (test_long["dim_end"] > test_long["dim"]).all())
    check("test snapshot = last row of each truncated test lactation",
          (test_long.groupby("lact_id")["dim"].first() == test.groupby("lact_id")["dim"].max()).all())
    snap = test_tgt.drop_duplicates("lact_id").merge(
        test[["lact_id", "dim", "n_td_observed"]], left_on=["lact_id", "snapshot_dim"], right_on=["lact_id", "dim"])
    agree = (snap["observed_test_days"] == snap["n_td_observed"]).mean()
    check("provider's observed_test_days = n_td_observed at the test snapshot", agree == 1,
          f"{agree:.4f} of lactations agree", level="WARN")
    rule = snap[["lact_id", "dim"]].merge(tgt[["interval", "dim_end"]].drop_duplicates(), how="cross")
    rule_n = rule[rule["dim_end"] > rule["dim"]].groupby("lact_id").size()
    raw_n = test_tgt.groupby("lact_id").size()
    agree = rule_n.reindex(raw_n.index).eq(raw_n).mean()
    check("test periods = not-ended periods at the snapshot", agree == 1, f"{agree:.4f} of lactations agree",
          level="WARN")

    # 9. Evaluation snapshots in train
    ev = train[train["eval_snapshot"]]
    ev_snaps = ev[["lact_id", "dim"]].drop_duplicates()
    check("eval_snapshot: at most one snapshot per lactation", not ev_snaps["lact_id"].duplicated().any())
    cover = ev_snaps["lact_id"].nunique() / train["lact_id"].nunique()
    check("eval_snapshot: covers almost every lactation (>= 99%)", cover >= 0.99, f"{cover:.4f}", level="WARN")
    check("eval_snapshot: only at 0, 1, 3, 6 or 9 observed test days",
          ev["n_td_observed"].isin(STRATA).all())
    ev_lact = ev.drop_duplicates("lact_id")
    shares = pd.crosstab(ev_lact["calving_year"], ev_lact["n_td_observed"], normalize="index")
    check("eval_snapshot: each stratum 20% (+/-0.01) in every year", ((shares - 0.2).abs() <= 0.01).all().all(),
          "", level="WARN")

    # 10. Facts for the team
    test_lact = test_long.drop_duplicates("lact_id")
    extra += ["## Facts for the team", ""]
    extra.append(f"- Calving-day share of snapshots: all train snapshots {day0.mean():.3f}; "
                 f"eval snapshots {(ev_lact['n_td_observed'] == 0).mean():.3f}; "
                 f"test {(test_lact['is_calving_day'] == 1).mean():.3f}")
    extra.append(f"- Future periods per lactation: eval snapshots {len(ev) / len(ev_lact):.2f}, "
                 f"test {len(test_long) / len(test_lact):.2f}")
    q = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
    dims = pd.DataFrame({"all train snapshots": feat["dim"].quantile(q).values,
                         "eval snapshots": ev_lact["dim"].quantile(q).values,
                         "test snapshots": test_lact["dim"].quantile(q).values},
                        index=[f"q{int(x*100)}" for x in q])
    extra += ["", "Days in milk at the snapshot (quantiles):", "", md_table(dims.round(0).astype(int)), ""]
    extra += ["Eval snapshots: share of lactations per stratum (observed test days) and calving year:", "",
              md_table(shares.round(3)), ""]
    tstats = pd.concat({"train_long": train[TARGETS].describe(percentiles=[0.5]).T,
                        "test_long": test_long[TARGETS].describe(percentiles=[0.5]).T}).round(2)
    extra += ["Targets:", "", md_table(tstats), ""]
    per_year = (train.groupby("calving_year")
                .agg(herds=("herd_id", "nunique"), lactations=("lact_id", "nunique"), rows=("lact_id", "size"),
                     first_lact_share=("parity", lambda s: round(float((s == 1).mean()), 3)),
                     mean_milk=("milk_kg", lambda s: round(float(s.mean()), 2))))
    extra += ["Training data by calving year:", "", md_table(per_year), ""]

    # Report
    n_fail = sum(r[0] == "FAIL" for r in results)
    n_warn = sum(r[0] == "WARN" for r in results)
    lines = ["# Data checks (data v2)", "", f"{len(results)} checks: {n_fail} FAIL, {n_warn} WARN.", "",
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
