"""Score every baseline on the herd folds with src.evaluation.evaluate() and save the results.

For each fold k, the baselines that learn something (fit) learn it on the other 4 folds and
predict fold k. The out-of-fold predictions of all 5 folds are then scored together on:
    all        every row of the training table
    test_like  one snapshot per lactation, matched to the test set's days in milk
               (the number to compare with the test result; gets the 95% herd CIs)

Baselines without a value for a row (e.g. last_test_day on calving day) are scored only on
the rows they cover; `coverage` gives that share.

Writes:
    results/baseline_scores.csv    one row per baseline x eval_set x target x subset
    results/reference_numbers.md   the best baseline per target and the milk reference numbers

Run from the repo root:
    python 02_evaluation_baselines/run_baselines.py                      # full data, ~10 min
    python 02_evaluation_baselines/run_baselines.py --herd-fraction 0.1 --no-ci   # quick try
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from baselines import BASELINES, INPUT_COLUMNS, fit, predict  # noqa: E402
from src.columns import TARGETS  # noqa: E402
from src.data import load_test, load_train  # noqa: E402
from src.evaluation import META_COLUMNS, evaluate, test_like_snapshots  # noqa: E402

COLUMNS = list(dict.fromkeys(INPUT_COLUMNS + META_COLUMNS + TARGETS + ["dim"]))
RESULTS_DIR = HERE / "results"
SCORE_COLUMNS = ["baseline", "eval_set", "target", "subset", "n", "coverage", "medae", "mae",
                 "ci_low", "ci_high"]
CI_SET = "test_like"  # CIs on all 7.7 M rows would take over an hour
UNITS = {"milk_kg": "kg/day", "fat_pct": "percentage points", "protein_pct": "percentage points"}


def out_of_fold(name, train, fold_params):
    """Predictions of one baseline for every row, each fold predicted from the other folds."""
    pred = np.full((len(train), len(TARGETS)), np.nan)
    fold = train["fold"].to_numpy()
    for k, params in fold_params.items():
        m = fold == k
        pred[m] = predict(name, train.loc[m], params)[TARGETS].to_numpy()
    return pred


def score(name, train, pred, eval_sets, ci, n_boot):
    rows = []
    for set_name, in_set in eval_sets.items():
        for j, t in enumerate(TARGETS):
            m = in_set & ~np.isnan(pred[:, j])
            res = evaluate(train.loc[m, [t]], pd.DataFrame({t: pred[m, j]}), train.loc[m],
                           ci=ci and set_name == CI_SET, n_boot=n_boot)
            res["baseline"] = name
            res["eval_set"] = set_name
            res["coverage"] = m.sum() / in_set.sum()
            rows.append(res)
    return pd.concat(rows, ignore_index=True)[SCORE_COLUMNS]


def fmt(row):
    text = f"{row['medae']:.3f}"
    if pd.notna(row["ci_low"]):
        text += f" (95% CI {row['ci_low']:.3f}-{row['ci_high']:.3f})"
    return text


def reference_numbers(results, n_rows, n_herds):
    """Markdown: best full-coverage baseline per target, and the milk reference numbers."""
    r = results[results["eval_set"] == CI_SET]
    full = r[(r["subset"] == "all") & (r["coverage"] == 1.0)]
    best = full.loc[full.groupby("target", sort=False)["medae"].idxmin()]

    lines = [
        "# Baseline reference numbers",
        "",
        f"Out-of-fold scores (5 herd folds) on the test-matched set: one snapshot per lactation, "
        f"matched to the test set's days in milk. Data: {n_rows:,} rows, {n_herds} herds. "
        "MEDAE in each target's own unit; 95% CI by resampling herds.",
        "",
        "## Best baseline per target (to beat by at least 10%)",
        "",
        "| Target | Best baseline | MEDAE | Target for models (-10%) |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in best.iterrows():
        lines.append(f"| {row['target']} ({UNITS[row['target']]}) | {row['baseline']} | "
                     f"{fmt(row)} | < {0.9 * row['medae']:.3f} |")

    milk_best = best.loc[best["target"] == "milk_kg", "baseline"].iloc[0]
    milk = r[(r["baseline"] == milk_best) & (r["target"] == "milk_kg")].set_index("subset")
    lines += [
        "",
        "## Milk reference numbers for the project plan",
        "",
        f"Best milk baseline: `{milk_best}`.",
        "",
        "| Snapshot | Milk MEDAE (kg/day) |",
        "| --- | --- |",
        f"| calving day (no test days yet) | {fmt(milk.loc['calving_day'])} |",
        f"| with test days | {fmt(milk.loc['later'])} |",
        f"| all | {fmt(milk.loc['all'])} |",
        "",
        "All scores: `baseline_scores.csv`.",
        "",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--herd-fraction", type=float, default=None,
                    help="use only this share of herds (e.g. 0.1) for a quick try")
    ap.add_argument("--no-ci", action="store_true", help="skip the herd-bootstrap CIs (fast)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    t0 = time.time()
    train = load_train(columns=COLUMNS, herd_fraction=args.herd_fraction)
    test = load_test(columns=["lact_id", "dim"])
    n_herds = train["herd_id"].nunique()
    print(f"loaded {len(train):,} rows, {n_herds} herds ({time.time() - t0:.0f} s)")

    test_like = train.index.isin(test_like_snapshots(train, test).index)
    eval_sets = {"all": np.ones(len(train), dtype=bool), "test_like": test_like}
    fold_params = {k: fit(train[train["fold"] != k]) for k in sorted(train["fold"].unique())}

    results = []
    for name in BASELINES:
        pred = out_of_fold(name, train, fold_params)
        results.append(score(name, train, pred, eval_sets, not args.no_ci, args.n_boot))
        print(f"scored {name} ({time.time() - t0:.0f} s)")
    results = pd.concat(results, ignore_index=True)

    if args.herd_fraction is not None and args.out_dir == RESULTS_DIR:
        print("quick try (--herd-fraction): results not saved, so the full-data files stay")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out_dir / "baseline_scores.csv", index=False, float_format="%.6g")
        (args.out_dir / "reference_numbers.md").write_text(
            reference_numbers(results, len(train), n_herds), encoding="utf-8")
        print(f"wrote {args.out_dir / 'baseline_scores.csv'} and reference_numbers.md")

    pd.set_option("display.width", 200)
    r = results[(results["eval_set"] == CI_SET)
                & results["subset"].isin(["all", "calving_day", "later"])]
    print(f"\nMEDAE, eval set '{CI_SET}'")
    print(r.pivot_table(index="baseline", columns=["target", "subset"], values="medae",
                        sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
