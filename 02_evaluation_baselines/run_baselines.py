"""Score every baseline on the 2024 validation year with src.evaluation.evaluate() and save it.

The baselines that learn something (fit) learn it on split == "train" (calvings 2021-2023).
Every baseline then predicts split == "valid" (calvings 2024) and is scored on the
eval_snapshot rows only: one snapshot per lactation, picked like the 2025 test set.
Scores: FPCM (the partner's main score) and milk, fat and protein, with 95% herd CIs.

Baselines without a value for a row (e.g. last_test_day on calving day) are scored only on
the rows they cover; `coverage` gives that share. For fpcm a row needs all three predictions.

Writes:
    results/baseline_scores.csv    one row per baseline x target x subset
    results/reference_numbers.md   the best baseline per target, the bar models must beat

Run from the repo root:
    python 02_evaluation_baselines/run_baselines.py                               # full data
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
from src.data import VALID_YEAR, load_train  # noqa: E402
from src.evaluation import FPCM, META_COLUMNS, evaluate  # noqa: E402

COLUMNS = list(dict.fromkeys(INPUT_COLUMNS + META_COLUMNS + TARGETS))
RESULTS_DIR = HERE / "results"
EVAL_SET = f"valid_{VALID_YEAR}_eval_snapshot"
SCORE_COLUMNS = ["baseline", "eval_set", "target", "subset", "n", "coverage", "medae", "mae",
                 "ci_low", "ci_high"]
UNITS = {FPCM: "kg/day", "milk_kg": "kg/day", "fat_pct": "percentage points",
         "protein_pct": "percentage points"}


def score_baselines(df, ci=True, n_boot=1000):
    """Fit on split == "train", score every baseline on split == "valid" & eval_snapshot."""
    params = fit(df[df["split"] == "train"])
    va = df[(df["split"] == "valid") & df["eval_snapshot"]]
    results = []
    for name in BASELINES:
        pred = predict(name, va, params)
        has = {t: pred[t].notna().to_numpy() for t in TARGETS}
        covered = {FPCM: has["milk_kg"] & has["fat_pct"] & has["protein_pct"], **has}
        for t, m in covered.items():
            cols = TARGETS if t == FPCM else [t]
            res = evaluate(va.loc[m, cols], pred.loc[m, cols], va.loc[m], ci=ci, n_boot=n_boot)
            res = res[res["target"] == t].assign(baseline=name, eval_set=EVAL_SET,
                                                 coverage=m.mean())
            results.append(res)
    return pd.concat(results, ignore_index=True)[SCORE_COLUMNS]


def fmt(row):
    text = f"{row['medae']:.3f}"
    if pd.notna(row["ci_low"]):
        text += f" ({row['ci_low']:.3f}-{row['ci_high']:.3f})"
    return text


def reference_numbers(results, n_rows, n_herds):
    """Markdown: best full-coverage baseline per target, and its calving-day vs later scores."""
    full = results[(results["subset"] == "all") & (results["coverage"] == 1.0)]
    best = full.loc[full.groupby("target", sort=False)["medae"].idxmin()]

    lines = [
        "# Baseline reference numbers",
        "",
        f"Fit on calvings 2021-2023, scored on the {VALID_YEAR} calvings' `eval_snapshot` rows "
        f"(one snapshot per lactation, picked like the test set): {n_rows:,} rows, {n_herds} herds. "
        "MEDAE in each target's own unit, 95% CI by resampling herds in brackets. "
        "FPCM is the partner's main score.",
        "",
        "## Best baseline per target (models must beat it by at least 10%)",
        "",
        "| Target | Best baseline | MEDAE (95% CI) | Bar for models (-10%) |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in best.iterrows():
        lines.append(f"| {row['target']} ({UNITS[row['target']]}) | {row['baseline']} | "
                     f"{fmt(row)} | < {0.9 * row['medae']:.3f} |")

    lines += ["", "## Calving day vs later snapshots (best baseline per target)", "",
              "| Target | Calving day | With test days |", "| --- | --- | --- |"]
    for _, row in best.iterrows():
        r = results[(results["baseline"] == row["baseline"]) & (results["target"] == row["target"])]
        r = r.set_index("subset")
        lines.append(f"| {row['target']} | {fmt(r.loc['calving_day'])} | {fmt(r.loc['later'])} |")
    lines += ["", "All scores: `baseline_scores.csv`.", ""]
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
    df = load_train(columns=COLUMNS, herd_fraction=args.herd_fraction)
    n_eval = int(((df["split"] == "valid") & df["eval_snapshot"]).sum())
    n_herds = df.loc[df["split"] == "valid", "herd_id"].nunique()
    print(f"loaded {len(df):,} rows; scoring {n_eval:,} eval rows of {VALID_YEAR}, "
          f"{n_herds} herds ({time.time() - t0:.0f} s)")

    results = score_baselines(df, ci=not args.no_ci, n_boot=args.n_boot)
    print(f"scored {len(BASELINES)} baselines ({time.time() - t0:.0f} s)")

    if args.herd_fraction is not None and args.out_dir == RESULTS_DIR:
        print("quick try (--herd-fraction): results not saved, so the full-data files stay")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out_dir / "baseline_scores.csv", index=False, float_format="%.6g")
        (args.out_dir / "reference_numbers.md").write_text(
            reference_numbers(results, n_eval, n_herds), encoding="utf-8")
        print(f"wrote {args.out_dir / 'baseline_scores.csv'} and reference_numbers.md")

    pd.set_option("display.width", 200)
    r = results[results["subset"].isin(["all", "calving_day", "later"])]
    print(f"\nMEDAE on {EVAL_SET}")
    print(r.pivot_table(index="baseline", columns=["target", "subset"], values="medae",
                        sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
