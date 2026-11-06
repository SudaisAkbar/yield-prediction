"""Score every baseline on the herd folds with src.evaluation.evaluate().

For each fold k, the baselines that learn something (fit) learn it on the other 4 folds and
predict fold k. The out-of-fold predictions of all 5 folds are then scored together on:
    all        every row of the training table
    test_like  one snapshot per lactation, matched to the test set's days in milk
               (the number to compare with the test result)

Baselines without a value for a row (e.g. last_test_day on calving day) are scored only on
the rows they cover; `coverage` gives that share.

Run from the repo root:
    python 02_evaluation_baselines/run_baselines.py                      # full data
    python 02_evaluation_baselines/run_baselines.py --herd-fraction 0.1  # quick try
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
                           ci=ci, n_boot=n_boot)
            res.insert(0, "eval_set", set_name)
            res.insert(0, "baseline", name)
            res["coverage"] = m.sum() / in_set.sum()
            rows.append(res)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--herd-fraction", type=float, default=None,
                    help="use only this share of herds (e.g. 0.1) for a quick try")
    ap.add_argument("--ci", action="store_true", help="add herd-bootstrap 95%% CIs (slow)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    train = load_train(columns=COLUMNS, herd_fraction=args.herd_fraction)
    test = load_test(columns=["lact_id", "dim"])
    print(f"loaded {len(train):,} rows, {train['herd_id'].nunique()} herds "
          f"({time.time() - t0:.0f} s)")

    test_like = train.index.isin(test_like_snapshots(train, test).index)
    eval_sets = {"all": np.ones(len(train), dtype=bool), "test_like": test_like}
    fold_params = {k: fit(train[train["fold"] != k]) for k in sorted(train["fold"].unique())}

    results = []
    for name in BASELINES:
        pred = out_of_fold(name, train, fold_params)
        results.append(score(name, train, pred, eval_sets, args.ci, args.n_boot))
        print(f"scored {name} ({time.time() - t0:.0f} s)")
    results = pd.concat(results, ignore_index=True)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for set_name in eval_sets:
        r = results[(results["eval_set"] == set_name)
                    & results["subset"].isin(["all", "calving_day", "later"])]
        table = r.pivot_table(index="baseline", columns=["target", "subset"], values="medae",
                              sort=False)
        cov = r[r["subset"] == "all"].pivot_table(index="baseline", columns="target",
                                                  values="coverage", sort=False)
        print(f"\nMEDAE, eval set '{set_name}'")
        print(table.round(3).to_string())
        print(f"\ncoverage (share of rows with a prediction), eval set '{set_name}'")
        print(cov.round(3).to_string())
    return results


if __name__ == "__main__":
    main()
