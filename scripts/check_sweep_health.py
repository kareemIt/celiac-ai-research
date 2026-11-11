"""Integrity of a sweep's outputs: completeness, failed fits, numerical errors, GPU memory.

Run after (or during) a sweep. It answers the questions a long unattended job raises, and it exits
non-zero if anything it finds would make the results misleading rather than merely incomplete:

  completeness   every entrant x protocol cell present, with the fold count the splits file says
                 that protocol has. A missing cell is incompleteness; a cell with the wrong number
                 of folds is a silent partial result, which is worse.
  numerics       NaN or out-of-range metrics, and whether each NaN is explained by a test fold
                 holding a single class (where AUROC is genuinely undefined) rather than a failure.
  predictions    every scored cell has predictions, one row per test molecule, probabilities inside
                 [0, 1] and no NaNs, and no duplicated (model, split, seed, smiles) rows.
  memory         peak GPU memory per entrant, to see how close the run came to the card.

Usage: python scripts/check_sweep_health.py [--target tg2v2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_sota import paths  # noqa: E402

KEY = ["model", "split", "seed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2v2")
    a = ap.parse_args()
    splits_path, metrics_path, preds_path = paths(a.target)
    problems, notes = [], []

    splits = pd.read_csv(ROOT / splits_path, low_memory=False)
    expected = splits.groupby("split_kind").seed.nunique().to_dict()
    met = pd.read_csv(ROOT / metrics_path)
    print(f"{metrics_path}: {len(met)} rows, {met.model.nunique()} entrants, "
          f"{met.split.nunique()} protocols")

    # --- completeness ---------------------------------------------------------------------
    print("\nfolds per entrant and protocol (expected in brackets):")
    grid = met.groupby(["model", "split"]).size().unstack(fill_value=0)
    print(grid.to_string())
    print("  expected: " + ", ".join(f"{k} {v}" for k, v in sorted(expected.items())))
    for model in grid.index:
        for split in grid.columns:
            got, want = int(grid.loc[model, split]), expected.get(split)
            if want and 0 < got < want:
                problems.append(f"{model}/{split} has {got} of {want} folds (partial cell)")
            elif want and got == 0:
                notes.append(f"{model}/{split} not run")
    for split in set(expected) - set(grid.columns):
        notes.append(f"{split} not run by any entrant ({expected[split]} folds exported)")

    # --- numerics -------------------------------------------------------------------------
    single_class = set()
    for (kind, seed), g in splits.groupby(["split_kind", "seed"]):
        te = g[g.fold == "test"]
        if te.y.nunique() < 2:
            single_class.add((kind, int(seed)))
    for metric in ("auroc", "auprc", "brier", "mcc"):
        if metric not in met:
            continue
        bad = met[met[metric].isna()]
        for _, r in bad.iterrows():
            if (r.split, int(r.seed)) in single_class:
                continue
            problems.append(f"{r.model}/{r.split} seed {int(r.seed)}: {metric} is NaN but that "
                            f"test fold has both classes")
    for metric, lo, hi in (("auroc", 0, 1), ("auprc", 0, 1), ("brier", 0, 1), ("mcc", -1, 1)):
        if metric in met:
            out = met[(met[metric] < lo) | (met[metric] > hi)]
            if len(out):
                problems.append(f"{len(out)} rows with {metric} outside [{lo}, {hi}]")
    nan_ok = sum(1 for _, r in met.iterrows()
                 if pd.isna(r.get("auroc")) and (r.split, int(r.seed)) in single_class)
    print(f"\nNaN AUROCs explained by a single-class test fold: {nan_ok}")
    print(f"single-class test folds in the splits file: {sorted(single_class)}")

    dup = met.duplicated(KEY).sum()
    if dup:
        problems.append(f"{dup} duplicated {KEY} rows in the metrics file")

    # --- predictions ----------------------------------------------------------------------
    pp = ROOT / preds_path
    if not pp.exists():
        problems.append(f"{preds_path} does not exist")
    else:
        pr = pd.read_csv(pp)
        print(f"\n{preds_path}: {len(pr)} rows")
        have = set(map(tuple, pr[KEY].drop_duplicates().values))
        want = set(map(tuple, met.dropna(subset=["auroc"])[KEY].values))
        missing = want - have
        if missing:
            problems.append(f"{len(missing)} scored cells have no predictions, e.g. "
                            f"{sorted(missing)[:3]}")
        if pr.p.isna().any():
            problems.append(f"{int(pr.p.isna().sum())} NaN probabilities")
        if ((pr.p < 0) | (pr.p > 1)).any():
            problems.append(f"{int(((pr.p < 0) | (pr.p > 1)).sum())} probabilities outside [0, 1]")
        if pr.duplicated(KEY + ["smiles"]).any():
            problems.append(f"{int(pr.duplicated(KEY + ['smiles']).sum())} duplicated predictions")
        n_by_cell = pr.groupby(KEY).size().rename("rows").reset_index()
        merged = met.merge(n_by_cell, on=KEY, how="inner")
        wrong = merged[merged.rows != merged.n_test]
        if len(wrong):
            problems.append(f"{len(wrong)} cells whose prediction count differs from n_test")

    # --- memory and time ------------------------------------------------------------------
    if "peak_vram_mib" in met:
        v = met.groupby("model").peak_vram_mib.max().sort_values(ascending=False)
        print("\npeak GPU memory per entrant (MiB):")
        print(v[v > 0].round(0).to_string() if (v > 0).any() else "  none reported (CPU only)")
    if "seconds" in met:
        print(f"\ntotal compute so far: {met.seconds.sum() / 3600:.2f} h"
              f" (slowest cell {met.seconds.max():.0f}s)")

    print()
    for n in notes:
        print(f"NOTE: {n}")
    for p in problems:
        print(f"PROBLEM: {p}")
    if problems:
        print(f"\nFAIL: {len(problems)} problem(s)")
        sys.exit(1)
    print(f"OK: no integrity problems{' (sweep still incomplete)' if notes else ''}")


if __name__ == "__main__":
    main()
