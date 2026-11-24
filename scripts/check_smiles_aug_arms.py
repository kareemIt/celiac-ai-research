"""Integrity checks for the SMILES-augmentation pilot, run before any arm is compared.

Three things have to hold before the arm differences mean anything, and each has a way of being
wrong that would look like a result:

  1. **Arm A reproduces the committed primary arm.** Arm A *is* the paper's 5.23 configuration,
     retrained. `train_epoch` was changed to support the other two arms; if that change altered
     the behaviour of the unaugmented path, arm A will not match results/jev_qlora_tg2_tg2v2_det20.csv
     and nothing else in the experiment is trustworthy. This is the check that licenses the rest.
  2. **Arms B and C saw the same number of training examples.** Matched compute is the whole point
     of arm B; if the two arms' exposures differ, a difference between them is confounded with how
     much training each got.
  3. **The arms were trained on identical folds.** Same molecules, same splits, same evaluation
     rows, or the comparison is the one this project has withdrawn claims over twice.

Exit status is non-zero if any check fails, so this can gate the analysis.
Usage: python scripts/check_smiles_aug_arms.py [--arms smilesaug_A,smilesaug_B,smilesaug_C]
"""
import argparse
import json
import os
import sys

import pandas as pd

REFERENCE = "results/jev_qlora_tg2_tg2v2_det20.csv"
# The committed arm is bit-exact by construction (deterministic=True), so arm A should match it
# exactly. A small tolerance is allowed only because metrics are re-derived, not copied.
TOL = 1e-6


def rows(tag):
    p = f"results/jev_qlora_tg2_{tag}.csv"
    return pd.read_csv(p) if os.path.exists(p) else None


def policy_records(tag):
    p = f"results/jev_qlora_augpolicy_{tag}.json"
    if not os.path.exists(p):
        return []
    with open(p) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main(arms):
    a_tag = arms[0]
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    a = rows(a_tag)
    if a is None:
        print(f"arm A ({a_tag}) has not been run yet", file=sys.stderr)
        return 1

    # --- 1. arm A against the committed primary arm ---------------------------------------------
    if os.path.exists(REFERENCE):
        ref = pd.read_csv(REFERENCE).set_index("seed")
        got = a.set_index("seed")
        shared = sorted(set(ref.index) & set(got.index))
        check("arm A covers seeds that the committed arm also has", len(shared) > 0,
              f"{len(shared)} shared seeds")
        for col in ("auroc", "auprc", "brier", "best_epoch"):
            if col not in ref or col not in got:
                continue
            gap = (ref.loc[shared, col] - got.loc[shared, col]).abs()
            check(f"arm A reproduces the committed {col}", bool(gap.max() <= TOL),
                  f"max |diff| {gap.max():.2e} over seeds {shared}")
    else:
        check("committed reference present", False, f"{REFERENCE} missing")

    # --- 2. matched exposure between the two augmented arms -------------------------------------
    if len(arms) >= 3:
        recs = {t: {r["seed"]: r for r in policy_records(t)} for t in arms[1:3]}
        seeds = sorted(set(recs[arms[1]]) & set(recs[arms[2]]))
        check("both augmented arms recorded a policy for the same seeds", len(seeds) > 0,
              f"seeds {seeds}")
        for s in seeds:
            b, c = recs[arms[1]][s], recs[arms[2]][s]
            check(f"seed {s}: arms B and C saw the same number of training items",
                  b["training_items"] == c["training_items"],
                  f"B {b['training_items']} vs C {c['training_items']}")
            check(f"seed {s}: arms B and C used the same molecules",
                  b["molecules"] == c["molecules"], f"{b['molecules']} vs {c['molecules']}")
            check(f"seed {s}: arm C actually varied the spelling", c["variants_total"] > 0,
                  f"{c['variants_total']} variants")

    # --- 3. identical evaluation folds across every arm ------------------------------------------
    folds = {}
    for t in arms:
        p = f"results/jev_qlora_preds_{t}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            folds[t] = {(s, f): frozenset(g.smiles)
                        for (s, f), g in d.groupby(["seed", "fold"])}
    if len(folds) > 1:
        base_tag = arms[0]
        for t in list(folds)[1:]:
            shared = set(folds[base_tag]) & set(folds[t])
            same = all(folds[base_tag][k] == folds[t][k] for k in shared)
            check(f"{t} is evaluated on the same molecules as {base_tag}", same and shared,
                  f"{len(shared)} (seed, fold) groups compared")

    out = pd.DataFrame(checks)
    print(out.to_string(index=False))
    bad = out[~out.ok]
    if len(bad):
        print(f"\nFAIL: {len(bad)} integrity check(s) failed", file=sys.stderr)
        return 1
    print(f"\nOK: {len(out)} integrity checks pass")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="smilesaug_A,smilesaug_B,smilesaug_C")
    a = ap.parse_args()
    sys.exit(main(a.arms.split(",")))
