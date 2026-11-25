"""Step B's integrity gate: is the retrained control a valid stand-in for the committed one?

docs/smiles_aug_stage3_design_2026-11-24.md makes step B conditional on this. The matched-epoch
comparison needs the canonical arm's intermediate adapters, which tg2v2_det20 never kept, so the
control has to be retrained -- and a retrained control is only usable if it reproduces the committed
one. The unaugmented configuration reproduces det20 to 0.000000 on seeds 0-2
(results/jev_qlora_preds_smilesaug_A.csv), so the same configuration on seeds 3-7 must do the same.

**If this fails, step B is abandoned, not reinterpreted.** A control that diverges from det20 would
make every matched-epoch number a comparison against a different model than the one stage 2 used,
and no amount of caveating fixes that.

Two checks, both prespecified here before the run finished:
  1. the selected epoch per seed equals det20's (1,2,2,2,1 on seeds 3-7);
  2. canonical predictions match det20's on both folds, max |diff| < TOL.

TOL is 1e-4: stage 1 reproduced det20 exactly, so anything above float noise means a different
model, and 1e-4 is far below any difference that could move a metric.

Usage: python scripts/check_stage3b_gate.py [--arm smilesaug_A2]
"""
import argparse
import sys

import numpy as np
import pandas as pd

CONTROL = "tg2v2_det20"
SEEDS = (3, 4, 5, 6, 7)
TOL = 1e-4


def gate(arm=CONTROL, control=CONTROL, seeds=SEEDS, tol=TOL):
    """(label, ok, detail) per check. Pure, so the tests can drive it off frames on disk."""
    out = []
    try:
        a_tg = pd.read_csv(f"results/jev_qlora_tg2_{arm}.csv")
        a_pr = pd.read_csv(f"results/jev_qlora_preds_{arm}.csv")
    except FileNotFoundError as e:
        return [("the retrained control exists", False, str(e))]
    c_tg = pd.read_csv(f"results/jev_qlora_tg2_{control}.csv").set_index("seed")
    c_pr = pd.read_csv(f"results/jev_qlora_preds_{control}.csv")

    missing = [s for s in seeds if s not in set(a_tg.seed)]
    out.append((f"{arm}: all of seeds {seeds[0]}-{seeds[-1]} trained", not missing,
                "complete" if not missing else f"missing {missing}"))

    a_tg = a_tg.set_index("seed")
    for s in seeds:
        if s not in a_tg.index:
            continue
        got, want = int(a_tg.loc[s].best_epoch), int(c_tg.loc[s].best_epoch)
        out.append((f"seed {s}: selected epoch matches {control}", got == want,
                    f"selected {got}, {control} selected {want}"))

    for s in seeds:
        for fold in ("valid", "test"):
            x = a_pr[(a_pr.seed == s) & (a_pr.fold == fold)].set_index("smiles").logodds
            y = c_pr[(c_pr.seed == s) & (c_pr.fold == fold)].set_index("smiles").logodds
            common = x.index.intersection(y.index)
            if len(common) == 0 or len(x) == 0:
                out.append((f"seed {s} {fold}: predictions comparable", False,
                            f"{len(x)} rows in {arm}, {len(common)} shared with {control}"))
                continue
            gap = float(np.nanmax(np.abs(x.loc[common].to_numpy() - y.loc[common].to_numpy())))
            same_n = len(x) == len(y) == len(common)
            out.append((f"seed {s} {fold}: reproduces {control}", gap < tol and same_n,
                        f"{len(common)} molecules, max |diff| {gap:.6f} (tol {tol})"
                        + ("" if same_n else f" -- ROW COUNTS DIFFER {len(x)} vs {len(y)}")))
    return out


def main(arm="smilesaug_A2"):
    checks = gate(arm)
    print(pd.DataFrame(checks, columns=["check", "ok", "detail"]).to_string(index=False))
    bad = [c for c in checks if not c[1]]
    if bad:
        print(f"\nGATE FAILED: {len(bad)} of {len(checks)} checks. Step B is abandoned, per the "
              f"design -- the retrained control is not a stand-in for {CONTROL}.", file=sys.stderr)
        return 1
    print(f"\nGATE PASSED: all {len(checks)} checks. The retrained control reproduces {CONTROL}.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="smilesaug_A2")
    a = ap.parse_args()
    sys.exit(main(a.arm))
