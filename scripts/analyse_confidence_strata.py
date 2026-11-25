"""Stage 3 step A1: is the mixture's flip-rate deficit a composition effect or a per-molecule one?

Stage 2 found arm E2 flipping more often than its control while being 0.66x as confident. Flip rate
is mechanically sensitive to threshold proximity -- a molecule scored near zero log-odds flips on
any perturbation -- so a less confident arm can flip more without being less invariant per molecule.
This conditions on confidence and asks whether the deficit survives.

**The primary comparison conditions on the CONTROL's deciles**, so both arms are evaluated on the
same fixed sets of molecules. Binning each arm by its own confidence instead would compare
like-confidence *populations* of different molecules, which answers a different and weaker question;
that version is printed too, as descriptive, together with the stratum occupancies that the
composition story actually rests on.

Criteria fixed in docs/smiles_aug_stage3_design_2026-11-24.md section A1 before this ran:
supported if the arm is no worse in >= 7/10 deciles, refuted if strictly worse in >= 7/10,
inconclusive otherwise. Diagnostic only -- nothing can be promoted from it.

Usage: python scripts/analyse_confidence_strata.py [--arm smilesaug_E2] [--control tg2v2_det20]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from analyse_smiles_aug import load, per_molecule  # noqa: E402

DECILES = 10
SUPPORT_MIN = 7   # of DECILES


def strata(pm, arm, control, bins=DECILES):
    """Flip rate per confidence decile, with the deciles cut on the control's confidence.

    Merged on (seed, smiles) so every row is one molecule scored by both arms: the stratum holds
    the same molecules for each, which is what makes the comparison a per-molecule one.
    """
    a = pm[pm.arm == arm].set_index(["seed", "smiles"])
    c = pm[pm.arm == control].set_index(["seed", "smiles"])
    shared = a.index.intersection(c.index)
    d = pd.DataFrame({"arm_flip": a.loc[shared, "flip"], "ctl_flip": c.loc[shared, "flip"],
                      "ctl_conf": c.loc[shared, "canonical_logodds"].abs(),
                      "arm_conf": a.loc[shared, "canonical_logodds"].abs()})
    # Duplicate edges are dropped rather than forced: a confidence distribution with ties can admit
    # fewer than `bins` distinct quantiles, and silently emitting empty strata would inflate the
    # denominator of a prespecified 7-of-10 count.
    d["decile"] = pd.qcut(d.ctl_conf, bins, labels=False, duplicates="drop")
    # All-tied confidence leaves every label NaN, and groupby would then drop every row and return
    # no strata at all -- which verdict() would read as a legitimate "inconclusive" off an empty
    # table. One stratum is the truthful answer when there is only one confidence level.
    if d.decile.isna().all():
        d["decile"] = 0
    g = d.groupby("decile")
    out = pd.DataFrame({"n": g.size(), "ctl_conf_lo": g.ctl_conf.min(), "ctl_conf_hi": g.ctl_conf.max(),
                        "arm_flip": g.arm_flip.mean(), "ctl_flip": g.ctl_flip.mean()})
    out["delta"] = out.arm_flip - out.ctl_flip
    return out, d


def verdict(table, support_min=SUPPORT_MIN):
    """The prespecified A1 call. Ties count as 'not worse', per the design's 'no worse' wording."""
    n = len(table)
    if n == 0:
        return "NOT EVALUABLE", 0, 0, 0
    not_worse = int((table.delta <= 0).sum())
    worse = int((table.delta > 0).sum())
    if not_worse >= support_min:
        return "SUPPORTED", not_worse, worse, n
    if worse >= support_min:
        return "REFUTED", not_worse, worse, n
    return "INCONCLUSIVE", not_worse, worse, n


def occupancy(d, bins=DECILES):
    """How each arm's molecules distribute over the control's confidence deciles.

    This is the composition story stated directly: if the arm's deficit were composition alone, its
    own confidence would have to sit systematically lower than the control's on the same molecules.
    """
    return pd.DataFrame({
        "control |log-odds|": pd.qcut(d.ctl_conf, bins, labels=False, duplicates="drop")
                                .value_counts().sort_index(),
        "arm below control": d.groupby(pd.qcut(d.ctl_conf, bins, labels=False, duplicates="drop"))
                              .apply(lambda g: float((g.arm_conf < g.ctl_conf).mean())),
    })


def main(arm="smilesaug_E2", control="tg2v2_det20"):
    pm = per_molecule(load([control, arm]))
    table, d = strata(pm, arm, control)
    call, not_worse, worse, n = verdict(table)

    print(f"\n## Flip rate by the control's confidence decile ({len(d)} molecule-seed pairs)\n")
    print(table.round(4).to_string())
    print(f"\n{arm} is no worse in {not_worse}/{n} deciles, strictly worse in {worse}/{n}")
    print(f"prespecified A1 verdict (needs {SUPPORT_MIN}/{DECILES} either way): {call}")

    print("\n## Composition: is the arm less confident on the same molecules?\n")
    print(occupancy(d).round(4).to_string())
    print(f"\narm less confident than control on "
          f"{float((d.arm_conf < d.ctl_conf).mean()):.3f} of molecule-seed pairs")

    print("\n## Descriptive: each arm binned by its OWN confidence (different molecules per bin)\n")
    own = pd.DataFrame({
        "arm_flip": d.groupby(pd.qcut(d.arm_conf, DECILES, labels=False,
                                      duplicates="drop")).arm_flip.mean(),
        "ctl_flip": d.groupby(pd.qcut(d.ctl_conf, DECILES, labels=False,
                                      duplicates="drop")).ctl_flip.mean()})
    print(own.round(4).to_string())
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="smilesaug_E2")
    ap.add_argument("--control", default="tg2v2_det20")
    a = ap.parse_args()
    sys.exit(main(a.arm, a.control))
