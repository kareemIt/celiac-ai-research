"""Epoch-selection analysis for the ordinal arms, and the 3-vs-5-epoch budget diagnostic.

Two questions, both answered from already-logged per-epoch curves at no GPU cost:

1. **Is the inherited epoch rule hurting the ordinal arms?** Arm A selects the checkpoint with the
   best *validation binary Brier*, and the Phase 1 diagnostic (results/qwen_diag_epoch_rule_summary
   .csv) showed that rule is the worst of the non-oracle rules for arm A -- 0.027 AUROC below an
   oracle that picks the best test epoch. The ordinal arms inherited the rule unchanged, so that
   the objective and the selection rule are not confounded. This script measures what the rule
   costs each arm, so a null cannot be blamed on selection after the fact.

2. **Was the 3-epoch budget binding?** Arm B selected the last available epoch on 3 of 4 pilot
   seeds. The 5-epoch runs (--tag ep5, seeds prespecified in docs/qwen_pilot_2026-11-16.md §7)
   extend the curve on the same folds. The comparison is read on VALIDATION, which is what a
   budget decision may legitimately use; test performance is shown beside it only to say whether a
   validation gain transfers, and is not what the decision is based on.

`oracle` is reported as an upper bound only -- it selects on the test fold and is not a usable rule.

Usage: python scripts/analyse_epoch_rule.py [--arms B,C,D] [--tag ep5]
Outputs: results/pilot_epoch_rule.csv, results/pilot_epoch_budget.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
RULES = ("valid_brier", "valid_auroc", "last_epoch", "oracle")


def per_epoch(path):
    """(arm, seed, epoch) -> valid Brier / valid AUROC / test AUROC, trained epochs only."""
    d = pd.read_csv(path)
    out = []
    for (arm, seed, epoch), g in d.groupby(["arm", "seed", "epoch"]):
        if epoch == 0:                      # the pre-training snapshot is not a selectable
            continue                        # checkpoint; the runner never considers it
        va, te = g[g.fold == "valid"], g[g.fold == "test"]
        row = {"arm": arm, "seed": seed, "epoch": epoch,
               "valid_brier": float(np.mean((va.y - va.p_potent) ** 2))}
        for name, f in [("valid_auroc", va), ("test_auroc", te)]:
            row[name] = roc_auc_score(f.y, f.p_potent) if f.y.nunique() > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def pick(g, rule):
    """The epoch a rule selects. `oracle` peeks at the test fold and is a bound, not a rule."""
    if rule == "valid_brier":
        return g.loc[g.valid_brier.idxmin()]
    if rule == "valid_auroc":
        return g.loc[g.valid_auroc.idxmax()]
    if rule == "last_epoch":
        return g.loc[g.epoch.idxmax()]
    return g.loc[g.test_auroc.idxmax()]


def rule_table(curves):
    rows = []
    for (arm, seed), g in curves.groupby(["arm", "seed"]):
        if g.test_auroc.isna().all():
            continue
        for rule in RULES:
            s = pick(g, rule)
            rows.append({"arm": arm, "seed": seed, "rule": rule,
                         "epoch": int(s.epoch), "test_auroc": s.test_auroc})
    return pd.DataFrame(rows)


def summarise(picks):
    out = []
    for arm, g in picks.groupby("arm"):
        wide = g.pivot(index="seed", columns="rule", values="test_auroc")
        for rule in RULES:
            out.append({"arm": arm, "rule": rule, "seeds": len(wide),
                        "mean_test_auroc": wide[rule].mean(), "sd": wide[rule].std(),
                        "vs_valid_brier": wide[rule].mean() - wide["valid_brier"].mean(),
                        "cost_vs_oracle": wide["oracle"].mean() - wide[rule].mean(),
                        "mean_epoch": g[g.rule == rule].epoch.mean()})
    return pd.DataFrame(out)


def budget(arms, tag):
    """3-epoch versus 5-epoch on the same arm, seeds and folds: help, or overfit?"""
    rows = []
    for arm in arms:
        short, long_ = RESULTS / f"jev_ordinal_epochs_{arm}.csv", \
            RESULTS / f"jev_ordinal_epochs_{arm}_{tag}.csv"
        if not long_.exists():
            print(f"  (no {long_.name}; skipping the budget diagnostic for arm {arm})")
            continue
        a, b = per_epoch(short), per_epoch(long_)
        for seed in sorted(set(a.seed) & set(b.seed)):
            ga, gb = a[a.seed == seed], b[b.seed == seed]
            # the 3-epoch run's own choice, and what the longer run finds beyond epoch 3
            pa, pb = pick(ga, "valid_brier"), pick(gb, "valid_brier")
            rows.append({"arm": arm, "seed": seed,
                         "epochs_short": int(ga.epoch.max()), "epochs_long": int(gb.epoch.max()),
                         "short_sel_epoch": int(pa.epoch), "long_sel_epoch": int(pb.epoch),
                         "short_valid_brier": pa.valid_brier, "long_valid_brier": pb.valid_brier,
                         "best_valid_brier_beyond_short": gb[gb.epoch > ga.epoch.max()]
                         .valid_brier.min(),
                         "short_test_auroc": pa.test_auroc, "long_test_auroc": pb.test_auroc})
    return pd.DataFrame(rows)


def main(arms, tag):
    curves = pd.concat([per_epoch(RESULTS / f"jev_ordinal_epochs_{a}.csv") for a in arms
                        if (RESULTS / f"jev_ordinal_epochs_{a}.csv").exists()])
    picks = rule_table(curves)
    summary = summarise(picks)
    picks.to_csv(RESULTS / "pilot_epoch_rule.csv", index=False)

    print("## epoch-selection rule, per arm (test AUROC of the checkpoint each rule picks)")
    print(summary.to_string(index=False), "\n")
    prior = RESULTS / "qwen_diag_epoch_rule_summary.csv"
    if prior.exists():
        print("## arm A, for reference (results/qwen_diag_epoch_rule_summary.csv, 10 seeds)")
        print(pd.read_csv(prior).to_string(index=False), "\n")

    b = budget(arms, tag)
    if not b.empty:
        b.to_csv(RESULTS / "pilot_epoch_budget.csv", index=False)
        print(f"## budget diagnostic: 3 epochs versus {b.epochs_long.max()} epochs, same folds")
        print(b.to_string(index=False), "\n")
        gain = b.short_valid_brier - b.best_valid_brier_beyond_short
        print(f"validation Brier improvement available after epoch {b.epochs_short.max()}: "
              f"mean {gain.mean():+.4f} (positive = the longer budget found a better checkpoint)")
        moved = (b.long_sel_epoch > b.epochs_short).sum()
        print(f"seeds whose selected epoch moved beyond the short budget: {moved} of {len(b)}")
    return summary, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B,C,D")
    ap.add_argument("--tag", default="ep5")
    a = ap.parse_args()
    main(a.arms.split(","), a.tag)
