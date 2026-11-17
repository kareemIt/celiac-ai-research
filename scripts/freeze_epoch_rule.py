"""Re-evaluate and freeze the baseline's epoch-selection rule using existing predictions only.

No GPU, no training, no new inference. Everything here is read off the per-epoch validation and test
log-odds that the committed runs already wrote.

Two things happen, in this order, and the order is the point:

1. **The validation-only holdout check.** Each seed's validation fold is split into halves by a
   deterministic hash of the SMILES. Each candidate rule selects an epoch on one half; the selected
   checkpoint is then scored on the *other* half. Both directions are run and averaged, so neither
   half is privileged. The test fold is never read. This is the only empirical evidence admitted to
   the freeze -- and it is weak evidence, since a half is 30-48 molecules.

2. **The frozen rule is applied to arm A**, re-deriving its test predictions from the existing
   per-epoch file, so the next experiment's baseline is the baseline under the frozen rule rather
   than under the superseded one. This step reads test log-odds, but only to *report* what the
   already-frozen rule yields; it cannot feed back into the choice.

Then, clearly separated and labelled, the post-hoc test-set comparison is printed, because hiding a
comparison I have already seen (Phase 1 ran it) would be worse than disclosing it. See
`src/evaluation/epoch_rule.py` for the grounds of the choice.

Usage: python scripts/freeze_epoch_rule.py
Outputs: results/frozen_epoch_rule_holdout.csv   the validation-only split-half comparison
         results/frozen_epoch_rule.csv            arm A per seed under the frozen rule
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import epoch_rule  # noqa: E402

RESULTS = ROOT / "results"
ARM_A = RESULTS / "jev_qlora_epochs_tg2v2.csv"
RULES = ("valid_brier", "valid_auroc", "last_epoch")


def load(path):
    """Per-epoch validation/test predictions, epoch 0 dropped, log-odds turned into probabilities."""
    d = pd.read_csv(path)
    d = d[d.epoch > 0].copy()
    d["p"] = 1.0 / (1.0 + np.exp(-d.logodds.to_numpy(dtype=float)))
    return d


def half(smiles):
    """A fixed 0/1 assignment per molecule. md5 so it does not move with PYTHONHASHSEED."""
    return int(hashlib.md5(smiles.encode()).hexdigest(), 16) & 1


def rule_score(rule, y, p, epoch, last):
    """Each rule's selection score on whatever rows it is given. Higher is better, nan is abstain."""
    if rule == "valid_auroc":
        return epoch_rule.score(y, p)
    if rule == "valid_brier":
        return -float(np.mean((y - p) ** 2))
    return float(epoch == last)        # last_epoch: constant rule, ignores the data entirely


def holdout(d):
    """Split-half validation: select on one half, score on the other. Test fold never read."""
    rows = []
    va = d[d.fold == "valid"].assign(h=lambda f: f.smiles.map(half))
    for seed, g in va.groupby("seed"):
        last = int(g.epoch.max())
        for sel_h in (0, 1):
            fit, held = g[g.h == sel_h], g[g.h != sel_h]
            if held.y.nunique() < 2 or fit.empty:
                continue
            for rule in RULES:
                cand = [(e, rule_score(rule, f.y, f.p, e, last))
                        for e, f in fit.groupby("epoch")]
                usable = [(e, s) for e, s in cand if not np.isnan(s)]
                chosen = min(e for e, s in usable if s == max(s for _, s in usable)) \
                    if usable else last
                hg = held[held.epoch == chosen]
                rows.append({"seed": seed, "select_half": sel_h, "rule": rule, "epoch": chosen,
                             "heldout_auroc": epoch_rule.score(hg.y, hg.p),
                             "heldout_brier": float(np.mean((hg.y - hg.p) ** 2)),
                             "heldout_n": len(hg)})
    return pd.DataFrame(rows)


def apply_frozen(d):
    """Arm A per seed under the frozen rule, from the existing predictions."""
    rows = []
    for seed, g in d.groupby("seed"):
        va, te = g[g.fold == "valid"], g[g.fold == "test"]
        chosen = epoch_rule.select(*zip(*[(e, f.y.to_numpy(), f.p.to_numpy())
                                          for e, f in va.groupby("epoch")]))
        old = min(e for e, f in va.groupby("epoch")
                  if np.mean((f.y - f.p) ** 2) == min(np.mean((h.y - h.p) ** 2)
                                                      for _, h in va.groupby("epoch")))
        t, t_old = te[te.epoch == chosen], te[te.epoch == old]
        rows.append({"seed": seed, "frozen_epoch": chosen, "superseded_epoch": old,
                     "test_n": len(t), "test_auroc": epoch_rule.score(t.y, t.p),
                     "test_brier": float(np.mean((t.y - t.p) ** 2)),
                     "superseded_test_auroc": epoch_rule.score(t_old.y, t_old.p),
                     "superseded_test_brier": float(np.mean((t_old.y - t_old.p) ** 2))})
    return pd.DataFrame(rows)


def main():
    d = load(ARM_A)
    hold = holdout(d)
    agg = hold.groupby("rule").agg(folds=("heldout_auroc", "size"),
                                   heldout_auroc=("heldout_auroc", "mean"),
                                   sd=("heldout_auroc", "std"),
                                   heldout_brier=("heldout_brier", "mean"),
                                   mean_epoch=("epoch", "mean")).reindex(RULES)
    hold.to_csv(RESULTS / "frozen_epoch_rule_holdout.csv", index=False)
    print("## 1. validation-only split-half holdout (no test fold read)")
    print(agg.to_string(), "\n")
    print(f"frozen rule: {epoch_rule.NAME} (supersedes {epoch_rule.SUPERSEDES}), "
          f"frozen {epoch_rule.FROZEN_ON}\n")

    a = apply_frozen(d)
    a.to_csv(RESULTS / "frozen_epoch_rule.csv", index=False)
    print("## 2. arm A re-derived under the frozen rule (existing predictions, no GPU)")
    print(a.to_string(index=False), "\n")
    print(f"mean test AUROC {a.test_auroc.mean():.3f} under the frozen rule, "
          f"{a.superseded_test_auroc.mean():.3f} under the superseded one "
          f"({a.test_auroc.mean() - a.superseded_test_auroc.mean():+.3f}); "
          f"epoch differs on {(a.frozen_epoch != a.superseded_epoch).sum()} of {len(a)} seeds\n")

    print("## 3. DISCLOSURE ONLY -- post-hoc, not a basis for the freeze")
    prior = RESULTS / "qwen_diag_epoch_rule_summary.csv"
    if prior.exists():
        print("Phase 1 had already ranked these rules on test AUROC "
              "(results/qwen_diag_epoch_rule_summary.csv):")
        print(pd.read_csv(prior).to_string(index=False))
    print("\nThe freeze stands on the a priori argument in src/evaluation/epoch_rule.py. "
          "It is prespecified, not blind.")
    return agg, a


if __name__ == "__main__":
    main()
