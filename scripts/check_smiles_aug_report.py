"""Does every headline number in the SMILES-augmentation pilot report still match the tables?

Same contract as scripts/check_paper.py, pointed at the pilot report instead of the manuscript, and
reusing that script's `locate` so both apply one matching rule. The pilot's numbers are not in
docs/paper.md and should not be until the result has been reviewed, so they need their own check or
they have none at all.

This recomputes from results/ and fails loudly on disagreement. It is the guard against the failure
this project has already had twice: a prose number re-rounded or copied from a superseded table.

Usage: python scripts/check_smiles_aug_report.py
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

from check_paper import locate  # noqa: E402

REPORT = "docs/smiles_aug_pilot_2026-11-24.md"
ARMS = {"smilesaug_A": "A", "smilesaug_B": "B", "smilesaug_C": "C"}


def claims():
    """(label, computed value, decimals) for every number the report's argument rests on."""
    out = []
    ps = pd.read_csv("results/smiles_aug_per_seed.csv").set_index(["arm", "seed"])
    # Arm means are recomputed from the per-seed table, NOT read from smiles_aug_summary.csv:
    # that file is written with .round(4), and re-rounding its 0.8835 to three places gives 0.883
    # where the true 0.88354 gives 0.884. Double-rounding a cached number is the exact failure this
    # script exists to catch, so it must not commit it itself.
    s = ps.groupby(level="arm").mean(numeric_only=True)

    for tag, name in ARMS.items():
        r = s.loc[tag]
        out.append((f"{name} canonical AUROC", r.auroc_canonical, 3))
        out.append((f"{name} rewritten AUROC", r.auroc_rewritten, 3))
        out.append((f"{name} AUROC drop", r.auroc_drop, 3))
        out.append((f"{name} Spearman", r.spearman, 3))
        out.append((f"{name} mean abs log-odds", r.mean_abs_logodds, 3))
        # flip rates are quoted as percentages in the report
        out.append((f"{name} flip rate %", 100 * r.flip_rate, 1))
        out.append((f"{name} flip rate confident half %", 100 * r.flip_rate_confident_half, 1))
        out.append((f"{name} normalised shift", r.shift_over_sd, 3))

    # The two paired contrasts that carry the conclusion.
    a, b, c = (ps.loc[t] for t in ARMS)
    for lab, x, z in [("C-A", a, c), ("C-B", b, c)]:
        out.append((f"{lab} canonical AUROC", (z.auroc_canonical - x.auroc_canonical).mean(), 3))
        out.append((f"{lab} flip rate", (z.flip_rate - x.flip_rate).mean(), 3))
        out.append((f"{lab} Spearman", (z.spearman - x.spearman).mean(), 3))
        out.append((f"{lab} normalised shift", (z.shift_over_sd - x.shift_over_sd).mean(), 3))

    # Matched-epoch deltas: the claim that the canonical deficit is not a selection artefact.
    mm = pd.read_csv("results/smiles_aug_matched_epoch.csv")
    mm = mm[(mm.fold == "test") & (mm.metric == "auroc")].set_index("epoch")
    for epoch in (1, 2, 3):
        out.append((f"matched epoch {epoch} C-B AUROC", mm.loc[epoch, "delta_mean"], 3))

    # Exposure: the numbers that distinguish per-epoch from realized.
    ex = pd.read_csv("results/smiles_aug_exposure.csv").groupby("arm").mean(numeric_only=True)
    out.append(("B items per epoch", ex.loc["B repeat", "items_per_epoch"], 0))
    out.append(("A items per epoch", ex.loc["A canonical", "items_per_epoch"], 1))
    out.append(("B optimizer steps per epoch", ex.loc["B repeat", "optimizer_steps_per_epoch"], 1))
    rz = pd.read_csv("results/smiles_aug_exposure_realized.csv").groupby("arm").mean(
        numeric_only=True)
    for arm, name in [("A canonical", "A"), ("B repeat", "B"), ("C variant", "C")]:
        out.append((f"{name} realized items", rz.loc[arm, "realized_items"], 0))
        out.append((f"{name} realized steps", rz.loc[arm, "realized_optimizer_steps"], 0))

    # Per-seed canonical AUROC, so the per-seed table cannot drift from the tables it came from.
    for tag, name in ARMS.items():
        for seed in (0, 1, 2):
            out.append((f"{name} seed {seed} canonical AUROC", ps.loc[(tag, seed), "auroc_canonical"], 3))

    return out


def main(report=REPORT, claims_fn=None):
    """Check every recomputed claim against `report`.

    Parameterised so the stage-1 guard (scripts/check_smiles_aug_stage1_report.py) reuses this loop
    instead of copying it: the matching rule and the weak-match caveat must stay identical across
    reports, or two guards drift into disagreeing about what counts as a match.
    """
    claims_fn = claims_fn or claims
    if not os.path.exists(report):
        print(f"{report} not found", file=sys.stderr)
        return 1
    text = io.open(report, encoding="utf-8").read()
    bad = []
    print(f"{'claim':<46}{'computed':>10}  hits  verdict")
    checked = claims_fn()
    for claim in checked:
        label, value, dp = claim[:3]
        needle, hits, _ = locate(claim, text)
        s = f"{float(value):.{dp}f}"
        # Same presence-not-attribution caveat as check_paper.py: a short digit string can match by
        # coincidence, so repeated or very short matches are flagged rather than passed silently.
        soft = hits > 2 or len(needle) <= 3
        verdict = "MISSING" if hits == 0 else ("weak" if soft else "ok")
        print(f"{label:<46}{s:>10}  {hits:>4}  {verdict}")
        if hits == 0:
            bad.append((label, s))
    if bad:
        print(f"\nFAIL: these computed values do not appear in {report}:", file=sys.stderr)
        for label, s in bad:
            print(f"  {label} = {s}", file=sys.stderr)
        return 1
    print(f"\nOK: all {len(checked)} recomputed values appear in {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
