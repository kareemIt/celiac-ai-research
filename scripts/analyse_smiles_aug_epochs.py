"""Learning dynamics and matched-epoch comparison for the SMILES-augmentation pilot.

**Why this script exists.** The validation rule picked epoch 1 on every arm-B seed and may pick a
later epoch for arm C. The arms are matched on items and optimizer steps *per epoch*, so if they
select different epochs the models actually compared differ in realized exposure as well as in
treatment, and a B-vs-C difference is confounded. Comparing B and C at the *same* epoch removes
that confound, which is why these numbers are here.

**They are diagnostic, not a result.** Picking whichever epoch flatters the intervention would be
selecting on test labels. The validation-selected checkpoint stays the primary comparison; every
matched-epoch figure below is reported for all three epochs at once, never as a best-of.

**What can and cannot be recovered.** scripts/run_jev_qlora.py writes valid and test log-odds after
every epoch (epoch 0 being the untouched base model) into results/jev_qlora_epochs_{arm}.csv, so
canonical discrimination and calibration are available per epoch for free. Two things are not:

  * **Rewritten-SMILES metrics per epoch.** Those need the adapter weights at that epoch, and
    `model.save_pretrained` is called once per seed, on the selected epoch only. Intermediate
    adapters were never written, and the overnight mandate forbids retraining to recover them. So
    invariance is measured at the selected checkpoint only.
  * **Training loss.** `train_epoch` returns per-example losses and run_jev_qlora discards the
    return value, so there is no training curve to plot against the validation one. "Overfitting
    behaviour" below therefore means the shape of the validation and test curves, not a
    train/validation gap.

Epoch 0 is the same base model for every arm on a given seed, so its rows must agree across arms
to the bit. That is asserted rather than assumed: it is a free check that the three runs really did
share folds, prompts and base weights.

Usage: python scripts/analyse_smiles_aug_epochs.py [--arms smilesaug_A,smilesaug_B,smilesaug_C]
Cost: CPU only, seconds; reads stored predictions and trains nothing.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from src.evaluation.metrics import ece

OUT_EPOCH = "results/smiles_aug_epoch_metrics.csv"
OUT_MATCH = "results/smiles_aug_matched_epoch.csv"
FIGDIR = "figures"
LABEL = {"smilesaug_A": "A canonical", "smilesaug_B": "B repeat (matched compute)",
         "smilesaug_C": "C variant (augmented)"}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def load(arms):
    frames = []
    for t in arms:
        p = f"results/jev_qlora_epochs_{t}.csv"
        if not os.path.exists(p):
            print(f"  (missing {p}; arm skipped)")
            continue
        d = pd.read_csv(p)
        d["arm"] = t
        frames.append(d)
    if not frames:
        raise SystemExit("no per-epoch files found")
    return pd.concat(frames, ignore_index=True)


def check_base_model_agrees(d):
    """Epoch 0 is the untouched base model, so every arm must hold identical rows for it.

    A mismatch means the arms did not share folds, prompts or base weights, and nothing downstream
    of it is a treatment effect. Returns the check rows rather than raising, so the report can show
    the check even when it fails.
    """
    base = d[d.epoch == 0]
    rows, arms = [], sorted(base.arm.unique())
    ref_tag = arms[0]
    ref = base[base.arm == ref_tag].set_index(["seed", "fold", "smiles"]).logodds.sort_index()
    for t in arms[1:]:
        got = base[base.arm == t].set_index(["seed", "fold", "smiles"]).logodds.sort_index()
        same_index = ref.index.equals(got.index)
        gap = float((ref - got).abs().max()) if same_index else np.nan
        rows.append({"check": f"{t} epoch-0 base model matches {ref_tag}",
                     "ok": bool(same_index and gap == 0.0),
                     "detail": (f"max |diff| {gap:.2e} over {len(ref)} rows" if same_index
                                else "epoch-0 molecules/folds differ between arms")})
    return pd.DataFrame(rows)


def epoch_metrics(d):
    """One row per (arm, seed, epoch, fold). Canonical predictions only."""
    rows = []
    for (arm, seed, epoch, fold), g in d.groupby(["arm", "seed", "epoch", "fold"]):
        if g.y.nunique() < 2:
            continue
        p = sigmoid(g.logodds)
        rows.append({"arm": arm, "seed": seed, "epoch": epoch, "fold": fold, "n": len(g),
                     "auroc": roc_auc_score(g.y, g.logodds),
                     "auprc": average_precision_score(g.y, g.logodds),
                     "brier": float(np.mean((g.y - p) ** 2)),
                     "ece": float(ece(g.y.to_numpy(), p)),
                     "logloss": log_loss(g.y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
                     "mean_abs_logodds": float(np.mean(np.abs(g.logodds)))})
    return pd.DataFrame(rows)


def matched_epoch(em, a, b):
    """b minus a at each epoch, paired by seed, on both folds. Every epoch is reported."""
    rows = []
    for fold in ("valid", "test"):
        for epoch in sorted(em.epoch.unique()):
            if epoch == 0:
                continue   # the base model, identical by construction
            sel = em[(em.fold == fold) & (em.epoch == epoch)]
            x = sel[sel.arm == a].set_index("seed")
            z = sel[sel.arm == b].set_index("seed")
            shared = sorted(set(x.index) & set(z.index))
            if not shared:
                continue
            for col in ("auroc", "auprc", "brier", "ece", "logloss", "mean_abs_logodds"):
                dlt = z.loc[shared, col] - x.loc[shared, col]
                rows.append({"fold": fold, "epoch": epoch, "metric": col,
                             f"{a}_mean": float(x.loc[shared, col].mean()),
                             f"{b}_mean": float(z.loc[shared, col].mean()),
                             "delta_mean": float(dlt.mean()),
                             "seeds_up": int((dlt > 0).sum()), "seeds": len(shared)})
    return pd.DataFrame(rows)


def figure(em, arms):
    """Validation and test AUROC against epoch, one line per arm, individual seeds behind it.

    Palette and output conventions come from scripts/make_figures.py so the pilot figure sits in the
    same visual system as the manuscript's, without making it a manuscript figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.make_figures import BLUE, FAINT, GREEN, GREY, VERMILION

    colour = dict(zip(arms, [BLUE, VERMILION, GREEN]))
    os.makedirs(FIGDIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=True)
    for ax, fold in zip(axes, ("valid", "test")):
        for t in arms:
            g = em[(em.arm == t) & (em.fold == fold)]
            if g.empty:
                continue
            for _, gs in g.groupby("seed"):          # individual seeds, so n=3 is visible
                gs = gs.sort_values("epoch")
                ax.plot(gs.epoch, gs.auroc, color=colour[t], alpha=0.30, lw=0.9, zorder=1)
            m = g.groupby("epoch").auroc.mean().sort_index()
            ax.plot(m.index, m.values, color=colour[t], lw=2.0, marker="o", ms=4,
                    label=LABEL.get(t, t), zorder=2)
        ax.axhline(0.5, color=FAINT, lw=0.8, zorder=0)
        ax.set_title(f"{fold} AUROC", color=GREY)
        ax.set_xlabel("epoch (0 = base model)")
        ax.set_xticks(sorted(em.epoch.unique()))
    axes[0].set_ylabel("AUROC")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{FIGDIR}/smiles_aug_curves.{ext}")
    plt.close(fig)
    print(f"-> {FIGDIR}/smiles_aug_curves.png (+.pdf)")


def main(arms):
    d = load(arms)
    present = [t for t in arms if t in set(d.arm)]

    print("\n## Integrity: the base model is shared across arms\n")
    chk = check_base_model_agrees(d)
    print(chk.to_string(index=False) if len(chk) else "  (only one arm present)")

    em = epoch_metrics(d)
    em.to_csv(OUT_EPOCH, index=False)

    print("\n## Canonical metrics by epoch (mean over seeds; epoch 0 = base model)\n")
    show = em.groupby(["fold", "arm", "epoch"])[["auroc", "auprc", "brier", "ece",
                                                 "mean_abs_logodds"]].mean().round(3)
    print(show.to_string())

    print("\n## Per seed, test AUROC by epoch\n")
    piv = em[em.fold == "test"].pivot_table(index=["arm", "seed"], columns="epoch",
                                            values="auroc").round(3)
    print(piv.to_string())

    matches = []
    if "smilesaug_B" in present and "smilesaug_C" in present:
        mm = matched_epoch(em, "smilesaug_B", "smilesaug_C")
        mm.to_csv(OUT_MATCH, index=False)
        matches.append(mm)
        print("\n## Matched-epoch C minus B (diagnostic; every epoch shown, not a best-of)\n")
        print(mm[mm.fold == "test"].round(4).to_string(index=False))

    if len(present) > 1:
        figure(em, present)

    print(f"\n-> {OUT_EPOCH}" + (f", {OUT_MATCH}" if matches else ""))
    print("\nNOTE: canonical predictions only. Rewritten-SMILES metrics per epoch are not "
          "recoverable -- intermediate adapters were never saved -- and training loss was never "
          "persisted, so no train/validation gap can be shown.")
    return 0 if (len(chk) == 0 or chk.ok.all()) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="smilesaug_A,smilesaug_B,smilesaug_C")
    a = ap.parse_args()
    sys.exit(main(a.arms.split(",")))
