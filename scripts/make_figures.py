"""Figures for the write-up. Reads only saved result CSVs, so it refits nothing.

Usage: python scripts/make_figures.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results/figures"
PALETTE = {"rf": "#2d6a9f", "xgb": "#c2693a", "logreg": "#7a8b99",
           "ensemble": "#1b4332", "qwen_zeroshot": "#9b5fa8", "qwen_qlora": "#b03a5b"}


def fig_similarity():
    """AUROC against how close the nearest training molecule is."""
    d = pd.read_csv("results/generalization_bins.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    order = sorted(d["bin"].unique())
    for name, g in d.groupby("model"):
        g = g.set_index("bin").reindex(order).dropna(subset=["auroc"])
        ax.plot(g.index, g.auroc, marker="o", label=name, color=PALETTE.get(name), lw=2)
    ax.axhline(0.5, ls="--", c="#999", lw=1)
    ax.text(0.02, 0.505, "chance", color="#777", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_xlabel("maximum Tanimoto similarity to any training molecule")
    ax.set_ylabel("test AUROC (pooled over 10 scaffold seeds)")
    ax.set_title("TG2 potency ranking degrades on unfamiliar chemistry")
    ax.set_ylim(0.35, 1.0)
    ax.legend(frameon=False, fontsize=8)
    counts = d[d.model == "rf"].set_index("bin").reindex(order)["n"]
    for x, n in enumerate(counts):
        if not np.isnan(n):
            ax.annotate(f"n={int(n)}", (x, 0.37), ha="center", fontsize=7, color="#777")
    fig.tight_layout()
    fig.savefig(f"{OUT}/similarity_vs_auroc.png", dpi=160)


def fig_selective():
    """Risk-coverage: error rate of what you keep, by abstention criterion."""
    d = pd.read_csv("results/uncertainty_selective.csv")
    d = d[d.split == "scaffold"].groupby(["criterion", "coverage"])["error"].agg(["mean", "sem"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = {"confidence": "#1b4332", "agreement": "#2d6a9f", "similarity": "#c2693a", "random": "#999999"}
    for crit, g in d.groupby("criterion"):
        ax.errorbar(g.coverage, g["mean"], yerr=g["sem"], marker="o", capsize=2,
                    label=crit, color=colors.get(crit), lw=2)
    ax.set_xlabel("fraction of molecules kept (coverage)")
    ax.set_ylabel("error rate on kept molecules")
    ax.set_title("Abstaining on low confidence works; abstaining on low similarity does not")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/risk_coverage.png", dpi=160)


def fig_conformal():
    """Conformal sets get wider under scaffold shift instead of losing coverage."""
    d = pd.read_csv("results/uncertainty_conformal.csv")
    d = d[~d.mondrian].groupby(["split", "alpha"])[["target_coverage", "coverage", "mean_set_size"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    labels = [f"{s}\nalpha={a}" for s, a in d.index]
    x = np.arange(len(d))
    axes[0].bar(x, d.coverage, color=["#2d6a9f", "#2d6a9f", "#c2693a", "#c2693a"])
    for i, t in enumerate(d.target_coverage):
        axes[0].hlines(t, i - 0.4, i + 0.4, color="k", ls="--", lw=1.2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("empirical coverage"); axes[0].set_ylim(0.7, 1.0)
    axes[0].set_title("Coverage holds (dashed = target)", fontsize=10)
    axes[1].bar(x, d.mean_set_size, color=["#2d6a9f", "#2d6a9f", "#c2693a", "#c2693a"])
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("mean prediction-set size")
    axes[1].set_title("...by becoming less decisive", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/conformal.png", dpi=160)


def fig_models():
    """Headline model comparison with 95% CIs over seeds."""
    rows = []
    base = pd.read_csv("results/baselines_tg2_combined.csv")
    base = base[base.task == "classification"]
    for m in ["prior", "logreg", "rf", "xgb"]:
        rows.append((m, base[base.model == m].auroc.values))
    tuned = pd.read_csv("results/tuned_baselines_tg2.csv")
    rows.append(("rf_tuned", tuned[tuned.model == "rf_tuned"].auroc.values))
    ens = pd.read_csv("results/uncertainty_ensemble.csv")
    rows.append(("ensemble", ens[(ens.split == "scaffold") & (ens.model == "ensemble")].auroc.values))
    zs = pd.read_csv("results/jev_probe_tg2.csv")
    rows.append(("qwen_zeroshot", zs[zs.model == "jev_smiles+name"].auroc.values))
    q = "results/jev_qlora_tg2_combined.csv"
    if os.path.exists(q):
        v = pd.read_csv(q).auroc.values
        rows.append((f"qwen_qlora (n={len(v)})", v))

    rows = [(n, v[~np.isnan(v)]) for n, v in rows if len(v)]
    rows.sort(key=lambda r: np.mean(r[1]))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(rows))
    means = [np.mean(v) for _, v in rows]
    errs = [1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 for _, v in rows]
    cols = ["#b03a5b" if "qwen" in n else "#2d6a9f" for n, _ in rows]
    ax.barh(y, means, xerr=errs, color=cols, capsize=3)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows], fontsize=9)
    ax.axvline(0.5, ls="--", c="#999", lw=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("test AUROC, mean with 95% CI over scaffold seeds")
    ax.set_title("TG2 potency, 631 molecules, identical scaffold splits")
    fig.tight_layout()
    fig.savefig(f"{OUT}/model_comparison.png", dpi=160)


def fig_forgetting():
    """Overall accuracy rises; the novel-subset curve swings in both directions under both lambdas."""
    d = pd.read_csv("results/kl_compare_det_kl.csv")
    d = d[d.epoch.astype(str).str.isdigit() & d.overall_auroc.notna()].astype({"epoch": int})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    style = {0.0: ("#b03a5b", "lambda = 0 (no anchors)"), 1.0: ("#1b4332", "lambda = 1 (paper default)")}
    for ax, (col, lo, hi, title) in zip(axes, [
            ("overall_auroc", None, None, "All test molecules"),
            ("novel_auroc", "novel_lo", "novel_hi", "Max Tanimoto to train < 0.5 (42 molecules, 6 actives)")]):
        for lam, g in d.groupby("lam"):
            c, lab = style.get(lam, ("#777", str(lam)))
            g = g.sort_values("epoch")
            ax.plot(g.epoch, g[col], marker="o", color=c, lw=2, label=lab)
            if lo and g[lo].notna().all():
                ax.fill_between(g.epoch, g[lo], g[hi], color=c, alpha=0.12)
            elif col == "overall_auroc":
                ax.fill_between(g.epoch, g[col] - g.overall_sd, g[col] + g.overall_sd, color=c, alpha=0.12)
        ax.axhline(0.5, ls="--", c="#999", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epochs of QLoRA (0 = untouched base model)")
        ax.set_xticks(sorted(d.epoch.unique()))
    axes[0].set_ylabel("test AUROC")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Overall accuracy rises; the unfamiliar-chemistry curve is noise", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/forgetting.png", dpi=160)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_similarity, fig_selective, fig_conformal, fig_models, fig_forgetting,
              fig_rank_distribution, fig_paired_differences):
        f()
        print("wrote", f.__name__)
    print(f"figures in {OUT}/")


def _rank_shares():
    """Share of replicates each model lands at rank 1, 2, 3 -- per protocol and arm."""
    from scripts.analyse_ranking_stability import per_rep_mean
    m = per_rep_mean(pd.read_csv("results/ranking_stability_tg2.csv"))
    m["rank"] = m.groupby(["split", "arm", "rep"]).auroc.rank(ascending=False).astype(int)
    return (m.groupby(["split", "arm", "model", "rank"]).size()
            .div(m.groupby(["split", "arm", "model"]).size()).rename("share").reset_index())


def fig_rank_distribution():
    """Where each model lands across replicates. On paper_lopo the first place is not one model's."""
    s = _rank_shares()
    shades = {1: "#2d6a9f", 2: "#8fb3cd", 3: "#dde5ec"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True)
    for ax, split in zip(axes, ["paper_lopo", "scaffold"]):
        g = s[s.split == split]
        rows = [(arm, model) for arm in ("seed", "order") for model in ("rf", "xgb", "logreg")]
        y = np.arange(len(rows))
        for rank in (1, 2, 3):
            vals = [g[(g.arm == a) & (g.model == m) & (g["rank"] == rank)].share.sum()
                    for a, m in rows]
            left = [sum(g[(g.arm == a) & (g.model == m) & (g["rank"] < rank)].share)
                    for a, m in rows]
            ax.barh(y, vals, left=left, color=shades[rank], height=0.72,
                    label=f"rank {rank}" if split == "paper_lopo" else None)
            for i, (v, l) in enumerate(zip(vals, left)):
                if v >= 0.18:
                    ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if rank == 1 else "#33414d")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m}  ({a})" for a, m in rows], fontsize=9)
        ax.axhline(2.5, color="#bbb", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_title("publication held-out, 11 folds" if split == "paper_lopo"
                     else "scaffold, 20 folds", fontsize=10)
        ax.invert_yaxis()
    axes[0].set_xlabel("share of 10 replicates")
    axes[1].set_xlabel("share of 10 replicates")
    axes[0].legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
                   bbox_to_anchor=(0.5, -0.42))
    fig.suptitle("Which model is best depends on the perturbation, not the data", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(f"{OUT}/ranking_distribution.png", dpi=160, bbox_inches="tight")


def fig_paired_differences():
    """Statistical uncertainty (the bar) against algorithmic instability (the dots), one axis each.

    The bar is the publication-clustered CI of the reference configuration -- what sampling error
    alone allows. The dots are the per-replicate means. Where the dots straddle zero, the sign of
    the difference is a property of the run rather than of the models.
    """
    from scripts.analyse_ranking_stability import pair_spread, per_rep_mean
    d = pd.read_csv("results/ranking_stability_tg2.csv")
    s = pd.read_csv("results/ranking_stability_summary_tg2.csv")
    ci = s[s.section == "paired"]
    sp = pair_spread(per_rep_mean(d))
    pairs = ["rf - xgb", "logreg - rf", "logreg - xgb"]
    marks = {"seed": ("o", "#c2693a"), "order": ("^", "#7a8b99")}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, split in zip(axes, ["paper_lopo", "scaffold"]):
        for i, pair in enumerate(pairs):
            c = ci[(ci.split == split) & (ci.pair == pair)]
            if len(c):
                r = c.iloc[0]
                ax.plot([r.ci_lo, r.ci_hi], [i, i], color="#2d6a9f", lw=7, alpha=0.3,
                        solid_capstyle="butt",
                        label="95% CI, publications resampled" if i == 0 else None)
                ax.plot(r.mean_diff, i, "|", color="#2d6a9f", ms=14, mew=2)
            for arm, (mk, col) in marks.items():
                g = sp[(sp.split == split) & (sp.arm == arm) & (sp.pair == pair)]
                if not len(g):
                    continue
                w = d[(d.split == split) & (d.arm == arm)]
                wide = per_rep_mean(w).pivot_table(index="rep", columns="model", values="auroc")
                a, b = pair.split(" - ")
                vals = (wide[a] - wide[b]).dropna()
                off = 0.17 if arm == "seed" else -0.17
                ax.plot(vals, np.full(len(vals), i + off), mk, color=col, ms=4.5, alpha=0.85,
                        label=f"per replicate, {arm} arm" if i == 0 else None)
        ax.axvline(0, color="#333", lw=1)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs, fontsize=9)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference in mean AUROC")
        ax.set_title("publication held-out, 11 folds" if split == "paper_lopo"
                     else "scaffold, 20 folds", fontsize=10)
    axes[1].set_xlim(-0.03, 0.03)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="lower center",
                   bbox_to_anchor=(1.05, -0.45))
    fig.suptitle("No pair clears zero, and on the left the dots cross it too", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    fig.savefig(f"{OUT}/paired_differences.png", dpi=160, bbox_inches="tight")
