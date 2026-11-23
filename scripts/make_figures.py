"""Figures for the write-up. Reads only saved result CSVs, so it refits nothing.

Usage: python scripts/make_figures.py

Dataset per figure, because the two label policies must not be mixed inside one panel:

    1 similarity_vs_auroc     tg2v2 (720)  sota_tg2v2_bands_scaffold.csv
    2 model_comparison        tg2v2 (720)  sota_tg2v2.csv + det20 Qwen arm + zero-shot probe
    3 conformal               tg2v2 (720)  uncertainty_conformal_tg2v2.csv
    4 risk_coverage           tg2v2 (720)  uncertainty_selective_tg2v2.csv
    5 forgetting              tg2  (631)   the KL experiments are stopped and are a v1 result (5.5)
    6 ranking_distribution    tg2  (631)   no v2 stability sweep exists
    7 paired_differences      tg2  (631)   same

Figure 2 deliberately does NOT read results/jev_qlora_tg2_combined.csv: that arm is a single
nondeterministic draw, superseded by the 20-seed deterministic run (paper 5.23).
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

# Four categorical hues, Okabe-Ito, checked with the dataviz validator at --pairs all: every
# check passes (worst CVD pair deutan dE 9.5, normal-vision 15.3, all >= 3:1 on white).
# The previous palette failed three of the five -- its two Qwen colours were dE 12.6 apart in
# normal vision, i.e. hard to separate even with full colour sight, in the one figure that
# carries both.
BLUE, VERMILION, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#785EF0"
GREY, FAINT, RULE = "#595f66", "#b9bec4", "#8c9196"
BLUE_RAMP = ["#0072B2", "#6BAED6", "#D4E4F2"]  # sequential, one hue, light to dark

PALETTE = {"rf": BLUE, "xgb": VERMILION, "logreg": GREEN, "ensemble": GREEN,
           "qwen_zeroshot": PURPLE, "qwen_qlora": PURPLE}

CHEAP = ["rf", "xgb", "logreg"]  # the three indistinguishable fingerprint baselines

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6b7177", "axes.labelcolor": "#2b2f33", "text.color": "#2b2f33",
    "xtick.color": "#4a4f54", "ytick.color": "#4a4f54",
    "axes.grid": True, "grid.color": "#e4e7ea", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.markersize": 4.5,
    "pdf.fonttype": 42,  # editable text rather than outlines, which typesetters ask for
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


def _band_order(bands):
    """Bands are strings like "[0.4, 0.5)"; sort them by their lower bound, not lexically."""
    return sorted(bands, key=lambda b: float(b.strip("[)").split(",")[0]))


def fig_similarity():
    """AUROC against how close the nearest training molecule is, on the corrected labels.

    Ten entrants is past the point where one hue each is readable, so the three cheap baselines
    carry the colour and the seven learned representations go to a single grey: the claim is
    about the collective collapse below 0.4, not about any one learned model.
    """
    d = pd.read_csv("results/sota_tg2v2_bands_scaffold.csv")
    order = _band_order(d["band"].unique())
    x = {b: i for i, b in enumerate(order)}
    fig, ax = plt.subplots(figsize=(7, 4.2))

    for name, g in d.groupby("model"):
        if name in CHEAP:
            continue
        g = g.dropna(subset=["auroc"]).sort_values("band", key=lambda s: s.map(x))
        ax.plot(g.band.map(x), g.auroc, marker="o", color=FAINT, lw=1.1, ms=3, zorder=2)
    ax.plot([], [], color=FAINT, lw=1.1, marker="o", ms=3,
            label="seven learned representations")

    for name in CHEAP:
        g = d[d.model == name].dropna(subset=["auroc"]).sort_values("band", key=lambda s: s.map(x))
        ax.plot(g.band.map(x), g.auroc, marker="o", color=PALETTE[name], label=name, zorder=3)

    ax.axhline(0.5, ls="--", c=RULE, lw=1, zorder=1)
    ax.text(0.015, 0.505, "chance", color=GREY, fontsize=8,
            transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("maximum Tanimoto similarity to any training molecule")
    ax.set_ylabel("test AUROC (pooled over 20 scaffold seeds)")
    ax.set_title("TG2 potency ranking degrades on unfamiliar chemistry")
    ax.set_ylim(0.02, 1.0)
    ax.legend(frameon=False, loc="upper left")

    # The active count, not just n: the leftmost band is 32 molecules holding 2 actives, so the
    # spread across models there is resolution, not ten separate findings.
    ref = d[d.model == "rf"].set_index("band")
    for b, i in x.items():
        if b in ref.index:
            r = ref.loc[b]
            ax.annotate(f"n={int(r.n_molecules)}\n{round(r.n_molecules * r.positive_rate)} active",
                        (i, 0.045), ha="center", fontsize=7, color=GREY, linespacing=1.3)
    save(fig, "similarity_vs_auroc")


def fig_models():
    """Headline model comparison on the corrected labels, with 95% CIs over scaffold seeds.

    Dots rather than bars: AUROC has a floor at 0.5, and a bar from zero that is then clipped to
    start at 0.45 overstates every difference in it.

    Every row is on the same 20 frozen scaffold folds. The ensemble was re-run onto them on
    2026-11-23 (`run_sota.py --model ensemble`) and now comes from this same file; the older
    results/uncertainty_ensemble_tg2v2.csv is NOT read here and is not comparable to these rows,
    because run_uncertainty.py re-derives its own scaffold split rather than reading the committed
    one, which alone put its random forest 0.044 of AUROC higher.

    The Qwen arm is matched too: its mean is 0.0265 below this file's XGBoost, which is the paired
    figure the 20-seed comparison reports, so the two were scored on the same splits.
    """
    sota = pd.read_csv("results/sota_tg2v2.csv")
    sota = sota[sota.split == "scaffold"]
    # The ensemble is the mean of logreg/rf/xgb, so it belongs to the fingerprint family rather
    # than to the learned representations it is plotted against.
    rows = [(m, "cheap" if m in CHEAP or m == "ensemble" else "learned", g.auroc.values)
            for m, g in sota.groupby("model")]

    zs = pd.read_csv("results/jev_probe_tg2_tg2v2.csv")
    rows.append(("qwen zero-shot", "qwen", zs[zs.model == "jev_smiles+name"].auroc.values))
    det = pd.read_csv("results/jev_qlora_tg2_tg2v2_det20.csv")
    assert len(det) == 20 and det.deterministic.all(), "figure 2 wants the deterministic 20-seed arm"
    rows.append(("qwen QLoRA, fine-tuned", "qwen", det.auroc.values))

    rows = [(n, k, v[~np.isnan(v)]) for n, k, v in rows]
    rows = [r for r in rows if len(r[2])]
    rows.sort(key=lambda r: np.mean(r[2]))
    # Say so on the row itself where a row rests on fewer seeds than the rest of the panel.
    rows = [(f"{n}  ({len(v)} seeds)" if len(v) != 20 else n, k, v) for n, k, v in rows]

    colour = {"cheap": BLUE, "learned": GREY, "qwen": PURPLE}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    y = np.arange(len(rows))
    for i, (name, kind, v) in enumerate(rows):
        err = 1.96 * np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
        ax.errorbar(np.mean(v), i, xerr=err, fmt="o", color=colour[kind], ms=6,
                    capsize=3, lw=1.6, zorder=3)
    ax.axvline(0.5, ls="--", c=RULE, lw=1, zorder=1)
    ax.text(0.5, len(rows) / 2, " chance", color=GREY, fontsize=8, ha="left",
            va="center", rotation=90)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in rows])
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("test AUROC, mean with 95% CI over scaffold seeds")
    ax.set_title("TG2 potency, 720 molecules (corrected labels), scaffold splits")
    ax.grid(axis="y", visible=False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
               [("fingerprint baselines", BLUE), ("learned representations", GREY),
                ("Qwen 9B", PURPLE)]]
    ax.legend(handles=handles, frameon=False, loc="lower right")
    save(fig, "model_comparison")


def fig_conformal():
    """Conformal sets get wider under scaffold shift instead of losing coverage."""
    d = pd.read_csv("results/uncertainty_conformal_tg2v2.csv")
    d = d[~d.mondrian].groupby(["split", "alpha"])[
        ["target_coverage", "coverage", "mean_set_size"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    labels = [f"{s}\nalpha={a}" for s, a in d.index]
    cols = [BLUE if s == "random" else VERMILION for s, _ in d.index]
    x = np.arange(len(d))

    # Dots, not bars: coverage is a level read against its target, and a bar from zero clipped to
    # start at 0.7 would turn a 0.01 miss into half a panel.
    for i, (c, t) in enumerate(zip(d.coverage, d.target_coverage)):
        axes[0].vlines(i, min(c, t), max(c, t), color=cols[i], lw=1.4, zorder=2)
        axes[0].plot(i, t, "_", color="#2b2f33", ms=16, mew=1.6, zorder=3)
        axes[0].plot(i, c, "o", color=cols[i], ms=7, zorder=4)
    axes[0].set_ylabel("empirical coverage")
    axes[0].set_ylim(0.76, 0.94)
    axes[0].set_title("Coverage holds (bar = target, dot = achieved)")

    axes[1].bar(x, d.mean_set_size, color=cols, width=0.68)
    axes[1].set_ylabel("mean prediction-set size")
    axes[1].set_title("...by becoming less decisive")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="x", visible=False)
    save(fig, "conformal")


def fig_selective():
    """Risk-coverage: error rate of what you keep, by abstention criterion."""
    d = pd.read_csv("results/uncertainty_selective_tg2v2.csv")
    d = (d[d.split == "scaffold"].groupby(["criterion", "coverage"])["error"]
         .agg(["mean", "sem"]).reset_index())
    colors = {"confidence": BLUE, "agreement": GREEN, "similarity": VERMILION, "random": GREY}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for crit, g in d.groupby("criterion"):
        ax.errorbar(g.coverage, g["mean"], yerr=g["sem"], marker="o", capsize=2,
                    label=crit, color=colors.get(crit, GREY))
    ax.set_xlabel("fraction of molecules kept (coverage)")
    ax.set_ylabel("error rate on kept molecules")
    ax.set_title("Abstaining on low confidence works; abstaining on low similarity does not")
    ax.legend(frameon=False)
    save(fig, "risk_coverage")


def fig_forgetting():
    """Overall accuracy rises; the novel-subset curve swings both ways under both lambdas."""
    d = pd.read_csv("results/kl_compare_det_kl.csv")
    d = d[d.epoch.astype(str).str.isdigit() & d.overall_auroc.notna()].astype({"epoch": int})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    style = {0.0: (VERMILION, "lambda = 0 (no anchors)"), 1.0: (BLUE, "lambda = 1 (paper default)")}
    for ax, (col, lo, hi, title) in zip(axes, [
            ("overall_auroc", None, None, "All test molecules"),
            ("novel_auroc", "novel_lo", "novel_hi",
             "Max Tanimoto to train < 0.5 (42 molecules, 6 actives)")]):
        for lam, g in d.groupby("lam"):
            c, lab = style.get(lam, (GREY, str(lam)))
            g = g.sort_values("epoch")
            ax.plot(g.epoch, g[col], marker="o", color=c, label=lab)
            if lo and g[lo].notna().all():
                ax.fill_between(g.epoch, g[lo], g[hi], color=c, alpha=0.12)
            elif col == "overall_auroc":
                ax.fill_between(g.epoch, g[col] - g.overall_sd, g[col] + g.overall_sd,
                                color=c, alpha=0.12)
        ax.axhline(0.5, ls="--", c=RULE, lw=1)
        ax.set_title(title)
        ax.set_xlabel("epochs of QLoRA (0 = untouched base model)")
        ax.set_xticks(sorted(d.epoch.unique()))
    axes[0].set_ylabel("test AUROC")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Overall accuracy rises; the unfamiliar-chemistry curve is noise", fontsize=11)
    fig.tight_layout()
    save(fig, "forgetting")


def _rank_shares():
    """Share of replicates each model lands at rank 1, 2, 3 -- per protocol and arm."""
    from scripts.analyse_ranking_stability import per_rep_mean
    m = per_rep_mean(pd.read_csv("results/ranking_stability_tg2.csv"))
    m["rank"] = m.groupby(["split", "arm", "rep"]).auroc.rank(ascending=False).astype(int)
    return (m.groupby(["split", "arm", "model", "rank"]).size()
            .div(m.groupby(["split", "arm", "model"]).size()).rename("share").reset_index())


def fig_rank_distribution():
    """Where each model lands across replicates. On paper_lopo first place is not one model's."""
    s = _rank_shares()
    shades = dict(zip((1, 2, 3), BLUE_RAMP))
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
                            color="white" if rank == 1 else "#2b2f33")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m}  ({a})" for a, m in rows])
        ax.axhline(2.5, color="#d4d8db", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_title("publication held-out, 11 folds" if split == "paper_lopo"
                     else "scaffold, 20 folds")
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[0].set_xlabel("share of 10 replicates")
    axes[1].set_xlabel("share of 10 replicates")
    axes[0].legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    fig.suptitle("Which model is best depends on the perturbation, not the data", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    save(fig, "ranking_distribution")


def fig_paired_differences():
    """Statistical uncertainty (the bar) against algorithmic instability (the dots).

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
    marks = {"seed": ("o", VERMILION), "order": ("^", GREY)}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, split in zip(axes, ["paper_lopo", "scaffold"]):
        for i, pair in enumerate(pairs):
            c = ci[(ci.split == split) & (ci.pair == pair)]
            if len(c):
                r = c.iloc[0]
                ax.plot([r.ci_lo, r.ci_hi], [i, i], color=BLUE, lw=7, alpha=0.3,
                        solid_capstyle="butt",
                        label="95% CI, publications resampled" if i == 0 else None)
                ax.plot(r.mean_diff, i, "|", color=BLUE, ms=14, mew=2)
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
        ax.axvline(0, color="#2b2f33", lw=1)
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference in mean AUROC")
        ax.set_title("publication held-out, 11 folds" if split == "paper_lopo"
                     else "scaffold, 20 folds")
    axes[1].set_xlim(-0.03, 0.03)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="lower center",
                   bbox_to_anchor=(1.05, -0.45))
    fig.suptitle("No pair clears zero, and on the left the dots cross it too", fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.3)
    save(fig, "paired_differences")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_similarity, fig_models, fig_conformal, fig_selective, fig_forgetting,
              fig_rank_distribution, fig_paired_differences):
        f()
        print("wrote", f.__name__)
    print(f"figures in {OUT}/ (png at 300 dpi and pdf)")
