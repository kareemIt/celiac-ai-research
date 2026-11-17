"""Evaluate the ordinal-objective pilot against the existing Qwen baseline on identical folds.

Arms (scripts/run_jev_ordinal.py): B ordinal, C shuffled-level control, D coarse-category control.
**Arm A is the committed binary run** in results/jev_qlora_preds_tg2v2.csv and is the primary
comparison; the ten cheap/learned baselines in results/sota_preds_tg2v2.csv are references only.

Every arm is scored on the untouched binary label `y` and on the true potency level, on the same
scaffold folds, with paired per-seed differences against arm A. With a handful of pilot seeds the
intervals are wide by construction -- the pilot is for feasibility, control behaviour and effect-size
estimation, not for establishing improvement. `mde()` prints what the pilot could and could not have
resolved, so the write-up cannot quietly read a null as evidence of no effect.

Endpoint families, as requested on 2026-11-16:
  1 binary        AUROC and AUPRC on the original activity task
  2 ordinal       potency-prediction quality: Spearman and MAE against true pIC50 and true level
  3 nearthresh    near-threshold and cliff pair ranking
  4 class         false positives and false negatives
  5 novelty       performance by nearest-train Tanimoto (unfamiliar structures)
  6 calibration   ECE, Brier, and selective prediction
  7 publication   per-publication error and the class-prior correlation

Usage: python scripts/analyse_ordinal_pilot.py [--seeds 0,1,2,3]
Outputs: results/<prefix>_<family>.csv (default prefix `pilot`)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import (TIE_DRAWS, boot_ci, holm, nearest_train_similarity,  # noqa: E402
                                 SIM_EDGES, sigmoid)
from export_splits import dataset  # noqa: E402
from src.data import ordinal, tg2  # noqa: E402
from src.evaluation import metrics  # noqa: E402

RESULTS = ROOT / "results"
BASE = "A_binary"          # the existing Qwen run: the primary comparison
ARMS = ("B", "C", "D")
THRESHOLD = 0.5
RNG_SEED = 0


def mde(sd, n, power=0.8, alpha=0.05):
    """Minimum detectable paired difference, two-sided t."""
    if not np.isfinite(sd) or n < 3:
        return np.nan
    return sd / np.sqrt(n) * (stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1))


def load(seeds):
    """(model, seed, smiles, y, level, p_potent, score) over the pilot seeds' test folds.

    `p_potent` is the probability of the binary class, used for thresholded and calibration
    endpoints. `score` is the quantity used for ranking potency: the ordinal arms' expected level,
    arm A's log-odds. Arm A has no level distribution, so its ordinal quality is judged on the only
    score it has -- which is the point of the comparison.
    """
    frames = []
    a = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    a = a[(a.fold == "test") & a.seed.isin(seeds)]
    frames.append(pd.DataFrame({"model": BASE, "seed": a.seed, "smiles": a.smiles, "y": a.y,
                                "p_potent": sigmoid(a.logodds.to_numpy()),
                                "score": a.logodds.to_numpy()}))
    for arm in ARMS:
        path = RESULTS / f"jev_ordinal_preds_{arm}.csv"
        if not path.exists():
            print(f"  (skipping arm {arm}: {path.name} not present)")
            continue
        d = pd.read_csv(path)
        d = d[(d.fold == "test") & d.seed.isin(seeds)]
        if d.empty:
            continue
        frames.append(pd.DataFrame({"model": arm, "seed": d.seed, "smiles": d.smiles, "y": d.y,
                                    "p_potent": d.p_potent, "score": d.exp_level}))
    both = pd.concat(frames, ignore_index=True)

    # reference baselines, same folds
    s = pd.read_csv(RESULTS / "sota_preds_tg2v2.csv")
    s = s[(s.split == "scaffold") & s.seed.isin(seeds)]
    both = pd.concat([both, pd.DataFrame({"model": s.model.astype(str), "seed": s.seed,
                                          "smiles": s.smiles, "y": s.y, "p_potent": s.p,
                                          "score": s.p})], ignore_index=True)

    # truth: the stored binary label, the true level, and the measured pIC50
    pic = ordinal.pic50()
    tab = tg2.combined("classification", blank_qualifier="exact")
    smiles_all = tab.smiles.tolist()
    lv = {}
    from src.data import chem
    for seed in seeds:
        tr, _, _ = chem.scaffold_split(smiles_all, seed=seed)
        s_lv, _, _ = ordinal.levels(smiles_all, [smiles_all[i] for i in tr])
        lv[seed] = s_lv
    both["level"] = [lv[sd][sm] for sd, sm in zip(both.seed, both.smiles)]
    both["pic50"] = both.smiles.map(pic)

    folds = {sd: set(both[(both.model == BASE) & (both.seed == sd)].smiles) for sd in seeds}
    for (m, sd), g in both.groupby(["model", "seed"]):
        assert set(g.smiles) == folds[sd], f"{m} seed {sd} is not scored on arm A's test fold"
    return both


def paired(long, value_col, by, rng, higher_is_better=True, base=BASE):
    """Per-(model, bucket) mean plus the paired per-seed difference against `base`.

    An empty input is normal, not an error: a small test fold can contain no scorable molecule pair
    in a bucket at all (seed 0's 42-molecule fold has none), so the family is simply absent.
    """
    if len(long) == 0 or "model" not in long.columns:
        return pd.DataFrame()
    ref = long[long.model == base].set_index(by + ["seed"])[value_col]
    rows = []
    for key, g in long.groupby(["model"] + by, observed=True):
        model, rest = key[0], list(key[1:])
        v = g.set_index(by + ["seed"])[value_col]
        row = {"model": model, **dict(zip(by, rest)), "seeds": int(v.notna().sum()),
               "mean": v.mean(), "sd": v.std() if len(v) > 1 else np.nan}
        if model != base:
            d = (v - ref.reindex(v.index)).dropna()
            if not higher_is_better:
                d = -d
            lo, hi = boot_ci(d, rng)
            row.update({"d_vs_A": d.mean(), "d_lo": lo, "d_hi": hi,
                        "better_seeds": int((d > 0).sum()), "n_paired": len(d),
                        "sd_paired": d.std() if len(d) > 1 else np.nan,
                        "mde_at_n": mde(d.std() if len(d) > 1 else np.nan, len(d)),
                        "mde_at_20": mde(d.std() if len(d) > 1 else np.nan, 20),
                        "p_wilcoxon": (stats.wilcoxon(d).pvalue
                                       if len(d) >= 6 and d.abs().sum() else np.nan),
                        "p_t": stats.ttest_1samp(d, 0).pvalue if len(d) >= 3 else np.nan})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    if by:
        for _, g in out.groupby(by, dropna=False, observed=True):
            out.loc[g.index, "p_holm"] = holm(g.get("p_t", pd.Series(np.nan, index=g.index)))
    elif "p_t" in out:
        out["p_holm"] = holm(out.p_t)
    return out


# --- 1 binary -----------------------------------------------------------------------------------

def family_binary(preds, rng):
    rows = []
    for (m, sd), g in preds.groupby(["model", "seed"]):
        if g.y.nunique() < 2:
            continue
        rows.append({"model": m, "seed": sd, "auroc": roc_auc_score(g.y, g.p_potent),
                     "auprc": average_precision_score(g.y, g.p_potent)})
    long = pd.DataFrame(rows)
    out = []
    for metric in ("auroc", "auprc"):
        t = paired(long.rename(columns={metric: "value"}), "value", [], rng)
        out.append(t.assign(metric=metric))
    return pd.concat(out, ignore_index=True), long


# --- 2 ordinal ----------------------------------------------------------------------------------

def family_ordinal(preds, rng):
    """Potency-ranking quality. Spearman against the measured pIC50 is the headline, because it is
    free of the binning: it asks whether the model orders molecules by potency at all.

    MAE is reported only for the arms that predict a level; arm A's score is a log-odds on a
    different scale, so a level MAE for it would be meaningless and is left NaN.
    """
    rows = []
    for (m, sd), g in preds.groupby(["model", "seed"]):
        h = g.dropna(subset=["pic50"])
        r = {"model": m, "seed": sd, "n_pic50": len(h)}
        r["spearman_pic50"] = stats.spearmanr(h.score, h.pic50).statistic if len(h) > 5 else np.nan
        r["spearman_level"] = stats.spearmanr(g.score, g.level).statistic if len(g) > 5 else np.nan
        # restricted to actives: can it order potency WITHIN the class the binary label collapses?
        act = h[h.y == 1]
        r["spearman_pic50_actives"] = (stats.spearmanr(act.score, act.pic50).statistic
                                       if len(act) > 5 else np.nan)
        r["level_mae"] = (np.abs(g.score - g.level).mean() if m in ARMS else np.nan)
        rows.append(r)
    long = pd.DataFrame(rows)
    out = []
    for metric in ("spearman_pic50", "spearman_pic50_actives", "spearman_level"):
        out.append(paired(long.rename(columns={metric: "value"}), "value", [], rng)
                   .assign(metric=metric))
    out.append(paired(long.rename(columns={"level_mae": "value"}), "value", [], rng,
                      higher_is_better=False).assign(metric="level_mae"))
    return pd.concat(out, ignore_index=True), long


# --- 3 near-threshold and cliff pairs -----------------------------------------------------------

def family_nearthresh(preds, rng):
    pairs = pd.read_csv(RESULTS / "cliff_pairs_tg2v2.csv")
    rows = []
    for (m, sd), g in preds.groupby(["model", "seed"]):
        p = dict(zip(g.smiles, g.score))
        for kind, sel in [("cliff", pairs.is_cliff), ("near_threshold", ~pairs.is_cliff)]:
            hit = [1.0 if p[a] > p[b] else 0.5 if p[a] == p[b] else 0.0
                   for a, b in zip(pairs.smiles_pos[sel], pairs.smiles_neg[sel])
                   if a in p and b in p]
            if hit:
                rows.append({"model": m, "seed": sd, "pair_kind": kind, "pairs": len(hit),
                             "value": float(np.mean(hit))})
    long = pd.DataFrame(rows)
    return paired(long, "value", ["pair_kind"], rng), long


# --- 4 class errors -----------------------------------------------------------------------------

def family_class(preds, rng):
    rows = []
    for (m, sd), g in preds.groupby(["model", "seed"]):
        pos, neg = g[g.y == 1], g[g.y == 0]
        rows.append({"model": m, "seed": sd,
                     "fn_rate": (pos.p_potent < THRESHOLD).mean() if len(pos) else np.nan,
                     "fp_rate": (neg.p_potent >= THRESHOLD).mean() if len(neg) else np.nan,
                     "error_rate": ((g.p_potent >= THRESHOLD).astype(int) != g.y).mean()})
    long = pd.DataFrame(rows)
    out = []
    for metric in ("fn_rate", "fp_rate", "error_rate"):
        out.append(paired(long.rename(columns={metric: "value"}), "value", [], rng,
                          higher_is_better=False).assign(metric=metric))
    return pd.concat(out, ignore_index=True), long


# --- 5 unfamiliar structures --------------------------------------------------------------------

def family_novelty(preds, rng, sim):
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    assert m.max_tanimoto.notna().all()
    m["band"] = pd.cut(m.max_tanimoto, SIM_EDGES, include_lowest=True)
    rows = []
    for (mod, sd, band), g in m.groupby(["model", "seed", "band"], observed=True):
        if g.y.nunique() < 2:
            continue
        rows.append({"model": mod, "seed": sd, "band": str(band), "n": len(g),
                     "value": roc_auc_score(g.y, g.p_potent)})
    long = pd.DataFrame(rows)
    if long.empty:
        return long, long
    return paired(long, "value", ["band"], rng), long


# --- 6 calibration and selective prediction -----------------------------------------------------

def family_calibration(preds, rng):
    rng2 = np.random.default_rng(RNG_SEED)
    rows, sel = [], []
    for (m, sd), g in preds.groupby(["model", "seed"]):
        if g.y.nunique() < 2:
            continue
        mm = metrics.classification(g.y.to_numpy(), g.p_potent.to_numpy())
        rows.append({"model": m, "seed": sd, "ece": mm["ece"], "brier": mm["brier"]})
        conf = np.abs(g.p_potent.to_numpy() - 0.5)
        wrong = (g.p_potent.to_numpy() >= THRESHOLD).astype(int) != g.y.to_numpy()
        for cov in (1.0, 0.6, 0.4, 0.2):
            k = max(1, int(round(cov * len(g))))
            draws = [wrong[np.lexsort((rng2.permutation(len(conf)), -conf))[:k]].mean()
                     for _ in range(TIE_DRAWS)]
            sel.append({"model": m, "seed": sd, "coverage": cov, "value": float(np.mean(draws))})
    cal, sell = pd.DataFrame(rows), pd.DataFrame(sel)
    out = []
    for metric in ("ece", "brier"):
        out.append(paired(cal.rename(columns={metric: "value"}), "value", [], rng,
                          higher_is_better=False).assign(metric=metric))
    selective = paired(sell, "value", ["coverage"], rng, higher_is_better=False)
    return pd.concat(out, ignore_index=True), selective


# --- 7 publication patterns ---------------------------------------------------------------------

def family_publication(preds):
    paper_of = dataset("exact").set_index("smiles").paper.dropna()
    m = preds.assign(paper=preds.smiles.map(paper_of)).dropna(subset=["paper"])
    m = m.assign(wrong=((m.p_potent >= THRESHOLD).astype(int) != m.y).astype(float))
    per_pub, tests = [], []
    for model, g in m.groupby("model"):
        by = g.groupby("paper")
        tab = pd.DataFrame({"model": model, "molecules": by.smiles.nunique(), "rows": by.size(),
                            "active_fraction": by.y.mean(), "error_rate": by.wrong.mean(),
                            "fn_rate": g[g.y == 1].groupby("paper").wrong.mean(),
                            "fp_rate": g[g.y == 0].groupby("paper").wrong.mean()}).reset_index()
        per_pub.append(tab)
        big = tab[tab.molecules >= 5]
        t = {"model": model, "publications": len(big)}
        for kind in ("fn_rate", "fp_rate"):
            sub = big.dropna(subset=[kind])
            if len(sub) >= 5:
                r = stats.spearmanr(sub.active_fraction, sub[kind])
                t[f"rho_{kind}"], t[f"p_{kind}"] = r.statistic, r.pvalue
            else:
                t[f"rho_{kind}"], t[f"p_{kind}"] = np.nan, np.nan
        # concentration: share of this model's error mass in the worst fifth of publications
        if len(big):
            w = big.nlargest(max(1, len(big) // 5), "error_rate")
            t["worst_fifth_error_share"] = (w.error_rate * w.rows).sum() / (
                big.error_rate * big.rows).sum()
            t["worst_fifth_row_share"] = w.rows.sum() / big.rows.sum()
        tests.append(t)
    return pd.concat(per_pub, ignore_index=True), pd.DataFrame(tests)


def main(seeds, prefix="pilot"):
    rng = np.random.default_rng(RNG_SEED)
    preds = load(seeds)
    arms_present = [a for a in ARMS if a in set(preds.model)]
    print(f"pilot seeds {sorted(seeds)}; arms present {arms_present}; "
          f"{preds[preds.model == BASE].smiles.nunique()} distinct test molecules\n")

    out = {}
    out["binary"], out["binary_seeds"] = family_binary(preds, rng)
    out["ordinal"], out["ordinal_seeds"] = family_ordinal(preds, rng)
    out["nearthresh"], _ = family_nearthresh(preds, rng)
    out["class"], _ = family_class(preds, rng)
    out["novelty"], _ = family_novelty(preds, rng, nearest_train_similarity())
    out["calibration"], out["selective"] = family_calibration(preds, rng)
    out["publication"], out["publication_prior"] = family_publication(preds)

    for name, frame in out.items():
        if frame is None or len(frame) == 0:
            continue
        frame.to_csv(RESULTS / f"{prefix}_{name}.csv", index=False)
        print(f"-> results/{prefix}_{name}.csv ({len(frame)} rows)")

    focus = [BASE] + arms_present + ["xgb", "rf"]
    cols = ["model", "metric", "mean", "sd", "d_vs_A", "d_lo", "d_hi", "better_seeds",
            "mde_at_n", "mde_at_20", "p_t"]
    for name in ("binary", "ordinal", "class", "calibration"):
        f = out[name]
        if f is None or len(f) == 0:
            continue
        print(f"\n## {name}")
        print(f[f.model.isin(focus)][[c for c in cols if c in f.columns]]
              .sort_values(["metric", "mean"], ascending=[True, False])
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for name, key in (("nearthresh", "pair_kind"), ("novelty", "band"),
                      ("selective", "coverage")):
        f = out[name]
        if f is None or len(f) == 0 or key not in f.columns:
            print(f"\n## {name} by {key}: no scorable rows on these seeds")
            continue
        print(f"\n## {name} by {key}")
        print(f[f.model.isin(focus)][[c for c in ["model", key, "mean", "d_vs_A", "d_lo", "d_hi",
                                                  "better_seeds", "p_t"] if c in f.columns]]
              .sort_values([key, "mean"], ascending=[True, False])
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## publication class-prior correlation")
    print(out["publication_prior"][out["publication_prior"].model.isin(focus)]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--prefix", default="pilot",
                    help="output stem; a wider seed set gets its own, e.g. --prefix pilot10")
    a = ap.parse_args()
    main([int(s) for s in a.seeds.split(",")], a.prefix)
