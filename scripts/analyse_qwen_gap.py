"""Why is the Qwen fine-tune worse than the fingerprint baselines in every similarity band?

Runs entirely on committed predictions. **No model was retrained and no GPU was used.** Nothing in
results/ is overwritten: every output file is new and named qwen_gap_*.

docs/scaffold_conditioning_2026-11-17.md section 2 found Qwen's error rate above rf's and xgb's in
every nearest-train-scaffold similarity band, with the same error *shape*. This asks where that
difference actually lives, testing the competing explanations against each other rather than
assuming one. The six on the table are: weaker molecular discrimination; a readout or calibration
limit; a training objective that does not extract the available potency ordering; the SMILES/name
input not being used; small-data seed variability; and a benchmark that favours fingerprints.

What is NOT redone here, because docs/qwen_diagnostic_2026-11-16.md already settled it:
  - standing and the paired AUROC deltas (section 1), FP/FN asymmetry (section 2)
  - the publication-prior mechanism (section 3) and the scaffold conditioning that followed it
  - error concordance with the baselines, phi = 0.751 (section 5)
  - selective prediction: Qwen's confidence ranking is the best of eleven models (section 6)
  - the readout correction (digit logit vs option suffix) and the epoch-rule supersession
  - the implementation audit of the training objective (section 8)
Those are referenced, not recomputed. One exception is deliberate: the standing table was computed
under the superseded valid_brier epoch rule, so Qwen appears here twice -- as committed, and under
the frozen valid_auroc rule of src/evaluation/epoch_rule.py.

Sections, each writing one CSV:
  1 standing    qwen_gap_standing.csv    ranking, calibration and threshold decomposition per seed
  2 bands       qwen_gap_bands.csv       paired AUROC/AUPRC by nearest-train-scaffold similarity
  3 scores      qwen_gap_scores.csv      score spread, ties, Brier decomposition, recalibration
  4 structure   qwen_gap_structure.csv   error concentration, within-scaffold and potency ranking
  5 stability   qwen_gap_stability.csv   leave-one-publication-out and per-molecule influence

Usage: python scripts/analyse_qwen_gap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import (  # noqa: E402  Phase 1's definitions, reused unchanged
    QWEN,
    SIM_EDGES,
    THRESHOLD,
    boot_ci,
    load_predictions,
    nearest_train_similarity,
    sigmoid,
)
from export_splits import dataset  # noqa: E402
from src.evaluation import epoch_rule, metrics  # noqa: E402

RESULTS = ROOT / "results"
FROZEN = "qwen_frozen_rule"
BASELINES = ["rf", "xgb"]
MODELS = [QWEN, FROZEN] + BASELINES
SEEDS = range(10)
BINS = 10            # forecast bins for the Brier decomposition
MIN_SCAFFOLD = 4     # molecules a scaffold needs in one fold before it is scored on its own
RNG_SEED = 0


def frozen_rule_predictions():
    """Qwen's test predictions under the frozen valid_auroc epoch rule.

    The committed jev_qlora_preds_tg2v2.csv was written under valid_brier, which
    src/evaluation/epoch_rule.py superseded on 2026-11-17 (0.857 vs 0.844 mean AUROC). Every
    comparison against the baselines in docs/qwen_diagnostic_2026-11-16.md therefore scores Qwen
    under a rule the project has since abandoned. This re-selects the epoch from the same stored
    per-epoch predictions -- no retraining, nothing overwritten -- so the gap can be read under the
    rule actually in force.
    """
    e = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    rows = []
    for seed in SEEDS:
        g = e[e.seed == seed]
        va = g[g.fold == "valid"]
        epochs = sorted(ep for ep in va.epoch.unique() if ep > 0)
        ys = [va[va.epoch == ep].y.to_numpy() for ep in epochs]
        ps = [sigmoid(va[va.epoch == ep].logodds.to_numpy()) for ep in epochs]
        pick = epoch_rule.select(epochs, ys, ps)
        te = g[(g.fold == "test") & (g.epoch == pick)]
        rows.append(pd.DataFrame({"model": FROZEN, "seed": seed, "smiles": te.smiles,
                                  "y": te.y, "p": sigmoid(te.logodds.to_numpy()),
                                  "epoch": pick}))
    return pd.concat(rows, ignore_index=True)


def _auroc_bounds(y, p):
    """AUROC with ties broken in the model's favour and against it.

    Qwen's stored log-odds are bf16-quantised, so molecules tie at identical scores and sklearn's
    tie-averaging reports the midpoint of a range the model never earned. The width of that range is
    how much of any AUROC difference is not a ranking claim at all. Computed by nudging the two
    classes apart in each direction rather than by enumerating tie orders.
    """
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    eps = 1e-9
    best = roc_auc_score(y, p + eps * y)
    worst = roc_auc_score(y, p - eps * y)
    ties = pd.Series(p).duplicated(keep=False).mean()
    return float(best), float(worst), float(ties)


def _brier_parts(y, p, bins=BINS):
    """Murphy decomposition: Brier = reliability - resolution + uncertainty.

    This is the statistic that separates the two leading readout stories. Reliability is pure
    calibration error, removable by a monotone rescaling that cannot change AUROC at all. Resolution
    is how far the model's forecasts move away from the base rate when it is right to -- the
    discrimination component. A Brier deficit that is all reliability is a readout problem; one that
    is resolution is a discrimination problem.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    base = y.mean()
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    rel = res = 0.0
    for b in np.unique(idx):
        m = idx == b
        n = m.sum()
        rel += n * (p[m].mean() - y[m].mean()) ** 2
        res += n * (y[m].mean() - base) ** 2
    n = len(y)
    return {"reliability": rel / n, "resolution": res / n, "uncertainty": base * (1 - base)}


def _oracle_threshold_accuracy(y, p):
    """Best accuracy any single cut on this model's scores could reach, on the test fold itself.

    Deliberately optimistic -- the cut is chosen on the data it is scored on -- because the question
    is an upper bound: if the oracle-threshold accuracies are equal, no threshold change can close
    the observed accuracy gap and the difference is in the ranking.
    """
    y, p = np.asarray(y), np.asarray(p)
    cuts = np.unique(np.concatenate([p, [-np.inf]]))
    return float(max(((p >= c).astype(int) == y).mean() for c in cuts))


def standing(preds, rng):
    """Section 1. Ranking, calibration and threshold placement, separated, with paired intervals."""
    rows = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        y, p = g.y.to_numpy(), g.p.to_numpy()
        pos, neg = p[y == 1], p[y == 0]
        best, worst, ties = _auroc_bounds(y, p)
        parts = _brier_parts(y, p)
        sd = np.sqrt(((len(pos) - 1) * pos.var(ddof=1) + (len(neg) - 1) * neg.var(ddof=1))
                     / (len(pos) + len(neg) - 2)) if len(pos) > 1 and len(neg) > 1 else np.nan
        rows.append({
            "model": model, "seed": seed, "n": len(g), "positives": int(y.sum()),
            **metrics.classification(y, p),
            "auroc_tiebreak_best": best, "auroc_tiebreak_worst": worst, "tied_share": ties,
            "accuracy": float(((p >= THRESHOLD).astype(int) == y).mean()),
            "accuracy_oracle_threshold": _oracle_threshold_accuracy(y, p),
            "separation_d": (pos.mean() - neg.mean()) / sd if sd and np.isfinite(sd) else np.nan,
            "score_sd": float(p.std(ddof=1)), "score_iqr": float(np.subtract(*np.percentile(p, [75, 25]))),
            "distinct_scores": int(g.p.nunique()), **parts,
        })
    per_seed = pd.DataFrame(rows)

    # Paired against both Qwen arms: the committed one, for continuity with the Phase 1 tables, and
    # the frozen-rule one, because that is the rule actually in force for any future comparison.
    paired = []
    for reference in (QWEN, FROZEN):
        paired += _paired_rows(per_seed, reference, rng)
    return per_seed, pd.DataFrame(paired)


def _paired_rows(per_seed, reference, rng):
    rows = []
    qw = per_seed[per_seed.model == reference].set_index("seed")
    for model, g in per_seed.groupby("model"):
        g = g.set_index("seed")
        row = {"reference": reference, "model": model, "seeds": len(g)}
        for metric in ("auroc", "auprc", "brier", "ece", "accuracy",
                       "accuracy_oracle_threshold", "separation_d", "reliability", "resolution",
                       "score_sd", "tied_share"):
            row[f"{metric}_mean"] = g[metric].mean()
            row[f"{metric}_sd"] = g[metric].std()
        if model != reference:
            for metric in ("auroc", "auprc", "accuracy", "accuracy_oracle_threshold",
                           "reliability", "resolution"):
                d = (qw[metric] - g[metric]).dropna()      # positive = the reference arm ahead
                lo, hi = boot_ci(d, rng)
                row[f"d_{metric}"] = d.mean()
                row[f"d_{metric}_lo"], row[f"d_{metric}_hi"] = lo, hi
                if metric == "auroc":
                    row["qwen_better_seeds"] = int((d > 0).sum())
                    row["p_wilcoxon"] = stats.wilcoxon(d).pvalue if len(d) >= 6 else np.nan
        rows.append(row)
    return rows


def bands(preds, sim, rng):
    """Section 2. AUROC and AUPRC inside each similarity band, paired per seed.

    The committed qwen_diag_similarity.csv reports unpaired band means over whatever seeds could
    score each band. These quantities vary far more between folds than between models, so the
    difference is paired on the seeds where *both* models scored the band, and the count of such
    seeds is reported beside it -- in the two lowest bands it is 2 and 0.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    assert m.max_tanimoto.notna().all(), "a test molecule has no similarity to its own train fold"
    m["band"] = pd.cut(m.max_tanimoto, SIM_EDGES, include_lowest=True).astype(str)
    long = []
    for (model, band, seed), g in m.groupby(["model", "band", "seed"]):
        if g.y.nunique() == 2:
            long.append({"model": model, "band": band, "seed": seed, "n": len(g),
                         "auroc": roc_auc_score(g.y, g.p),
                         "auprc": average_precision_score(g.y, g.p)})
    long = pd.DataFrame(long)
    rows = []
    for reference in (QWEN, FROZEN):
        qw = long[long.model == reference].set_index(["band", "seed"])
        for (model, band), g in long.groupby(["model", "band"]):
            g = g.set_index(["band", "seed"])
            row = {"reference": reference, "model": model, "band": band, "seeds_scored": len(g),
                   "molecules": int(m[(m.model == model) & (m.band == band)].smiles.nunique()),
                   "auroc_mean": g.auroc.mean(), "auprc_mean": g.auprc.mean()}
            if model != reference:
                for metric in ("auroc", "auprc"):
                    d = (qw[metric].reindex(g.index) - g[metric]).dropna()
                    lo, hi = boot_ci(d, rng)
                    row[f"d_{metric}"] = d.mean()
                    row[f"d_{metric}_lo"], row[f"d_{metric}_hi"] = lo, hi
                    row[f"n_paired_{metric}"] = len(d)
            rows.append(row)
    return pd.DataFrame(rows)


def scores(preds, rng):
    """Section 3. Does recalibration close any of the gap?

    Two versions, because the artifacts are asymmetric. `*_after` is honest Platt scaling, fitted on
    each seed's *validation* fold and applied to its test fold -- available for the two Qwen arms
    only, because results/sota_preds_tg2v2.csv stores no validation-fold predictions for the
    baselines and refitting them would be generating new predictions. `brier_oracle_recal` is Platt
    fitted on the test fold itself: deliberately optimistic, but applied identically to all four
    arms, so it bounds what *any* monotone rescaling of each model's scores could buy and is
    comparable across them.

    AUROC is invariant to any strictly monotone map, so `auroc_delta_after` exists only to confirm
    the implementation -- it must be ~0, and if it is not, the recalibration is not monotone and the
    rest of this section is wrong.

    The decision threshold is also re-chosen honestly for the Qwen arms: the cut maximising
    validation accuracy, then applied to test. That is the fair version of section 1's oracle bound.
    """
    valid = {}
    e = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    qv = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    qv = qv[qv.fold == "valid"]
    valid[QWEN] = pd.DataFrame({"seed": qv.seed, "y": qv.y, "p": sigmoid(qv.logodds.to_numpy())})
    fz = []
    for seed in SEEDS:
        g = e[(e.seed == seed) & (e.fold == "valid")]
        epochs = sorted(ep for ep in g.epoch.unique() if ep > 0)
        pick = epoch_rule.select(epochs, [g[g.epoch == ep].y.to_numpy() for ep in epochs],
                                 [sigmoid(g[g.epoch == ep].logodds.to_numpy()) for ep in epochs])
        h = g[g.epoch == pick]
        fz.append(pd.DataFrame({"seed": seed, "y": h.y, "p": sigmoid(h.logodds.to_numpy())}))
    valid[FROZEN] = pd.concat(fz, ignore_index=True)
    rows = []
    for model, g in preds.groupby("model"):
        va = valid.get(model)
        per_seed = []
        for seed, gs in g.groupby("seed"):
            y, p = gs.y.to_numpy(), gs.p.to_numpy()
            rec = {"brier_after": np.nan, "ece_after": np.nan, "auroc_after": np.nan,
                   "accuracy_valid_threshold": np.nan}
            if va is not None:
                v = va[va.seed == seed]
                if v.y.nunique() == 2:
                    lr = LogisticRegression(C=1e6).fit(v.p.to_numpy().reshape(-1, 1), v.y)
                    q = lr.predict_proba(p.reshape(-1, 1))[:, 1]
                    cuts = np.unique(np.concatenate([v.p.to_numpy(), [-np.inf]]))
                    cut = max(cuts, key=lambda c: (((v.p >= c).astype(int) == v.y).mean(), -c))
                    rec = {"brier_after": brier_score_loss(y, q),
                           "ece_after": metrics.ece(y, q),
                           "auroc_after": roc_auc_score(y, q) if len(np.unique(y)) > 1 else np.nan,
                           "accuracy_valid_threshold": float(((p >= cut).astype(int) == y).mean())}
            if len(np.unique(y)) > 1:
                o = LogisticRegression(C=1e6).fit(p.reshape(-1, 1), y).predict_proba(
                    p.reshape(-1, 1))[:, 1]
                oracle = brier_score_loss(y, o)
            else:
                oracle = np.nan
            per_seed.append({"seed": seed, "brier": brier_score_loss(y, p),
                             "ece": metrics.ece(y, p), "accuracy": ((p >= THRESHOLD).astype(int) == y).mean(),
                             "auroc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
                             "brier_oracle_recal": oracle, **rec})
        f = pd.DataFrame(per_seed)
        row = {"model": model, "seeds": len(f), "recalibrated": va is not None}
        for col in ("brier", "ece", "accuracy", "auroc", "brier_after", "ece_after",
                    "auroc_after", "accuracy_valid_threshold", "brier_oracle_recal"):
            row[f"{col}_mean"] = f[col].mean()
        row["brier_gain"] = f.brier.mean() - f.brier_after.mean()
        row["brier_gain_oracle"] = f.brier.mean() - f.brier_oracle_recal.mean()
        row["auroc_delta_after"] = f.auroc_after.mean() - f.auroc.mean()
        row["accuracy_threshold_gain"] = f.accuracy_valid_threshold.mean() - f.accuracy.mean()
        lo, hi = boot_ci((f.brier - f.brier_after).dropna(), rng)
        row["brier_gain_lo"], row["brier_gain_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def structure(preds, rng, scaffold_of, potency):
    """Section 4. Does Qwen use the structural information it is given?

    Three descriptive probes, all paired per seed:
      `worst_fifth_error_share` -- of the scaffolds in a fold, how much of the model's error mass
        lands in the worst fifth. High means the failures are concentrated in particular chemistry;
        the same value for Qwen and the baselines means they are concentrated in the *same* way.
      `within_scaffold_auroc` -- ranking inside one Murcko scaffold series, where the molecules are
        near-identical and only a real structure-activity signal can order them. This is the probe
        for "insensitive to meaningful structural differences".
      `potency_spearman` -- how well the score tracks pIC50 on the molecules whose potency is known
        from results/cliff_pairs_tg2v2.csv. A binary 1 uM objective never asked for this, so a low
        value is evidence about the objective, not about the representation.
    """
    m = preds.assign(scaffold=preds.smiles.map(scaffold_of),
                     pic50=preds.smiles.map(potency))
    m["wrong"] = ((m.p >= THRESHOLD).astype(int) != m.y).astype(float)
    long = []
    for (model, seed), g in m.groupby(["model", "seed"]):
        by = g.groupby("scaffold").wrong.sum().sort_values(ascending=False)
        k = max(1, int(round(0.2 * len(by))))
        share = by.iloc[:k].sum() / by.sum() if by.sum() else np.nan
        inner = [roc_auc_score(h.y, h.p) for _, h in g.groupby("scaffold")
                 if len(h) >= MIN_SCAFFOLD and h.y.nunique() == 2]
        pot = g.dropna(subset=["pic50"])
        rho = (stats.spearmanr(pot.p, pot.pic50).statistic
               if len(pot) >= 10 and pot.p.nunique() > 1 else np.nan)
        long.append({"model": model, "seed": seed, "scaffolds": int(g.scaffold.nunique()),
                     "worst_fifth_error_share": share,
                     "scaffolds_scored": len(inner),
                     "within_scaffold_auroc": np.mean(inner) if inner else np.nan,
                     "potency_molecules": int(pot.smiles.nunique()), "potency_spearman": rho})
    long = pd.DataFrame(long)
    qw = long[long.model == QWEN].set_index("seed")
    rows = []
    for model, g in long.groupby("model"):
        g = g.set_index("seed")
        row = {"model": model, "seeds": len(g)}
        for metric in ("worst_fifth_error_share", "within_scaffold_auroc", "potency_spearman"):
            row[f"{metric}_mean"] = g[metric].mean()
            row[f"{metric}_sd"] = g[metric].std()
            if model != QWEN:
                d = (qw[metric] - g[metric]).dropna()
                lo, hi = boot_ci(d, rng)
                row[f"d_{metric}"] = d.mean()
                row[f"d_{metric}_lo"], row[f"d_{metric}_hi"] = lo, hi
                row[f"n_paired_{metric}"] = len(d)
        row["scaffolds_scored_mean"] = g.scaffolds_scored.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_auroc_gap(preds, baseline, keep=None):
    """Mean over seeds of (Qwen AUROC - baseline AUROC), optionally on a subset of molecules.

    Both models are rescored on the *same* reduced fold, so the difference stays paired. Seeds whose
    reduced fold loses a class contribute nothing rather than zero.
    """
    g = preds if keep is None else preds[preds.smiles.isin(keep)]
    d = []
    for seed, gs in g.groupby("seed"):
        a = gs[gs.model == QWEN]
        b = gs[gs.model == baseline]
        if a.y.nunique() == 2 and b.y.nunique() == 2:
            d.append(roc_auc_score(a.y, a.p) - roc_auc_score(b.y, b.p))
    return float(np.mean(d)) if d else np.nan, len(d)


def stability(preds, paper_of):
    """Section 5. Is the gap carried by a few molecules or a few source groups?

    Leave-one-publication-out and a per-molecule jackknife, both descriptive: a molecule appearing
    in ten folds is dropped from all ten at once, so no molecule is treated as ten observations, and
    the deltas are recomputed on the reduced fold for both models together.
    """
    allmol = set(preds.smiles)
    rows = []
    for baseline in BASELINES:
        full, nfull = _paired_auroc_gap(preds, baseline)
        rows.append({"baseline": baseline, "kind": "all", "label": "all molecules",
                     "molecules": len(allmol), "d_auroc": full, "seeds": nfull,
                     "change_vs_full": 0.0})
        papers = preds.smiles.map(paper_of)
        for label in list(pd.unique(papers.dropna())) + ["_no_paper"]:
            drop = set(preds.smiles[papers == label]) if label != "_no_paper" \
                else set(preds.smiles[papers.isna()])
            keep = allmol - drop
            d, n = _paired_auroc_gap(preds, baseline, keep)
            rows.append({"baseline": baseline, "kind": "drop_publication", "label": label,
                         "molecules": len(drop), "d_auroc": d, "seeds": n,
                         "change_vs_full": d - full})
        # per-molecule jackknife: only the extremes are worth reporting
        jack = []
        for s in sorted(allmol):
            d, _ = _paired_auroc_gap(preds, baseline, allmol - {s})
            jack.append((d - full, s))
        jack.sort()
        for change, s in jack[:3] + jack[-3:]:
            rows.append({"baseline": baseline, "kind": "drop_molecule", "label": s,
                         "molecules": 1, "d_auroc": full + change, "seeds": nfull,
                         "change_vs_full": change})
        rows.append({"baseline": baseline, "kind": "jackknife_spread", "label": "max |change|",
                     "molecules": len(allmol), "d_auroc": np.nan, "seeds": nfull,
                     "change_vs_full": max(abs(c) for c, _ in jack)})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)
    base = load_predictions()
    base = base[base.model.isin([QWEN] + BASELINES)][["model", "seed", "smiles", "y", "p"]]
    fz = frozen_rule_predictions()
    assert set(fz.smiles) == set(base[base.model == QWEN].smiles), \
        "the frozen-rule arm is not scored on the committed Qwen test folds"
    preds = pd.concat([base, fz[["model", "seed", "smiles", "y", "p"]]], ignore_index=True)
    print(f"{preds.model.nunique()} arms x {len(list(SEEDS))} seeds, "
          f"{preds.smiles.nunique()} distinct test molecules; frozen rule picked epochs "
          f"{sorted(fz.groupby('seed').epoch.first().tolist())}\n")

    table = dataset("exact")
    scaffold_of = {s: MurckoScaffold.MurckoScaffoldSmiles(s) for s in table.smiles}
    paper_of = table.set_index("smiles").paper.dropna()
    pairs = pd.read_csv(RESULTS / "cliff_pairs_tg2v2.csv")
    pairs = pairs[pairs.potency_known]
    potency = pd.concat([pairs[["smiles_pos", "pic50_pos"]].rename(
        columns={"smiles_pos": "smiles", "pic50_pos": "pic50"}),
        pairs[["smiles_neg", "pic50_neg"]].rename(
            columns={"smiles_neg": "smiles", "pic50_neg": "pic50"})]) \
        .groupby("smiles").pic50.mean()

    per_seed, paired = standing(preds, rng)
    sim = nearest_train_similarity()
    out = {
        "standing": paired,
        "per_seed": per_seed,
        "bands": bands(preds, sim, rng),
        "scores": scores(preds, rng),
        "structure": structure(preds, rng, scaffold_of, potency),
        "stability": stability(preds, paper_of),
    }
    for name, frame in out.items():
        path = RESULTS / f"qwen_gap_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("\n## 1a where the gap lives (positive delta = the reference Qwen arm ahead)")
    print(out["standing"][["reference", "model", "auroc_mean", "auprc_mean", "accuracy_mean",
                           "accuracy_oracle_threshold_mean", "d_auroc", "d_auroc_lo", "d_auroc_hi",
                           "d_accuracy", "d_accuracy_oracle_threshold", "qwen_better_seeds"]]
          .to_string(index=False, float_format=fmt))
    print("\n## 1b ranking resolution, separation and the Brier decomposition")
    print(out["standing"][out["standing"].reference == QWEN][["model", "separation_d_mean", "score_sd_mean", "tied_share_mean",
                           "reliability_mean", "resolution_mean", "brier_mean", "ece_mean",
                           "d_reliability", "d_resolution"]]
          .to_string(index=False, float_format=fmt))
    print("\n   tie-break ambiguity in AUROC (best minus worst ordering of tied scores):")
    for model, g in out["per_seed"].groupby("model"):
        w = (g.auroc_tiebreak_best - g.auroc_tiebreak_worst)
        print(f"     {model:16s} mean {w.mean():.4f}  max {w.max():.4f}")
    print("\n## 2 paired AUROC/AUPRC by nearest-train-scaffold similarity")
    print(out["bands"][["reference", "model", "band", "molecules", "seeds_scored", "auroc_mean", "d_auroc",
                        "d_auroc_lo", "d_auroc_hi", "n_paired_auroc", "auprc_mean", "d_auprc"]]
          .sort_values(["reference", "band", "model"]).to_string(index=False, float_format=fmt))
    print("\n## 3 recalibration on the validation fold (auroc_delta_after must be ~0)")
    print(out["scores"][["model", "recalibrated", "brier_mean", "brier_after_mean", "brier_gain",
                         "brier_gain_lo", "brier_gain_hi", "brier_oracle_recal_mean",
                         "brier_gain_oracle", "ece_mean", "ece_after_mean",
                         "auroc_delta_after", "accuracy_mean", "accuracy_valid_threshold_mean",
                         "accuracy_threshold_gain"]]
          .to_string(index=False, float_format=fmt))
    print("\n## 4 structural information use (positive delta = Qwen ahead)")
    print(out["structure"].to_string(index=False, float_format=fmt))
    print("\n## 5 stability of the gap")
    st = out["stability"]
    print(st[st.kind.isin(["all", "jackknife_spread"])]
          .to_string(index=False, float_format=fmt))
    print("\n   leave-one-publication-out, the five largest changes per baseline:")
    lopo = st[st.kind == "drop_publication"].copy()
    lopo["abs"] = lopo.change_vs_full.abs()
    print(lopo.sort_values(["baseline", "abs"], ascending=[True, False])
          .groupby("baseline").head(5)
          .drop(columns="abs").to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
