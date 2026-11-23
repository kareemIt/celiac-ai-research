"""Phase 1 diagnostic: where the Qwen QLoRA fine-tune fails on the corrected 720-molecule TG2 set.

Runs entirely on committed predictions. **No model was retrained and no GPU was used.** Nothing in
results/ is overwritten: every output file is new and named qwen_diag_*.

The Qwen predictions are results/jev_qlora_preds_tg2v2.csv (10 scaffold seeds, policy "exact") and
the ten cheap/learned baselines are results/sota_preds_tg2v2.csv. tests/test_qwen_diag.py pins the
one fact the whole comparison rests on: for seeds 0-9 on the `scaffold` protocol the two files hold
byte-identical test folds, so every delta below is paired on the same molecules.

Inference convention follows docs/row_order_and_ranking_stability_2026-11-12.md section 7: paired
per-seed differences with a bootstrap over the 10 seeds. Molecules inside a seed share a model, so
pooling the folds and bootstrapping over molecules is what that document shows manufactures
significant findings; it is not done here.

Sections, each writing one CSV:
  1 standing      qwen_diag_standing.csv      per-seed metrics and paired deltas vs each baseline
  2 class         qwen_diag_class.csv         FP/FN decomposition at 0.5
  3 publication   qwen_diag_publication.csv   error rate per source paper + the class-prior test
  4 similarity    qwen_diag_similarity.csv    AUROC by nearest-train-neighbour Tanimoto
  5 cliffs        qwen_diag_cliffs.csv        pairwise accuracy on MoleculeACE cliff pairs
  6 concordance   qwen_diag_concordance.csv   does Qwen fail on the same molecules as the baselines
  7 confidence    qwen_diag_confidence.csv    risk-coverage: is |log-odds| an error signal
  8 readout       qwen_diag_readout.csv       the training readout vs the zero-shot probe readout

Usage: python scripts/analyse_qwen_errors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from export_splits import dataset  # noqa: E402
from src.data import chem  # noqa: E402
from src.evaluation import metrics  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = range(10)          # the seeds the Qwen run covers; the baselines also have 10-19
THRESHOLD = 0.5
BOOT, RNG_SEED = 4000, 0
TIE_DRAWS = 200            # random tie-breaks averaged over in the risk-coverage curve
QWEN = "qwen_qlora"

# Models in sota_preds that are combinations of other models in the same file. This diagnostic
# places Qwen among the individual entrants, so a mean of logreg/rf/xgb would both triple-count
# those three and move every rank for a reason that is not a new model. Excluded by name rather
# than by filtering to a fixed list, so that a genuinely new entrant does enter and is noticed.
DERIVED = {"ensemble"}
# Tanimoto bands from docs/generalization.md, so this table is readable against that one.
SIM_EDGES = [0.0, 0.3, 0.4, 0.5, 0.7, 1.0]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def holm(p):
    """Holm-Bonferroni adjusted p-values, in the input order.

    Every table here compares Qwen against ten baselines at once, so the unadjusted p-value of the
    most extreme of the ten is not the probability of seeing it by chance. Holm is used rather than
    Bonferroni because it is uniformly more powerful and makes no independence assumption, which
    matters: the ten baselines are scored on the same folds and their errors are correlated (section
    5 measures phi up to 0.75).
    """
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    m, run = len(idx), 0.0
    for rank, i in enumerate(idx):
        run = max(run, (m - rank) * p[i])     # Holm's step-down, enforcing monotonicity
        out[i] = min(1.0, run)
    return out


def boot_ci(x, rng):
    """Percentile CI of the mean of x, resampling x itself (here: one value per seed)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = rng.choice(x, (BOOT, len(x)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def load_predictions():
    """One tidy frame of (model, seed, smiles, y, p) over the scaffold test folds of seeds 0-9.

    Qwen's stored score is an unsquashed log-odds, so sigmoid is the probability the run itself
    reports (scripts/run_jev_qlora.py uses the same transform for its metrics); AUROC is invariant
    to it and only the threshold and calibration sections depend on the choice.
    """
    q = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    q = q[(q.fold == "test") & q.seed.isin(SEEDS)]
    q = pd.DataFrame({"model": QWEN, "seed": q.seed, "smiles": q.smiles, "y": q.y,
                      "p": sigmoid(q.logodds.to_numpy())})
    s = pd.read_csv(RESULTS / "sota_preds_tg2v2.csv")
    s = s[(s.split == "scaffold") & s.seed.isin(SEEDS) & ~s.model.isin(DERIVED)]
    s = s[["model", "seed", "smiles", "y", "p"]]
    s["model"] = s.model.astype(str)
    both = pd.concat([q, s], ignore_index=True)

    folds = {seed: set(q[q.seed == seed].smiles) for seed in SEEDS}
    for model, seed in both.groupby(["model", "seed"]).size().index:
        got = set(both[(both.model == model) & (both.seed == seed)].smiles)
        assert got == folds[seed], f"{model} seed {seed} is not scored on Qwen's test fold"
    return both


def per_seed_metrics(preds):
    rows = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        rows.append({"model": model, "seed": seed, "n": len(g), "positives": int(g.y.sum()),
                     **metrics.classification(g.y.to_numpy(), g.p.to_numpy())})
    return pd.DataFrame(rows)


def standing(per_seed, rng):
    """Where Qwen sits among the baselines, and the paired per-seed delta against each one."""
    rows = []
    qw = per_seed[per_seed.model == QWEN].set_index("seed")
    for model, g in per_seed.groupby("model"):
        g = g.set_index("seed")
        row = {"model": model, "seeds": len(g)}
        for metric in ("auroc", "auprc", "mcc", "ece", "brier"):
            row[f"{metric}_mean"] = g[metric].mean()
            row[f"{metric}_sd"] = g[metric].std()
        if model != QWEN:
            d = (qw.auroc - g.auroc).dropna()           # positive = Qwen ahead
            lo, hi = boot_ci(d, rng)
            row.update({"d_auroc_qwen_minus": d.mean(), "d_auroc_lo": lo, "d_auroc_hi": hi,
                        "qwen_better_seeds": int((d > 0).sum()), "n_paired": len(d),
                        "p_wilcoxon": stats.wilcoxon(d).pvalue if len(d) >= 6 else np.nan})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("auroc_mean", ascending=False)
    out["p_holm"] = holm(out.p_wilcoxon)       # one family: Qwen against all ten baselines
    return out


def class_errors(preds, rng):
    """False positives and false negatives at 0.5, per model, with a seed-level interval."""
    rows = []
    for model, g in preds.groupby("model"):
        per_seed = []
        for seed, gs in g.groupby("seed"):
            pos, neg = gs[gs.y == 1], gs[gs.y == 0]
            per_seed.append(((pos.p < THRESHOLD).mean() if len(pos) else np.nan,
                             (neg.p >= THRESHOLD).mean() if len(neg) else np.nan))
        fn, fp = (np.array([x[i] for x in per_seed]) for i in (0, 1))
        fn_lo, fn_hi = boot_ci(fn, rng)
        fp_lo, fp_hi = boot_ci(fp, rng)
        rows.append({"model": model, "positives": int(g.y.sum()), "negatives": int((g.y == 0).sum()),
                     "fn_rate": np.nanmean(fn), "fn_lo": fn_lo, "fn_hi": fn_hi,
                     "fp_rate": np.nanmean(fp), "fp_lo": fp_lo, "fp_hi": fp_hi,
                     "fn_minus_fp": np.nanmean(fn) - np.nanmean(fp),
                     "mean_p": g.p.mean(), "base_rate": g.y.mean()})
    return pd.DataFrame(rows).sort_values("fn_minus_fp")


def publication_errors(preds, paper_of):
    """Per-publication error rate for each model, and the test from
    docs/error_structure_2026-11-09.md section 1.3: does a paper's own class balance decide which
    error it attracts? A Spearman rho near -1 for FN and +1 for FP means the model is reproducing
    the surrounding chemistry's class prior rather than reading the molecule.
    """
    m = preds.assign(paper=preds.smiles.map(paper_of)).dropna(subset=["paper"])
    m = m.assign(wrong=((m.p >= THRESHOLD).astype(int) != m.y).astype(float))
    rows, tests = [], []
    for model, g in m.groupby("model"):
        by = g.groupby("paper")
        tab = pd.DataFrame({
            "model": model,
            "molecules": by.smiles.nunique(),
            "rows": by.size(),
            "active_fraction": by.y.mean(),
            "error_rate": by.wrong.mean(),
            "fn_rate": g[g.y == 1].groupby("paper").wrong.mean(),
            "fp_rate": g[g.y == 0].groupby("paper").wrong.mean(),
        }).reset_index()
        rows.append(tab)
        big = tab[tab.molecules >= 5]          # same cutoff as analyse_error_sources.py
        test = {"model": model, "publications": len(big)}
        for kind in ("fn_rate", "fp_rate"):
            sub = big.dropna(subset=[kind])
            if len(sub) >= 5:
                r = stats.spearmanr(sub.active_fraction, sub[kind])
                test[f"rho_{kind}"], test[f"p_{kind}"] = r.statistic, r.pvalue
            else:
                test[f"rho_{kind}"], test[f"p_{kind}"] = np.nan, np.nan
        tests.append(test)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(tests)


def nearest_train_similarity():
    """Per (seed, test molecule) the maximum Tanimoto to that seed's own training fold.

    Derived from src.data.chem.scaffold_split on the corrected set, which is the same call
    scripts/run_jev_qlora.py made, rather than from the committed 631-molecule split file.
    """
    table = dataset("exact")
    smiles = table.smiles.tolist()
    fps = chem.morgan(smiles)
    X = np.asarray(fps, dtype=float)
    inter = X @ X.T
    size = X.sum(1)
    tan = inter / (size[:, None] + size[None, :] - inter)
    out = []
    for seed in SEEDS:
        tr, _, te = chem.scaffold_split(smiles, seed=seed)
        sub = tan[np.ix_(te, tr)].max(1)
        out.append(pd.DataFrame({"seed": seed, "smiles": [smiles[k] for k in te], "max_tanimoto": sub}))
    return pd.concat(out, ignore_index=True)


def similarity_bins(preds, sim):
    """AUROC inside each Tanimoto band, scored per seed and then averaged, so a band is never
    pooled across folds. Bands with fewer than 2 classes in a seed are skipped for that seed.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    assert m.max_tanimoto.notna().all(), "a test molecule has no similarity to its own train fold"
    m["band"] = pd.cut(m.max_tanimoto, SIM_EDGES, include_lowest=True)
    rows = []
    for (model, band), g in m.groupby(["model", "band"], observed=True):
        aurocs, ns = [], []
        for _, gs in g.groupby("seed"):
            if gs.y.nunique() == 2:
                aurocs.append(roc_auc_score(gs.y, gs.p))
                ns.append(len(gs))
        rows.append({"model": model, "band": str(band), "molecules": g.smiles.nunique(),
                     "rows": len(g), "positives": int(g.y.sum()), "seeds_scored": len(aurocs),
                     "auroc_mean": np.mean(aurocs) if aurocs else np.nan,
                     "auroc_sd": np.std(aurocs, ddof=1) if len(aurocs) > 1 else np.nan})
    return pd.DataFrame(rows)


def cliff_accuracy(preds):
    """Pairwise accuracy on the MoleculeACE cliff pairs of results/cliff_pairs_tg2v2.csv, scored the
    way scripts/analyse_cliffs.py scores them: for a discordant pair whose two molecules land in the
    same test fold, the model is right if the potent one gets the higher probability, ties 0.5.
    """
    pairs = pd.read_csv(RESULTS / "cliff_pairs_tg2v2.csv")
    rows = []
    for model, g in preds.groupby("model"):
        for kind, sel in [("cliff", pairs.is_cliff), ("near_threshold", ~pairs.is_cliff)]:
            for seed, gs in g.groupby("seed"):
                p = dict(zip(gs.smiles, gs.p))
                hit = [1.0 if p[a] > p[b] else 0.5 if p[a] == p[b] else 0.0
                       for a, b in zip(pairs.smiles_pos[sel], pairs.smiles_neg[sel])
                       if a in p and b in p]
                if hit:
                    rows.append({"model": model, "pair_kind": kind, "seed": seed,
                                 "pairs": len(hit), "value": float(np.mean(hit))})
    return pd.DataFrame(rows)


def concordance(preds):
    """Does Qwen fail on the same molecules as each baseline?

    phi is the correlation between the two models' 0/1 error indicators over the shared
    (seed, molecule) rows. `both_wrong_excess` is the observed joint error rate minus the rate two
    independent models with these marginals would give: a large excess means the two share a
    failure mode, so an ensemble of them has little to recover. `oracle_error` is the rate at which
    *both* are wrong, i.e. the floor a perfect per-molecule chooser between the pair could reach.
    """
    wide = preds.assign(wrong=((preds.p >= THRESHOLD).astype(int) != preds.y).astype(int))
    wide = wide.pivot_table(index=["seed", "smiles"], columns="model", values="wrong")
    rows = []
    for model in wide.columns:
        if model == QWEN:
            continue
        pair = wide[[QWEN, model]].dropna()
        a, b = pair[QWEN].to_numpy(), pair[model].to_numpy()
        both = float(((a == 1) & (b == 1)).mean())
        rows.append({"model": model, "rows": len(pair), "qwen_error": a.mean(),
                     "baseline_error": b.mean(), "both_wrong": both,
                     "both_wrong_excess": both - a.mean() * b.mean(),
                     "either_wrong": float(((a == 1) | (b == 1)).mean()),
                     "phi": float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else np.nan})
    return pd.DataFrame(rows).sort_values("both_wrong_excess", ascending=False)


def confidence(preds):
    """Risk-coverage: keep the most confident fraction of each seed's fold and report its error
    rate. Confidence is |p - 0.5|. A model whose confidence carries information has error falling
    as coverage falls; a flat curve means the score cannot be used to abstain.
    """
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for model, g in preds.groupby("model"):
        for cov in (1.0, 0.8, 0.6, 0.4, 0.2):
            for seed, gs in g.groupby("seed"):
                k = max(1, int(round(cov * len(gs))))
                conf = (gs.p.to_numpy() - 0.5).__abs__()
                wrong = ((gs.p.to_numpy() >= THRESHOLD).astype(int) != gs.y.to_numpy())
                # Qwen's stored log-odds are bf16-quantised, so molecules tie at the cut and the
                # kept set would otherwise be decided by row order -- the exact sensitivity
                # docs/determinism_2026-11-11.md traced a 0.056 AUROC swing to. Averaged over
                # random tie-breaks instead, with the spread across draws reported.
                draws = [wrong[np.lexsort((rng.permutation(len(conf)), -conf))[:k]].mean()
                         for _ in range(TIE_DRAWS)]
                rows.append({"model": model, "coverage": cov, "seed": seed, "kept": k,
                             "value": float(np.mean(draws)),
                             "tiebreak_sd": float(np.std(draws))})
    return pd.DataFrame(rows)


def paired_vs_qwen(long, by, rng, higher_is_better=True):
    """Summarise a per-seed long frame (columns: model, `by`..., seed, value) and pair every model
    against Qwen on the seeds both scored. The pairing is the point: these quantities vary more
    between folds than between models, so an unpaired comparison of the means says little."""
    qw = long[long.model == QWEN].set_index(by + ["seed"]).value
    rows = []
    for key, g in long.groupby(["model"] + by):
        model, rest = key[0], list(key[1:])
        g = g.set_index(by + ["seed"]).value
        row = {"model": model, **dict(zip(by, rest)), "seeds": len(g),
               "mean": g.mean(), "sd": g.std() if len(g) > 1 else np.nan}
        if model != QWEN:
            d = (qw.reindex(g.index) - g).dropna()     # positive = Qwen ahead
            if not higher_is_better:
                d = -d
            lo, hi = boot_ci(d, rng)
            row.update({"d_qwen_minus": d.mean(), "d_lo": lo, "d_hi": hi,
                        "qwen_better_seeds": int((d > 0).sum()), "n_paired": len(d),
                        "p_wilcoxon": stats.wilcoxon(d).pvalue if len(d) >= 6 and d.abs().sum() else np.nan})
        rows.append(row)
    out = pd.DataFrame(rows)
    # One family per bucket: within a bucket Qwen is compared against all ten baselines at once.
    out["p_holm"] = np.nan
    for _, g in out.groupby(by, dropna=False, observed=True):
        out.loc[g.index, "p_holm"] = holm(g.p_wilcoxon)
    return out


def provenance_errors(preds, rng):
    """Error rate per provenance group, extending results/tg2v2_errors.csv -- which covers the ten
    baselines but not Qwen -- to the same groups, scored the same way.

    The groups are scripts/analyse_tg2v2_errors.py's: `new` molecules the corrected label policy
    admitted, `flipped` molecules whose label it changed, `carried` the unchanged remainder.
    """
    from analyse_tg2v2_errors import groups  # the single definition of the three groups
    tag = groups()
    m = preds.assign(group=preds.smiles.map(tag)).dropna(subset=["group"])
    m = m.assign(wrong=((m.p >= THRESHOLD).astype(int) != m.y).astype(float))
    rows = []
    for (model, group), g in m.groupby(["model", "group"]):
        per_seed = g.groupby("seed").wrong.mean()
        lo, hi = boot_ci(per_seed, rng)
        rows.append({"model": model, "group": group, "molecules": g.smiles.nunique(),
                     "rows": len(g), "positives": int(g.y.sum()),
                     "error_rate": g.wrong.mean(), "lo": lo, "hi": hi,
                     "fn_rate": g[g.y == 1].wrong.mean() if (g.y == 1).any() else np.nan,
                     "fp_rate": g[g.y == 0].wrong.mean() if (g.y == 0).any() else np.nan})
    return pd.DataFrame(rows)


def below_chance(preds):
    """Is Qwen's pairwise accuracy actually below chance?

    Section 4 reports 0.388 on near-threshold pairs. That reads as "the model systematically inverts
    them", but it is a claim about one model against the fixed value 0.5 -- a SINGLE prespecified
    hypothesis, with none of the ten-baseline multiplicity the paired tables carry. It deserves its
    own test rather than being inferred from a comparison against XGBoost.
    """
    ca = cliff_accuracy(preds)
    rows = []
    for (model, kind), g in ca.groupby(["model", "pair_kind"]):
        v = g.value.to_numpy()
        rows.append({"model": model, "pair_kind": kind, "seeds": len(v), "accuracy": v.mean(),
                     "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "seeds_below_chance": int((v < 0.5).sum()),
                     "p_wilcoxon_vs_0.5": (stats.wilcoxon(v - 0.5).pvalue
                                           if len(v) >= 6 and np.any(v != 0.5) else np.nan),
                     "p_t_vs_0.5": stats.ttest_1samp(v, 0.5).pvalue if len(v) >= 3 else np.nan,
                     "min_seed": v.min(), "max_seed": v.max()})
    return pd.DataFrame(rows)


def order_asymmetry():
    """Does the train/eval option-order asymmetry of section 8c matter after fine-tuning?

    Training shows one randomly chosen option order per example; evaluation averages both. The
    stored predictions keep only the average, so scripts/rescore_option_order.py rescored the ten
    saved adapters per order -- a rescore of saved weights, no retraining. This reads that file.

    The zero-shot probe had a large position bias (docs/jev_probe.md: listing "potent" first moved
    AUROC from 0.60 to 0.73), so the question is whether fine-tuning inherits it.
    """
    path = RESULTS / "qwen_order_rescore.csv"
    if not path.exists():
        return None
    r = pd.read_csv(path)
    rows = []
    for (fold, seed), g in r.groupby(["fold", "seed"]):
        if g.y.nunique() < 2:
            continue
        rows.append({"fold": fold, "seed": seed, "molecules": len(g),
                     "auroc_potent_first": roc_auc_score(g.y, g.lo_first),
                     "auroc_potent_second": roc_auc_score(g.y, g.lo_second),
                     "auroc_order_averaged": roc_auc_score(g.y, g.lo_mean),
                     "spearman_between_orders": stats.spearmanr(g.lo_first, g.lo_second).statistic,
                     "decision_flip_rate": float(((g.lo_first > 0) != (g.lo_second > 0)).mean()),
                     "mean_logodds_shift": float((g.lo_first - g.lo_second).mean())})
    out = pd.DataFrame(rows)
    out["d_first_minus_second"] = out.auroc_potent_first - out.auroc_potent_second
    # What order-averaging actually buys over committing to the better single order.
    out["averaging_gain"] = out.auroc_order_averaged - out[
        ["auroc_potent_first", "auroc_potent_second"]].max(axis=1)
    return out


def epoch_selection():
    """What the valid-Brier epoch rule costs, against the alternatives, on the saved per-epoch
    predictions.

    scripts/run_jev_qlora.py keeps the epoch with the best **valid Brier**. Brier is a proper score
    of the *probability*, and the stored score is an uncalibrated log-odds pushed through a plain
    sigmoid, so that rule partly selects for how well the raw logit happens to be scaled rather than
    for how well the model ranks. Valid AUROC selects on ranking alone. Both are computable from
    results/jev_qlora_epochs_tg2v2.csv without retraining, so the choice can be priced.

    "oracle" selects on *test* AUROC and is not a usable rule; it is the ceiling the rule is
    measured against.
    """
    ep = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    ep = ep[ep.seed.isin(SEEDS)]
    rows = []
    for seed, g in ep.groupby("seed"):
        va, te = g[g.fold == "valid"], g[g.fold == "test"]
        scores = {}
        for epoch, t in te.groupby("epoch"):
            v = va[va.epoch == epoch]
            if t.y.nunique() < 2 or v.y.nunique() < 2:
                continue
            scores[epoch] = {
                "valid_brier": np.mean((v.y - sigmoid(v.logodds)) ** 2),
                "valid_auroc": roc_auc_score(v.y, v.logodds),
                "test_auroc": roc_auc_score(t.y, t.logodds),
            }
        if not scores:
            continue
        trained = {e: s for e, s in scores.items() if e > 0}   # epoch 0 is the untrained base model
        pick = {
            "valid_brier": min(trained, key=lambda e: trained[e]["valid_brier"]),
            "valid_auroc": max(trained, key=lambda e: trained[e]["valid_auroc"]),
            "last_epoch": max(trained),
            "oracle": max(trained, key=lambda e: trained[e]["test_auroc"]),
        }
        for rule, epoch in pick.items():
            rows.append({"seed": seed, "rule": rule, "epoch": epoch,
                         "test_auroc": trained[epoch]["test_auroc"]})
    out = pd.DataFrame(rows)
    summary = out.groupby("rule").test_auroc.agg(["mean", "std", "count"]).reset_index()
    base = summary.loc[summary.rule == "valid_brier", "mean"].iloc[0]
    summary["vs_valid_brier"] = summary["mean"] - base
    return out, summary.sort_values("mean", ascending=False)


def readout_gap():
    """The zero-shot probe and the fine-tune do not share a readout, so their AUROCs are not two
    points on one curve.

    src/models/jev_readout.py scores option k as the full-vocabulary log-prob of the whole suffix
    "k]" and softmaxes over options. scripts/run_jev_qlora.py scores it as the digit logit alone,
    with the "]" token and the rest of the vocabulary dropped. Epoch 0 of the QLoRA run is the
    untouched base model read out the second way, and results/jev_tg2_scores_tg2v2.csv is the same
    weights read out the first way, so the gap between them is measurable with no GPU.
    """
    ep = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    ep = ep[(ep.epoch == 0) & (ep.fold == "test") & ep.seed.isin(SEEDS)]
    zs = pd.read_csv(RESULTS / "jev_tg2_scores_tg2v2.csv")
    # "smiles+name" is the variant run_jev_qlora.py prompts with, so it is the one that isolates the
    # readout; the SMILES-only variant is kept alongside to show the gap is not a prompt artefact.
    rows = []
    for variant in ("smiles+name", "smiles"):
        v = zs[zs.prompt == variant].groupby("smiles").logodds.mean()  # averaged over both orders
        m = ep.assign(zeroshot=ep.smiles.map(v)).dropna(subset=["zeroshot"])
        for seed, g in m.groupby("seed"):
            if g.y.nunique() < 2:
                continue
            rows.append({"prompt": variant, "seed": seed, "molecules": len(g),
                         "auroc_digit_readout": roc_auc_score(g.y, g.logodds),
                         "auroc_suffix_readout": roc_auc_score(g.y, g.zeroshot),
                         "spearman": stats.spearmanr(g.logodds, g.zeroshot).statistic})
    out = pd.DataFrame(rows)
    out["d_auroc"] = out.auroc_digit_readout - out.auroc_suffix_readout
    return out


def main():
    rng = np.random.default_rng(RNG_SEED)
    preds = load_predictions()
    print(f"{preds.model.nunique()} models x {len(SEEDS)} seeds, "
          f"{preds.smiles.nunique()} distinct test molecules\n")

    per_seed = per_seed_metrics(preds)
    out = {}
    out["standing"] = standing(per_seed, rng)
    out["class"] = class_errors(preds, rng)

    paper_of = dataset("exact").set_index("smiles").paper.dropna()
    pub, pub_test = publication_errors(preds, paper_of)
    out["publication"] = pub
    out["publication_prior"] = pub_test

    out["similarity"] = similarity_bins(preds, nearest_train_similarity())
    out["cliffs"] = paired_vs_qwen(cliff_accuracy(preds), ["pair_kind"], rng)
    out["concordance"] = concordance(preds)
    conf_long = confidence(preds)
    out["confidence"] = paired_vs_qwen(conf_long, ["coverage"], rng, higher_is_better=False)
    out["below_chance"] = below_chance(preds)
    order = order_asymmetry()
    if order is not None:
        out["order_asymmetry"] = order
    out["provenance"] = provenance_errors(preds, rng)
    out["epoch_rule"], out["epoch_rule_summary"] = epoch_selection()
    out["readout"] = readout_gap()
    out["per_seed"] = per_seed

    for name, frame in out.items():
        path = RESULTS / f"qwen_diag_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    cols = ["model", "auroc_mean", "auroc_sd", "ece_mean", "brier_mean",
            "d_auroc_qwen_minus", "d_auroc_lo", "d_auroc_hi", "qwen_better_seeds",
            "p_wilcoxon", "p_holm"]
    print("\n## 1 standing on the corrected 720-molecule set, scaffold, seeds 0-9")
    print(out["standing"][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 2 class asymmetry at 0.5")
    print(out["class"][["model", "fn_rate", "fp_rate", "fn_minus_fp", "mean_p"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 3 does a paper's class balance decide its errors")
    print(out["publication_prior"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 4 AUROC by nearest-train Tanimoto")
    print(out["similarity"][out["similarity"].model.isin([QWEN, "rf", "xgb"])]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 5 cliff pairs (paired on seeds; positive delta = Qwen ahead)")
    print(out["cliffs"].sort_values(["pair_kind", "mean"], ascending=[True, False])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 6 error concordance with Qwen")
    print(out["concordance"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 7 risk-coverage (error at coverage; positive delta = Qwen ahead)")
    print(out["confidence"].pivot(index="model", columns="coverage", values="mean")
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print(out["confidence"][out["confidence"].coverage.isin([0.2, 0.4])]
          .sort_values(["coverage", "mean"])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tie = conf_long[conf_long.coverage == 0.2].groupby("model").tiebreak_sd.max()
    print(f"  worst per-seed tie-break SD at 20% coverage: qwen {tie[QWEN]:.3f}, "
          f"max over baselines {tie.drop(QWEN).max():.3f}")
    print("\n## 5b is the pairwise accuracy below chance? (one prespecified test, no multiplicity)")
    print(out["below_chance"][out["below_chance"].model.isin([QWEN, "rf", "xgb"])]
          .sort_values(["pair_kind", "model"])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "order_asymmetry" in out:
        o = out["order_asymmetry"]
        t = o[o.fold == "test"]
        print("\n## 5c option-order asymmetry after fine-tuning (test folds, rescored adapters)")
        print(t.drop(columns=["fold"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"  AUROC potent-first {t.auroc_potent_first.mean():.3f} vs potent-second "
              f"{t.auroc_potent_second.mean():.3f} (wilcoxon p="
              f"{stats.wilcoxon(t.d_first_minus_second).pvalue:.3f}); "
              f"order-averaging buys {t.averaging_gain.mean():+.3f} AUROC over the better order; "
              f"decisions flip on {t.decision_flip_rate.mean():.1%} of molecules")
    print("\n## 7b error rate by provenance group (the corrected labels' own molecules)")
    print(out["provenance"][out["provenance"].model.isin([QWEN, "rf", "xgb"])]
          .sort_values(["group", "model"])
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 7c what the valid-Brier epoch rule costs (no retraining)")
    print(out["epoch_rule_summary"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n## 8 readout mismatch at epoch 0 (same weights, two readouts)")
    print(out["readout"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for variant, g in out["readout"].groupby("prompt"):
        print(f"  {variant}: mean dAUROC {g.d_auroc.mean():+.3f}, "
              f"spearman {g.spearman.min():.2f}-{g.spearman.max():.2f}, "
              f"|dAUROC| max {g.d_auroc.abs().max():.3f}")


if __name__ == "__main__":
    main()
