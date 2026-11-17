"""Is Qwen's publication class-prior dependence explained by chemical similarity to its training set?

Runs entirely on committed predictions. **No model was retrained and no GPU was used.** Nothing in
results/ is overwritten: every output file is new and named scaffold_cond_*.

Why this exists. docs/qwen_diagnostic_2026-11-16.md section 3 found that every model's errors track
each source publication's class prior (Qwen rho_fn = -0.876). docs/weighted_baselines_2026-11-17.md
then showed that removing that prior from the random forest's training signal does not reduce its
dependence. A fingerprint model cannot read a publication's identity except through its chemistry,
so for the baselines "publication prior dependence" can only be chemotype-prior dependence. Qwen
reads a prompt and has pretraining exposure to this literature, so it *might* differ. If it does
not, the publication-balancing hypothesis has no LLM-specific mechanism left to test.

The three models are scored on byte-identical test folds (asserted by analyse_qwen_errors'
load_predictions, pinned by tests/test_qwen_diag.py), so every comparison below is matched on
molecules and folds.

What this can and cannot establish. Every number here is a descriptive association. Similarity to
the training fold and a publication's class balance are both properties of the same chemistry, and
assays are perfectly nested inside publications
(docs/proposal_publication_balance_2026-11-17.md section 1.3), so no analysis on this dataset can
separate "the model reads the publication" from "the model reads the chemotype the publication
happens to contain". Conditioning on similarity is the weakest available probe of that question:
if the association survives conditioning it is *consistent with* an additional source-group
effect; it is not evidence of one, and nothing here is causal.

Sections, each writing one CSV:
  1 prior        scaffold_cond_prior.csv       reproduction of the committed Phase 1 correlations
  2 errors       scaffold_cond_errors.csv      FP/FN rates by nearest-train-scaffold similarity
  3 strata       scaffold_cond_strata.csv      the prior test *inside* each similarity stratum
  4 partial      scaffold_cond_partial.csv     prior association with similarity partialled out
  5 provenance   scaffold_cond_provenance.csv  do the 36% unattributable molecules change it

Usage: python scripts/analyse_scaffold_conditioning.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import (  # noqa: E402  the Phase 1 definitions, reused unchanged
    QWEN,
    SIM_EDGES,
    THRESHOLD,
    load_predictions,
    nearest_train_similarity,
    publication_errors,
)
from export_splits import dataset  # noqa: E402

RESULTS = ROOT / "results"
MODELS = [QWEN, "rf", "xgb"]
MIN_PUB = 5            # Phase 1's cutoff: fewer than 5 publications and Spearman is not identifiable
MIN_MOLECULES = 5      # Phase 1's cutoff for a publication to enter the prior test
# The project's own documented floor: below ~0.4 Tanimoto every model ranks at chance on TG2
# (docs/generalization.md). Used as the stratum boundary so the cut is not chosen from this analysis.
SIM_CUT = 0.4
BOOT, RNG_SEED = 4000, 0


def _pub_table(rows, paper_of):
    """Per-publication active fraction and error rates, collapsing seeds first.

    A molecule appears in one test fold per seed and the seeds share nothing but the molecule, so
    its ten error indicators are not ten observations. Each molecule is reduced to its mean error
    over the seeds that scored it before any publication-level statistic is taken.
    """
    m = rows.assign(paper=rows.smiles.map(paper_of)).dropna(subset=["paper"])
    per_mol = m.groupby(["paper", "smiles"]).agg(y=("y", "first"), wrong=("wrong", "mean"))
    by = per_mol.groupby("paper")
    tab = pd.DataFrame({
        "molecules": by.size(),
        "active_fraction": by.y.mean(),
        "error_rate": by.wrong.mean(),
        "fn_rate": per_mol[per_mol.y == 1].groupby("paper").wrong.mean(),
        "fp_rate": per_mol[per_mol.y == 0].groupby("paper").wrong.mean(),
    })
    return tab[tab.molecules >= MIN_MOLECULES].reset_index()


def _rho(tab, kind):
    sub = tab.dropna(subset=[kind])
    if len(sub) < MIN_PUB or sub[kind].nunique() < 2 or sub.active_fraction.nunique() < 2:
        return np.nan, len(sub)
    return float(stats.spearmanr(sub.active_fraction, sub[kind]).statistic), len(sub)


def cluster_boot(tab, stat, rng, papers=None, draws=BOOT):
    """Percentile interval for a statistic of a per-publication table, resampling publications.

    Publications are the cluster everywhere in this project: molecules from one paper share a
    laboratory, a protocol and usually a scaffold series. `_pub_table` is already one row per
    publication, so resampling publications is resampling rows. `papers` passes a fixed array of
    draws so two models can be bootstrapped on the *same* resampled publication sets, which is what
    makes a between-model difference interval paired; the draws are paper names rather than
    positions because two models' tables need not list the same publications in the same order.
    """
    if papers is None:
        papers = rng.choice(tab.paper.to_numpy(), (draws, len(tab)), replace=True)
    at = {p: i for i, p in enumerate(tab.paper)}
    vals = []
    for draw in papers:
        take = [at[p] for p in draw if p in at]
        vals.append(stat(tab.iloc[take].reset_index(drop=True)) if take else np.nan)
    vals = np.asarray(vals, float)
    ok = vals[np.isfinite(vals)]
    if len(ok) < len(papers) // 2:  # mostly unidentifiable resamples: report no interval
        return np.nan, np.nan, papers
    return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5)), papers


def reproduce(preds, paper_of):
    """Section 1. Recompute the committed Phase 1 correlations and the seed-collapsed version.

    The Phase 1 statistic pools every (seed, molecule) row, so a molecule that appears in ten folds
    counts ten times and a publication's value is weighted by how often its molecules were tested.
    `rho_fn_rate_bymol` is the same statistic after collapsing each molecule to its mean error. If
    the two disagree the original was partly an artefact of fold composition; they are reported side
    by side rather than one replacing the other.
    """
    _, committed_now = publication_errors(preds, paper_of)
    old = pd.read_csv(RESULTS / "qwen_diag_publication_prior.csv")
    rows = []
    for model in MODELS:
        now = committed_now[committed_now.model == model].iloc[0]
        was = old[old.model == model].iloc[0]
        tab = _pub_table(preds[preds.model == model], paper_of)
        row = {"model": model, "publications": int(now.publications)}
        for kind in ("fn_rate", "fp_rate"):
            r, n = _rho(tab, kind)
            row[f"rho_{kind}"] = now[f"rho_{kind}"]
            row[f"rho_{kind}_committed"] = was[f"rho_{kind}"]
            row[f"rho_{kind}_bymol"] = r
            row[f"n_{kind}_bymol"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def error_strata(preds, sim):
    """Section 2. FP and FN rates by nearest-train-scaffold similarity band, per model.

    Scored per seed and averaged, so a band is never pooled across folds -- the pooling
    docs/row_order_and_ranking_stability_2026-11-12.md section 7 shows manufactures findings.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    assert m.max_tanimoto.notna().all(), "a test molecule has no similarity to its own train fold"
    m["band"] = pd.cut(m.max_tanimoto, SIM_EDGES, include_lowest=True).astype(str)
    rows = []
    for (model, band), g in m.groupby(["model", "band"]):
        per_seed = []
        for _, gs in g.groupby("seed"):
            pos, neg = gs[gs.y == 1], gs[gs.y == 0]
            per_seed.append((gs.wrong.mean(),
                             pos.wrong.mean() if len(pos) else np.nan,
                             neg.wrong.mean() if len(neg) else np.nan))
        err, fn, fp = (np.array([x[i] for x in per_seed], float) for i in range(3))
        rows.append({"model": model, "band": band, "molecules": g.smiles.nunique(),
                     "rows": len(g), "positives": int(g.y.sum()), "seeds": len(per_seed),
                     "error_rate": np.nanmean(err), "fn_rate": np.nanmean(fn),
                     "fp_rate": np.nanmean(fp),
                     "fn_minus_fp": np.nanmean(fn) - np.nanmean(fp)})
    return pd.DataFrame(rows)


def prior_within_strata(preds, sim, paper_of, rng):
    """Section 3. The prior test inside each similarity stratum.

    The question: if the model's errors track a publication's class balance only because near
    molecules are easy and the near molecules are not spread evenly across publications, then
    holding similarity roughly fixed should weaken the association. Two strata at SIM_CUT, because
    a publication needs >= MIN_MOLECULES molecules *inside* a stratum to enter the test at all and
    the five Phase 1 bands leave too few.

    `identifiable` is False where fewer than MIN_PUB publications qualify. An unidentifiable cell
    is reported as such, not as a null.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    m["stratum"] = np.where(m.max_tanimoto >= SIM_CUT, f"near (>={SIM_CUT})", f"far (<{SIM_CUT})")
    rows, papers = [], {}
    for stratum, gst in m.groupby("stratum"):
        for model in MODELS:
            tab = _pub_table(gst[gst.model == model], paper_of)
            row = {"model": model, "stratum": stratum, "publications": len(tab),
                   "molecules": int(tab.molecules.sum()) if len(tab) else 0}
            for kind in ("fn_rate", "fp_rate"):
                r, n = _rho(tab, kind)
                row[f"rho_{kind}"], row[f"n_{kind}"] = r, n
                if np.isfinite(r):
                    lo, hi, papers[stratum] = cluster_boot(
                        tab, lambda t, k=kind: _rho(t, k)[0], rng, papers.get(stratum))
                    row[f"lo_{kind}"], row[f"hi_{kind}"] = lo, hi
                else:
                    row[f"lo_{kind}"], row[f"hi_{kind}"] = np.nan, np.nan
            row["identifiable"] = bool(row["n_fn_rate"] >= MIN_PUB)
            rows.append(row)
    return pd.DataFrame(rows)


def _partial(tab, control):
    """Spearman between active_fraction and fn_rate, with `control` partialled out of both.

    Rank-based: all three are rank-transformed, the two variables of interest are residualised on
    the control by least squares, and the residuals correlated. This is the standard partial
    Spearman; with 12 publications it has very little power, which is the point of reporting the
    interval beside it.
    """
    sub = tab.dropna(subset=["fn_rate", control])
    if len(sub) < MIN_PUB or sub.fn_rate.nunique() < 2 or sub.active_fraction.nunique() < 2:
        return np.nan
    r = sub[["active_fraction", "fn_rate", control]].rank().to_numpy()
    z = np.column_stack([np.ones(len(r)), r[:, 2]])
    resid = r[:, :2] - z @ np.linalg.lstsq(z, r[:, :2], rcond=None)[0]
    # A residual that is only floating-point dust is no variation at all: correlating two such
    # vectors returns a confident value computed from rounding error. Ranks are O(n), so the
    # tolerance scales with n.
    if min(resid[:, 0].std(), resid[:, 1].std()) < 1e-8 * len(sub):
        return np.nan
    return float(np.corrcoef(resid[:, 0], resid[:, 1])[0, 1])


def partial_association(preds, sim, paper_of, rng):
    """Section 4. Does publication active fraction still predict FN rate once the publication's own
    mean similarity to the training folds is held fixed? And does Qwen differ from the baselines?

    The control is the publication's mean nearest-train Tanimoto, averaged over seeds -- the
    publication-level analogue of the molecule-level stratification in section 3. The Qwen-minus-
    baseline difference is bootstrapped on the *same* resampled publication sets for both models,
    so the interval is paired.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    m["paper"] = m.smiles.map(paper_of)
    mean_sim = m.dropna(subset=["paper"]).groupby(["paper", "smiles"]).max_tanimoto.mean() \
                .groupby("paper").mean().rename("mean_tanimoto")
    tabs = {model: _pub_table(m[m.model == model], paper_of).merge(mean_sim, on="paper")
            for model in MODELS}
    draws = None
    rows = []
    for model in MODELS:
        tab = tabs[model]
        raw, n = _rho(tab, "fn_rate")
        par = _partial(tab, "mean_tanimoto")
        lo, hi, draws = cluster_boot(tab, lambda t: _partial(t, "mean_tanimoto"), rng, draws)
        rows.append({"model": model, "publications": n, "rho_fn_rate": raw,
                     "partial_rho": par, "lo": lo, "hi": hi,
                     "attenuation": raw - par if np.isfinite(par) else np.nan})
    # paired differences against Qwen on identical resampled publication sets
    out = pd.DataFrame(rows).set_index("model")
    for model in MODELS:
        if model == QWEN:
            continue
        at_q = {p: i for i, p in enumerate(tabs[QWEN].paper)}
        at_m = {p: i for i, p in enumerate(tabs[model].paper)}
        d = []
        for draw in draws:
            a = _partial(tabs[QWEN].iloc[[at_q[p] for p in draw if p in at_q]]
                         .reset_index(drop=True), "mean_tanimoto")
            b = _partial(tabs[model].iloc[[at_m[p] for p in draw if p in at_m]]
                         .reset_index(drop=True), "mean_tanimoto")
            d.append(a - b)
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        out.loc[model, "d_partial_qwen_minus"] = out.loc[QWEN, "partial_rho"] - out.loc[model, "partial_rho"]
        if len(d) >= BOOT // 2:
            out.loc[model, "d_lo"] = float(np.percentile(d, 2.5))
            out.loc[model, "d_hi"] = float(np.percentile(d, 97.5))
    return out.reset_index()


def provenance(preds, sim, paper_of):
    """Section 5. The 36% of molecules with no publication attribution.

    They cannot enter any of the tests above -- a publication class prior is undefined for a
    molecule with no publication -- so the question is whether they are a different population. If
    they are harder, or less similar to the training folds, then the prior tests run on the
    attributed 64% and the conclusions apply to that subset only.
    """
    m = preds.merge(sim, on=["seed", "smiles"], how="left")
    m["attributed"] = m.smiles.map(paper_of).notna()
    rows = []
    for (model, attr), g in m.groupby(["model", "attributed"]):
        per_seed = g.groupby("seed").wrong.mean()
        rows.append({"model": model, "attributed": bool(attr), "molecules": g.smiles.nunique(),
                     "rows": len(g), "active_fraction": g.y.mean(),
                     "mean_tanimoto": g.max_tanimoto.mean(),
                     "share_far": float((g.max_tanimoto < SIM_CUT).mean()),
                     "error_rate": g.wrong.mean(), "error_sd_over_seeds": per_seed.std(),
                     "fn_rate": g[g.y == 1].wrong.mean() if (g.y == 1).any() else np.nan,
                     "fp_rate": g[g.y == 0].wrong.mean() if (g.y == 0).any() else np.nan})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)
    preds = load_predictions()
    preds = preds[preds.model.isin(MODELS)].copy()
    preds["wrong"] = ((preds.p >= THRESHOLD).astype(int) != preds.y).astype(float)
    sim = nearest_train_similarity()
    paper_of = dataset("exact").set_index("smiles").paper.dropna()
    print(f"{len(MODELS)} models x {preds.seed.nunique()} seeds, "
          f"{preds.smiles.nunique()} distinct test molecules, "
          f"{preds.smiles.map(paper_of).notna().mean():.1%} of rows attributed to a publication\n")

    out = {
        "prior": reproduce(preds, paper_of),
        "errors": error_strata(preds, sim),
        "strata": prior_within_strata(preds, sim, paper_of, rng),
        "partial": partial_association(preds, sim, paper_of, rng),
        "provenance": provenance(preds, sim, paper_of),
    }
    for name, frame in out.items():
        path = RESULTS / f"scaffold_cond_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("\n## 1 reproduction of the Phase 1 publication-prior correlations")
    print(out["prior"][["model", "publications", "rho_fn_rate", "rho_fn_rate_committed",
                        "rho_fn_rate_bymol", "rho_fp_rate", "rho_fp_rate_committed",
                        "rho_fp_rate_bymol"]].to_string(index=False, float_format=fmt))
    print("\n## 2 error rates by nearest-train-scaffold similarity")
    print(out["errors"][["model", "band", "molecules", "positives", "error_rate", "fn_rate",
                         "fp_rate", "fn_minus_fp"]]
          .sort_values(["band", "model"]).to_string(index=False, float_format=fmt))
    print("\n## 3 the prior test inside each similarity stratum")
    print(out["strata"][["model", "stratum", "publications", "molecules", "n_fn_rate",
                         "rho_fn_rate", "lo_fn_rate", "hi_fn_rate", "rho_fp_rate",
                         "identifiable"]]
          .sort_values(["stratum", "model"]).to_string(index=False, float_format=fmt))
    print("\n## 4 prior association with publication mean similarity partialled out")
    print(out["partial"].to_string(index=False, float_format=fmt))
    print("\n## 5 attributed vs unattributable molecules")
    print(out["provenance"].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
