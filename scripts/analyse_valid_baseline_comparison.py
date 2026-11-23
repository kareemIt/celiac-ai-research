"""Does Qwen add anything over rf/xgb/logreg when every decision is made on validation data?

Runs entirely on committed predictions. **No model was trained or fine-tuned, no GPU was used, no
new predictions were generated and nothing under results/ is overwritten**: every output file is new
and named qvb_*.

What makes this analysis possible, and what it supersedes. `docs/qwen_selective_cascade_2026-11-17.md`
could only gate the baselines on the test fold, because run_sota.py discarded its validation
probabilities (`docs/baseline_validation_prediction_storage_2026-11-17.md` section 1). The
collection run under `--no-test-preds` wrote `results/sota_valid_preds_tg2v2.csv`, so for the first
time every gate in designs C and D can be frozen off-test. The cascade document's designs A and B
were already validated; its C and D were oracle-only and are replaced here.

The distinction every table turns on, unchanged from the cascade document:

  ORACLE    -- a coverage or threshold read off the test fold being scored. An upper bound. Kept
               only as a labelled ceiling, never as evidence of deployable performance.
  VALIDATED -- an absolute confidence cut taken from the model's own validation fold, frozen, then
               applied to test. Whatever coverage results is an outcome, reported not targeted.
               Now possible for logreg, rf and xgb as well as for Qwen.

Pairing: Qwen covers scaffold seeds 0-9 only, so every paired table is on those ten seeds. The
baselines' seeds 10-19 have no Qwen counterpart and are used only where a baseline is described on
its own. Uncertainty is a bootstrap over seeds, never over molecules -- molecules inside a seed
share a model, and `docs/row_order_and_ranking_stability_2026-11-12.md` section 7 shows pooling
them manufactures significance.

Sections, each writing one CSV:
  1 artifacts    qvb_artifacts.csv     phase-1 provenance and pairing checks
  2 standing     qvb_standing.csv      valid and test metrics per model, paired deltas, Holm
    reliability  qvb_reliability.csv   binned reliability, both folds
  3 risk         qvb_risk.csv          risk-coverage, AURC, error at 10-50% coverage
  4 transfer     qvb_transfer.csv      validation-frozen cuts applied to test
  5 cascades     qvb_cascades.csv      designs A-D, validated and oracle
  6 overlap      qvb_overlap.csv       disagreements, shared errors, corrections each way

Usage: python scripts/analyse_valid_baseline_comparison.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import (  # noqa: E402
    QWEN,
    THRESHOLD,
    boot_ci,
    holm,
    load_predictions,
    sigmoid,
)
from analyse_qwen_gap import FROZEN, _brier_parts, frozen_rule_predictions  # noqa: E402
from analyse_selective_cascade import (  # noqa: E402
    _cascade_rows,
    confidence,
    qwen_validation,
    selective_error,
    validation_gate,
    wrong,
)
from src.evaluation import metrics  # noqa: E402

RESULTS = ROOT / "results"
SPLITS = RESULTS / "splits_tg2v2.csv"
VALID_PREDS = RESULTS / "sota_valid_preds_tg2v2.csv"
SPLIT = "scaffold"
SEEDS = range(10)                   # the seeds Qwen covers; the baselines also have 10-19
BASELINES = ["logreg", "rf", "xgb"]
QWEN_ARMS = [FROZEN, QWEN]          # the arm in force first, then the committed arm
MODELS = QWEN_ARMS + BASELINES
COVERAGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
TARGETS = (0.1, 0.2, 0.3, 0.4, 0.5)
REL_BINS = 5                        # pooled reliability bins; folds are 42-97 molecules
GATE_PAIRS = ([(a, f) for a in QWEN_ARMS for f in ("rf", "xgb")]          # designs A, B
              + [(g, a) for g in ("rf", "xgb") for a in QWEN_ARMS])      # designs C, D
RNG_SEED = 0


# --------------------------------------------------------------------------- loading

def baseline_validation(seeds=SEEDS):
    """The baselines' stored validation-fold predictions, as (model, seed, smiles, y, p)."""
    v = pd.read_csv(VALID_PREDS)
    v = v[(v.split == SPLIT) & v.seed.isin(list(seeds)) & v.model.isin(BASELINES)]
    assert (v.fold == "valid").all(), "the validation file holds a row that is not fold=valid"
    return v[["model", "seed", "smiles", "y", "p"]].reset_index(drop=True)


def validation_frame():
    """Validation predictions for all five models on the ten pairable seeds."""
    frames = [baseline_validation()]
    for arm in QWEN_ARMS:
        q = qwen_validation(arm).copy()
        q["model"] = arm
        frames.append(q[["model", "seed", "smiles", "y", "p"]])
    return pd.concat(frames, ignore_index=True)


def test_frame():
    """Test predictions for the same five models, on byte-identical folds (asserted upstream)."""
    base = load_predictions()
    base = base[base.model.isin(BASELINES)][["model", "seed", "smiles", "y", "p"]]
    qw = load_predictions()
    qw = qw[qw.model == QWEN][["model", "seed", "smiles", "y", "p"]]
    fz = frozen_rule_predictions()[["model", "seed", "smiles", "y", "p"]]
    return pd.concat([base, qw, fz], ignore_index=True)


# --------------------------------------------------------------------------- 1 artifacts

def artifacts(valid, test):
    """Section 1. Every phase-1 check, as a table rather than a claim in prose.

    Each row is one check with the count it is asserted against, so a future run that breaks one
    fails loudly here instead of producing a quietly wrong comparison downstream.
    """
    raw = pd.read_csv(VALID_PREDS)
    split = pd.read_csv(SPLITS)
    split = split[split.split_kind == SPLIT]
    rows = []

    def check(name, got, want, detail=""):
        rows.append({"check": name, "value": got, "expected": want,
                     "ok": bool(got == want), "detail": detail})

    # Scoped to the three baselines this comparison is about. The file also carries the three-model
    # ensemble's validation predictions since 2026-11-23, which are not wrong and are not ours: the
    # counts below would otherwise move every time an unrelated entrant is run. The extra models
    # are pinned by name on their own line, so a fourth one still fails here rather than passing.
    base = raw[raw.model.isin(BASELINES)]
    check("validation rows for the baselines", len(base), 4374, "3 models x 20 seeds")
    check("baselines in file", len(set(base.model)), 3, ",".join(sorted(set(base.model))))
    check("other models in file", ",".join(sorted(set(raw.model) - set(BASELINES))), "ensemble",
          "a combination of the three, written by run_sota.py --model ensemble")
    check("seeds in file", raw.seed.nunique(), 20, "baselines cover 0-19")
    check("splits in file", len(set(raw.split)), 1, SPLIT)
    check("fold column values", len(set(raw.fold)), 1, "valid")
    check("duplicate (model,split,seed,smiles) rows",
          int(raw.duplicated(["model", "split", "seed", "smiles"]).sum()), 0)
    check("probabilities outside [0,1] or nan",
          int((~raw.p.between(0, 1)).sum() + raw.p.isna().sum()), 0)
    check("recorded decision thresholds", len(set(raw.threshold)), 1, str(sorted(set(raw.threshold))))
    check("recorded selection metrics", len(set(raw.selection_metric)), 1,
          ",".join(sorted(set(raw.selection_metric))))

    # molecule ids and labels against the split file itself, per (model, seed)
    mismatch_set = mismatch_label = mismatch_order = 0
    for (_, seed), g in raw.groupby(["model", "seed"]):
        want = split[(split.seed == seed) & (split.fold == "valid")]
        if set(g.smiles) != set(want.smiles):
            mismatch_set += 1
            continue
        if list(g.smiles) != list(want.smiles):
            mismatch_order += 1
        lab = want.set_index("smiles").y.reindex(g.smiles).to_numpy()
        mismatch_label += int((g.y.to_numpy() != lab).sum())
    check("(model,seed) cells whose molecules differ from the split", mismatch_set, 0)
    check("(model,seed) cells whose row order differs from the split", mismatch_order, 0)
    check("label disagreements with the split file", mismatch_label, 0)

    # validation/test disjointness, on the molecules actually used downstream
    overlap = 0
    for seed in SEEDS:
        a = set(valid[valid.seed == seed].smiles)
        overlap += len(a & set(test[test.seed == seed].smiles))
    check("validation/test molecule overlap within a fold", overlap, 0)

    # Qwen/baseline compatibility: identical molecules and identical labels, both folds
    incompatible = 0
    for fold, frame in (("valid", valid), ("test", test)):
        for seed in SEEDS:
            ref = frame[(frame.model == FROZEN) & (frame.seed == seed)].set_index("smiles").y
            for model in MODELS:
                g = frame[(frame.model == model) & (frame.seed == seed)].set_index("smiles").y
                if set(g.index) != set(ref.index) or not (g.reindex(ref.index) == ref).all():
                    incompatible += 1
                    print(f"   incompatible: {model} {fold} seed {seed}")
    check("(model,fold,seed) cells incompatible with Qwen's molecules/labels", incompatible, 0)

    # pairing: which seeds can carry a paired comparison at all
    paired = sorted(set(test[test.model == QWEN].seed) & set(raw[raw.split == SPLIT].seed)
                    & set(valid[valid.model == "rf"].seed))
    # Derived, not hardcoded: the requirement is that every seed under study pairs, and that the
    # unpaired remainder is exactly the baseline seeds this study does not cover. Writing 10 here
    # made the check silently wrong for any other seed count.
    want = len(list(SEEDS))
    check("seeds pairable between Qwen and the baselines", len(paired), want, str(paired))
    check("baseline seeds with no Qwen counterpart",
          len(set(raw.seed) - set(paired)), len(set(raw.seed)) - want,
          str(sorted(set(raw.seed) - set(paired))))

    out = pd.DataFrame(rows)
    assert out.ok.all(), f"phase-1 checks failed:\n{out[~out.ok].to_string(index=False)}"
    return out


# --------------------------------------------------------------------------- 2 standing

def per_seed_metrics(frame, fold):
    rows = []
    for (model, seed), g in frame.groupby(["model", "seed"]):
        y, p = g.y.to_numpy(), g.p.to_numpy()
        rows.append({"fold": fold, "model": model, "seed": seed, "n": len(g),
                     "positives": int(y.sum()),
                     **metrics.classification(y, p), **_brier_parts(y, p)})
    return pd.DataFrame(rows)


def standing(per_seed, rng):
    """Section 2. Each model's own metrics, and the paired delta against Qwen's arm in force.

    Positive d = Qwen (frozen rule) ahead. Holm runs over the three baselines within one fold and
    one metric: that is the family a reader compares at once.
    """
    rows = []
    for fold, pf in per_seed.groupby("fold"):
        ref = pf[pf.model == FROZEN].set_index("seed")
        for model, g in pf.groupby("model"):
            g = g.set_index("seed")
            row = {"fold": fold, "model": model, "seeds": len(g)}
            for metric in ("auroc", "auprc", "brier", "ece", "mcc", "logloss",
                           "reliability", "resolution"):
                row[f"{metric}_mean"] = g[metric].mean()
                row[f"{metric}_sd"] = g[metric].std()
            if model != FROZEN:
                for metric, sign in (("auroc", 1), ("auprc", 1), ("brier", -1)):
                    d = (sign * (ref[metric] - g[metric])).dropna()
                    lo, hi = boot_ci(d, rng)
                    row.update({f"d_{metric}": d.mean(), f"d_{metric}_lo": lo,
                                f"d_{metric}_hi": hi,
                                f"qwen_better_seeds_{metric}": int((d > 0).sum()),
                                f"p_{metric}": (stats.wilcoxon(d).pvalue
                                                if d.nunique() > 1 else np.nan)})
                row["n_paired"] = len(d)
            rows.append(row)
    out = pd.DataFrame(rows)
    for metric in ("auroc", "auprc", "brier"):
        out[f"p_{metric}_holm"] = np.nan
        for fold in out.fold.unique():
            m = (out.fold == fold) & out.model.isin(BASELINES)
            out.loc[m, f"p_{metric}_holm"] = holm(out.loc[m, f"p_{metric}"])
    return out


def reliability(frames):
    """Binned reliability, pooled over the ten seeds because a single fold has 42-97 molecules."""
    rows = []
    for fold, frame in frames.items():
        for model, g in frame.groupby("model"):
            b = np.minimum((g.p.to_numpy() * REL_BINS).astype(int), REL_BINS - 1)
            for i in range(REL_BINS):
                m = b == i
                rows.append({"fold": fold, "model": model,
                             "bin": f"[{i / REL_BINS:.1f},{(i + 1) / REL_BINS:.1f})",
                             "n": int(m.sum()),
                             "mean_p": float(g.p.to_numpy()[m].mean()) if m.any() else np.nan,
                             "observed": float(g.y.to_numpy()[m].mean()) if m.any() else np.nan})
    out = pd.DataFrame(rows)
    out["gap"] = out.observed - out.mean_p
    return out


# --------------------------------------------------------------------------- 3 risk-coverage

def risk_coverage(frames, rng):
    """Section 3. Selective error at each coverage, per model, per seed, on each fold.

    On the test fold this is the ORACLE top-k convention -- the coverage is read off the fold being
    scored -- and is reported as a ceiling. On the validation fold the same construction uses no
    test label at all, so the validation curve is an honest description of the model's confidence
    ordering; section 4 is what tests whether that ordering survives the move to test.
    """
    long = []
    for fold, frame in frames.items():
        for (model, seed), g in frame.groupby(["model", "seed"]):
            for cov in COVERAGES:
                err, sd, k = selective_error(g.y, g.p, cov, rng)
                long.append({"fold": fold, "model": model, "seed": seed, "coverage": cov,
                             "kept": k, "selective_error": err, "tiebreak_sd": sd})
    long = pd.DataFrame(long)
    aurc = (long.sort_values("coverage").groupby(["fold", "model", "seed"])
            .apply(lambda g: np.trapezoid(g.selective_error, g.coverage)
                   / (max(COVERAGES) - min(COVERAGES)), include_groups=False)
            .rename("aurc").reset_index())

    rows = []
    for (fold, cov), g in long.groupby(["fold", "coverage"]):
        ref = g[g.model == FROZEN].set_index("seed").selective_error
        for model, h in g.groupby("model"):
            h = h.set_index("seed").selective_error
            d = (h - ref).dropna()              # positive = Qwen's arm in force has lower error
            lo, hi = boot_ci(d, rng) if model != FROZEN else (np.nan, np.nan)
            rows.append({"fold": fold, "coverage": cov, "model": model,
                         "selective_error": h.mean(), "qwen_error": ref.mean(),
                         "d_error": d.mean() if model != FROZEN else np.nan,
                         "d_lo": lo, "d_hi": hi,
                         "qwen_better_seeds": int((d > 0).sum()) if model != FROZEN else -1,
                         "p_wilcoxon": (stats.wilcoxon(d).pvalue
                                        if model != FROZEN and d.nunique() > 1 else np.nan)})
    summary = pd.DataFrame(rows)
    summary["p_holm"] = np.nan
    for (fold, cov), g in summary.groupby(["fold", "coverage"]):
        m = g.index[g.model.isin(BASELINES)]
        summary.loc[m, "p_holm"] = holm(summary.loc[m, "p_wilcoxon"])
    return long, aurc, summary


# --------------------------------------------------------------------------- 4 transfer

def transfer(valid, test, aurc, rng):
    """Section 4. Freeze an absolute confidence cut on validation, then apply it to test.

    The cut is the validation fold's own `target`-quantile of |p - 0.5|, per model per seed, and the
    test fold decides nothing about it. Realized test coverage is therefore an outcome: the gap
    between it and the target is the honest measure of how well confidence ordering transfers.

    With 49-97 validation molecules a target coverage is only resolvable to about 1/n, so a target
    of 0.1 on a 59-molecule fold means "keep 6", and the cut lands wherever the 6th most confident
    molecule happens to sit. `coverage_gap` is reported per seed for that reason.
    """
    per_seed = []
    for model in MODELS:
        cuts = {t: validation_gate(valid[valid.model == model], t) for t in TARGETS}
        for seed in SEEDS:
            g = test[(test.model == model) & (test.seed == seed)]
            y, p = g.y.to_numpy(), g.p.to_numpy()
            c, w = confidence(p), wrong(y, p)
            v = valid[(valid.model == model) & (valid.seed == seed)]
            cv, wv = confidence(v.p.to_numpy()), wrong(v.y.to_numpy(), v.p.to_numpy())
            for t in TARGETS:
                cut = cuts[t][seed]
                keep = c >= cut
                keep_v = cv >= cut
                per_seed.append({
                    "model": model, "seed": seed, "target_coverage": t, "cut": float(cut),
                    "n_valid": len(cv), "n_test": len(c),
                    "valid_coverage": float(keep_v.mean()),
                    "valid_error_on_accepted": (float(wv[keep_v].mean())
                                                if keep_v.any() else np.nan),
                    "test_coverage": float(keep.mean()),
                    "test_error_on_accepted": float(w[keep].mean()) if keep.any() else np.nan,
                    "test_accepted": int(keep.sum()),
                    "test_error_overall": float(w.mean())})
    per_seed = pd.DataFrame(per_seed)
    per_seed["coverage_gap"] = per_seed.test_coverage - per_seed.target_coverage

    rows = []
    for (model, t), g in per_seed.groupby(["model", "target_coverage"]):
        lo, hi = boot_ci(g.test_error_on_accepted, rng)
        clo, chi = boot_ci(g.test_coverage, rng)
        rows.append({"model": model, "target_coverage": t, "seeds": len(g),
                     "cut_mean": g.cut.mean(),
                     "valid_coverage_mean": g.valid_coverage.mean(),
                     "test_coverage_mean": g.test_coverage.mean(),
                     "test_coverage_lo": clo, "test_coverage_hi": chi,
                     "test_coverage_sd": g.test_coverage.std(),
                     "coverage_gap_mean": g.coverage_gap.mean(),
                     "coverage_gap_abs_mean": g.coverage_gap.abs().mean(),
                     "valid_error_mean": g.valid_error_on_accepted.mean(),
                     "test_error_mean": g.test_error_on_accepted.mean(),
                     "test_error_lo": lo, "test_error_hi": hi,
                     "test_error_overall_mean": g.test_error_overall.mean(),
                     "seeds_where_selection_helped":
                         int((g.test_error_on_accepted < g.test_error_overall).sum())})
    summary = pd.DataFrame(rows)

    # does the confidence ORDERING transfer at all, independent of any threshold?
    order = []
    for model in MODELS:
        a = aurc[(aurc.fold == "valid") & (aurc.model == model)].set_index("seed").aurc
        b = aurc[(aurc.fold == "test") & (aurc.model == model)].set_index("seed").aurc
        rho = stats.spearmanr(a, b)
        order.append({"model": model, "valid_aurc_mean": a.mean(), "test_aurc_mean": b.mean(),
                      "aurc_spearman_valid_test": rho.statistic, "p_spearman": rho.pvalue,
                      "seeds": len(a)})
    return per_seed, summary, pd.DataFrame(order)


# --------------------------------------------------------------------------- 5 cascades

def cascades(valid, test, rng):
    """Section 5. Designs A-D, each with a validation-frozen gate and an oracle ceiling.

    A: Qwen gate -> xgb fallback      C: xgb gate -> Qwen fallback
    B: Qwen gate -> rf  fallback      D: rf  gate -> Qwen fallback

    Every design and every comparator is scored on the entire test fold, so the molecules are
    identical by construction (asserted per seed). `validated` freezes the cut on the gating
    model's own validation fold; `oracle_topk` reads it off the test fold and is a ceiling only.
    Designs C and D could previously only be run as oracles.
    """
    cuts = {(m, t): validation_gate(valid[valid.model == m], t) for m in MODELS for t in TARGETS}
    rows = []
    for seed in SEEDS:
        fold = {m: g.sort_values("smiles").reset_index(drop=True)
                for m, g in test[test.seed == seed].groupby("model")}
        order = fold[FROZEN].smiles.tolist()
        for m, g in fold.items():
            assert g.smiles.tolist() == order, f"{m} seed {seed} is not on the same molecules"
        for gate, fb in GATE_PAIRS:
            c = confidence(fold[gate].p.to_numpy())
            for t in TARGETS:
                k = max(1, int(round(t * len(c))))
                for label, cut in (("validated", cuts[(gate, t)][seed]),
                                   ("oracle_topk", float(np.sort(c)[::-1][k - 1]))):
                    rows.append({**_cascade_rows(fold, gate, fb, c >= cut, label, seed),
                                 "target_coverage": t, "cut": float(cut)})
    per_seed = pd.DataFrame(rows)

    summary = []
    for (design, gate, fb, t), g in per_seed.groupby(["design", "gate", "fallback",
                                                      "target_coverage"]):
        g = g.set_index("seed")
        row = {"design": design, "gate": gate, "fallback": fb, "target_coverage": t,
               "seeds": len(g)}
        for col in ("coverage", "cascade_error", "gate_error_on_accepted",
                    "fallback_error_on_accepted", "fallback_error_on_routed",
                    "gate_alone_error", "fallback_alone_error"):
            row[f"{col}_mean"] = g[col].mean()
        for name, d in (("vs_fallback_alone", g.fallback_alone_error - g.cascade_error),
                        ("vs_gate_alone", g.gate_alone_error - g.cascade_error),
                        ("on_accepted", g.fallback_error_on_accepted - g.gate_error_on_accepted)):
            d = d.dropna()                      # positive = the cascade / the gate is better
            lo, hi = boot_ci(d, rng)
            row.update({f"d_{name}": d.mean(), f"d_{name}_lo": lo, f"d_{name}_hi": hi,
                        f"better_seeds_{name}": int((d > 0).sum()),
                        f"p_{name}": (stats.wilcoxon(d).pvalue if d.nunique() > 1 else np.nan)})
        summary.append(row)
    summary = pd.DataFrame(summary)
    # one family per design label: four gate/fallback pairs x five target coverages
    summary["p_vs_fallback_alone_holm"] = np.nan
    for design, g in summary.groupby("design"):
        summary.loc[g.index, "p_vs_fallback_alone_holm"] = holm(g.p_vs_fallback_alone)
    return per_seed, summary


# --------------------------------------------------------------------------- 6 overlap

def overlap(valid, test, rng):
    """Section 6. Does the cascade correct errors, or route cases where both already agree?

    At the validation-frozen 20% cut, per seed: how often the two models decide differently on the
    accepted molecules at all (a cascade cannot change an outcome anywhere they agree), how many
    errors they share, and how many each one corrects in the other's region.
    """
    cuts = {m: validation_gate(valid[valid.model == m], 0.2) for m in MODELS}
    rows = []
    for seed in SEEDS:
        fold = {m: g.sort_values("smiles").reset_index(drop=True)
                for m, g in test[test.seed == seed].groupby("model")}
        for gate, fb in GATE_PAIRS:
            g, f = fold[gate], fold[fb]
            cg, cf = confidence(g.p.to_numpy()), confidence(f.p.to_numpy())
            wg, wf = wrong(g.y, g.p), wrong(f.y, f.p)
            dg = (g.p.to_numpy() >= THRESHOLD) != (f.p.to_numpy() >= THRESHOLD)
            acc = cg >= cuts[gate][seed]
            acc_f = cf >= cuts[fb][seed]
            rows.append({
                "gate": gate, "fallback": fb, "seed": seed, "n": len(g),
                "accepted": int(acc.sum()),
                "disagreements_on_accepted": int(dg[acc].sum()),
                "disagreements_overall": int(dg.sum()),
                "jaccard_accepted": float((acc & acc_f).sum() / (acc | acc_f).sum()),
                "accepted_by_gate_only": int((acc & ~acc_f).sum()),
                "shared_errors_overall": int((wg * wf).sum()),
                "gate_corrects_fallback": int(((wf == 1) & (wg == 0) & dg).sum()),
                "fallback_corrects_gate": int(((wg == 1) & (wf == 0) & dg).sum()),
                "gate_corrects_on_accepted": int(((wf == 1) & (wg == 0) & dg)[acc].sum()),
                "fallback_corrects_on_accepted": int(((wg == 1) & (wf == 0) & dg)[acc].sum()),
                "gate_error_on_accepted": float(wg[acc].mean()) if acc.any() else np.nan,
                "fallback_error_on_accepted": float(wf[acc].mean()) if acc.any() else np.nan,
                "both_wrong_on_accepted": float((wg * wf)[acc].mean()) if acc.any() else np.nan,
                "phi_errors": (float(np.corrcoef(wg, wf)[0, 1])
                               if wg.std() and wf.std() else np.nan)})
    per_seed = pd.DataFrame(rows)
    summary = []
    for (gate, fb), g in per_seed.groupby(["gate", "fallback"]):
        row = {"gate": gate, "fallback": fb, "seeds": len(g)}
        for col in g.columns.drop(["gate", "fallback", "seed"]):
            row[f"{col}_mean"] = g[col].mean()
        d = (g.fallback_error_on_accepted - g.gate_error_on_accepted).dropna()
        lo, hi = boot_ci(d, rng)
        row.update({"d_on_accepted": d.mean(), "d_lo": lo, "d_hi": hi,
                    "gate_better_seeds": int((d > 0).sum()),
                    "seeds_with_any_disagreement_on_accepted":
                        int((g.disagreements_on_accepted > 0).sum())})
        summary.append(row)
    return per_seed, pd.DataFrame(summary)


# --------------------------------------------------------------------------- main

def main():
    rng = np.random.default_rng(RNG_SEED)
    valid, test = validation_frame(), test_frame()
    frames = {"valid": valid, "test": test}

    arts = artifacts(valid, test)
    per_seed = pd.concat([per_seed_metrics(f, name) for name, f in frames.items()],
                         ignore_index=True)
    stand = standing(per_seed, rng)
    rel = reliability(frames)
    risk_seed, aurc, risk = risk_coverage(frames, rng)
    tr_seed, tr, order = transfer(valid, test, aurc, rng)
    cas_seed, cas = cascades(valid, test, rng)
    ov_seed, ov = overlap(valid, test, rng)

    out = {"artifacts": arts, "standing": stand, "standing_per_seed": per_seed,
           "reliability": rel, "risk": risk, "risk_per_seed": risk_seed, "aurc": aurc,
           "transfer": tr, "transfer_per_seed": tr_seed, "order_transfer": order,
           "cascades": cas, "cascades_per_seed": cas_seed,
           "overlap": ov, "overlap_per_seed": ov_seed}
    for name, frame in out.items():
        path = RESULTS / f"qvb_{name}.csv"
        assert not path.exists() or path.name.startswith("qvb_"), path
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print("\n## 1 artifact and pairing checks")
    print(arts.to_string(index=False))

    print("\n## 2 metrics per model and fold (mean over the ten pairable seeds)")
    print(stand[["fold", "model", "auroc_mean", "auprc_mean", "brier_mean", "ece_mean",
                 "mcc_mean", "reliability_mean", "resolution_mean"]]
          .to_string(index=False, float_format=fmt))
    print("\n   paired against the Qwen arm in force (positive = Qwen ahead):")
    print(stand[stand.model.isin(BASELINES)][
        ["fold", "model", "d_auroc", "d_auroc_lo", "d_auroc_hi", "qwen_better_seeds_auroc",
         "p_auroc", "p_auroc_holm", "d_brier", "qwen_better_seeds_brier", "p_brier_holm"]]
        .to_string(index=False, float_format=fmt))
    print("\n   reliability, pooled over seeds:")
    print(rel.pivot_table(index=["fold", "bin"], columns="model", values="gap")
          .to_string(float_format=fmt))

    print("\n## 3 selective error by coverage")
    for fold in ("valid", "test"):
        print(f"\n   {fold} fold ({'oracle top-k' if fold == 'test' else 'within validation'}):")
        print(risk_seed[risk_seed.fold == fold]
              .groupby(["model", "coverage"]).selective_error.mean().unstack()
              .to_string(float_format=fmt))
    print("\n   AURC over the grid (lower is better):")
    print(aurc.pivot_table(index="model", columns="fold", values="aurc")
          .to_string(float_format=fmt))
    print("\n   paired vs the Qwen arm in force at matched coverage, test fold:")
    print(risk[(risk.fold == "test") & risk.model.isin(BASELINES)][
        ["coverage", "model", "qwen_error", "selective_error", "d_error", "d_lo", "d_hi",
         "qwen_better_seeds", "p_wilcoxon", "p_holm"]].to_string(index=False, float_format=fmt))

    print("\n## 4 validation-frozen cut applied to test")
    print(tr[["model", "target_coverage", "valid_coverage_mean", "test_coverage_mean",
              "test_coverage_sd", "coverage_gap_abs_mean", "valid_error_mean", "test_error_mean",
              "test_error_lo", "test_error_hi", "test_error_overall_mean",
              "seeds_where_selection_helped"]].to_string(index=False, float_format=fmt))
    print("\n   does the confidence ordering transfer (AURC, valid vs test)?")
    print(order.to_string(index=False, float_format=fmt))

    print("\n## 5 cascades (positive d = the cascade beats that model used alone)")
    cols = ["gate", "fallback", "target_coverage", "coverage_mean", "cascade_error_mean",
            "fallback_alone_error_mean", "gate_alone_error_mean", "d_vs_fallback_alone",
            "d_vs_fallback_alone_lo", "d_vs_fallback_alone_hi", "better_seeds_vs_fallback_alone",
            "p_vs_fallback_alone", "p_vs_fallback_alone_holm"]
    for design in ("validated", "oracle_topk"):
        print(f"\n   {design}:")
        print(cas[cas.design == design][cols].to_string(index=False, float_format=fmt))

    print("\n## 6 complementarity at the validation-frozen 20% cut")
    print(ov[["gate", "fallback", "accepted_mean", "disagreements_on_accepted_mean",
              "seeds_with_any_disagreement_on_accepted", "disagreements_overall_mean",
              "jaccard_accepted_mean", "shared_errors_overall_mean",
              "gate_corrects_fallback_mean", "fallback_corrects_gate_mean",
              "gate_error_on_accepted_mean", "fallback_error_on_accepted_mean",
              "d_on_accepted", "d_lo", "d_hi", "gate_better_seeds", "phi_errors_mean"]]
          .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
