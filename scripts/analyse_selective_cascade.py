"""Can Qwen's confidence ordering carry a screening cascade, when its ranking cannot?

Runs entirely on committed predictions. **No GPU was used, no model was retrained and no new
predictions were generated.** Nothing in results/ is overwritten: every output file is new and named
cascade_*.

docs/qwen_performance_gap_2026-11-17.md §7 left one asset unexploited: Qwen's selective-prediction
error at 20% coverage is the lowest of eleven models (2.1% against XGBoost's 6.0%) while its Brier
is the worst. The hypothesis is that its confidence ordering is useful for deciding *when to
abstain* even though its ranking is not useful for ordering all molecules. This tests that as a
cascade rather than as a curve.

The distinction the whole document turns on:

  ORACLE   -- coverage or a threshold chosen on the test fold being scored. Every "top k% of the
              test fold" number is this, including the committed 2.1%. It is an upper bound, not a
              deployable result.
  VALIDATED -- an absolute confidence threshold chosen on the model's own *validation* fold, frozen,
              then applied to test, with whatever coverage that happens to produce. Possible for
              Qwen, whose validation predictions are stored. NOT possible for rf or xgb: run_sota.py
              computes validation predictions for tuning and stores only test predictions, so any
              baseline-gated comparator here is oracle-only and labelled as such.

Sections, each writing one CSV:
  1 reproduction  cascade_reproduction.csv   the committed risk-coverage numbers, recomputed
  2 risk          cascade_risk_coverage.csv  curves, AURC, paired per-seed differences
  3 designs       cascade_designs.csv        Qwen-gated cascades vs every single-model comparator
  4 overlap       cascade_overlap.csv        is Qwen's confidence complementary, or redundant?

Usage: python scripts/analyse_selective_cascade.py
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
    TIE_DRAWS,
    boot_ci,
    load_predictions,
    sigmoid,
)
from analyse_qwen_gap import FROZEN, frozen_rule_predictions  # noqa: E402
from src.evaluation import epoch_rule  # noqa: E402

RESULTS = ROOT / "results"
GATES = [QWEN, FROZEN]
FALLBACKS = ["rf", "xgb"]
SEEDS = range(10)
COVERAGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
TARGETS = (0.1, 0.2, 0.3, 0.4, 0.5)       # cascade coverages examined
ERROR_TARGETS = (0.02, 0.05, 0.10)
RNG_SEED = 0


def confidence(p):
    """Distance from the decision threshold.

    This is the quantity the committed result used (`analyse_qwen_errors.confidence`: |p - 0.5|).
    For a two-class problem it is a monotone function of the maximum class probability and of the
    absolute logit margin, so "which confidence definition" has one answer here, not three.
    """
    return np.abs(np.asarray(p, float) - THRESHOLD)


def wrong(y, p):
    return ((np.asarray(p) >= THRESHOLD).astype(int) != np.asarray(y)).astype(float)


def selective_error(y, p, cov, rng, draws=TIE_DRAWS):
    """Error on the most confident `cov` fraction of this fold, averaged over random tie-breaks.

    Keeping the top k by confidence uses the test fold's own confidence ordering to decide the
    coverage, so this is an ORACLE quantity. Ties are broken at random and averaged because Qwen's
    log-odds sit on a 1/32 grid (docs/qwen_full_precision_readout_2026-11-17.md), and the kept set
    would otherwise be decided by row order.
    """
    y, p = np.asarray(y), np.asarray(p, float)
    k = max(1, int(round(cov * len(y))))
    c, w = confidence(p), wrong(y, p)
    vals = [w[np.lexsort((rng.permutation(len(c)), -c))[:k]].mean() for _ in range(draws)]
    return float(np.mean(vals)), float(np.std(vals)), k


def validation_gate(preds_valid, cov):
    """Absolute confidence cut giving `cov` coverage on the validation fold, per seed.

    Frozen here and never revisited: the test fold decides nothing about it. The coverage it then
    produces on test is an outcome, reported rather than targeted.
    """
    out = {}
    for seed, g in preds_valid.groupby("seed"):
        c = np.sort(confidence(g.p.to_numpy()))[::-1]
        k = max(1, int(round(cov * len(c))))
        out[seed] = float(c[k - 1])          # keep molecules at least this confident
    return out


def qwen_validation(arm):
    """Qwen's stored validation-fold predictions for the committed arm or the frozen-rule arm."""
    if arm == QWEN:
        q = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
        q = q[(q.fold == "valid") & q.seed.isin(SEEDS)]
        return pd.DataFrame({"seed": q.seed, "smiles": q.smiles, "y": q.y,
                             "p": sigmoid(q.logodds.to_numpy())})
    e = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    rows = []
    for seed in SEEDS:
        g = e[(e.seed == seed) & (e.fold == "valid")]
        epochs = sorted(ep for ep in g.epoch.unique() if ep > 0)
        pick = epoch_rule.select(epochs, [g[g.epoch == ep].y.to_numpy() for ep in epochs],
                                 [sigmoid(g[g.epoch == ep].logodds.to_numpy()) for ep in epochs])
        h = g[g.epoch == pick]
        rows.append(pd.DataFrame({"seed": seed, "smiles": h.smiles, "y": h.y,
                                  "p": sigmoid(h.logodds.to_numpy())}))
    return pd.concat(rows, ignore_index=True)


def reproduction(preds, rng):
    """Section 1. Recompute the committed risk-coverage table and diff against it."""
    old = pd.read_csv(RESULTS / "qwen_diag_confidence.csv")
    rows = []
    for model in [QWEN] + FALLBACKS:
        g = preds[preds.model == model]
        for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
            per_seed = [selective_error(h.y, h.p, cov, rng)[0] for _, h in g.groupby("seed")]
            was = old[(old.model == model) & (np.isclose(old.coverage, cov))]
            rows.append({"model": model, "coverage": cov, "seeds": len(per_seed),
                         "selective_error": float(np.mean(per_seed)),
                         "committed": float(was["mean"].iloc[0]) if len(was) else np.nan,
                         "sd_over_seeds": float(np.std(per_seed, ddof=1))})
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out.selective_error - out.committed).abs()
    return out


def risk_coverage(preds, rng):
    """Section 2. Curves, AURC and paired per-seed differences at matched coverage."""
    long = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        for cov in COVERAGES:
            err, sd, k = selective_error(g.y, g.p, cov, rng)
            long.append({"model": model, "seed": seed, "coverage": cov, "kept": k,
                         "selective_error": err, "tiebreak_sd": sd})
    long = pd.DataFrame(long)

    # AURC over the coverage grid, trapezoidal; lower is better. Same grid for every model.
    aurc = (long.groupby(["model", "seed"])
            .apply(lambda g: np.trapezoid(g.sort_values("coverage").selective_error,
                                      g.sort_values("coverage").coverage)
                   / (max(COVERAGES) - min(COVERAGES)), include_groups=False)
            .rename("aurc").reset_index())

    # coverage at which each seed first reaches a target error, on this grid; nan = never
    reach = []
    for (model, seed), g in long.groupby(["model", "seed"]):
        g = g.sort_values("coverage", ascending=False)
        for e in ERROR_TARGETS:
            ok = g[g.selective_error <= e]
            reach.append({"model": model, "seed": seed, "error_target": e,
                          "max_coverage": ok.coverage.max() if len(ok) else np.nan})
    reach = pd.DataFrame(reach)

    rows = []
    for gate in GATES:
        q = long[long.model == gate].set_index(["coverage", "seed"]).selective_error
        qa = aurc[aurc.model == gate].set_index("seed").aurc
        for model in [QWEN, FROZEN] + FALLBACKS:
            g = long[long.model == model].set_index(["coverage", "seed"]).selective_error
            for cov in COVERAGES:
                a, b = q.xs(cov, level="coverage"), g.xs(cov, level="coverage")
                d = (b - a).dropna()         # positive = the gate has the lower error
                lo, hi = boot_ci(d, rng)
                rows.append({"gate": gate, "model": model, "coverage": cov,
                             "model_error": b.mean(), "gate_error": a.mean(),
                             "d_error": d.mean() if model != gate else np.nan,
                             "d_lo": lo if model != gate else np.nan,
                             "d_hi": hi if model != gate else np.nan,
                             "gate_better_seeds": int((d > 0).sum()) if model != gate else -1,
                             "p_wilcoxon": (stats.wilcoxon(d).pvalue
                                            if model != gate and d.nunique() > 1 else np.nan)})
            ga = aurc[aurc.model == model].set_index("seed").aurc
            da = (ga - qa).dropna()
            rows.append({"gate": gate, "model": model, "coverage": np.nan,
                         "model_error": ga.mean(), "gate_error": qa.mean(),
                         "d_error": da.mean() if model != gate else np.nan,
                         "gate_better_seeds": int((da > 0).sum()) if model != gate else -1})
    return long, aurc, reach, pd.DataFrame(rows)


def _cascade_rows(test, gate, fallback, keep_mask, label, seed):
    """One cascade's per-seed accounting, on the whole fold so comparators match exactly."""
    g, f = test[gate], test[fallback]
    wg, wf = wrong(g.y, g.p), wrong(f.y, f.p)
    n = len(g)
    err = np.where(keep_mask, wg, wf)
    return {"design": label, "gate": gate, "fallback": fallback, "seed": seed, "n": n,
            "coverage": float(keep_mask.mean()),
            "cascade_error": float(err.mean()),
            "gate_error_on_accepted": float(wg[keep_mask].mean()) if keep_mask.any() else np.nan,
            "fallback_error_on_accepted": float(wf[keep_mask].mean()) if keep_mask.any() else np.nan,
            "fallback_error_on_routed": float(wf[~keep_mask].mean()) if (~keep_mask).any() else np.nan,
            "gate_alone_error": float(wg.mean()),
            "fallback_alone_error": float(wf.mean())}


def designs(preds, rng):
    """Section 3. The two cascades, under an oracle gate and a validation-frozen gate.

    Design A is Qwen gating with XGBoost catching the abstentions; design B is the same with the
    random forest. Both are scored on the entire test fold, which is also what every single-model
    comparator is scored on, so the compounds are identical by construction.

    `oracle_topk` sets coverage on the test fold itself -- the committed 2.1% convention -- and is an
    upper bound. `validated` uses an absolute confidence cut taken from Qwen's validation fold and
    frozen; its test coverage is an outcome. `fallback_gated_oracle` routes by the FALLBACK's own
    confidence instead, as the comparator the brief asks for; it is oracle-only, because no
    validation predictions exist for rf or xgb.
    """
    valid = {arm: qwen_validation(arm) for arm in GATES}
    rows = []
    for seed in SEEDS:
        test = {m: g.sort_values("smiles").reset_index(drop=True)
                for m, g in preds[preds.seed == seed].groupby("model")}
        order = test[QWEN].smiles.tolist()
        for m, g in test.items():
            assert g.smiles.tolist() == order, f"{m} seed {seed} is not on the same molecules"
        for target in TARGETS:
            for gate in GATES:
                c = confidence(test[gate].p.to_numpy())
                k = max(1, int(round(target * len(c))))
                cut_oracle = np.sort(c)[::-1][k - 1]
                cut_valid = validation_gate(valid[gate], target)[seed]
                for fallback in FALLBACKS:
                    for label, cut in [("oracle_topk", cut_oracle), ("validated", cut_valid)]:
                        rows.append({**_cascade_rows(test, gate, fallback, c >= cut, label, seed),
                                     "target_coverage": target, "cut": float(cut)})
                    cf = confidence(test[fallback].p.to_numpy())
                    kf = max(1, int(round(target * len(cf))))
                    rows.append({**_cascade_rows(test, fallback, gate, cf >= np.sort(cf)[::-1][kf - 1],
                                                 "fallback_gated_oracle", seed),
                                 "target_coverage": target, "cut": np.nan})
    per_seed = pd.DataFrame(rows)

    summary = []
    for (design, gate, fallback, target), g in per_seed.groupby(
            ["design", "gate", "fallback", "target_coverage"]):
        g = g.set_index("seed")
        row = {"design": design, "gate": gate, "fallback": fallback, "target_coverage": target,
               "seeds": len(g)}
        for col in ("coverage", "cascade_error", "gate_error_on_accepted",
                    "fallback_error_on_accepted", "fallback_error_on_routed",
                    "gate_alone_error", "fallback_alone_error"):
            row[f"{col}_mean"] = g[col].mean()
        # the only comparison that matters: does the cascade beat the fallback used alone?
        d = (g.fallback_alone_error - g.cascade_error).dropna()   # positive = cascade better
        lo, hi = boot_ci(d, rng)
        row.update({"d_vs_fallback_alone": d.mean(), "d_lo": lo, "d_hi": hi,
                    "cascade_better_seeds": int((d > 0).sum()),
                    "p_wilcoxon": stats.wilcoxon(d).pvalue if d.nunique() > 1 else np.nan})
        # and the mechanism: on the accepted molecules, is the gate better than the fallback?
        da = (g.fallback_error_on_accepted - g.gate_error_on_accepted).dropna()
        alo, ahi = boot_ci(da, rng)
        row.update({"d_on_accepted": da.mean(), "d_on_accepted_lo": alo,
                    "d_on_accepted_hi": ahi,
                    "gate_better_on_accepted_seeds": int((da > 0).sum())})
        summary.append(row)
    return per_seed, pd.DataFrame(summary)


def overlap(preds, rng):
    """Section 4. Is Qwen's confidence complementary to the fallback's, or the same information?

    Low selective error is not complementary information: a model that is confident exactly where
    the fallback is also confident and also right adds nothing to it. Measured per seed at the
    oracle top-20%: how far the two accepted sets agree, and whether the fallback is already right
    on what Qwen accepts.
    """
    rows = []
    for seed in SEEDS:
        test = {m: g.sort_values("smiles").reset_index(drop=True)
                for m, g in preds[preds.seed == seed].groupby("model")}
        for gate in GATES:
            cg = confidence(test[gate].p.to_numpy())
            kg = max(1, int(round(0.2 * len(cg))))
            acc_g = cg >= np.sort(cg)[::-1][kg - 1]
            wg = wrong(test[gate].y, test[gate].p)
            for fallback in FALLBACKS:
                cf = confidence(test[fallback].p.to_numpy())
                acc_f = cf >= np.sort(cf)[::-1][kg - 1]
                wf = wrong(test[fallback].y, test[fallback].p)
                both = acc_g & acc_f
                rows.append({
                    "gate": gate, "fallback": fallback, "seed": seed,
                    "accepted": int(acc_g.sum()),
                    "jaccard_accepted": float(both.sum() / (acc_g | acc_f).sum()),
                    "accepted_by_gate_only": int((acc_g & ~acc_f).sum()),
                    "fallback_error_on_gate_only": (float(wf[acc_g & ~acc_f].mean())
                                                    if (acc_g & ~acc_f).any() else np.nan),
                    "gate_error_on_gate_only": (float(wg[acc_g & ~acc_f].mean())
                                                if (acc_g & ~acc_f).any() else np.nan),
                    "fallback_error_where_gate_accepts": float(wf[acc_g].mean()),
                    "gate_error_where_gate_accepts": float(wg[acc_g].mean()),
                    "both_wrong_on_accepted": float((wg * wf)[acc_g].mean()),
                    # the number that decides the whole question: on the molecules the gate accepts,
                    # how many does the fallback classify differently at all? A cascade can only
                    # change an outcome on a molecule where the two models disagree.
                    "decision_disagreements_on_accepted": int((
                        (test[gate].p.to_numpy() >= THRESHOLD)
                        != (test[fallback].p.to_numpy() >= THRESHOLD))[acc_g].sum()),
                    "decision_disagreements_overall": int((
                        (test[gate].p.to_numpy() >= THRESHOLD)
                        != (test[fallback].p.to_numpy() >= THRESHOLD)).sum()),
                    "phi_errors": (float(np.corrcoef(wg, wf)[0, 1])
                                   if wg.std() and wf.std() else np.nan)})
    per_seed = pd.DataFrame(rows)
    summary = []
    for (gate, fallback), g in per_seed.groupby(["gate", "fallback"]):
        row = {"gate": gate, "fallback": fallback, "seeds": len(g)}
        for col in g.columns.drop(["gate", "fallback", "seed"]):
            row[f"{col}_mean"] = g[col].mean()
        d = (g.fallback_error_where_gate_accepts - g.gate_error_where_gate_accepts).dropna()
        lo, hi = boot_ci(d, rng)
        row.update({"d_where_gate_accepts": d.mean(), "d_lo": lo, "d_hi": hi,
                    "gate_better_seeds": int((d > 0).sum())})
        summary.append(row)
    return per_seed, pd.DataFrame(summary)


def main():
    rng = np.random.default_rng(RNG_SEED)
    base = load_predictions()
    base = base[base.model.isin([QWEN] + FALLBACKS)][["model", "seed", "smiles", "y", "p"]]
    fz = frozen_rule_predictions()[["model", "seed", "smiles", "y", "p"]]
    preds = pd.concat([base, fz], ignore_index=True)

    rep = reproduction(preds, rng)
    long, aurc, reach, risk = risk_coverage(preds, rng)
    cas_seed, cas = designs(preds, rng)
    ov_seed, ov = overlap(preds, rng)
    out = {"reproduction": rep, "risk_coverage": risk, "risk_per_seed": long,
           "aurc": aurc, "reach": reach, "designs": cas, "designs_per_seed": cas_seed,
           "overlap": ov, "overlap_per_seed": ov_seed}
    for name, frame in out.items():
        path = RESULTS / f"cascade_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print("\n## 1 reproduction of the committed risk-coverage table")
    print(rep.to_string(index=False, float_format=fmt))
    print(f"   worst absolute difference from the committed value: {rep.abs_diff.max():.2e}")

    print("\n## 2a risk-coverage curves (oracle top-k, selective error)")
    print(long.groupby(["model", "coverage"]).selective_error.mean().unstack()
          .to_string(float_format=fmt))
    print("\n   AURC over the grid (lower is better):")
    print(aurc.groupby("model").aurc.agg(["mean", "std"]).to_string(float_format=fmt))
    print("\n   largest coverage reaching an error target, mean over seeds that reach it:")
    print(reach.dropna().groupby(["model", "error_target"])
          .agg(seeds=("seed", "size"), max_coverage=("max_coverage", "mean"))
          .to_string(float_format=fmt))
    print("\n## 2b paired differences at matched coverage (positive = gate has lower error)")
    r = risk[(risk.gate == FROZEN) & risk.model.isin(FALLBACKS) & risk.coverage.notna()]
    print(r[["model", "coverage", "gate_error", "model_error", "d_error", "d_lo", "d_hi",
             "gate_better_seeds", "p_wilcoxon"]].to_string(index=False, float_format=fmt))

    print("\n## 3 cascades (positive d = cascade beats the fallback used alone)")
    cols = ["design", "gate", "fallback", "target_coverage", "coverage_mean", "cascade_error_mean",
            "fallback_alone_error_mean", "d_vs_fallback_alone", "d_lo", "d_hi",
            "cascade_better_seeds", "gate_error_on_accepted_mean",
            "fallback_error_on_accepted_mean", "d_on_accepted", "d_on_accepted_lo",
            "d_on_accepted_hi"]
    for design in ("oracle_topk", "validated", "fallback_gated_oracle"):
        g = cas[(cas.design == design) & (cas.gate.isin(GATES + FALLBACKS))]
        g = g[g.gate == FROZEN] if design != "fallback_gated_oracle" else g[g.fallback == FROZEN]
        print(f"\n   {design}:")
        print(g[cols].to_string(index=False, float_format=fmt))

    print("\n## 4 complementarity at the oracle top-20% (positive d = gate better where it accepts)")
    print(ov[["gate", "fallback", "accepted_mean", "decision_disagreements_on_accepted_mean",
              "decision_disagreements_overall_mean", "jaccard_accepted_mean",
              "accepted_by_gate_only_mean", "gate_error_where_gate_accepts_mean",
              "fallback_error_where_gate_accepts_mean", "d_where_gate_accepts", "d_lo", "d_hi",
              "gate_better_seeds", "both_wrong_on_accepted_mean", "phi_errors_mean"]]
          .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
