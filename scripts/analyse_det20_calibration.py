"""Can post-hoc calibration make the deterministic 20-seed Qwen arm reliable?

No training and no GPU: this reads the log-odds that `run_jev_qlora.py --tag tg2v2_det20` saved for
both folds of all 20 seeds, fits calibrators on the validation fold, and applies them unchanged to
test. Everything lands in `results/calibration_det20/`, so nothing archived is touched.

**The design point that matters.** The calibrators themselves have always been fit on validation
only (`src/evaluation/calibration.py`). The gap in the earlier `calibrate_qlora.py` analysis is that
it reports all four methods scored on *test*, which means a reader picking the best row is choosing
a method with test labels. So the deployable arm here is `selected`: each seed's method is chosen by
cross-validated negative log-likelihood **inside its own validation fold**, refit on that whole
fold, and only then applied to test. The four fixed methods are still reported, labelled as
diagnostics -- they say what each method can do, not what a deployment would have got.

**Stated before the numbers were read:** isotonic regression is expected to do badly. Validation
folds here hold 49-97 molecules, and a non-parametric monotone fit on that many points overfits and
creates ties; the 10-seed run already showed it dropping AUROC from 0.844 to 0.814. It is included
because the brief asks whether the sample supports it, and this is the answer.

Discrimination: temperature and Platt are strictly monotone maps of the score, so AUROC and AUPRC
are unchanged *by construction* -- they are reported to confirm the implementation, not as findings.
Isotonic is only weakly monotone, so it can move them, and any movement there is a loss from ties.

Outputs, all under results/calibration_det20/:
  per_seed.csv      every seed x method, both folds, all metrics, fitted parameters
  summary.csv       means, paired deltas vs uncalibrated, bootstrap CIs, Wilcoxon, Holm
  reliability.csv   binned reliability for the diagrams
  selection.csv     which method each seed's validation fold chose, and why
  baselines.csv     calibrated and uncalibrated baselines on the shared seeds

Usage: python scripts/analyse_det20_calibration.py
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import boot_ci, holm  # noqa: E402
from src.evaluation import calibration, metrics  # noqa: E402

RESULTS = ROOT / "results"
OUTDIR = RESULTS / "calibration_det20"
PREDS = "jev_qlora_preds_tg2v2_det20.csv"
ARM = "qwen_det20"
SEEDS = range(20)
KINDS = list(calibration.KINDS)          # none, temperature, platt, isotonic
SELECTED = "selected"
BINS = np.linspace(0, 1, 11)
# The baselines' calibration sweep covers 10 seeds, not 20, so any comparison against it is made on
# the shared seeds only and said to be.
BASELINE_FILE = "calibration_tg2v2_scaffold.csv"
BASELINE_MODELS = ("logreg", "rf", "xgb")


def predictions():
    """Validation and test log-odds per seed, from the committed deterministic arm."""
    p = pd.read_csv(RESULTS / PREDS)
    assert set(p.seed.unique()) == set(SEEDS), f"expected seeds 0-19, got {sorted(p.seed.unique())}"
    assert set(p.fold.unique()) == {"valid", "test"}, f"unexpected folds: {set(p.fold.unique())}"
    return p


def select_method(z, y, rng, folds=5):
    """Choose a calibrator using the validation fold alone.

    Cross-validated inside the validation fold: fit on k-1 parts, score NLL on the held-out part,
    average. Fitting and scoring a calibrator on the same points would always favour the most
    flexible one (isotonic can drive in-sample NLL to near zero), which is exactly the overfitting
    this is meant to detect. Test labels are not read anywhere in this function.
    """
    n_min = min(int(y.sum()), int((1 - y).sum()))
    k = int(min(folds, n_min))
    scores = {}
    if k < 2:                     # cannot cross-validate; fall back to no calibration
        return "none", {kind: np.nan for kind in KINDS}, k
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    for kind in KINDS:
        nll = []
        for fit_idx, held in cv.split(z.reshape(-1, 1), y):
            if len(np.unique(y[fit_idx])) < 2:
                continue
            f = calibration.fit(kind, z[fit_idx], y[fit_idx])
            p = np.clip(f(z[held]), 1e-6, 1 - 1e-6)
            nll.append(-np.mean(y[held] * np.log(p) + (1 - y[held]) * np.log(1 - p)))
        scores[kind] = float(np.mean(nll)) if nll else np.inf
    # Ties go to the simpler method, in KINDS order (none, temperature, platt, isotonic), so a
    # calibrator is only chosen when it actually beats doing nothing.
    best = min(KINDS, key=lambda kind: (round(scores[kind], 12), KINDS.index(kind)))
    return best, scores, k


def fit_and_apply(p, rng):
    """Per seed: fit each calibrator on validation, apply to validation and test, and also run the
    validation-only method selection. Returns per-seed metric rows and the selection record."""
    rows, chosen, rel = [], [], []
    for seed in SEEDS:
        g = p[p.seed == seed]
        va, te = g[g.fold == "valid"], g[g.fold == "test"]
        zv, yv = va.logodds.to_numpy(), va.y.to_numpy()
        zt, yt = te.logodds.to_numpy(), te.y.to_numpy()

        best, scores, k = select_method(zv, yv, rng)
        temp = calibration.fit_temperature(zv, yv)
        chosen.append({"seed": seed, "chosen": best, "cv_folds": k, "n_valid": len(yv),
                       "n_test": len(yt), "valid_positives": int(yv.sum()),
                       "temperature": temp,
                       **{f"cv_nll_{kind}": scores[kind] for kind in KINDS}})

        for kind in KINDS + [SELECTED]:
            f = calibration.fit(best if kind == SELECTED else kind, zv, yv)
            for fold, z, y in (("valid", zv, yv), ("test", zt, yt)):
                pr = np.clip(f(z), 1e-6, 1 - 1e-6)
                rows.append({"model": ARM, "calibration": kind, "seed": seed, "fold": fold,
                             "n": len(y), "temperature": temp if kind == "temperature" else np.nan,
                             **metrics.classification(y, pr)})
                if fold == "test":
                    idx = np.clip(np.digitize(pr, BINS) - 1, 0, len(BINS) - 2)
                    for b in range(len(BINS) - 1):
                        m = idx == b
                        if m.any():
                            rel.append({"calibration": kind, "seed": seed, "bin": b,
                                        "bin_mid": (BINS[b] + BINS[b + 1]) / 2,
                                        "n": int(m.sum()), "mean_p": float(pr[m].mean()),
                                        "observed": float(y[m].mean())})
    return pd.DataFrame(rows), pd.DataFrame(chosen), pd.DataFrame(rel)


def summarise(per_seed, rng):
    """Means, paired deltas against uncalibrated, bootstrap CIs over seeds, Wilcoxon, Holm.

    Paired over seeds -- never over molecules. Pooling molecules across seeds would treat the same
    scaffold split as independent evidence many times over and manufacture significance
    (docs/row_order_and_ranking_stability_2026-11-12.md section 7).
    """
    out = []
    lower_is_better = {"brier", "ece", "logloss"}
    for fold in ("valid", "test"):
        f = per_seed[per_seed.fold == fold]
        base = f[f.calibration == "none"].set_index("seed")
        for kind in KINDS[1:] + [SELECTED]:
            m = f[f.calibration == kind].set_index("seed")
            for metric in ("brier", "logloss", "ece", "auroc", "auprc"):
                d = (m[metric] - base[metric]).dropna()
                lo, hi = boot_ci(d, rng)
                better = int((d < 0).sum() if metric in lower_is_better else (d > 0).sum())
                out.append({
                    "fold": fold, "calibration": kind, "metric": metric, "seeds": len(d),
                    "uncalibrated_mean": base[metric].mean(), "calibrated_mean": m[metric].mean(),
                    "d_mean": d.mean(), "d_lo": lo, "d_hi": hi,
                    "improved_seeds": better, "improved_frac": better / len(d) if len(d) else np.nan,
                    "p_wilcoxon": (stats.wilcoxon(d).pvalue if len(d) > 1 and d.nunique() > 1
                                   else np.nan)})
    out = pd.DataFrame(out)
    # Holm within each (fold, metric) family: one family per question asked of the data.
    out["p_holm"] = np.nan
    for (fold, metric), g in out.groupby(["fold", "metric"]):
        ok = g.p_wilcoxon.notna()
        if ok.any():
            out.loc[g.index[ok], "p_holm"] = holm(g.p_wilcoxon[ok].to_numpy())
    return out


def versus_baselines(per_seed, rng):
    """Calibrated Qwen against the baselines, calibrated and not, paired on the shared seeds.

    Only legitimate because the folds coincide: the baselines' sweep and this arm report the same
    per-seed test sizes on seeds 0-9, which is asserted here rather than assumed. If a future
    baseline sweep derives different splits this returns nothing instead of pairing across folds.
    """
    path = RESULTS / BASELINE_FILE
    if not path.exists():
        return pd.DataFrame()
    b = pd.read_csv(path)
    b = b[b.model.isin(BASELINE_MODELS) & b.seed.isin(SEEDS)]
    q = per_seed[(per_seed.fold == "test") & (per_seed.calibration == SELECTED)].set_index("seed")
    shared = sorted(set(b.seed.unique()) & set(q.index))
    sizes = b.groupby("seed").n_test.first()
    if not all(sizes[s] == q.loc[s, "n"] for s in shared):
        print("!! baseline folds do not match this arm's; the paired comparison is skipped")
        return pd.DataFrame()
    rows = []
    for (model, kind), g in b[b.seed.isin(shared)].groupby(["model", "calibration"]):
        g = g.set_index("seed")
        for metric in ("brier", "logloss", "ece"):
            d = (q.loc[shared, metric].to_numpy() - g.loc[shared, metric].to_numpy())
            lo, hi = boot_ci(d, rng)
            rows.append({"vs_model": model, "vs_calibration": kind, "metric": metric,
                         "seeds": len(shared), "qwen_selected_mean": q.loc[shared, metric].mean(),
                         "baseline_mean": g.loc[shared, metric].mean(), "d_mean": d.mean(),
                         "d_lo": lo, "d_hi": hi,
                         "qwen_better_seeds": int((d < 0).sum()),
                         "p_wilcoxon": (stats.wilcoxon(d).pvalue if np.ptp(d) > 0 else np.nan)})
    return pd.DataFrame(rows)


def baselines(per_seed):
    """The baselines' own calibration sweep, on the seeds it shares with this arm."""
    path = RESULTS / BASELINE_FILE
    if not path.exists():
        return pd.DataFrame()
    b = pd.read_csv(path)
    b = b[b.model.isin(BASELINE_MODELS) & b.seed.isin(SEEDS)]
    shared = sorted(set(b.seed.unique()))
    q = per_seed[(per_seed.fold == "test") & per_seed.seed.isin(shared)]
    rows = []
    for model, g in b.groupby("model"):
        for kind, gg in g.groupby("calibration"):
            rows.append({"model": model, "calibration": kind, "seeds": gg.seed.nunique(),
                         **{k: gg[k].mean() for k in ("auroc", "auprc", "brier", "ece", "logloss")}})
    for kind, gg in q.groupby("calibration"):
        rows.append({"model": ARM, "calibration": kind, "seeds": gg.seed.nunique(),
                     **{k: gg[k].mean() for k in ("auroc", "auprc", "brier", "ece", "logloss")}})
    out = pd.DataFrame(rows)
    out.attrs["shared_seeds"] = shared
    return out


def main(outdir=OUTDIR):
    rng = np.random.default_rng(0)
    os.makedirs(outdir, exist_ok=True)
    p = predictions()
    per_seed, chosen, rel = fit_and_apply(p, rng)
    summary = summarise(per_seed, rng)
    base = baselines(per_seed)
    vs = versus_baselines(per_seed, rng)

    for name, df in (("per_seed", per_seed), ("summary", summary), ("reliability", rel),
                     ("selection", chosen), ("baselines", base), ("versus_baselines", vs)):
        if len(df):
            df.to_csv(Path(outdir) / f"{name}.csv", index=False)
            print(f"-> {Path(outdir) / f'{name}.csv'}  ({len(df)} rows)")

    print(f"\n## post-hoc calibration of {ARM}, {len(list(SEEDS))} deterministic seeds")
    print("\n## 1 test-fold metrics by method (the four fixed methods are DIAGNOSTIC: a reader")
    print("##   choosing among them by these columns would be selecting with test labels)")
    t = per_seed[per_seed.fold == "test"]
    print(t.groupby("calibration")[["auroc", "auprc", "brier", "ece", "logloss"]]
          .mean().round(4).to_string())

    print("\n## 2 method chosen per seed by validation NLL alone (the deployable arm)")
    print("   " + chosen.chosen.value_counts().to_dict().__str__())
    print(f"   fitted temperature {chosen.temperature.mean():.2f} ± {chosen.temperature.std():.2f} "
          f"(range {chosen.temperature.min():.2f}–{chosen.temperature.max():.2f})")

    print("\n## 3 change from uncalibrated, paired by seed, test fold")
    s = summary[(summary.fold == "test") & summary.metric.isin(["brier", "logloss", "ece"])]
    print(s[["calibration", "metric", "uncalibrated_mean", "calibrated_mean", "d_mean", "d_lo",
             "d_hi", "improved_seeds", "p_wilcoxon", "p_holm"]].to_string(index=False))

    print("\n## 4 discrimination (expected unchanged for temperature/platt by construction)")
    s = summary[(summary.fold == "test") & summary.metric.isin(["auroc", "auprc"])]
    print(s[["calibration", "metric", "uncalibrated_mean", "calibrated_mean", "d_mean",
             "improved_seeds"]].to_string(index=False))

    if len(base):
        print(f"\n## 5 against the baselines' own calibration sweep "
              f"(shared seeds: {base.attrs['shared_seeds']})")
        print(base.set_index(["model", "calibration"])[["auroc", "brier", "ece", "logloss"]]
              .round(4).to_string())
    if len(vs):
        print("\n## 6 calibrated Qwen vs the baselines, paired on the shared seeds "
              "(negative = Qwen better; all three metrics are lower-is-better)")
        print(vs[vs.metric.isin(["brier", "logloss"])]
              [["vs_model", "vs_calibration", "metric", "qwen_selected_mean", "baseline_mean",
                "d_mean", "d_lo", "d_hi", "qwen_better_seeds", "p_wilcoxon"]]
              .to_string(index=False))
    return {"per_seed": per_seed, "summary": summary, "selection": chosen,
            "reliability": rel, "baselines": base, "versus_baselines": vs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUTDIR))
    main(ap.parse_args().outdir)
