"""Shared metrics so every model (baseline or Qwen-based) is scored identically."""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, matthews_corrcoef,
                             r2_score, roc_auc_score)


def ece(y, p, bins=15):
    """Expected calibration error, equal-width bins (same as LLM-as-Jev)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def classification(y, p):
    y, p = np.asarray(y), np.asarray(p)
    two = len(np.unique(y)) == 2  # AUROC/AUPRC undefined if the test fold has one class
    return {
        "auroc": roc_auc_score(y, p) if two else np.nan,
        "auprc": average_precision_score(y, p) if two else np.nan,
        "mcc": matthews_corrcoef(y, p >= 0.5),
        "ece": ece(y, p),
        "brier": brier_score_loss(y, p),
        # clipped: one confident mistake would otherwise send log loss to infinity
        "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
    }


def _ratio(num, den):
    return float(num) / den if den else np.nan


def per_class(y, p, threshold):
    """Threshold-dependent metrics, kept separate from classification() so that function's
    committed outputs do not change. Undefined ratios (an empty row or column of the confusion
    matrix) are nan rather than 0, because 0 would read as a measured failure."""
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= threshold
    tp = int(np.sum((y == 1) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    sens, spec = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    ppv = _ratio(tp, tp + fp)
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "sensitivity": sens,
        "specificity": spec,
        "fnr": np.nan if np.isnan(sens) else 1 - sens,
        "fpr": np.nan if np.isnan(spec) else 1 - spec,
        "ppv": ppv,
        "npv": _ratio(tn, tn + fn),
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn),
        "balanced_accuracy": np.nan if np.isnan(sens) or np.isnan(spec) else (sens + spec) / 2,
        "f1": np.nan if np.isnan(ppv) or np.isnan(sens) or ppv + sens == 0 else 2 * ppv * sens / (ppv + sens),
        "mcc": matthews_corrcoef(y, pred) if len(np.unique(y)) == 2 else np.nan,
        "pred_pos_rate": _ratio(tp + fp, tp + tn + fp + fn),
    }


def best_balanced_threshold(y, p):
    """The threshold maximising balanced accuracy on these same labels: an oracle upper bound,
    not an achievable operating point. Ties go to the lowest threshold."""
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return np.nan
    cands = np.unique(np.concatenate([p, [0.0, 1.0]]))
    scores = [per_class(y, p, t)["balanced_accuracy"] for t in cands]
    return float(cands[int(np.nanargmax(scores))])


def regression(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    const = np.ptp(pred) == 0  # correlations undefined for a constant predictor
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2": r2_score(y, pred),
        "pearson": np.nan if const else pearsonr(y, pred)[0],
        "spearman": np.nan if const else spearmanr(y, pred)[0],
    }


def ranking(y, p, ks=(5, 10, 20), ef_fracs=(0.01, 0.05, 0.10)):
    """Top-of-list metrics, which are what a screening campaign actually consumes.

    AUROC answers "would the model rank a random active above a random inactive"; a screen asks
    "of the twenty compounds I can afford to buy, how many are real". Those come apart badly on
    this project's data, where Stage D2 found the applicability domain collapses ranking while
    leaving the error rate flat, so both are reported and the ranking one decides.

    `precision_at_k` is nan when the fold holds fewer than k molecules rather than being computed
    over a short list, which would silently mix a P@10 over 10 with a P@10 over 4.

    The enrichment factor is the top-fraction hit rate divided by the fold's own base rate, so 1.0
    is "no better than picking at random from this fold" whatever the fold's class prior. It is nan
    when the fold has no actives (the base rate is 0 and the ratio is undefined) or when the top
    fraction rounds to no molecules.
    """
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    order = np.argsort(-p, kind="stable")  # stable so ties keep table order, which is pinned
    ys = y[order]
    base = y.mean()
    out = {}
    for k in ks:
        out[f"p_at_{k}"] = float(ys[:k].mean()) if n >= k else np.nan
    for f in ef_fracs:
        top = int(np.floor(n * f))
        out[f"ef_{int(f * 100)}"] = (float(ys[:top].mean() / base)
                                     if top >= 1 and base > 0 else np.nan)
    out["base_rate"] = float(base)
    out["n"] = n
    return out


def cluster_ci(values, clusters, stat=np.nanmean, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap interval, resampling whole clusters with replacement.

    The cluster is the publication. `docs/paper.md` section 5.20 established that the class prior
    varies by publication, so resampling molecules treats correlated rows as independent and
    returns an interval that is too narrow. Resampling publications is the honest unit.

    `values` is one number per unit (usually one metric per fold) and `clusters` its publication.
    Returns (point, low, high, n_units, n_clusters). nan values are carried through to `stat`,
    which defaults to nanmean, so a fold where the metric was undefined contributes nothing rather
    than being counted as zero.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    keep = ~np.isnan(values)
    if not keep.any():
        return np.nan, np.nan, np.nan, 0, 0
    values, clusters = values[keep], clusters[keep]
    uniq = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        draws[b] = stat(np.concatenate([values[idx[c]] for c in pick]))
    return (float(stat(values)), float(np.nanpercentile(draws, 100 * alpha / 2)),
            float(np.nanpercentile(draws, 100 * (1 - alpha / 2))), len(values), len(uniq))


def paired_cluster_ci(a, b, clusters, **kw):
    """Interval on the *paired* per-fold difference a - b, clustered by publication.

    Two arms evaluated on the same folds share those folds' difficulty, so the paired difference
    has a much tighter interval than the difference of two independent intervals -- and it is the
    quantity the Stage D3 decision rule is written against. Overlapping marginal intervals do not
    mean the difference is zero.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return cluster_ci(a - b, clusters, **kw)
