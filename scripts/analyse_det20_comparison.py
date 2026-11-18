"""The deterministic 20-seed Qwen arm against the matching 20-seed baselines.

Runs entirely on committed predictions; no model is trained here and no GPU is used. Every output
is new and named det20_*.

**Why this is a separate script rather than a flag on `analyse_valid_baseline_comparison.py`.**
That script's committed outputs (`results/qvb_*.csv`) describe the 10-seed archived arm and are
cited by `docs/qwen_validation_baseline_comparison_2026-11-17.md`. Re-running it with different
constants would replace them. So the statistics live there and are reused here unchanged -- this
file only supplies different inputs and a different model list, which keeps one implementation of
the metric, bootstrap and cascade logic rather than two that can drift apart.

Sections, each writing one CSV:
  1 standing     det20_standing.csv     valid and test metrics per model, paired deltas, Holm
    reliability  det20_reliability.csv  binned reliability, both folds
  2 risk         det20_risk.csv         risk-coverage, AURC
  3 transfer     det20_transfer.csv     validation-frozen cuts applied to test
  4 cascades     det20_cascades.csv     Qwen-gated and baseline-gated, validated and oracle
  5 overlap      det20_overlap.csv      disagreements, shared errors, corrections each way
  6 draw         det20_draw_delta.csv   the new seeds 0-9 against the ARCHIVED non-deterministic
                                        draw: how much did training nondeterminism move things?

Usage:
  python scripts/analyse_det20_comparison.py
  python scripts/analyse_det20_comparison.py --self-test   # validates the reuse against qvb_*
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_valid_baseline_comparison as avbc  # noqa: E402
from analyse_qwen_errors import THRESHOLD, boot_ci, sigmoid  # noqa: E402
from analyse_selective_cascade import confidence, wrong  # noqa: E402
from src.evaluation import epoch_rule  # noqa: E402

RESULTS = ROOT / "results"
ARM = "qwen_det20"
TAG = "tg2v2_det20"
BASELINES = ["logreg", "rf", "xgb"]
SEEDS = range(20)
ARCHIVED = "qwen_archived_draw"     # the preserved non-deterministic arm, seeds 0-9


def _retarget(seeds, models, arm):
    """Point the reused module at this experiment's seeds and model list.

    The functions in `analyse_valid_baseline_comparison` read these as module globals at call time,
    so rebinding them here is what lets the statistics be reused without copying them. Done in one
    place, explicitly, rather than scattered through the call sites.
    """
    avbc.SEEDS = seeds
    avbc.BASELINES = list(BASELINES)
    avbc.QWEN_ARMS = [arm]
    avbc.MODELS = [arm] + list(BASELINES)
    avbc.FROZEN = arm                      # the reference every paired delta is taken against
    avbc.QWEN = arm                        # the phase-1 pairing check reads this one, not FROZEN
    avbc.GATE_PAIRS = ([(arm, f) for f in ("rf", "xgb")]
                       + [(g, arm) for g in ("rf", "xgb")])


def qwen_frame(fold, tag=TAG, arm=ARM, seeds=SEEDS):
    """The new arm's stored predictions for one fold, as (model, seed, smiles, y, p)."""
    q = pd.read_csv(RESULTS / f"jev_qlora_preds_{tag}.csv")
    q = q[(q.fold == fold) & q.seed.isin(list(seeds))]
    return pd.DataFrame({"model": arm, "seed": q.seed.to_numpy(), "smiles": q.smiles.to_numpy(),
                         "y": q.y.to_numpy(), "p": sigmoid(q.logodds.to_numpy())})


def baseline_frame(fold, seeds=SEEDS):
    if fold == "valid":
        return avbc.baseline_validation(seeds=seeds)
    s = pd.read_csv(RESULTS / "sota_preds_tg2v2.csv")
    s = s[(s.split == "scaffold") & s.seed.isin(list(seeds)) & s.model.isin(BASELINES)]
    return s[["model", "seed", "smiles", "y", "p"]].reset_index(drop=True)


def frames(tag=TAG, arm=ARM, seeds=SEEDS):
    out = {}
    for fold in ("valid", "test"):
        out[fold] = pd.concat([qwen_frame(fold, tag, arm, seeds), baseline_frame(fold, seeds)],
                              ignore_index=True)
    return out


# --------------------------------------------------------------------------- 6 the draw delta

def draw_delta(new_test, rng):
    """How much did training nondeterminism move the result?

    The archived arm and the new arm are the same configuration on the same folds, differing in
    determinism and in the checkpoint rule (`valid_brier` then, `valid_auroc` now). So this is
    **not** a clean estimate of nondeterminism alone -- the rule change is confounded with it, and
    that is stated rather than adjusted away. Both components are reported: the per-seed metric
    deltas, and prediction-level agreement, which is rule-independent in the sense that it compares
    whatever each run actually shipped.
    """
    old = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    old = old[(old.fold == "test") & old.seed.isin(range(10))]
    old = pd.DataFrame({"seed": old.seed.to_numpy(), "smiles": old.smiles.to_numpy(),
                        "y": old.y.to_numpy(), "p": sigmoid(old.logodds.to_numpy())})
    new = new_test[(new_test.model == ARM) & (new_test.seed < 10)]

    rows = []
    for seed in range(10):
        a = old[old.seed == seed].set_index("smiles").sort_index()
        b = new[new.seed == seed].set_index("smiles").sort_index()
        assert list(a.index) == list(b.index), f"seed {seed}: the two draws are not on one fold"
        assert (a.y.to_numpy() == b.y.to_numpy()).all(), f"seed {seed}: labels differ"
        ya, pa, pb = a.y.to_numpy(), a.p.to_numpy(), b.p.to_numpy()
        ma = avbc.metrics.classification(ya, pa)
        mb = avbc.metrics.classification(ya, pb)
        flips = int(((pa >= THRESHOLD) != (pb >= THRESHOLD)).sum())
        rows.append({
            "seed": seed, "n": len(ya),
            **{f"old_{k}": v for k, v in ma.items()},
            **{f"new_{k}": v for k, v in mb.items()},
            **{f"d_{k}": mb[k] - ma[k] for k in ma},
            "decision_flips": flips,
            "decision_flip_rate": flips / len(ya),
            "spearman_p": stats.spearmanr(pa, pb).statistic,
            "mean_abs_dp": float(np.abs(pa - pb).mean()),
            "max_abs_dp": float(np.abs(pa - pb).max()),
            "old_errors": int(wrong(ya, pa).sum()), "new_errors": int(wrong(ya, pb).sum())})
    per_seed = pd.DataFrame(rows)

    summary = []
    for metric in ("auroc", "auprc", "brier", "ece", "mcc"):
        d = per_seed[f"d_{metric}"].dropna()
        lo, hi = boot_ci(d, rng)
        summary.append({"metric": metric, "seeds": len(d),
                        "old_mean": per_seed[f"old_{metric}"].mean(),
                        "new_mean": per_seed[f"new_{metric}"].mean(),
                        "d_mean": d.mean(), "d_lo": lo, "d_hi": hi,
                        "d_abs_mean": d.abs().mean(), "d_abs_max": d.abs().max(),
                        "new_better_seeds": int((d > 0).sum()) if metric != "brier"
                        else int((d < 0).sum()),
                        "p_wilcoxon": stats.wilcoxon(d).pvalue if d.nunique() > 1 else np.nan})
    return per_seed, pd.DataFrame(summary)


# --------------------------------------------------------------------------- main

def run(tag=TAG, arm=ARM, seeds=SEEDS, prefix="det20", with_draw=True):
    rng = np.random.default_rng(0)
    _retarget(seeds, [arm] + BASELINES, arm)
    f = frames(tag, arm, seeds)

    arts = avbc.artifacts(f["valid"], f["test"])
    per_seed = pd.concat([avbc.per_seed_metrics(fr, name) for name, fr in f.items()],
                         ignore_index=True)
    stand = avbc.standing(per_seed, rng)
    rel = avbc.reliability(f)
    risk_seed, aurc, risk = avbc.risk_coverage(f, rng)
    tr_seed, tr, order = avbc.transfer(f["valid"], f["test"], aurc, rng)
    cas_seed, cas = avbc.cascades(f["valid"], f["test"], rng)
    ov_seed, ov = avbc.overlap(f["valid"], f["test"], rng)

    out = {"artifacts": arts, "standing": stand, "standing_per_seed": per_seed,
           "reliability": rel, "risk": risk, "risk_per_seed": risk_seed, "aurc": aurc,
           "transfer": tr, "transfer_per_seed": tr_seed, "order_transfer": order,
           "cascades": cas, "cascades_per_seed": cas_seed,
           "overlap": ov, "overlap_per_seed": ov_seed}
    if with_draw:
        d_seed, d_sum = draw_delta(f["test"], rng)
        out["draw_delta"] = d_sum
        out["draw_delta_per_seed"] = d_seed
    return out


def self_test():
    """Validate the reuse: pointed at the archived 10-seed arm, this must reproduce qvb_standing.

    The archived arm's committed analysis used two Qwen arms and `qwen_frozen_rule` as the
    reference; here there is one arm. So the comparable rows are the baselines' own metrics, which
    must match to floating-point exactness -- if they do not, `_retarget` has broken something in
    the reused statistics and no result from this script can be trusted.
    """
    rng = np.random.default_rng(0)
    _retarget(range(10), ["qwen_qlora"] + BASELINES, "qwen_qlora")
    old_q = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    f = {}
    for fold in ("valid", "test"):
        q = old_q[(old_q.fold == fold) & old_q.seed.isin(range(10))]
        qf = pd.DataFrame({"model": "qwen_qlora", "seed": q.seed.to_numpy(),
                           "smiles": q.smiles.to_numpy(), "y": q.y.to_numpy(),
                           "p": sigmoid(q.logodds.to_numpy())})
        f[fold] = pd.concat([qf, baseline_frame(fold, range(10))], ignore_index=True)

    got = avbc.standing(avbc.per_seed_metrics(f["test"], "test"), rng)
    want = pd.read_csv(RESULTS / "qvb_standing.csv")
    want = want[want.fold == "test"]
    bad = []
    for model in BASELINES + ["qwen_qlora"]:
        for metric in ("auroc", "auprc", "brier", "ece", "mcc"):
            a = got[got.model == model][f"{metric}_mean"].iloc[0]
            b = want[want.model == model][f"{metric}_mean"].iloc[0]
            if not np.isclose(a, b, atol=1e-12):
                bad.append(f"{model}.{metric}: {a!r} vs committed {b!r}")
    if bad:
        raise AssertionError("the reused statistics do not reproduce qvb_standing.csv:\n  "
                             + "\n  ".join(bad))
    print(f"self-test OK: {len(BASELINES) + 1} models x 5 metrics reproduce "
          f"results/qvb_standing.csv exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="validate the statistics reuse against the committed 10-seed outputs "
                         "and exit; needs no new-arm data")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return

    out = run()
    for name, frame in out.items():
        path = RESULTS / f"det20_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print(f"\n## selection rule: {epoch_rule.NAME}  arm: {ARM}  seeds: "
          f"{min(SEEDS)}-{max(SEEDS)}")
    print("\n## 1 artifact checks")
    print(out["artifacts"].to_string(index=False))
    print("\n## 2 metrics per model and fold")
    print(out["standing"][["fold", "model", "auroc_mean", "auroc_sd", "auprc_mean", "brier_mean",
                           "ece_mean", "mcc_mean"]].to_string(index=False, float_format=fmt))
    print("\n   paired against the new Qwen arm (positive = Qwen ahead):")
    print(out["standing"][out["standing"].model.isin(BASELINES)][
        ["fold", "model", "d_auroc", "d_auroc_lo", "d_auroc_hi", "qwen_better_seeds_auroc",
         "p_auroc", "p_auroc_holm", "d_brier", "qwen_better_seeds_brier", "p_brier_holm"]]
        .to_string(index=False, float_format=fmt))
    print("\n## 3 AURC by fold (lower is better)")
    print(out["aurc"].pivot_table(index="model", columns="fold", values="aurc")
          .to_string(float_format=fmt))
    print("\n## 4 validation-frozen cut applied to test")
    print(out["transfer"][["model", "target_coverage", "test_coverage_mean", "coverage_gap_abs_mean",
                           "test_error_mean", "test_error_overall_mean"]]
          .to_string(index=False, float_format=fmt))
    print("\n## 5 cascades, validated gates only")
    c = out["cascades"]
    print(c[c.design == "validated"][
        ["gate", "fallback", "target_coverage", "coverage_mean", "cascade_error_mean",
         "fallback_alone_error_mean", "gate_alone_error_mean", "d_vs_fallback_alone",
         "d_vs_gate_alone", "better_seeds_vs_fallback_alone", "p_vs_fallback_alone_holm"]]
        .to_string(index=False, float_format=fmt))
    print("\n## 6 complementarity at the validation-frozen 20% cut")
    print(out["overlap"][["gate", "fallback", "accepted_mean", "disagreements_on_accepted_mean",
                          "seeds_with_any_disagreement_on_accepted", "gate_corrects_fallback_mean",
                          "fallback_corrects_gate_mean", "phi_errors_mean"]]
          .to_string(index=False, float_format=fmt))
    print("\n## 7 the new deterministic draw vs the ARCHIVED non-deterministic draw, seeds 0-9")
    print(out["draw_delta"].to_string(index=False, float_format=fmt))
    print("\n   per seed:")
    print(out["draw_delta_per_seed"][
        ["seed", "n", "old_auroc", "new_auroc", "d_auroc", "old_brier", "new_brier", "d_brier",
         "decision_flips", "decision_flip_rate", "spearman_p", "mean_abs_dp"]]
        .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
