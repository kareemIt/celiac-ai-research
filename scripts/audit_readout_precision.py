"""Where Qwen's readout precision is lost, and what a full-precision re-score could change.

Runs entirely on committed predictions and checkpoint metadata. **No GPU was used, no model was
loaded and no model was retrained.** Nothing in results/ is overwritten: every output file is new
and named readout_precision_*.

This was commissioned as a full-precision re-scoring audit. The re-scoring itself is blocked -- see
section 3 below and `readout_precision_blocker.csv` -- so what this script does instead is settle
the question the re-score was meant to answer, from the artifacts that do exist:

  1 grid      readout_precision_grid.csv     where the precision went, measured on the stored scores
  2 bounds    readout_precision_bounds.csv   the best and worst AUROC any tie resolution could give
  3 blocker   readout_precision_blocker.csv  which seeds could be re-scored at all, and why

The bound in section 2 is the point. A full-precision readout can only reorder molecules that
currently tie; it cannot move any pair the model already ranks. So the AUROC under the most
favourable possible tie resolution is a hard upper bound on what re-scoring could deliver, and if
the model comparison survives that bound, the re-score cannot change the conclusion and does not
need to be run.

Usage: python scripts/audit_readout_precision.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import QWEN, boot_ci, load_predictions, sigmoid  # noqa: E402
from analyse_qwen_gap import FROZEN, frozen_rule_predictions  # noqa: E402

RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints" / "jev_qlora_tg2v2"
BASELINES = ["rf", "xgb"]
SEEDS = range(10)
MAX_EXP = 60         # beyond this a value is not a small dyadic rational, i.e. not on a coarse grid
RNG_SEED = 0


def dyadic_exponent(v, max_exp=MAX_EXP):
    """Smallest k with v * 2**k an integer, or None if there is none below max_exp.

    A bf16 value has an 8-bit mantissa, so for magnitudes in [2**e, 2**(e+1)) it is an integer
    multiple of 2**(e-8). Sums and differences of such values stay on that grid, and the readout
    divides by 2, which costs one more bit. So if the stored scores come from bf16 logits they are
    small dyadic rationals and this exponent is tiny; a score computed in float32 or float64 from
    unquantised inputs is dyadic only by accident and lands near 52.
    """
    v = float(v)
    if v == 0.0:
        return 0
    for k in range(max_exp + 1):
        x = v * (2.0 ** k)
        # Two guards against accepting a value that is not dyadic at all. Above 2**52 consecutive
        # floats are a whole number apart, so an integrality test there passes for anything; and the
        # scaling has to be exactly invertible, or the integer found is a rounding artefact.
        if abs(x) >= 2.0 ** 40:
            return None
        if x == np.floor(x) and x / (2.0 ** k) == v:
            return k
    return None


def tie_blocks(p, y):
    """Blocks of molecules sharing one score, and how many of them mix the two classes.

    A tie between two molecules of the same class costs nothing: AUROC never compares them. Only a
    tie that spans the class boundary is an unresolved pair, so these are the molecules a
    full-precision readout could actually help.
    """
    f = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y)})
    g = f.groupby("p").y
    size, pos = g.size(), g.sum()          # counted directly: deriving them from a mean rounds
    neg = size - pos
    mixed = (pos > 0) & (neg > 0)
    return {"distinct_scores": int(len(size)),
            "tie_blocks": int((size > 1).sum()),
            "mixed_class_tie_blocks": int(mixed.sum()),
            "molecules_in_mixed_ties": int(size[mixed].sum()),
            "unresolved_pairs": int((pos[mixed] * neg[mixed]).sum())}


def auroc_bounds(y, p):
    """(worst, reported, best) AUROC over every way of ordering the tied molecules.

    The extremes are reached by nudging one class past the other inside each tie block, which is
    what the eps terms do; no enumeration is needed because AUROC is linear in the pair indicators.
    """
    y, p = np.asarray(y), np.asarray(p, float)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan, np.nan
    eps = 1e-9
    return (float(roc_auc_score(y, p - eps * y)), float(roc_auc_score(y, p)),
            float(roc_auc_score(y, p + eps * y)))


def raw_scores(preds):
    """The score each model's own file stores, before any transform this analysis applies.

    The Qwen arms store unsquashed log-odds and `load_predictions` squashes them; a sigmoid followed
    by a logit does not return the original bits, so the dyadic structure has to be read off the
    stored column rather than reconstructed. The baselines store probabilities, which is already
    what their fitting code produced.
    """
    raw = {}
    q = pd.read_csv(RESULTS / "jev_qlora_preds_tg2v2.csv")
    raw[QWEN] = q[(q.fold == "test") & q.seed.isin(SEEDS)][["seed", "smiles", "logodds"]]
    e = pd.read_csv(RESULTS / "jev_qlora_epochs_tg2v2.csv")
    picked = frozen_rule_predictions().groupby("seed").epoch.first()
    raw[FROZEN] = pd.concat([e[(e.seed == s) & (e.fold == "test") & (e.epoch == picked.loc[s])]
                             [["seed", "smiles", "logodds"]] for s in SEEDS], ignore_index=True)
    for model in BASELINES:
        g = preds[preds.model == model][["seed", "smiles", "p"]]
        raw[model] = g.rename(columns={"p": "logodds"})
    return raw


def grid(preds, raw):
    """Section 1. The precision actually present in each model's stored scores."""
    rows = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        p = g.p.to_numpy()
        r = raw[model]
        z = g[["smiles"]].merge(r[r.seed == seed], on="smiles", how="left").logodds.to_numpy()
        assert np.isfinite(z).all(), f"{model} seed {seed} has a prediction with no stored score"
        exps = [dyadic_exponent(v) for v in z]
        known = [e for e in exps if e is not None]
        rows.append({"model": model, "seed": seed, "n": len(g),
                     # a value with no dyadic representation below MAX_EXP is not on any grid this
                     # analysis would call coarse, so it contributes to neither column below
                     "dyadic_values": len(known),
                     "max_dyadic_exponent": max(known) if known else np.nan,
                     "share_on_coarse_grid": float(np.mean([e is not None and e <= 12
                                                            for e in exps])),
                     "finest_spacing": float(2.0 ** -max(known)) if known else np.nan,
                     **tie_blocks(p, g.y.to_numpy())})
    return pd.DataFrame(rows)


def bounds(preds, rng):
    """Section 2. What the best conceivable tie resolution would do to the model comparison.

    Three scenarios, all paired per seed on identical folds:
      `reported`  -- the committed tie-averaged numbers
      `qwen_best` -- every Qwen tie resolved in Qwen's favour, baselines left as reported
      `extreme`   -- every Qwen tie in Qwen's favour AND every baseline tie against it
    `extreme` is not a plausible outcome of a re-score; it is the bound. Nothing a full-precision
    readout could produce lies outside it.
    """
    per_seed = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        lo, mid, hi = auroc_bounds(g.y, g.p)
        per_seed.append({"model": model, "seed": seed,
                         "auroc_worst": lo, "auroc": mid, "auroc_best": hi,
                         "auroc_ambiguity": hi - lo,
                         "auprc": average_precision_score(g.y, g.p)})
    per_seed = pd.DataFrame(per_seed)

    rows = []
    for arm in (QWEN, FROZEN):
        a = per_seed[per_seed.model == arm].set_index("seed")
        for baseline in BASELINES:
            b = per_seed[per_seed.model == baseline].set_index("seed")
            for scenario, qcol, bcol in [("reported", "auroc", "auroc"),
                                         ("qwen_best", "auroc_best", "auroc"),
                                         ("extreme", "auroc_best", "auroc_worst")]:
                d = (a[qcol] - b[bcol]).dropna()
                lo, hi = boot_ci(d, rng)
                rows.append({"arm": arm, "baseline": baseline, "scenario": scenario,
                             "arm_auroc": a[qcol].mean(), "baseline_auroc": b[bcol].mean(),
                             "d_auroc": d.mean(), "d_lo": lo, "d_hi": hi,
                             "arm_better_seeds": int((d > 0).sum()), "seeds": len(d)})
    return per_seed, pd.DataFrame(rows)


def blocker(preds):
    """Section 3. Which seeds could be re-scored, and what each one's adapter actually holds.

    scripts/run_jev_qlora.py restores and saves the epoch with the best *valid Brier* before calling
    save_pretrained, so each seed's single stored adapter is the valid_brier choice. The rule in
    force is valid_auroc (src/evaluation/epoch_rule.py), and no per-epoch adapters were kept, so a
    seed is re-scorable only where the two rules happen to agree.
    """
    summary = pd.read_csv(RESULTS / "jev_qlora_tg2_tg2v2.csv")
    picked = frozen_rule_predictions().groupby("seed").epoch.first()
    rows = []
    for seed in SEEDS:
        d = CKPT / f"seed{seed}"
        cfg = d / "adapter_config.json"
        meta = json.loads(cfg.read_text()) if cfg.exists() else {}
        saved = int(summary[summary.seed == seed].best_epoch.iloc[0])
        want = int(picked.loc[seed])
        rows.append({"seed": seed, "adapter_present": (d / "adapter_model.safetensors").exists(),
                     "base_model": meta.get("base_model_name_or_path"),
                     "lora_r": meta.get("r"), "lora_alpha": meta.get("lora_alpha"),
                     "saved_adapter_epoch_valid_brier": saved,
                     "required_epoch_valid_auroc": want,
                     "rescorable": saved == want})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)
    base = load_predictions()
    base = base[base.model.isin([QWEN] + BASELINES)][["model", "seed", "smiles", "y", "p"]]
    fz = frozen_rule_predictions()[["model", "seed", "smiles", "y", "p"]]
    preds = pd.concat([base, fz], ignore_index=True)

    g = grid(preds, raw_scores(preds))
    per_seed, bnd = bounds(preds, rng)
    blk = blocker(preds)
    out = {"grid": g, "bounds": bnd, "per_seed": per_seed, "blocker": blk}
    for name, frame in out.items():
        path = RESULTS / f"readout_precision_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"-> {path.relative_to(ROOT)}  ({len(frame)} rows)")

    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    print("\n## 1 precision present in the stored scores (log-odds scale for the Qwen arms)")
    print(g.groupby("model").agg(
        n=("n", "mean"), dyadic_values=("dyadic_values", "mean"),
        max_dyadic_exponent=("max_dyadic_exponent", "max"),
        finest_spacing=("finest_spacing", "min"),
        share_on_coarse_grid=("share_on_coarse_grid", "mean"),
        distinct=("distinct_scores", "mean"), tie_blocks=("tie_blocks", "mean"),
        mixed_ties=("mixed_class_tie_blocks", "mean"),
        mols_in_mixed_ties=("molecules_in_mixed_ties", "mean"),
        unresolved_pairs=("unresolved_pairs", "mean"),
    ).to_string(float_format=lambda v: f"{v:.4g}"))

    print("\n## 2 AUROC ambiguity, and the comparison under the most favourable tie resolution")
    print(per_seed.groupby("model")[["auroc_worst", "auroc", "auroc_best", "auroc_ambiguity"]]
          .mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print()
    print(bnd.to_string(index=False, float_format=fmt))

    print("\n## 3 can the adapters be re-scored?")
    print(blk.to_string(index=False))
    n = int(blk.rescorable.sum())
    print(f"\n   re-scorable seeds: {n} of {len(blk)}; "
          f"adapters present: {int(blk.adapter_present.sum())}; "
          f"base model {blk.base_model.dropna().unique().tolist()}")


if __name__ == "__main__":
    main()
