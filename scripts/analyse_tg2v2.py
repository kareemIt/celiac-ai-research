"""Model comparison *within* the corrected TG2 sweep, paired over folds.

Within tg2v2 every entrant is scored on the same folds of the same 720-molecule set, so the
comparison is paired and must be done that way: per-fold differences, a bootstrap interval over
folds, and a Wilcoxon signed-rank test, with Holm correction across the pairs of a protocol.
Reading two models' separate confidence intervals and checking whether they overlap throws the
pairing away and is both less powerful and able to mislead in either direction -- two overlapping
intervals can hide a difference that is consistent on every single fold.

v1-versus-v2 comparisons are not here. They cannot be paired: the molecule sets differ by 89
molecules and 8 labels, and v2's folds are a fresh partition of a larger set, so they are described
in `scripts/compare_label_policy_sweep.py` and never tested.

Entrants trained outside `run_sota.py` -- Qwen QLoRA, whose runner derives its own split -- are
merged in with `--extra` rather than appended to `results/sota_tg2v2.csv`, which must keep describing
exactly what the sweep ran. That is sound only because the folds are the same folds: `chem.
scaffold_split` over `tg2.combined("classification")` reproduces the sweep's `scaffold` arm on all 20
seeds, which `tests/test_tg2v2_errors.py` pins. An extra entrant scored on fewer seeds pairs against
the others on the seeds they share, and the `folds` column of each row says how many that was.

Output: results/tg2v2_ranking.csv and results/tg2v2_paired.csv, or, with --extra,
results/tg2v2_ranking_<metric>_with_extra.csv and tg2v2_paired_<metric>_with_extra.csv
Usage: python scripts/analyse_tg2v2.py [--metric auroc]
                                       [--extra results/jev_qlora_tg2_tg2v2.csv]
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "sota_tg2v2.csv"
BOOT, SEED = 4000, 0

# Entrants in the sweep file that are combinations of other entrants in it. The ensemble is the
# mean of logreg/rf/xgb, so ranking it against its own members answers nothing, and the paired
# tests below would compare it with three models it contains. Its standing is reported in the
# paper's Appendix B instead, from the same file, as a paired test against each member.
#
# Excluding it also keeps the published intervals still: one `rng` is drawn through the whole
# model loop, so an extra row shifts every later row's bootstrap sample and moves committed CI
# endpoints in their last digits with nothing to mark the change.
DERIVED = {"ensemble"}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = rng.choice(x, (BOOT, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="auroc", choices=["auroc", "auprc", "mcc", "brier"])
    ap.add_argument("--extra", action="append", default=[],
                    help="per-fold metrics for an entrant trained outside run_sota.py")
    ap.add_argument("--extra-split", default="scaffold",
                    help="protocol the --extra files were scored on, if they do not say")
    a = ap.parse_args()
    if not SWEEP.exists():
        raise SystemExit(f"{SWEEP} does not exist yet")
    d = pd.read_csv(SWEEP)
    d = d[~d.model.isin(DERIVED)]
    for path in a.extra:
        e = pd.read_csv(ROOT / path if not Path(path).is_absolute() else path)
        if "split" not in e:
            e = e.assign(split=a.extra_split)
        clash = set(e.model) & set(d.model)
        if clash:
            raise SystemExit(f"{path}: {sorted(clash)} already in the sweep; rename to compare")
        d = pd.concat([d, e[[c for c in e.columns if c in d.columns or c == a.metric]]],
                      ignore_index=True)
        print(f"merged {path}: {sorted(set(e.model))} on {sorted(set(e.split))}, "
              f"{e.seed.nunique()} seeds")
    rng = np.random.default_rng(SEED)
    m = a.metric

    rank_rows, pair_rows = [], []
    for split, g in d.groupby("split"):
        wide = g.pivot_table(index="seed", columns="model", values=m)
        for model in wide.columns:
            x = wide[model].dropna()
            lo, hi = boot_ci(x, rng)
            rank_rows.append({"split": split, "model": model, "metric": m, "folds": len(x),
                              "mean": x.mean(), "sd": x.std(), "lo": lo, "hi": hi})

        pairs, ps = [], []
        for x, y in itertools.combinations(sorted(wide.columns), 2):
            both = wide[[x, y]].dropna()
            if len(both) < 3:
                continue
            diff = (both[x] - both[y]).to_numpy()
            lo, hi = boot_ci(diff, rng)
            # Wilcoxon is undefined when every paired difference is zero.
            p = (stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0)
            pairs.append({"split": split, "metric": m, "model_a": x, "model_b": y,
                          "folds": len(both), "delta": diff.mean(), "delta_lo": lo,
                          "delta_hi": hi, "a_wins_folds": int((diff > 0).sum()),
                          "p_wilcoxon": p})
            ps.append(p)
        for row, adj in zip(pairs, holm(ps) if ps else []):
            row["p_holm"] = adj
            row["significant"] = bool(adj < 0.05)
        pair_rows += pairs

    rank = pd.DataFrame(rank_rows).sort_values(["split", "mean"], ascending=[True, False])
    pair = pd.DataFrame(pair_rows)
    # A merged run is not the sweep, so it writes beside the sweep's own files rather than over
    # them: results/tg2v2_ranking.csv must keep describing exactly the ten entrants run_sota.py ran.
    suffix = f"_{m}_with_extra" if a.extra else ""
    rank_csv = f"results/tg2v2_ranking{suffix}.csv"
    pair_csv = f"results/tg2v2_paired{suffix}.csv"
    rank.to_csv(ROOT / rank_csv, index=False)
    pair.to_csv(ROOT / pair_csv, index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    for split, g in rank.groupby("split"):
        print(f"\n--- {split}: {m} per entrant, interval bootstrapped over folds ---")
        print(g[["model", "folds", "mean", "sd", "lo", "hi"]].round(3).to_string(index=False))
        best = g.iloc[0].model
        print(f"  top entrant: {best}")
        if g.folds.nunique() > 1:
            # The means above are over each entrant's own folds, so an entrant run on fewer seeds
            # is ranked on a different, possibly easier subset. Only the paired rows compare like
            # with like, and they can disagree with this ordering.
            short = g[g.folds < g.folds.max()]
            print("  WARNING: not a like-for-like ranking -- "
                  + ", ".join(f"{r.model} has {r.folds} folds" for r in short.itertuples())
                  + f" against {g.folds.max()} for the rest; read the paired rows, not these means")
        if "significant" not in pair.columns or pair.empty:
            continue
        sig = pair[(pair.split == split) & pair.significant.fillna(False)]
        beaten = sig[((sig.model_a == best) & (sig.delta > 0))
                     | ((sig.model_b == best) & (sig.delta < 0))]
        losers = sorted((set(beaten.model_a) | set(beaten.model_b)) - {best})
        print(f"  entrants it beats with Holm-corrected significance: {len(losers)} of "
              f"{len(g) - 1}" + (f" ({', '.join(losers)})" if losers else ""))
    if len(pair):
        print(f"\npaired tests: {int(pair.significant.sum())} of {len(pair)} significant after Holm")
        top = pair.reindex(pair.p_holm.sort_values().index).head(8)
        print(top[["split", "model_a", "model_b", "folds", "delta", "delta_lo", "delta_hi",
                   "a_wins_folds", "p_holm"]].round(4).to_string(index=False))
    print(f"\nwrote {rank_csv} and {pair_csv}")


if __name__ == "__main__":
    main()
