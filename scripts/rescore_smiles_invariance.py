"""Does the fine-tuned model's decision survive rewriting the SMILES string?

A canonical SMILES is one of many valid strings for the same molecule. If the model's log-odds move
when the string is rewritten, it has learned string-specific regularities rather than molecular
ones, and randomized-SMILES augmentation is the standard remedy. If they do not move, the
representation question is closed and augmentation has nothing to fix.

This is a **rescore of saved weights: no retraining, and no adapter is modified.** It runs on the
v1 (631-molecule, `blank_qualifier="drop"`) adapters in checkpoints/jev_qlora_det_kl0/, because
those are the only Qwen checkpoints that still exist -- the corrected-label run's adapters were not
kept (docs/qwen_next_directions_2026-11-23.md section 3). Invariance is a property of the model
rather than of the label policy, so a v1 adapter answers "does this phenomenon exist at all".

**Self-check.** The canonical scoring must reproduce results/jev_qlora_preds_{tag}.csv, or the
rescore describes some other model and is worthless. Asserted per seed; nothing is written if it
fails. This mirrors scripts/rescore_option_order.py, which is where the convention comes from.

**One confound, measured rather than assumed.** The prompt carries `Compound name` when the dataset
has one. That text is identical across variants, so a named molecule can be recognised without
reading the string at all, and including those molecules would make the model look more invariant
than it is. Every statistic below is reported twice: over all molecules, and over the unnamed ones
only, which are the pure-SMILES cases.

Output: results/qwen_smiles_invariance.csv (one row per seed x molecule x variant)
Usage: python scripts/rescore_smiles_invariance.py [--seeds 3] [--variants 4] [--tag det_kl0]
Cost: inference only; about 2k forward passes for the default, a few minutes on one GPU.
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
from peft import PeftModel

from scripts.run_jev_qlora import build_inputs, option_logits
from src.data import chem, tg2
from src.models.qwen import load_qwen_4bit

OUT = "results/qwen_smiles_invariance.csv"
TOL = 0.05   # bf16 logit differences are quantised; same tolerance as the option-order rescore
DEFAULT_POLICY = "drop"   # the v1 label policy the det_kl0 adapters were trained under


def variants_of(smi, k, family="rooted", seed=0):
    """k distinct re-spellings of the same molecule, from one of the two generator families.

    Delegates to src.data.smiles_aug so that the spellings used to *evaluate* an arm come from the
    same tested code as the ones used to train it -- and so that "rooted" (training) and "random"
    (evaluation) stay genuinely different generators rather than drifting into each other.
    """
    from src.data import smiles_aug
    return (smiles_aug.rooted_variants(smi, k) if family == "rooted"
            else smiles_aug.random_variants(smi, k, seed))


@torch.no_grad()
def logodds(model, prompts, digit_ids):
    """Order-averaged log-odds of 'potent', which is exactly what the training run stored."""
    model.eval()
    out = []
    for pf, ps in prompts:
        a, b = option_logits(model, pf, digit_ids), option_logits(model, ps, digit_ids)
        out.append((((a[0] - a[1]) + (b[1] - b[0])) / 2).item())
    return np.array(out)


def main(tag, seeds, variants, fold, ckpt_root, no_adapter=False, out=OUT,
         policy=DEFAULT_POLICY, family="rooted", eval_seed=0, seed_start=0, epoch=None):
    d = tg2.load_raw()
    table = tg2.combined("classification", blank_qualifier=policy)
    names = d.groupby("smiles")["Compound_Name"].first().to_dict()
    smiles, y = table["smiles"].tolist(), table["y"].to_numpy()
    # With --epoch, the reference is that epoch's own recorded log-odds, not the selected
    # checkpoint's: an intermediate adapter is a different model and would fail a self-check against
    # jev_qlora_preds_*.csv. Keeping the check pointed at the right reference preserves it rather
    # than weakening it to accommodate the new mode.
    if epoch is None:
        stored = pd.read_csv(f"results/jev_qlora_preds_{tag}.csv")
    else:
        ep = pd.read_csv(f"results/jev_qlora_epochs_{tag}.csv")
        stored = ep[ep.epoch == epoch].drop(columns=["epoch"])
        if stored.empty:
            raise SystemExit(f"no epoch {epoch} rows in results/jev_qlora_epochs_{tag}.csv")
    label = tag if epoch is None else f"{tag}_ep{epoch}"

    base, tok = load_qwen_4bit()
    rows = []
    # See run_jev_qlora's --seed-start: a confirmation stage scores exactly its own seeds, so its
    # output file never mixes confirmation folds with the development folds that chose the arm.
    for seed in range(seed_start, seeds):
        ckpt = os.path.join(ckpt_root, f"jev_qlora_{tag}",
                            f"seed{seed}" if epoch is None else f"seed{seed}_ep{epoch}")
        if no_adapter:
            # The base-model control: is the instability something fine-tuning introduced, or
            # something it inherited? Same folds, same prompts, no LoRA. The self-check is skipped
            # because there is no stored prediction file for the untuned model on these folds.
            model = base
        elif not os.path.exists(os.path.join(ckpt, "adapter_config.json")):
            raise SystemExit(
                f"no adapter at {ckpt}. The checkpoints live in the WSL copy of this repository, "
                f"not in the Windows checkout (see START_HERE.md); pass --ckpt-root to point at "
                f"it, e.g. --ckpt-root ~/projects/celiac-ai-research/checkpoints")
        else:
            model = PeftModel.from_pretrained(base, ckpt)
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        idx = {"valid": va, "test": te}[fold]
        fold_smiles = [smiles[k] for k in idx]

        # --- self-check: the canonical scoring must reproduce the committed predictions ---------
        ctx = build_inputs(tok, fold_smiles, names, y[idx], kl=0.0)
        canon_lo = logodds(model, ctx["P"], ctx["digit_ids"])
        ref = stored[(stored.seed == seed) & (stored.fold == fold)].set_index("smiles").logodds
        gap = np.abs(canon_lo - ref.reindex(fold_smiles).to_numpy())
        assert no_adapter or np.nanmax(gap) < TOL, (
            f"seed {seed} {fold}: reloaded adapter does not reproduce the stored predictions "
            f"(max |diff| {np.nanmax(gap):.4f} > {TOL}); the rescore would describe a different model")
        print(f"  seed {seed}: {'BASE MODEL, no self-check' if no_adapter else 'reload matches'}"
              f" on {len(idx)} molecules (max |diff| vs stored {np.nanmax(gap):.4f})", flush=True)

        for j, s in enumerate(fold_smiles):
            rows.append({"seed": seed, "arm": label, "family": family,
                         "smiles": s, "variant": 0, "variant_smiles": s,
                         "y": int(y[idx][j]), "logodds": float(canon_lo[j]),
                         "named": isinstance(names.get(s), str)})

        # --- the variants -----------------------------------------------------------------------
        var_lists = [variants_of(s, variants, family, eval_seed) for s in fold_smiles]
        flat = [(j, v) for j, vs in enumerate(var_lists) for v in vs]
        if not flat:
            continue
        # The variant string must carry its ORIGINAL molecule's name, or the prompt would change
        # in two places at once. names is keyed by the string, so it needs the variant key added.
        vnames = dict(names)
        for j, v in flat:
            vnames[v] = names.get(fold_smiles[j])
        vctx = build_inputs(tok, [v for _, v in flat], vnames,
                            np.array([y[idx][j] for j, _ in flat]), kl=0.0)
        vlo = logodds(model, vctx["P"], vctx["digit_ids"])
        seen = {}
        for (j, v), lo in zip(flat, vlo):
            seen[j] = seen.get(j, 0) + 1
            s = fold_smiles[j]
            rows.append({"seed": seed, "arm": label, "family": family,
                         "smiles": s, "variant": seen[j], "variant_smiles": v,
                         "y": int(y[idx][j]), "logodds": float(lo),
                         "named": isinstance(names.get(s), str)})
        print(f"  seed {seed}: scored {len(flat)} variants of {len(fold_smiles)} molecules",
              flush=True)

        if not no_adapter:
            base = model.unload()
            del model

    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    print(f"\n-> {out} ({len(frame)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="det_kl0")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--fold", default="test", choices=["test", "valid"])
    ap.add_argument("--ckpt-root", default="checkpoints",
                    help="where the adapters live; the Windows checkout has none, so this is "
                         "normally the WSL copy's checkpoints/ directory")
    ap.add_argument("--no-adapter", action="store_true",
                    help="base-model control: score with no LoRA, to separate instability that "
                         "fine-tuning introduced from instability it inherited")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--policy", default=DEFAULT_POLICY, choices=["drop", "exact"],
                    help="label policy the adapters were trained under")
    ap.add_argument("--family", default="rooted", choices=["rooted", "random"],
                    help="which generator the EVALUATION spellings come from; use "
                         "'random' against arms trained on the 'rooted' family")
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed to score; --seed-start 3 --seeds 8 scores seeds 3-7")
    ap.add_argument("--epoch", type=int, default=None,
                    help="score the seed{N}_ep{E} intermediate adapter instead of the selected "
                         "one, for matched-epoch invariance; rows are labelled {tag}_ep{E}")
    a = ap.parse_args()
    main(a.tag, a.seeds, a.variants, a.fold, os.path.expanduser(a.ckpt_root),
         a.no_adapter, a.out, a.policy, a.family, a.eval_seed, a.seed_start, a.epoch)
