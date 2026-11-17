"""Quantify the train/eval option-order asymmetry of the Qwen QLoRA fine-tune, without retraining.

docs/qwen_diagnostic_2026-11-16.md section 8c: training shows each molecule ONE randomly chosen
option order per epoch, but evaluation averages the log-odds over BOTH orders. The stored
predictions keep only the average, so the per-order behaviour of the fine-tuned model has never
been looked at. The ten adapters in checkpoints/jev_qlora_tg2v2/ are enough to recover it: this is
a **rescore of saved weights, not a retrain**, and no adapter is modified.

For each seed and each molecule of that seed's valid and test fold it writes the two per-order
log-odds separately:

    lo_first   = logit("1") - logit("2")   with the potent option listed FIRST
    lo_second  = logit("2") - logit("1")   with the potent option listed SECOND

Both are "log-odds of potent", so under a model free of position bias they would agree. Their mean
is exactly what scripts/run_jev_qlora.py stored, which is the correctness check below.

**Self-check.** The reloaded adapter must reproduce results/jev_qlora_preds_tg2v2.csv to within
bf16 noise, or the rescore describes some other model and is worthless. The script asserts this per
seed and refuses to write a file if it fails.

Output: results/qwen_order_rescore.csv
Usage: python scripts/rescore_option_order.py [--seeds 10] [--folds test,valid]
Cost: inference only, about 1.4k forward passes; a few minutes on one GPU.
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

CKPT = "checkpoints/jev_qlora_tg2v2/seed{seed}"
STORED = "results/jev_qlora_preds_tg2v2.csv"
OUT = "results/qwen_order_rescore.csv"
# bf16 logit differences are quantised; the stored values land on steps of about 1/64, so the
# reload is required to match to a hair above that rather than exactly.
TOL = 0.05


@torch.no_grad()
def per_order_logodds(model, prompts, digit_ids):
    """(lo_first, lo_second) per molecule: both are log-odds of 'potent' under one option order."""
    model.eval()
    first, second = [], []
    for pf, ps in prompts:
        a, b = option_logits(model, pf, digit_ids), option_logits(model, ps, digit_ids)
        first.append((a[0] - a[1]).item())
        second.append((b[1] - b[0]).item())
    return np.array(first), np.array(second)


def main(seeds, folds):
    d = tg2.load_raw()
    table = tg2.combined("classification", blank_qualifier="exact")
    names = d.groupby("smiles")["Compound_Name"].first().to_dict()
    smiles, y = table["smiles"].tolist(), table["y"].to_numpy()

    base, tok = load_qwen_4bit()
    ctx = build_inputs(tok, smiles, names, y, kl=0.0)
    P, digit_ids = ctx["P"], ctx["digit_ids"]
    stored = pd.read_csv(STORED)

    rows = []
    for seed in range(seeds):
        model = PeftModel.from_pretrained(base, CKPT.format(seed=seed))
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        for fold, idx in [("valid", va), ("test", te)]:
            if fold not in folds:
                continue
            lo1, lo2 = per_order_logodds(model, [P[k] for k in idx], digit_ids)
            avg = (lo1 + lo2) / 2
            ref = stored[(stored.seed == seed) & (stored.fold == fold)].set_index("smiles").logodds
            mine = pd.Series(avg, index=[smiles[k] for k in idx])
            gap = (mine - ref.reindex(mine.index)).abs()
            assert gap.max() < TOL, (
                f"seed {seed} {fold}: reloaded adapter does not reproduce the stored predictions "
                f"(max |diff| {gap.max():.4f} > {TOL}); the rescore would describe a different model")
            rows.append(pd.DataFrame({"seed": seed, "fold": fold,
                                      "smiles": [smiles[k] for k in idx], "y": y[idx],
                                      "lo_first": lo1, "lo_second": lo2, "lo_mean": avg,
                                      "stored": ref.reindex(mine.index).to_numpy()}))
            print(f"  seed {seed} {fold}: {len(idx)} molecules, reload matches "
                  f"(max |diff| {gap.max():.4f})", flush=True)
        base = model.unload()   # strips the LoRA layers back out so the next seed starts clean
        del model

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(f"\n-> {OUT} ({len(out)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--folds", default="test,valid")
    a = ap.parse_args()
    main(a.seeds, set(a.folds.split(",")))
