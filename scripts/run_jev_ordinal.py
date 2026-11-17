"""Phase 3: train the Jev decision over ORDERED pIC50 levels instead of the binary 1 uM label.

docs/qwen_diagnostic_2026-11-16.md Phase 3. The diagnostic measured Qwen inverting near-threshold
molecule pairs at 0.388 -- below chance -- and argued the binary objective gives the model no reason
to represent how potent a molecule is. This trains the same model, prompt and readout over K = 5
ordered potency levels (Jev's "Score" rubric) and keeps everything else fixed.

Arms, which differ ONLY in the training target:

  B ordinal    the true level, with an order-aware soft target (src/data/ordinal.soft_targets)
  C shuffled   levels permuted WITHIN the training fold: same histogram, same option count, same
               compute, no molecule-to-potency information. The negative control that catches a
               gain coming from option-set size or capacity rather than from potency ordering.
  D coarse     the binary label expressed on the ordinal scale (levels 0 and K-1 only). The second
               negative control: isolates "more options" from "ordered options".

**Arm A is not retrained.** It is the committed run in results/jev_qlora_preds_tg2v2.csv, and it is
the primary comparison. Re-running it would burn a quarter of the budget to reproduce a file we
already have bit-exactly (commit 4b4de52 made training deterministic).

Budget parity, by construction rather than by assertion: every arm does one forward and one backward
per training molecule per epoch, over the same molecules, for the same number of epochs, with the
same LoRA rank, learning rate, accumulation and epoch-selection rule as arm A. Option count does not
change the cost -- the loss reads K logits at one position. Per-arm wall-clock is recorded in the
output so parity is evidenced, not claimed.

Epoch selection is arm A's rule unchanged (best valid *binary* Brier) so the arms stay comparable.
Section 8b of the diagnostic shows that rule is probably suboptimal; this run therefore also writes
every epoch's predictions, so a different rule can be re-derived later with no GPU, exactly as
arm A's epoch file allows.

Usage: python scripts/run_jev_ordinal.py --arms B,C,D --seeds 0,1,2,3
Outputs: results/jev_ordinal_{arm}.csv, results/jev_ordinal_preds_{arm}.csv,
         results/jev_ordinal_epochs_{arm}.csv
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch

from scripts.run_jev_qlora import ACCUM, OPTIMS, load_trainable, reset_adapter
from src.data import chem, ordinal, tg2
from src.evaluation import metrics
from src.models.jev_readout import build_prompt
from src.models.qwen import chat_prompt

# Band names carry the ordering in words and name the 1 uM threshold, which is where the binary
# readout comes from. Deliberately free of per-seed numbers: the bin edges are fit per training
# fold, so printing them would put fold-specific information into the prompt.
BANDS = [
    "Inactive (IC50 > 1 uM), very weak",
    "Inactive (IC50 > 1 uM), weak",
    "Potent (IC50 <= 1 uM), moderate",
    "Potent (IC50 <= 1 uM), strong",
    "Potent (IC50 <= 1 uM), very strong",
]
QUESTION = ("How potent an inhibitor of human tissue transglutaminase 2 (TG2) is this compound? "
            "The options are ordered from least to most potent.")
TAU = 1.0           # soft-target width; ordinal.soft_targets documents what tau -> 0 recovers
EPOCHS = 3          # arm A's budget


def build_prompts(tok, smiles, names, k):
    """Two tokenized prompts per molecule: bands listed ascending, and descending.

    Arm A averages its readout over its two option orders; the reversed listing is the K-option
    analogue, so evaluation costs the same two forward passes per molecule. Under the reversed
    listing, option index j denotes level k - 1 - j.
    """
    bands = BANDS[:k]
    out = []
    for s in smiles:
        state = f"Compound SMILES: {s}" + (
            f"\nCompound name: {names[s]}" if isinstance(names.get(s), str) else "")
        ids = []
        for opts in (bands, bands[::-1]):
            p = build_prompt(tok, state, QUESTION, opts)
            ids.append(tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda())
        out.append(tuple(ids))
    return out


def digit_ids_for(tok, k):
    ids = tok.convert_tokens_to_ids([str(i) for i in range(1, k + 1)])
    assert all(i is not None and i >= 0 for i in ids), "an option digit is not its own token"
    assert len(set(ids)) == k
    return ids


def option_logits(model, ids, digit_ids):
    """Logits of the k option digits at the position right after the 'Best answer: [' prefill."""
    return model(input_ids=ids, logits_to_keep=1).logits[0, -1, digit_ids].float()


@torch.no_grad()
def level_probs(model, prompts, digit_ids, k):
    """[n, k] distribution over levels, averaged in log-space over the two option orders."""
    model.eval()
    out = []
    for asc, desc in prompts:
        la = option_logits(model, asc, digit_ids).log_softmax(-1)
        ld = option_logits(model, desc, digit_ids).log_softmax(-1).flip(0)  # undo the reversal
        out.append(((la + ld) / 2).softmax(-1).cpu().numpy())
    model.train()
    return np.vstack(out)


def training_levels(arm, level, y, train_idx, seed, k):
    """The training target per arm. Valid and test targets are never touched, so every arm is
    evaluated against identical labels."""
    t = level.copy()
    if arm == "B":
        return t
    if arm == "C":
        rng = np.random.default_rng(1000 + seed)   # distinct from the training shuffle's stream
        t[train_idx] = rng.permutation(t[train_idx])
        return t
    if arm == "D":
        t[train_idx] = np.where(y[train_idx] == 1, k - 1, 0)
        return t
    raise ValueError(f"unknown arm {arm!r}; B, C and D are the trainable arms (A is not retrained)")


def train_epoch(model, opt, params, tr, rng, prompts, targets, digit_ids):
    """One pass in a fresh random order, one forward and one backward per molecule -- arm A's budget.

    The option order is chosen at random per example, as arm A does, so the train/eval asymmetry
    section 8c describes is held IDENTICAL across arms rather than silently fixed here. Fixing it
    would confound the objective change with a readout change.
    """
    order = rng.permutation(tr)
    losses = []
    for i, j in enumerate(order):
        ascending = rng.random() < 0.5
        tgt = torch.tensor(targets[j], device="cuda", dtype=torch.float32)
        if not ascending:
            tgt = tgt.flip(0)                      # option index j means level k-1-j
        lp = option_logits(model, prompts[j][0 if ascending else 1], digit_ids).log_softmax(-1)
        loss = -(tgt * lp).sum() / ACCUM           # cross-entropy against the ordered soft target
        loss.backward()
        losses.append(loss.item() * ACCUM)
        if (i + 1) % ACCUM == 0 or i == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    return np.array(losses)


def write_csv(frame, stem, tag, keys=("arm", "seed")):
    """Merge into an existing file rather than replacing it.

    Every output is keyed by (arm, seed), so extending a run to new seeds must not discard the
    seeds already on disk -- the earlier behaviour silently did. Rows for a (arm, seed) being
    rewritten are dropped first, so a genuine rerun still replaces its own rows. `tag` gives a
    separate namespace to runs that must never mix with the matched experiment (e.g. --tag ep5).
    """
    path = ROOT / "results" / f"jev_ordinal_{stem}{tag}.csv"
    key = list(keys)
    if path.exists():
        old = pd.read_csv(path)
        fresh = set(map(tuple, frame[key].drop_duplicates().to_numpy()))
        old = old[[tuple(r) not in fresh for r in old[key].to_numpy()]]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.sort_values(key, kind="stable").to_csv(path, index=False)


def main(arms, seeds, epochs=EPOCHS, k=ordinal.K, optim="paged8bit", tag=""):
    d = tg2.load_raw()
    table = tg2.combined("classification", blank_qualifier="exact")
    names = d.groupby("smiles")["Compound_Name"].first().to_dict()
    smiles, y = table["smiles"].tolist(), table["y"].to_numpy()

    model, tok = load_trainable()
    digit_ids = digit_ids_for(tok, k)
    prompts = build_prompts(tok, smiles, names, k)

    for arm in arms:
        rows, preds, curve = [], [], []
        for seed in seeds:
            tr, va, te = chem.scaffold_split(smiles, seed=seed)
            lv, edges, _ = ordinal.levels(smiles, [smiles[i] for i in tr], k=k)
            level = lv.to_numpy()
            assert ((level >= ordinal.LOW_LEVELS).astype(int) == y).all(), \
                "levels do not refine the binary label; see tests/test_ordinal.py"
            targets = ordinal.soft_targets(training_levels(arm, level, y, tr, seed, k), k=k, tau=TAU)

            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            reset_adapter(model)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = OPTIMS[optim](params)
            torch.cuda.reset_peak_memory_stats()
            t0, best = time.perf_counter(), (np.inf, epochs - 1, None)

            def snapshot(epoch):
                z = {}
                for fold, idx in [("valid", va), ("test", te)]:
                    p = level_probs(model, [prompts[i] for i in idx], digit_ids, k)
                    z[fold] = p
                    curve.append(pd.DataFrame({
                        "arm": arm, "seed": seed, "epoch": epoch, "fold": fold,
                        "smiles": [smiles[i] for i in idx], "y": y[idx], "level": level[idx],
                        "p_potent": ordinal.binary_score(p),
                        "exp_level": ordinal.expected_level(p),
                        **{f"p_l{j}": p[:, j] for j in range(k)}}))
                return z["valid"]

            model.train()
            snapshot(0)
            for epoch in range(epochs):
                train_epoch(model, opt, params, tr, rng, prompts, targets, digit_ids)
                pv = snapshot(epoch + 1)
                # arm A's rule, unchanged: best valid *binary* Brier
                vb = float(np.mean((y[va] - ordinal.binary_score(pv)) ** 2))
                if vb < best[0]:
                    best = (vb, epoch, {n: p.detach().clone()
                                        for n, p in model.named_parameters() if p.requires_grad})
                print(f"  {arm} seed {seed} epoch {epoch + 1}: valid Brier {vb:.3f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
            if best[2] is not None:
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in best[2]:
                            p.copy_(best[2][n])

            pt = level_probs(model, [prompts[i] for i in te], digit_ids, k)
            pvf = level_probs(model, [prompts[i] for i in va], digit_ids, k)
            for fold, idx, p in [("valid", va, pvf), ("test", te, pt)]:
                preds.append(pd.DataFrame({
                    "arm": arm, "seed": seed, "fold": fold, "smiles": [smiles[i] for i in idx],
                    "y": y[idx], "level": level[idx], "p_potent": ordinal.binary_score(p),
                    "exp_level": ordinal.expected_level(p),
                    **{f"p_l{j}": p[:, j] for j in range(k)}}))
            rows.append({"arm": arm, "seed": seed, "best_epoch": best[1] + 1,
                         "train_s": round(time.perf_counter() - t0),
                         "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                         "edges": " ".join(f"{e:.4f}" for e in edges),
                         **metrics.classification(y[te], ordinal.binary_score(pt))})
            print(f"  {arm} seed {seed}: test AUROC {rows[-1]['auroc']:.3f}, "
                  f"best epoch {best[1] + 1}, {rows[-1]['train_s']}s", flush=True)
            write_csv(pd.DataFrame(rows), arm, tag)
            write_csv(pd.concat(preds), f"preds_{arm}", tag)
            write_csv(pd.concat(curve), f"epochs_{arm}", tag)
            del opt, best
        out = pd.DataFrame(rows)
        print(f"arm {arm}: AUROC {out.auroc.mean():.3f} +- {out.auroc.std():.3f}, "
              f"{out.train_s.mean():.0f}s/seed, peak {out.peak_gib.max():.2f} GiB\n", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B,C,D")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--loose", action="store_true")
    ap.add_argument("--tag", default="", help="suffix the output files, e.g. --tag ep5")
    a = ap.parse_args()
    if a.deterministic:
        from src.models import determinism
        print("determinism:", determinism.enable(seed=0, strict=not a.loose), flush=True)
    main(a.arms.split(","), [int(s) for s in a.seeds.split(",")], a.epochs,
         tag=f"_{a.tag}" if a.tag else "")
