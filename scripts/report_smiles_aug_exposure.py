"""Exactly what each arm was trained on: optimizer steps, token exposure, epochs, wall time.

"Matched compute" is an assertion until someone counts, and the three arms differ precisely in how
much text the model sees, so this counts it. CPU only -- it loads the tokenizer, not the model, and
rebuilds the same prompt strings `build_inputs` would tokenize, so it can run while a GPU arm is
still training.

Token exposure is the figure that is *not* matched between arms B and C and cannot be: a re-spelled
SMILES is a different string and tokenizes to a different length. Arm B repeats the canonical
string, so its token count is the canonical length times the repeat count; arm C's is the sum over
distinct spellings. The gap between them is reported rather than hidden, because it is the one
unavoidable difference the design could not remove.

Usage: python scripts/report_smiles_aug_exposure.py [--seeds 3] [--k 4]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from scripts.run_jev_qlora import ACCUM, POTENT, QUESTION, WEAK
from src.data import chem, smiles_aug, tg2
from src.models.jev_readout import build_prompt
from src.models.qwen import MODEL_ID

OUT = "results/smiles_aug_exposure.csv"


def prompt_tokens(tok, smi, name):
    """Token count of one training prompt, both option orders, as build_inputs would build them."""
    state = f"Compound SMILES: {smi}" + (f"\nCompound name: {name}" if isinstance(name, str) else "")
    return sum(len(tok(build_prompt(tok, state, QUESTION, opts),
                       add_special_tokens=False)["input_ids"])
               for opts in ([POTENT, WEAK], [WEAK, POTENT])) / 2


def main(seeds, k, epochs):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)   # tokenizer only: no GPU needed
    d = tg2.load_raw()
    table = tg2.combined("classification", blank_qualifier="exact")
    names = d.groupby("smiles")["Compound_Name"].first().to_dict()
    smiles = table["smiles"].tolist()

    rows = []
    for seed in range(seeds):
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        variants = smiles_aug.augment_training_fold(smiles, tr, list(va) + list(te), k)
        canon_tok = {j: prompt_tokens(tok, smiles[j], names.get(smiles[j])) for j in tr}
        var_tok = {j: [prompt_tokens(tok, v, names.get(smiles[j])) for v in variants[j]] for j in tr}

        for arm, items, tokens in [
            ("A canonical", len(tr), sum(canon_tok.values())),
            ("B repeat", len(tr) + sum(len(variants[j]) for j in tr),
             sum(canon_tok[j] * (1 + len(variants[j])) for j in tr)),
            ("C variant", len(tr) + sum(len(variants[j]) for j in tr),
             sum(canon_tok[j] + sum(var_tok[j]) for j in tr)),
        ]:
            rows.append({"arm": arm, "seed": seed, "train_molecules": len(tr),
                         "items_per_epoch": items, "epochs": epochs,
                         "items_total": items * epochs,
                         # the loop steps the optimizer every ACCUM examples and once more at the
                         # end of each epoch if the epoch does not divide evenly
                         "optimizer_steps": math.ceil(items / ACCUM) * epochs,
                         "prompt_tokens_per_epoch": int(round(tokens)),
                         "prompt_tokens_total": int(round(tokens * epochs))})

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)

    agg = out.groupby("arm")[["items_per_epoch", "optimizer_steps", "prompt_tokens_total"]].mean()
    agg["items_vs_A"] = (agg.items_per_epoch / agg.loc["A canonical", "items_per_epoch"]).round(2)
    agg["tokens_vs_A"] = (agg.prompt_tokens_total / agg.loc["A canonical", "prompt_tokens_total"]).round(2)
    print("\n## Training exposure per arm (mean over seeds)\n")
    print(agg.round(1).to_string())

    b, c = agg.loc["B repeat"], agg.loc["C variant"]
    print(f"\nB vs C: items and optimizer steps identical "
          f"({int(b.items_per_epoch)} vs {int(c.items_per_epoch)}; "
          f"{int(b.optimizer_steps)} vs {int(c.optimizer_steps)} steps). "
          f"Token exposure differs by {100 * (c.prompt_tokens_total / b.prompt_tokens_total - 1):+.1f}%, "
          f"which is unavoidable: a re-spelling is a different string.")

    # the measured side: selected epochs and wall time, from the runs themselves
    for tag, label in [("smilesaug_A", "A canonical"), ("smilesaug_B", "B repeat"),
                       ("smilesaug_C", "C variant")]:
        p = f"results/jev_qlora_tg2_{tag}.csv"
        if os.path.exists(p):
            r = pd.read_csv(p)
            print(f"\n{label}: selected epochs {r.best_epoch.tolist()}, "
                  f"train {r.train_s.tolist()} s, peak VRAM {r.peak_gib.max():.2f} GiB")
            pol = f"results/jev_qlora_augpolicy_{tag}.json"
            if os.path.exists(pol):
                recs = [json.loads(x) for x in open(pol) if x.strip()]
                print(f"  recorded policy: {recs[0]['family']}, k={recs[0]['k_requested']}, "
                      f"{recs[0]['variants_total']} variants on seed {recs[0]['seed']}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    main(a.seeds, a.k, a.epochs)
