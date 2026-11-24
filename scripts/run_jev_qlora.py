"""Approach D: LLM-as-Jev fine-tuning of Qwen3.5-9B (4-bit QLoRA) for TG2 potency (IC50 <= 1 uM),
on the same 10 scaffold splits as run_baselines.py, compared seed-by-seed with fingerprint RF.

Same prompt/readout as run_jev_probe.py (SMILES + name variant). Training objective = the LLM-as-Jev
tree loss, which for two single-digit options reduces to cross-entropy over the logits of "1" vs "2"
right after the "Best answer: [" prefill. Option order is shuffled per example. Epoch chosen by valid Brier.

--kl adds the paper's KL anchors (src/models/jev_anchors.py) against the frozen base model, which is
this same model with the LoRA adapter switched off. --kl 0 is the paper's ablation and takes the
original cheap code path. Valid and test log-odds are written out after every epoch, including
epoch 0 (adapter at B=0, i.e. the untouched base model), so the forgetting curve can be read off
afterwards without retraining.

--deterministic pins the knobs listed in src/models/determinism.py. It does not make the run
reproducible by itself; scripts/check_determinism.py measures what is left.

Usage: python scripts/run_jev_qlora.py [--seeds 10] [--epochs 3] [--data combined] [--kl 1.0]
                                       [--deterministic] [--tag SUFFIX]
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer

from scripts.run_baselines import summarize
from scripts.run_jev_probe import POTENT, QUESTION, WEAK, sigmoid
from src.data import chem, tg2
from src.evaluation import epoch_rule, metrics
from src.models.jev_anchors import anchor_loss
from src.models.jev_readout import PREFILL, build_prompt
from src.models.qwen import chat_prompt, load_qwen_4bit

ACCUM, LR = 8, 1e-4  # LoRA lr from LLM-as-Jev

# paged8bit was the original choice and is the one scripts/check_determinism.py found to be the
# source of run-to-run variation; adamw keeps fp32 state and costs about 0.7 GiB more.
OPTIMS = {
    "paged8bit": lambda p: bnb.optim.PagedAdamW8bit(p, lr=LR),
    "adamw8bit": lambda p: bnb.optim.AdamW8bit(p, lr=LR),
    "adamw": lambda p: torch.optim.AdamW(p, lr=LR),
}


def option_logits(model, ids, digit_ids):
    """Logits of option numbers "1","2" at the token after the prefill. Only the last position is computed."""
    return model(input_ids=ids, logits_to_keep=1).logits[0, -1, digit_ids].float()


@torch.no_grad()
def log_odds(model, prompts, digit_ids):
    """log P(potent) - log P(not), averaged over both option orders (as in the zero-shot probe).
    Returned unsquashed so post-hoc calibration can rescale it later."""
    model.eval()
    lo = []
    for pf, ps in prompts:  # potent listed first / second
        a, b = option_logits(model, pf, digit_ids), option_logits(model, ps, digit_ids)
        lo.append(((a[0] - a[1]) + (b[1] - b[0])).item() / 2)
    model.train()
    return np.array(lo)


def gold_of(y_j, potent_first):
    return 0 if (y_j == 1) == potent_first else 1  # index of the correct option number


def build_inputs(tok, smiles, names, y, kl):
    """Tokenized prompts, and for kl > 0 the prompt + gold answer "k]" that the anchors need, plus
    the window indices the anchor positions sit at.

    With a sequence of P prompt tokens and A answer tokens, keeping the last A + n_prefill + 1
    positions puts the reply start at 0, the decision node at n_prefill, and the position after the
    closing bracket last -- the three positions LLM-as-Jev anchors.
    """
    digit_ids = tok.convert_tokens_to_ids(["1", "2"])

    def ids(s, potent_first):
        state = f"Compound SMILES: {s}" + (f"\nCompound name: {names[s]}" if isinstance(names.get(s), str) else "")
        opts = [POTENT, WEAK] if potent_first else [WEAK, POTENT]
        return tok(build_prompt(tok, state, QUESTION, opts), add_special_tokens=False,
                   return_tensors="pt")["input_ids"].cuda()

    P = [(ids(s, True), ids(s, False)) for s in smiles]
    ans = {k: tok(f"{k}]", add_special_tokens=False)["input_ids"] for k in (1, 2)}
    A = len(ans[1])
    assert len(ans[2]) == A and [ans[k][0] for k in (1, 2)] == digit_ids, "option digit is not its own token"
    tpl = chat_prompt(tok, "probe")
    n_prefill = (len(tok(tpl + PREFILL, add_special_tokens=False)["input_ids"])
                 - len(tok(tpl, add_special_tokens=False)["input_ids"]))

    E = None
    if kl > 0:
        def ext(prompt_ids, gold):
            return torch.cat([prompt_ids, torch.tensor([ans[gold + 1]], device="cuda")], dim=1)
        E = [(ext(P[j][0], gold_of(y[j], True)), ext(P[j][1], gold_of(y[j], False))) for j in range(len(smiles))]

    return {"P": P, "E": E, "digit_ids": digit_ids, "keep": A + n_prefill + 1,
            "decision": n_prefill, "context": [0, A + n_prefill]}


def train_epoch(model, opt, params, tr, rng, ctx, y, kl, items=None):
    """One pass over the training indices in a fresh random order. Returns the per-example losses,
    which is what scripts/check_determinism.py compares between repeats.

    `items`, when given, replaces "one example per training molecule, its canonical prompt" with an
    explicit list of (molecule index, prompt pair) -- which is how the SMILES-augmentation arms
    show a molecule several times, under the same spelling (the matched-compute control) or under
    several (the intervention). With items=None every line below runs exactly as it did before the
    option existed, including the order in which `rng` is consumed, so the committed arms
    reproduce bit-for-bit; tests/test_smiles_aug_arms.py pins that.
    """
    if items is None:
        order = rng.permutation(tr)
        pairs = [(int(j), ctx["P"][j]) for j in order]
    else:
        assert kl == 0, "the augmentation arms are defined for kl=0 only"
        pairs = [items[i] for i in rng.permutation(len(items))]
    losses = []
    for i, (j, prompt_pair) in enumerate(pairs):
        pf = rng.random() < 0.5
        gold = gold_of(y[j], pf)
        target = torch.tensor([gold], device="cuda")
        if kl > 0:
            e = ctx["E"][j][0 if pf else 1]
            lg = model(input_ids=e, logits_to_keep=ctx["keep"]).logits[0]
            with torch.no_grad(), model.disable_adapter():
                ref = model(input_ids=e, logits_to_keep=ctx["keep"]).logits[0]
            loss = F.cross_entropy(lg[ctx["decision"], ctx["digit_ids"]].float()[None], target)
            loss = (loss + kl * anchor_loss(lg, ref, ctx["decision"], ctx["context"], ctx["digit_ids"])) / ACCUM
        else:
            loss = F.cross_entropy(option_logits(model, prompt_pair[0 if pf else 1], ctx["digit_ids"])[None],
                                   target) / ACCUM
        loss.backward()
        losses.append(loss.item() * ACCUM)
        if (i + 1) % ACCUM == 0 or i == len(pairs) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    return np.array(losses)


def build_arm_items(tok, smiles, names, y, tr, held_out, k, mode, P):
    """The training items for one SMILES-augmentation arm, plus the policy record.

    mode "variant": each training molecule contributes its canonical prompt and one prompt per
    distinct re-spelling. mode "repeat": the same molecule contributes its canonical prompt that
    same number of times. So the two arms are matched **per molecule**, not merely in total --
    a molecule too small to yield k spellings is repeated exactly as often as it is re-spelled,
    and neither arm's exposure is tilted toward large molecules.

    mode "substitute" is the budget-neutral family, and returns a **pool** rather than an item
    list: {molecule index -> (canonical prompt pair, [variant prompt pairs])}. Those arms show
    each molecule once per epoch under a spelling redrawn every epoch, so the item list cannot be
    built once per seed; `pick_items` builds it per epoch from this pool. The caller branches on
    the mode, which is why one function returns two shapes.

    Variants are generated here, after the split, from the training indices only, and
    `augment_training_fold` raises if any spelling collides with a held-out molecule.
    """
    from src.data import smiles_aug
    variants = smiles_aug.augment_training_fold(smiles, tr, held_out, k)
    flat = [(j, v) for j in tr for v in variants[j]]
    vctx = None
    if mode in ("variant", "substitute") and flat:
        vnames = dict(names)
        for j, v in flat:
            vnames[v] = names.get(smiles[j])
        vctx = build_inputs(tok, [v for _, v in flat], vnames,
                            np.array([y[j] for j, _ in flat]), kl=0.0)

    if mode == "substitute":
        pool, pos = {}, 0
        for j in tr:
            n = len(variants[j])
            pool[int(j)] = (P[j], [vctx["P"][pos + i] for i in range(n)])
            pos += n                               # indexes `flat`, which is built in this order
        assert pos == len(flat), "variant prompts and pool disagree"
        record = smiles_aug.policy_record(k, list(tr), variants)
        # one item per molecule per epoch: the unaugmented arm's budget, exactly
        record.update({"mode": mode, "training_items": len(tr)})
        return pool, record, variants

    items, pos = [], 0
    for j in tr:
        items.append((int(j), P[j]))               # the canonical spelling, in both arms
        for _ in variants[j]:
            items.append((int(j), vctx["P"][pos] if mode == "variant" else P[j]))
            pos += 1                               # indexes `flat`, which is built in this order
    assert mode != "variant" or pos == len(flat), "variant prompts and training items disagree"
    # The property the control exists to provide: both arms see each molecule the same number of
    # times, so "repeat" and "variant" differ only in which spelling each of those times uses.
    assert len(items) == len(tr) + sum(len(v) for v in variants.values())
    record = smiles_aug.policy_record(k, list(tr), variants)
    record.update({"mode": mode, "training_items": len(items)})
    return items, record, variants


def pick_items(pool, tr, rng, canonical_p=None):
    """This epoch's items for a budget-neutral arm: each molecule once, spelling drawn afresh.

    Returns the item list and the **realized** canonical share, which is what the integrity check
    compares against the declared policy -- requested and realized differ because a molecule with
    no second spelling is always shown canonical.

    The choice logic itself is in src.data.smiles_aug.pick_spellings, which needs no GPU and is
    tested there; this only maps the chosen indices onto prompt pairs.
    """
    from src.data import smiles_aug
    picks = smiles_aug.pick_spellings([len(pool[int(j)][1]) for j in tr], rng, canonical_p)
    items = [(int(j), pool[int(j)][0] if p == 0 else pool[int(j)][1][p - 1])
             for j, p in zip(tr, picks)]
    return items, sum(p == 0 for p in picks) / len(picks)


def load_trainable():
    """Base model in 4-bit with a fresh LoRA adapter attached, set up for training."""
    model, tok = load_qwen_4bit()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    return model, tok


def reset_adapter(model):
    """Fresh adapter: B = 0, so training starts from the base model's own predictions."""
    for m in model.modules():
        if isinstance(m, LoraLayer):
            m.reset_lora_parameters("default", True)


def main(seeds, epochs, data="pubchem", kl=0.0, tag=None, optim="paged8bit", compare=True,
         policy="drop", select="brier", provenance=None, resume=False,
         aug_mode=None, aug_k=4, aug_canonical_p=None, epoch_adapters=True, seed_start=0):
    tg2.require_tag(policy, tag)   # before the default below: "combined_kl0" is a v1 path
    tag = tag or f"{data}_kl{kl:g}"
    out_csv = f"results/jev_qlora_tg2_{tag}.csv"
    if provenance is not None:   # durable, independent of whether stdout was captured to a log
        import json
        prov_path = f"results/jev_qlora_provenance_{tag}.json"
        # A list, appended to: a resumed run must not erase the invocation that produced the seeds
        # it keeps, so the sidecar ends up holding every invocation that contributed to the tag.
        prior = json.load(open(prov_path)) if os.path.exists(prov_path) else []
        with open(prov_path, "w") as fh:
            json.dump(([prior] if isinstance(prior, dict) else prior) + [provenance],
                      fh, indent=2, sort_keys=True, default=str)
    preds_csv = f"results/jev_qlora_preds_{tag}.csv"
    epochs_csv = f"results/jev_qlora_epochs_{tag}.csv"
    # The pilot could say nothing about the train/validation gap because these losses were thrown
    # away (docs/smiles_aug_pilot_2026-11-24.md section 10.5). `canonical_share` is constant within
    # a (seed, epoch) and repeated on every row: denormalized on purpose, so the realized share of
    # canonical spellings needs no second file to live in.
    trainloss_csv = f"results/jev_qlora_trainloss_{tag}.csv"

    d = tg2.load_raw()
    table = (tg2.combined("classification", blank_qualifier=policy) if data == "combined"
             else tg2.classification(d, blank_qualifier=policy))
    names = d.groupby("smiles")["Compound_Name"].first().to_dict()  # ChEMBL rows have no name
    smiles, y = table["smiles"].tolist(), table["y"].to_numpy()

    model, tok = load_trainable()
    ctx = build_inputs(tok, smiles, names, y, kl)
    P, digit_ids = ctx["P"], ctx["digit_ids"]

    ckpt_dir = f"checkpoints/jev_qlora_{tag}"
    os.makedirs(ckpt_dir, exist_ok=True)
    rows, preds, curve, tloss = [], [], [], []
    done = set()
    if resume:
        # A multi-hour run on a machine that reboots for updates loses everything without this; the
        # seed-independence check of docs/qwen_20_seed_comparison_2026-11-17.md section 4 is what
        # makes it sound, since a resumed seed trains identically to one run in the original process.
        have = [pd.read_csv(p) if os.path.exists(p) else None
                for p in (out_csv, preds_csv, epochs_csv)]
        if all(h is not None for h in have):
            # A seed counts as done only where every artifact exists, so a seed interrupted midway
            # through writing is re-run rather than half-trusted.
            done = {int(s) for s in set.intersection(*(set(h["seed"].unique()) for h in have))
                    if os.path.isdir(f"{ckpt_dir}/seed{s}")}
            rows.extend(have[0][have[0].seed.isin(done)].to_dict("records"))
            preds.append(have[1][have[1].seed.isin(done)])
            curve.append(have[2][have[2].seed.isin(done)])
        # Deliberately not part of the `done` intersection above: a tag written before training
        # losses were persisted has no such file, and requiring one would silently re-train every
        # seed of an arm that is in fact complete.
        if os.path.exists(trainloss_csv):
            prior_tl = pd.read_csv(trainloss_csv)
            tloss.append(prior_tl[prior_tl.seed.isin(done)])
        print(f"resuming: {len(done)} seeds already complete, skipping {sorted(done)}", flush=True)
    # `seed_start` exists so a confirmation stage can name its seeds exactly. Stage 2 of
    # docs/smiles_aug_followup_design_2026-11-24.md prespecifies seeds 3-7; without this the only
    # ways to reach them are to retrain seeds 0-2 (~1.4 GPU-h wasted) or to resume into the
    # development tag, which would rewrite the stage-1 artifacts its report guard recomputes from.
    for seed in range(seed_start, seeds):
        if seed in done:
            continue
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        items = pool = None
        if aug_mode:
            built, arm_record, _ = build_arm_items(tok, smiles, names, y, tr,
                                                   list(va) + list(te), aug_k, aug_mode, P)
            if aug_mode == "substitute":
                pool = built           # the item list is rebuilt per epoch from this
                arm_record["canonical_p"] = aug_canonical_p
            else:
                items = built
            print(f"  seed {seed}: arm {aug_mode!r}, {arm_record['training_items']} training items "
                  f"from {len(tr)} molecules ({arm_record['variants_total']} variants, "
                  f"{arm_record['molecules_with_fewer_than_k']} below k={aug_k})", flush=True)
            with open(f"results/jev_qlora_augpolicy_{tag}.json", "a") as fh:
                import json
                fh.write(json.dumps({"seed": seed, **arm_record}, sort_keys=True) + "\n")
        reset_adapter(model)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = OPTIMS[optim](params)
        torch.cuda.reset_peak_memory_stats()
        t0, best = time.perf_counter(), (np.inf, epochs - 1, None)

        def snapshot(epoch):
            """Valid/test log-odds after `epoch` epochs. epoch 0 is the base model (adapter at B=0)."""
            z = {f: log_odds(model, [P[k] for k in idx], digit_ids) for f, idx in [("valid", va), ("test", te)]}
            for fold, idx in [("valid", va), ("test", te)]:
                curve.append(pd.DataFrame({"seed": seed, "epoch": epoch, "fold": fold,
                                           "smiles": [smiles[k] for k in idx], "y": y[idx],
                                           "logodds": z[fold]}))
            return z["valid"]

        model.train()
        snapshot(0)
        # Selecting by the frozen rule needs every epoch's score at once, so each candidate's
        # adapter is parked on the CPU until the rule has seen them all. Snapshots are LoRA
        # parameters only (~170 MiB), so three of them cost host RAM rather than VRAM.
        cand = []
        for epoch in range(epochs):
            share = np.nan
            if pool is not None:
                items, share = pick_items(pool, tr, rng, aug_canonical_p)
            losses = train_epoch(model, opt, params, tr, rng, ctx, y, kl, items)
            tloss.append(pd.DataFrame({"seed": seed, "epoch": epoch + 1,
                                       "step": np.arange(len(losses)), "loss": losses,
                                       "canonical_share": share}))
            if epoch_adapters:
                # Invariance could not be compared at matched epochs in the pilot because only the
                # selected epoch's adapter was ever written. ~170 MB per epoch per seed.
                model.save_pretrained(f"{ckpt_dir}/seed{seed}_ep{epoch + 1}")
            z_va = snapshot(epoch + 1)
            if select == epoch_rule.NAME:
                p_va = sigmoid(z_va)
                cand.append((epoch + 1, y[va], p_va,
                             {n: p.detach().to("cpu", copy=True)
                              for n, p in model.named_parameters() if p.requires_grad}))
                print(f"  seed {seed} epoch {epoch + 1}: valid {epoch_rule.NAME} "
                      f"{epoch_rule.score(y[va], p_va):.3f} ({time.perf_counter() - t0:.0f}s)",
                      flush=True)
            elif len(va) >= 5:
                vb = np.mean((y[va] - sigmoid(z_va)) ** 2)
                if vb < best[0]:
                    best = (vb, epoch, {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad})
                print(f"  seed {seed} epoch {epoch + 1}: valid Brier {vb:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        if cand:
            pick = epoch_rule.select([c[0] for c in cand], [c[1] for c in cand], [c[2] for c in cand])
            best = (np.nan, pick - 1, next(c[3] for c in cand if c[0] == pick))
            print(f"  seed {seed}: {epoch_rule.NAME} rule selects epoch {pick}", flush=True)
        if best[2] is not None:  # restore selected epoch's adapter
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in best[2]:
                        p.copy_(best[2][n].to(p.device))
        cand.clear()
        z_va, z_te = (log_odds(model, [P[k] for k in idx], digit_ids) for idx in (va, te))
        p_te = sigmoid(z_te)
        model.save_pretrained(f"{ckpt_dir}/seed{seed}")  # LoRA weights only, ~170 MB per seed
        for fold, idx, z in [("valid", va, z_va), ("test", te, z_te)]:
            preds.append(pd.DataFrame({"seed": seed, "fold": fold, "smiles": [smiles[k] for k in idx],
                                       "y": y[idx], "logodds": z}))
        pd.concat(preds).to_csv(preds_csv, index=False)
        pd.concat(curve).to_csv(epochs_csv, index=False)
        pd.concat(tloss).to_csv(trainloss_csv, index=False)
        rows.append({"model": f"jev_qlora_kl{kl:g}", "seed": seed, "best_epoch": best[1] + 1,
                     # provenance travels with the data: docs/qwen_20_seed_feasibility_2026-11-17.md
                     # section 4.6 cost a GPU probe because a committed run recorded none of this.
                     "select_rule": select, "epochs_budget": epochs, "kl": kl, "policy": policy,
                     "optim": optim, "deterministic": bool((provenance or {}).get("deterministic")),
                     "train_s": round(time.perf_counter() - t0), "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                     **metrics.classification(y[te], p_te)})
        print(f"  seed {seed}: test AUROC {rows[-1]['auroc']:.3f}, best epoch {best[1] + 1}", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)  # incremental: partial results survive a crash
        del opt, best

    out = pd.DataFrame(rows)
    print(f"best epochs {out.best_epoch.value_counts().to_dict()}, train {out.train_s.mean():.0f}s/seed, "
          f"peak VRAM {out.peak_gib.max():.2f} GiB")
    # An epoch budget that is routinely exhausted means the rule was truncated rather than
    # satisfied, which is a limitation to report and not a reason to retune after seeing results.
    final = int((out.best_epoch == epochs).sum())
    print(f"epoch-budget check: the final epoch ({epochs}) was selected on {final}/{len(out)} seeds"
          + ("  <-- report as an epoch-budget limitation" if final > len(out) / 2 else ""))
    # The baseline and zero-shot files below hold the 631-molecule policy. Comparing a run on a
    # different molecule set against them would print a table whose rows are scored on different
    # molecules, so a corrected-policy run skips it rather than relying on the operator to pass
    # --no-compare; the comparison is made separately against results for the matching set.
    if policy != "drop":
        print(f"skipping the baseline comparison: it reads 631-molecule files and this run is "
              f"policy {policy!r}\n-> {out_csv}")
        return
    if not compare:
        print(f"skipping the baseline comparison: --no-compare\n-> {out_csv}")
        return
    base = pd.read_csv(f"results/baselines_tg2{'' if data == 'pubchem' else '_' + data}.csv")
    base = base[(base.task == "classification") & (base.model.isin(["prior", "rf"])) & (base.seed < seeds)]
    zs = pd.read_csv("results/jev_probe_tg2.csv")
    zs = zs[(zs.model == "jev_smiles+name") & (zs.seed < seeds)].assign(model="jev_zeroshot")
    cols = ["model", "seed", "auroc", "auprc", "mcc", "ece", "brier"]
    print(f"\n## TG2 potency: LLM-as-Jev QLoRA (lambda={kl:g}) vs baselines ({seeds} seeds)\n"
          f"{summarize(pd.concat([base, zs, out])[cols], ['model']).to_string()}")
    for ref_name, ref in [("RF", base[base.model == "rf"]), ("zero-shot", zs)]:
        m = out.merge(ref, on="seed", suffixes=("", "_ref"))
        parts = []
        for metric, hb in [("auroc", True), ("mcc", True), ("ece", False), ("brier", False)]:
            dd = (m[metric] - m[f"{metric}_ref"]).dropna()
            parts.append(f"Δ{metric} {dd.mean():+.3f} ± {dd.std():.3f} ({((dd > 0) if hb else (dd < 0)).sum()}/{len(dd)} better)")
        print(f"  QLoRA vs {ref_name}: " + ", ".join(parts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--data", default="pubchem", choices=["pubchem", "combined"])
    ap.add_argument("--kl", type=float, default=0.0, help="KL-anchor strength; the paper's default is 1.0")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--loose", action="store_true",
                    help="with --deterministic, let nondeterministic kernels run instead of raising")
    ap.add_argument("--tag", default=None, help="output suffix; defaults to {data}_kl{kl}")
    ap.add_argument("--optim", default="paged8bit", choices=sorted(OPTIMS))
    ap.add_argument("--policy", default="drop", choices=["drop", "exact"],
                    help="blank-qualifier label policy; 'exact' is the corrected "
                         "720-molecule set and requires --tag")
    ap.add_argument("--select", default="brier", choices=["brier", epoch_rule.NAME],
                    help=f"checkpoint selection; 'brier' is the historical behaviour and the "
                         f"default so committed runs stay reproducible, '{epoch_rule.NAME}' is the "
                         f"rule frozen in src/evaluation/epoch_rule.py on {epoch_rule.FROZEN_ON}")
    ap.add_argument("--aug-mode", default=None, choices=["repeat", "variant", "substitute"],
                    help="SMILES-augmentation arm: 'variant' trains on re-spellings of each "
                         "training molecule, 'repeat' is its matched-compute control and trains "
                         "on the canonical spelling the same number of times, and 'substitute' "
                         "shows each molecule once per epoch under a spelling redrawn each epoch, "
                         "which is the unaugmented arm's exact item and optimizer-step budget. "
                         "Default: neither, which is the committed behaviour")
    ap.add_argument("--aug-k", type=int, default=4,
                    help="re-spellings requested per training molecule (every arm)")
    ap.add_argument("--aug-canonical-p", type=float, default=None,
                    help="with --aug-mode substitute, P(the canonical spelling is the one shown). "
                         "Omitted means uniform over the canonical spelling and every variant; "
                         "0 means never canonical. Molecules with no second spelling are shown "
                         "canonical regardless, so the realized share is recorded per epoch in "
                         "results/jev_qlora_trainloss_{tag}.csv")
    ap.add_argument("--no-epoch-adapters", action="store_true",
                    help="do not write an adapter after every epoch. The default writes them "
                         "(~170 MB per epoch per seed) so that invariance can be compared at "
                         "matched epochs, which the k=4 pilot could not do")
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed to run; --seed-start 3 --seeds 8 runs seeds 3-7, which is how "
                         "a confirmation stage names its folds without touching the development "
                         "tag's artifacts")
    ap.add_argument("--resume", action="store_true",
                    help="skip seeds whose metrics, predictions, per-epoch rows and adapter are all "
                         "already present under --tag, and keep them in the rewritten outputs; for "
                         "continuing a long run after an interruption, not for changing a run")
    ap.add_argument("--no-compare", action="store_true",
                    help="skip the closing table against results/baselines_tg2*.csv and "
                         "results/jev_probe_tg2.csv, which describe the 631-molecule label policy")
    a = ap.parse_args()
    prov = {"argv": " ".join(sys.argv[1:]), "args": vars(a).copy(), "deterministic": a.deterministic}
    if a.deterministic:
        from src.models import determinism
        prov["determinism"] = determinism.enable(seed=0, strict=not a.loose)
        print("determinism:", prov["determinism"], flush=True)
    # The environment, recorded in the run's own output rather than in a sibling document: the two
    # committed QLoRA arms could not be audited without a GPU probe because neither recorded it.
    import platform

    import transformers
    prov["env"] = {"python": platform.python_version(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "transformers": transformers.__version__,
                   "bitsandbytes": bnb.__version__, "numpy": np.__version__,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    print("provenance:", prov, flush=True)
    main(a.seeds, a.epochs, a.data, a.kl, a.tag, a.optim, compare=not a.no_compare,
         policy=a.policy, select=a.select, provenance=prov, resume=a.resume,
         seed_start=a.seed_start,
         aug_mode=a.aug_mode, aug_k=a.aug_k, aug_canonical_p=a.aug_canonical_p,
         epoch_adapters=not a.no_epoch_adapters)
