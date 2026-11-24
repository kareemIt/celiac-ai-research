"""Integrity checks for the budget-neutral augmentation arms, run before any arm is compared.

The stage-1 design (docs/smiles_aug_followup_design_2026-11-24.md) buys its cheapness from one
claim: these arms have the **committed arm's exact training budget**, so the committed arm is
already their matched control and no control needs training. That claim is an assertion until
someone counts it, and it has a way of being wrong that would look like a result -- an arm that
quietly trained on more items than arm A would show both better accuracy and more exposure, and
the exposure would be invisible.

So this checks, from the written artifacts rather than from the code that wrote them:

  1. **One training item per molecule per epoch**, equal to arm A's molecule count on that seed,
     giving the same `ceil(items / ACCUM)` optimizer steps. This is the whole design.
  2. **The realized canonical share matches the declared policy.** Requested and realized differ
     because a molecule with no second spelling is shown canonical whatever the policy says, so
     the expected share is recomputed here from the variant counts rather than assumed to be the
     flag's value. An arm whose realized share drifted from its label would make the share curve
     -- the object of the experiment -- a curve through mislabelled points.
  3. **Identical folds and no leakage**, the checks the pilot already applies.
  4. **The instrumentation is actually there**: an adapter per epoch and a loss per training item,
     the two things the pilot could not report.

Variant counts are regenerated with the same deterministic generator the run used, which makes
this an independent recomputation rather than a reading of the run's own bookkeeping. CPU only, so
it can run while a GPU arm is still training.

Exit status is non-zero if any check fails, so this can gate the analysis.
Usage: python scripts/check_smiles_aug_budget.py [--arms smilesaug_D,smilesaug_E,smilesaug_G]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from src.data import chem, smiles_aug, tg2

# Arm A. The default is the stage-1 tag, which reproduces results/jev_qlora_tg2_tg2v2_det20.csv
# exactly; stage 2 passes --control tg2v2_det20, because its control is that committed run scored
# by inference and arm A was never trained on seeds 3-7.
DEFAULT_CONTROL = "smilesaug_A"
EPOCHS = 3
# run_jev_qlora's gradient-accumulation window, copied rather than imported: importing the runner
# pulls in torch and bitsandbytes, and this script is meant to run on CPU beside a training GPU.
# tests/test_smiles_aug_arms.py asserts the two still agree.
ACCUM = 8
# The realized share is one draw per molecule per epoch, so it scatters around the expected value.
# The band is that draw's own sd (smiles_aug.canonical_share_sd), not a flat number: at p = 0.5 and
# ~580 molecules the sd is 0.021, so a flat 0.05 would be a 2.4-sd band that an honest run trips
# about one epoch in nine, while at p = 0 the share is deterministic and any flat band is too
# loose. 4 sd passes sampling noise and still fails a mislabelled arm by a wide margin -- an arm
# that declared p = 0.5 but ran uniform would land 14 sd out.
SD_BAND = 4


def policy_records(tag):
    p = f"results/jev_qlora_augpolicy_{tag}.json"
    if not os.path.exists(p):
        return {}
    with open(p) as fh:
        return {r["seed"]: r for r in (json.loads(x) for x in fh if x.strip())}


def main(arms, k, seeds, control=DEFAULT_CONTROL):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    smiles = tg2.combined("classification", blank_qualifier="exact")["smiles"].tolist()
    control_preds = f"results/jev_qlora_preds_{control}.csv"
    if not os.path.exists(control_preds):
        print(f"control arm {control} has not been run", file=sys.stderr)
        return 1
    cp = pd.read_csv(control_preds)
    control_folds = {(s, f): frozenset(g.smiles) for (s, f), g in cp.groupby(["seed", "fold"])}

    # Arm A's budget, recomputed from the splits: one item per training molecule, per epoch.
    budget, counts = {}, {}
    for seed in range(seeds):
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        budget[seed] = len(tr)
        variants = smiles_aug.augment_training_fold(smiles, tr, list(va) + list(te), k)
        counts[seed] = [len(variants[j]) for j in tr]

    for tag in arms:
        recs = policy_records(tag)
        if not recs:
            check(f"{tag}: policy record present", False,
                  f"results/jev_qlora_augpolicy_{tag}.json missing or empty")
            continue
        tl_path = f"results/jev_qlora_trainloss_{tag}.csv"
        tl = pd.read_csv(tl_path) if os.path.exists(tl_path) else None
        check(f"{tag}: training losses were persisted", tl is not None, tl_path)

        for seed in sorted(recs):
            r = recs[seed]
            # --- 1. the budget claim -----------------------------------------------------------
            check(f"{tag} seed {seed}: mode is substitute", r.get("mode") == "substitute",
                  str(r.get("mode")))
            check(f"{tag} seed {seed}: one training item per molecule",
                  r["training_items"] == r["molecules"],
                  f"{r['training_items']} items / {r['molecules']} molecules")
            check(f"{tag} seed {seed}: items per epoch equal arm A's",
                  r["training_items"] == budget.get(seed),
                  f"{r['training_items']} vs arm A {budget.get(seed)}")
            check(f"{tag} seed {seed}: optimizer steps per epoch equal arm A's",
                  math.ceil(r["training_items"] / ACCUM) == math.ceil(budget.get(seed, 0) / ACCUM),
                  f"{math.ceil(r['training_items'] / ACCUM)} steps")
            check(f"{tag} seed {seed}: the arm has re-spellings to draw from",
                  r["variants_total"] > 0, f"{r['variants_total']} variants")

            # --- 2. the realized canonical share against the declared policy -------------------
            if tl is not None and seed in counts:
                want = smiles_aug.expected_canonical_share(counts[seed], r.get("canonical_p"))
                tol = SD_BAND * smiles_aug.canonical_share_sd(counts[seed], r.get("canonical_p"))
                got = tl[tl.seed == seed].groupby("epoch").canonical_share.first()
                worst = (got - want).abs().max() if len(got) else float("nan")
                check(f"{tag} seed {seed}: realized canonical share matches the policy",
                      len(got) and bool(worst <= tol),
                      f"declared p={r.get('canonical_p')}, expected {want:.3f} +/- {tol:.3f} "
                      f"({SD_BAND} sd), realized " + ", ".join(f"{v:.3f}" for v in got)
                      + f" (worst {worst:.3f})")
                check(f"{tag} seed {seed}: a loss per item per epoch",
                      len(tl[tl.seed == seed]) == EPOCHS * r["training_items"],
                      f"{len(tl[tl.seed == seed])} rows for {EPOCHS}x{r['training_items']}")

            # --- 4. per-epoch adapters ----------------------------------------------------------
            missing = [e for e in range(1, EPOCHS + 1)
                       if not os.path.exists(
                           f"checkpoints/jev_qlora_{tag}/seed{seed}_ep{e}/adapter_config.json")]
            check(f"{tag} seed {seed}: an adapter per epoch", not missing,
                  f"missing epochs {missing}" if missing else f"epochs 1-{EPOCHS} present")

            # --- 3. the generator families stay different ---------------------------------------
            check(f"{tag} seed {seed}: trained on rooted spellings, evaluated on random ones",
                  r["family"].startswith("rooted") and r["eval_family"].startswith("random"),
                  f"train {r['family'].split(' ')[0]}, eval {r['eval_family'].split(' ')[0]}")

        # --- 3. identical folds, and no training molecule scored --------------------------------
        pp = f"results/jev_qlora_preds_{tag}.csv"
        if os.path.exists(pp):
            d = pd.read_csv(pp)
            folds = {(s, f): frozenset(g.smiles) for (s, f), g in d.groupby(["seed", "fold"])}
            shared = sorted(set(folds) & set(control_folds))
            check(f"{tag}: evaluated on the same molecules as {control}",
                  bool(shared) and all(folds[kk] == control_folds[kk] for kk in shared),
                  f"{len(shared)} (seed, fold) groups compared")
            bad = []
            for seed in sorted(d.seed.unique()):
                tr, _, _ = chem.scaffold_split(smiles, seed=int(seed))
                overlap = {smiles[j] for j in tr} & set(d[d.seed == seed].smiles)
                if overlap:
                    bad.append(f"seed {seed}: {len(overlap)} molecules")
            check(f"{tag}: no training molecule appears in a scored fold", not bad,
                  "; ".join(bad) if bad else f"{len(d.seed.unique())} seeds clean")

    out = pd.DataFrame(checks)
    print(out.to_string(index=False))
    bad = out[~out.ok]
    if len(bad):
        print(f"\nFAIL: {len(bad)} integrity check(s) failed", file=sys.stderr)
        return 1
    print(f"\nOK: {len(out)} integrity checks pass")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="smilesaug_D,smilesaug_E,smilesaug_G")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--control", default=DEFAULT_CONTROL,
                    help="the arm whose folds and budget every arm is checked against")
    a = ap.parse_args()
    sys.exit(main(a.arms.split(","), a.k, a.seeds, a.control))
