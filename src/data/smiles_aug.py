"""SMILES augmentation for the representation-invariance experiment, with its integrity checks.

The experiment (docs/qwen_smiles_aug_2026-11-23.md) asks whether showing the fine-tune several
valid spellings of each training molecule reduces the 16.4% decision-flip rate measured in
docs/qwen_smiles_invariance_2026-11-23.md. That only means anything if a "variant" is provably the
same molecule and if no spelling of a held-out molecule can reach the training set, so the checks
live here beside the generator rather than in the runner that calls it.

Two deliberately different families:

  * `rooted_variants` -- TRAINING. Re-roots the SMILES traversal at chosen atoms. Fully
    deterministic: no RNG at any point, so a run reproduces exactly.
  * `random_variants` -- EVALUATION. RDKit's own random traversal, seeded. A different algorithm
    from the training family on purpose: an invariance gain measured on the spellings the model was
    trained on would be worth nothing, so the test-time rewritings must come from a generator the
    training never used.

Equivalence is checked on the canonical *isomeric* SMILES, which carries stereochemistry, formal
charge and isotope labels, and additionally on the molecular formula and the net charge. A variant
that changed any of those would fail `same_molecule`.
"""
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


def canonical(smi):
    """Canonical isomeric SMILES, or None if it does not parse."""
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m)


def _identity(m):
    """What must be preserved: connectivity+stereo+isotopes (canonical SMILES), formula, charge."""
    return (Chem.MolToSmiles(m),
            rdMolDescriptors.CalcMolFormula(m),
            Chem.GetFormalCharge(m))


def same_molecule(a, b):
    """True when two strings denote the same molecule, stereochemistry and charges included."""
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return False
    return _identity(ma) == _identity(mb)


def rooted_variants(smi, k):
    """Up to k distinct re-spellings of `smi`, by rooting the traversal at different atoms.

    Deterministic, and deduplicated against each other and against the input, so a molecule never
    contributes the same string twice -- which would quietly make the augmented arm's exposure
    uneven across molecules.
    """
    m = Chem.MolFromSmiles(smi)
    if m is None or k <= 0:
        return []
    n = m.GetNumAtoms()
    if n < 2:
        return []
    roots = sorted({int(round(i * (n - 1) / k)) for i in range(k + 1)})
    out = []
    for r in roots:
        if len(out) >= k:
            break
        v = Chem.MolToSmiles(m, rootedAtAtom=r, canonical=False)
        if v != smi and v not in out and same_molecule(smi, v):
            out.append(v)
    return out


def random_variants(smi, k, seed):
    """Up to k distinct re-spellings from RDKit's random traversal -- the EVALUATION family.

    Seeded, so it reproduces; a different algorithm from `rooted_variants`, so the evaluation
    rewritings are not the ones the augmented arm was trained on.
    """
    m = Chem.MolFromSmiles(smi)
    if m is None or k <= 0:
        return []
    out = []
    # Ask for more than k: duplicates and echoes of the input are discarded, and a small molecule
    # may not have k distinct spellings at all.
    for v in Chem.MolToRandomSmilesVect(m, k * 4, randomSeed=int(seed)):
        if len(out) >= k:
            break
        if v != smi and v not in out and same_molecule(smi, v):
            out.append(v)
    return out


def augment_training_fold(smiles, train_idx, held_out_idx, k):
    """{train index -> [variant strings]} for the training fold only, with the leakage check.

    `smiles` is the full molecule list; `train_idx` and `held_out_idx` index into it. Variants are
    generated *after* the split by construction -- this function cannot be called without one --
    and the result is verified disjoint from every held-out molecule before it is returned.

    Raises rather than warns. A silent leak here would inflate every number the experiment
    produces, and the experiment exists to measure a difference of a few points.
    """
    train_idx, held_out_idx = list(train_idx), list(held_out_idx)
    overlap = set(train_idx) & set(held_out_idx)
    if overlap:
        raise ValueError(f"train and held-out folds share {len(overlap)} indices")

    held_canon = {canonical(smiles[j]) for j in held_out_idx}
    out = {}
    for j in train_idx:
        vs = rooted_variants(smiles[j], k)
        for v in vs:
            cv = canonical(v)
            if cv in held_canon:
                raise ValueError(
                    f"augmenting training molecule {j} produced a spelling of a held-out "
                    f"molecule ({v}); this would be direct leakage")
        out[j] = vs
    return out


def pick_spellings(variant_counts, rng, canonical_p=None):
    """Which spelling each molecule is shown this epoch: 0 = canonical, 1..n = that variant.

    This is the budget-neutral family of arms (docs/smiles_aug_followup_design_2026-11-24.md):
    one training item per molecule per epoch, so items and optimizer steps match the unaugmented
    arm exactly, with only the *choice* of spelling varying. `canonical_p` is P(canonical);
    None means uniform over the canonical spelling and every variant, and 0.0 means never
    canonical.

    A molecule with no variants is shown canonical whatever the policy says -- small molecules
    have no second spelling, and silently dropping them would change the item count, which is the
    one thing these arms must hold fixed. Callers report the realized share rather than assuming
    the requested one.
    """
    out = []
    for n in variant_counts:
        if n <= 0:
            out.append(0)
        elif canonical_p is None:
            out.append(int(rng.integers(n + 1)))
        else:
            out.append(0 if rng.random() < canonical_p else 1 + int(rng.integers(n)))
    return out


def expected_canonical_share(variant_counts, canonical_p=None):
    """The share of items `pick_spellings` shows canonically, given the policy and the counts.

    Requested and realized differ, which is why this exists: a molecule with no second spelling is
    shown canonical whatever the policy says. Uniform means one of (n + 1) spellings, so the share
    is the mean of 1/(n + 1) -- **not** 1/(1 + mean n), which is a different and smaller number.
    """
    counts = [float(n) for n in variant_counts]
    if not counts:
        return 1.0
    if canonical_p is None:
        return sum(1.0 / (n + 1.0) for n in counts) / len(counts)
    none = sum(n == 0 for n in counts) / len(counts)
    return canonical_p + (1.0 - canonical_p) * none


def policy_record(k, train_idx, variants):
    """The augmentation policy and what it produced, for the provenance sidecar."""
    counts = [len(variants[j]) for j in train_idx]
    return {"family": "rooted_variants (deterministic, rootedAtAtom)",
            "eval_family": "random_variants (Chem.MolToRandomSmilesVect, seeded)",
            "k_requested": k,
            "molecules": len(train_idx),
            "variants_total": int(sum(counts)),
            "variants_per_molecule_min": int(min(counts)) if counts else 0,
            "variants_per_molecule_max": int(max(counts)) if counts else 0,
            "molecules_with_fewer_than_k": int(sum(c < k for c in counts)),
            "equivalence_checked_on": "canonical isomeric SMILES + molecular formula + net charge"}


def canonical_share_sd(variant_counts, canonical_p=None):
    """SD of the canonical share `pick_spellings` realizes -- the noise an integrity check allows.

    One independent draw per molecule, so the share is a mean of independent Bernoullis with
    *different* success probabilities: `canonical_p` where the molecule has variants, 1 where it
    has none (shown canonical with certainty, contributing no variance), and 1/(n + 1) under the
    uniform policy. A flat tolerance cannot stand in for this -- at p = 0.5 and ~580 molecules the
    sd is 0.021, so a flat 0.05 is only a 2.4-sd band and an honest run trips it about one epoch in
    nine, while at p = 0 the realized share is deterministic and any tolerance at all is too loose.
    """
    n = len(variant_counts)
    if n == 0:
        return 0.0
    ps = [1.0 if c <= 0 else (1.0 / (c + 1.0) if canonical_p is None else canonical_p)
          for c in variant_counts]
    return (sum(p * (1.0 - p) for p in ps) ** 0.5) / n
