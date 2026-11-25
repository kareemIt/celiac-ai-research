"""Hierarchical molecular identity: constitution, structure, and how specified the structure is.

Stage D2 (2026-11-25). The discovery data comes from three databases that specify stereochemistry
differently -- the PubChem export has none, ChEMBL often does, BindingDB usually does -- and the
evaluation set's 720 rows turned out to hold 512 distinct constitutions for exactly that reason
(docs/paper.md section 3.4). Deciding identity on a SMILES string is therefore wrong in both
directions: it splits one compound across two rows, and it hides that two rows may be genuinely
different stereoisomers.

Three levels, and nothing is merged between them:

  * **constitution** -- the connectivity. The first block of the InChIKey, which is a hash of the
    skeleton and is identical for stereoisomers of one compound. Used for grouping only.
  * **structure** -- the full InChIKey. Two records share a structure only if they are the same
    molecule at the same level of stereo specification.
  * **specification tier** -- how much of the stereochemistry the record actually states:
    `achiral`, `fully_specified`, `partially_specified` or `unspecified`.

The rule this module exists to enforce: an `unspecified` record is **not** evidence for any
particular stereoisomer, so it is never merged into one, and a `fully_specified` record is never
merged into another with different stereo descriptors. What the code does instead is label the
relationship (`relation_in_group`) and leave the decision to the analysis that reads it.

Tautomers are **not** handled: InChI's standard tautomer rules catch some and miss others, and no
tautomer policy is applied here. Two tautomers may therefore appear as two constitutions.
"""
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

TIERS = ("achiral", "fully_specified", "partially_specified", "unspecified", "unparseable")


def _largest(mol):
    frags = Chem.GetMolFrags(mol, asMols=True)
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def identify(smiles):
    """Identity record for one SMILES string. Never raises; returns tier `unparseable` instead.

    Keys: canonical, flat, inchikey, constitution, tier, n_centres, n_assigned, n_stereo_bonds,
    n_unassigned_bonds.
    """
    bad = {"canonical": None, "flat": None, "inchikey": None, "constitution": None,
           "tier": "unparseable", "n_centres": 0, "n_assigned": 0, "n_stereo_bonds": 0,
           "n_unassigned_bonds": 0}
    if not isinstance(smiles, str) or not smiles.strip():
        return bad
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return bad
    mol = _largest(mol)
    canonical = Chem.MolToSmiles(mol)

    flat_mol = Chem.MolFromSmiles(canonical)
    Chem.RemoveStereochemistry(flat_mol)
    flat = Chem.MolToSmiles(flat_mol)

    try:
        key = Chem.MolToInchiKey(mol) or None
    except Exception:
        key = None
    constitution = key.split("-")[0] if key else None

    # Potential tetrahedral centres, assigned or not, plus double bonds whose geometry could be
    # stated. `includeUnassigned` is what makes "unspecified" distinguishable from "achiral".
    centres = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    n_centres = len(centres)
    n_assigned = sum(1 for _, tag in centres if tag not in ("?", "Unassigned"))
    n_bonds = n_unassigned_bonds = 0
    for b in mol.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            n_bonds += 1
        elif b.GetBondType() == Chem.BondType.DOUBLE and _could_be_stereo(b):
            n_unassigned_bonds += 1

    total = n_centres + n_bonds + n_unassigned_bonds
    stated = n_assigned + n_bonds
    if total == 0:
        tier = "achiral"
    elif stated == 0:
        tier = "unspecified"
    elif stated == total:
        tier = "fully_specified"
    else:
        tier = "partially_specified"

    return {"canonical": canonical, "flat": flat, "inchikey": key, "constitution": constitution,
            "tier": tier, "n_centres": n_centres, "n_assigned": n_assigned,
            "n_stereo_bonds": n_bonds, "n_unassigned_bonds": n_unassigned_bonds}


def _could_be_stereo(bond):
    """Is this double bond one whose geometry could have been stated? Ring bonds in small rings and
    terminal double bonds cannot, so counting them would make almost every molecule look
    under-specified."""
    if bond.IsInRingSize(3) or bond.IsInRingSize(4) or bond.IsInRingSize(5) \
            or bond.IsInRingSize(6) or bond.IsInRingSize(7):
        return False
    for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
        heavy = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
        if len(heavy) < 2:
            return False
    return True


def relation(tiers, keys):
    """How do the records sharing one constitution relate? `tiers` and `keys` are parallel lists.

    One of:
      single                   -- one record
      identical                -- every record is the same full structure
      stereo_refinement        -- one structure unspecified or partial, one or more specified: the
                                  specified ones may be refinements of it, and may not be
      genuine_stereoisomers    -- two or more distinct fully specified structures
      mixed                    -- anything else, e.g. several partials with no full specification
    """
    if len(tiers) == 1:
        return "single"
    if len(set(keys)) == 1:
        return "identical"
    full = {k for k, t in zip(keys, tiers) if t in ("fully_specified", "achiral")}
    loose = {k for k, t in zip(keys, tiers) if t in ("unspecified", "partially_specified")}
    if len(full) >= 2:
        return "genuine_stereoisomers"
    if full and loose:
        return "stereo_refinement"
    return "mixed"
