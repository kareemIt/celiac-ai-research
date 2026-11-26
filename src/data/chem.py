"""Shared molecule utilities: canonical SMILES, fingerprints, scaffold and group splits."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def canonical(smiles):
    """Canonical SMILES of the largest fragment. 18 TG2 entries are salts, whose counterions would
    otherwise set fingerprint bits and shift the Murcko scaffold the split groups on."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    return Chem.MolToSmiles(max(frags, key=lambda m: m.GetNumHeavyAtoms()))


def canonical_order(df, by="smiles"):
    """Sort a one-row-per-molecule frame by canonical SMILES and renumber it from zero.

    The stored row order of a dataset is an input to every model that samples or streams rows: a
    random forest's bootstrap draws row *positions*, so the same seed on the same molecules builds
    a different forest once the table is concatenated differently. That is what moved the TG2
    leave-one-publication-out mean 0.612 -> 0.668 between two label policies that share every
    label and every fold (docs/determinism_2026-11-11.md). Sorting on the molecule's own identifier
    makes the order a property of the molecules rather than of how the sources were concatenated.

    The key is the canonical SMILES already produced by `canonical`, which is unique per row here,
    so no tie-breaking is needed. It is an RDKit-version-dependent string -- but so are the Murcko
    scaffolds the splits group on and the fingerprints the models see, so this adds no portability
    constraint the pipeline did not already have.
    """
    return df.sort_values(by, kind="stable", ignore_index=True)


def morgan(smiles_list, radius=2, n_bits=2048):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles_list]).astype(np.uint8)


def group_split(groups, frac=(0.8, 0.1, 0.1), seed=0):
    """Assign whole groups to train/valid/test so no group crosses splits. Returns index arrays.
    Groups are shuffled, then filled by row count (not group count), so split sizes stay near `frac`
    even when a few groups are large (e.g. a big analog series)."""
    groups = np.asarray(groups)
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(uniq))
    start = np.empty(len(uniq))
    start[order] = np.cumsum(counts[order]) - counts[order]  # rows already placed before each group
    n = len(groups)
    part = np.where(start < frac[0] * n, 0, np.where(start < (frac[0] + frac[1]) * n, 1, 2))
    which = part[inv]
    return tuple(np.where(which == i)[0] for i in range(3))


def scaffold_split(smiles, frac=(0.8, 0.1, 0.1), seed=0):
    """Bemis-Murcko scaffold split: analog series stay together, so test measures generalization to new chemotypes."""
    return group_split([MurckoScaffold.MurckoScaffoldSmiles(s) for s in smiles], frac, seed)


def _generators():
    """The four descriptors Stage D2 measured the applicability domain against.

    They are kept together because that stage's finding was that "inside the domain" is a property
    of the descriptor, not of the molecule: 92 of 319 new structures sit outside a 0.4 Tanimoto cut
    under Morgan r2, 7 under atom pair and 1 under MACCS. Any gate must therefore name its
    descriptor, and any code that offers a gate has to be able to compute all of them.
    """
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    return {"morgan_r2_2048": m2.GetFingerprint, "morgan_r3_2048": m3.GetFingerprint,
            "atom_pair_2048": ap.GetFingerprint, "maccs_166": MACCSkeys.GenMACCSKeys}


DESCRIPTORS = ("morgan_r2_2048", "morgan_r3_2048", "atom_pair_2048", "maccs_166")


def bitvects(smiles_list, kind="morgan_r2_2048"):
    """RDKit bit vectors for Tanimoto work. None for a SMILES that will not parse, so the caller
    sees the gap rather than a silently empty fingerprint that is similar to nothing."""
    gen = _generators()[kind]
    out = []
    for s in smiles_list:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(gen(mol) if mol is not None else None)
    return out


def features(smiles_list, kind="morgan_r2_2048"):
    """Numpy feature matrix for one descriptor. A molecule that will not parse becomes an all-zero
    row; `bitvects` is the call to use when the gap must be visible instead."""
    import numpy as _np
    bvs = bitvects(smiles_list, kind)
    # The width comes from a fingerprint RDKit actually produced -- MACCS is 167 bits, not the 166
    # its name says, and hard-coding the name's number pads every unparseable row one bit short.
    width = next((bv.GetNumBits() for bv in bvs if bv is not None), 0)
    return _np.stack([_np.frombuffer(bytes(bv.ToBitString(), "ascii"), dtype=_np.uint8) - ord("0")
                      if bv is not None else _np.zeros(width, _np.uint8) for bv in bvs])
