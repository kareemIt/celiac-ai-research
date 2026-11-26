"""Evaluation protocols over the master discovery table, grouped so nothing related can leak.

Stage D3. This is `scripts/build_discovery_splits.py`'s assignment logic, lifted out so the model
runner, the selectivity runner and the screening framework all use one definition instead of three
copies that drift. The semantics are unchanged: the grouping unit is the **constitution**, folds are
publications / a temporal cut / Murcko scaffold groups, and the leakage check is an assertion.

The one addition Stage D3 needs is `reserve`: when a constitution is held out under one endpoint, it
must not appear in another endpoint's training fold either. Within-endpoint grouping does not catch
that -- 149 of the 188 reserved Ki constitutions are also measured as Kinact or a rate ratio -- so
cross-endpoint reservation is a separate, explicit step.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def scaffold(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else None


def check_no_leakage(df, fold_col, group_col="constitution_id"):
    """The groups appearing in more than one fold. Empty means clean."""
    g = df[df[fold_col].notna()].groupby(group_col)[fold_col].nunique()
    return set(g[g > 1].index)


def _by_constitution(df, col):
    """One value per constitution -- its modal value -- mapped back to every row.

    Assigning a fold per row would let two records of one compound, cited by different papers, land
    on opposite sides of a boundary. Collapsing to the constitution first makes that impossible by
    construction rather than by a later check.
    """
    mode = df.groupby("constitution_id")[col].agg(
        lambda s: s.dropna().mode().iat[0] if len(s.dropna()) else None)
    return df.constitution_id.map(mode)


def assign(df, min_fold=5, cut_year=2018, n_scaffold_folds=5, years=None):
    """Add pub_fold / temporal_fold / scaffold_fold to a one-row-per-structure frame.

    Needs `constitution_id`, `smiles` and `primary_reference`; `years` is an optional
    reference -> year mapping. A fold of None means the row is unusable under that protocol, which
    is a state the caller must respect rather than fill in: a structure with no reference has no
    publication fold, and giving it one would put provenance-free rows into a protocol whose whole
    point is provenance.
    """
    df = df.copy()
    df["scaffold"] = [scaffold(s) for s in df.smiles]
    df["const_scaffold"] = _by_constitution(df, "scaffold")

    # --- publication-held-out -------------------------------------------------------------------
    df["pub_fold"] = _by_constitution(df, "primary_reference")
    big = df.pub_fold.value_counts()
    df["pub_fold"] = df.pub_fold.where(df.pub_fold.isin(big[big >= min_fold].index))

    # --- temporal -------------------------------------------------------------------------------
    ymap = years or {}
    df["year"] = [ymap.get(r) for r in df.primary_reference]
    cy = df.groupby("constitution_id").year.min()
    df["const_year"] = df.constitution_id.map(cy)
    df["temporal_fold"] = np.where(df.const_year.isna(), None,
                                   np.where(df.const_year <= cut_year, "train", "test"))

    # --- scaffold-held-out ----------------------------------------------------------------------
    # Largest group first into the currently smallest fold, so folds stay balanced by row count
    # even when one analog series dominates.
    sizes = [0] * n_scaffold_folds
    pick = {}
    counts = df.const_scaffold.value_counts()
    for sc, n in counts.items():
        k = int(np.argmin(sizes))
        pick[sc] = f"fold{k}"
        sizes[k] += int(n)
    df["scaffold_fold"] = df.const_scaffold.map(pick)

    for col in ("pub_fold", "temporal_fold", "scaffold_fold"):
        leaks = check_no_leakage(df, col)
        assert not leaks, f"{col}: {len(leaks)} constitutions straddle a fold boundary"
    return df


def reserve(train, held, label=""):
    """Drop from `train` every row whose constitution appears in `held`.

    Call this with the held-out rows of *every* endpoint, not just the one being trained, so a
    compound reserved as a Ki measurement cannot re-enter through its Kinact record. Returns
    (filtered frame, number of rows dropped).
    """
    bad = set(pd.Series(held).dropna()) if not isinstance(held, pd.DataFrame) else set(
        held.constitution_id.dropna())
    keep = ~train.constitution_id.isin(bad)
    return train[keep], int((~keep).sum())


def folds(df, col):
    """Iterate (fold_name, train_index, test_index) over one protocol, constitution-safe.

    For the temporal protocol there is exactly one split (train -> test) rather than a leave-one-out
    sweep, because a temporal cut has a direction and reversing it is not a fold.
    """
    usable = df[df[col].notna()]
    if col == "temporal_fold":
        tr = usable.index[usable[col] == "train"]
        te = usable.index[usable[col] == "test"]
        if len(tr) and len(te):
            yield "post_cut", tr, te
        return
    for name in sorted(usable[col].unique()):
        te = usable.index[usable[col] == name]
        held = set(usable.loc[te, "constitution_id"])
        tr = usable.index[(usable[col] != name) & ~usable.constitution_id.isin(held)]
        if len(tr) and len(te):
            yield str(name), tr, te
