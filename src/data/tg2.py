"""TG2 inhibitor data from Lailabcode/celiac-informatics (Wichka & Lai, CSBJ 2024).

Source of truth is TG2_compound_smiles.csv (PubChem CID, Type, Value, Activity, qualifier, SMILES).
The repo's pre-featurized CSVs drop SMILES/IDs, so we rebuild features from SMILES instead.
"""
import numpy as np
import pandas as pd

from src.data.chem import canonical

RAW = "data/raw/tg2/TG2_compound_smiles.csv"

# How an IC50 row with a value but no qualifier is read. "exact" is correct and is the default;
# "drop" is what produced every committed result in results/ and is kept only to reproduce them.
# See regression() for why the old behaviour was a defect rather than a conservative choice.
BLANK_DEFAULT = "exact"

# Which label policy a target name means. "tg2" is the superseded 631-molecule set that every
# committed result in results/ was computed under; "tg2v2" is the corrected 720 of
# docs/label_policy_fix_2026-11-11.md. Scripts take their policy from here rather than inheriting
# BLANK_DEFAULT, so that a policy and the output files it may overwrite always move together.
POLICY_FOR_TARGET = {"tg2": "drop", "tg2v2": "exact"}


def policy_for(target):
    """The blank-qualifier policy for a target name. Raises on an unknown target rather than
    guessing, because guessing is how a 720-molecule result lands in a 631-molecule file."""
    try:
        return POLICY_FOR_TARGET[target]
    except KeyError:
        raise ValueError(
            f"no label policy for target {target!r}; known: {sorted(POLICY_FOR_TARGET)}") from None


def require_tag(policy, tag):
    """Refuse a corrected-policy run that would write the untagged, committed v1 output paths.

    For the scripts that derive their own split and separate outputs by `--tag` rather than by a
    target name: the policy and the output path have to move together, and only the caller knows
    the path. Returns the policy so it can be used inline.
    """
    if policy == "exact" and not tag:
        raise SystemExit(
            'policy "exact" is the corrected 720-molecule set (docs/label_policy_fix_2026-11-11.md)'
            "; pass --tag so it writes its own files rather than the committed 631-molecule ones")
    return policy


def load_raw(path=RAW):
    df = pd.read_csv(path)
    df["smiles"] = df["Smiles"].map(canonical)
    return df.dropna(subset=["smiles"])


def classification(df, ic50_um=1.0, blank_qualifier=BLANK_DEFAULT):
    """Potent=1 if median exact IC50 <= ic50_um (pIC50 >= 6 for 1 uM), else 0.
    Molecules with no exact IC50 but a censored ">X" bound at or above the threshold are added as
    confirmed negatives: ">10 uM" proves "not potent at 1 uM" even though it gives no pIC50. A bound
    below the threshold (">0.5 uM" against a 1 uM cut) proves nothing, so it stays out.
    The repo's own Active/Inactive labels (10 uM cut) are 90% active, too imbalanced to evaluate on."""
    pot = regression(df, blank_qualifier)
    pot["y"] = (pot["y"] >= 6 - np.log10(ic50_um)).astype(int)
    cens = df[(df["Type"] == "IC50") & (df["Acqual"] == ">") & df["Value"].ge(ic50_um)]
    cens = cens[~cens["smiles"].isin(pot["smiles"])].drop_duplicates("smiles")
    return pd.concat([pot, cens[["smiles"]].assign(y=0)], ignore_index=True)


def regression(df, blank_qualifier=BLANK_DEFAULT):
    """pIC50 = 6 - log10(IC50 in uM), median per molecule over measurements treated as exact.
    Censored values ('>') are excluded rather than imputed.

    `blank_qualifier` decides what to do with an IC50 row that has a value but an empty `Acqual`:

      "exact"  treat it as reported, i.e. as if it said '='. The default, and the right reading of
               this export: 234 of its 724 IC50 rows have a value and no qualifier, including 83 of
               the 216 actives the source paper itself selected on those values.
      "drop"   discard it, which is what this function did until 2026-11-11 and what every
               committed TG2 result in results/ was produced with. Kept so those results stay
               reproducible, not because it is defensible.

    Dropping them was not a conservative choice, it was an oversight with a contradiction inside it:
    137 molecules have no '='-qualified IC50 at all, so their potency value was discarded, and 6 of
    them were then labelled *inactive* by classification() on the strength of a '>' bound in the very
    same record whose exact value had just been thrown away. Under "exact" that cannot happen,
    because the value is read before the bound is consulted.
    """
    if blank_qualifier not in ("exact", "drop"):
        raise ValueError(f"blank_qualifier must be 'exact' or 'drop', not {blank_qualifier!r}")
    usable = df["Acqual"].eq("=") if blank_qualifier == "drop" else (
        df["Acqual"].eq("=") | df["Acqual"].isna())
    d = df[(df["Type"] == "IC50") & usable & df["Value"].gt(0)]
    y = (6 - np.log10(d["Value"])).groupby(d["smiles"]).median()
    return y.rename("y").reset_index()


def replicate_spread(df, blank_qualifier=BLANK_DEFAULT):
    """Log10 spread of the usable IC50 values behind each molecule's median.

    Not a filter, a warning. Taking a median across measurements that span orders of magnitude
    treats them as replicates of one quantity when they are often different assays: one molecule in
    this export carries 0.015, 5.0, 65.0 and >100 uM, and its median is an artefact of pooling.
    Three of the nine label disagreements with the source paper come from exactly this. We have not
    changed the median rule, because choosing among heterogeneous assays needs the primary
    literature rather than a heuristic; this makes the affected molecules countable.
    """
    usable = df["Acqual"].eq("=") if blank_qualifier == "drop" else (
        df["Acqual"].eq("=") | df["Acqual"].isna())
    d = df[(df["Type"] == "IC50") & usable & df["Value"].gt(0)]
    p = 6 - np.log10(d["Value"])
    g = p.groupby(d["smiles"])
    return pd.DataFrame({"n_meas": g.size(), "spread_log": g.max() - g.min()}).reset_index()


def combined(task="classification", ic50_um=1.0, blank_qualifier=BLANK_DEFAULT):
    """Union of the PubChem export and ChEMBL's human TG2 target (CHEMBL2730), one row per molecule.

    Merging is safe because the two sources agree where they overlap: Spearman 1.000 on the 173
    molecules both give an exact pIC50 for, and identical class labels on all 196 they share
    (scripts/check_sources.py). PubChem's value is kept for a shared molecule so the earlier
    PubChem-only results stay a strict subset. `source` records where each row came from.
    """
    from src.data import chembl

    raw_p, raw_c = load_raw(), chembl.load_raw()
    if task == "classification":
        a, b = (classification(raw_p, ic50_um, blank_qualifier),
                chembl.classification(raw_c, ic50_um))
    else:
        a, b = regression(raw_p, blank_qualifier), chembl.regression(raw_c)
    a = a[["smiles", "y"]].assign(source="pubchem")
    b = b.loc[~b["smiles"].isin(a["smiles"]), ["smiles", "y"]].assign(source="chembl")
    return pd.concat([a, b], ignore_index=True)
