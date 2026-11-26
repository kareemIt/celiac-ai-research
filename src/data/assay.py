"""Assay families, so "same endpoint" is never mistaken for "same measurement".

Stage D2 counted selectivity pairs by matching endpoint names. That overcounts: two IC50 values
against TG2 can come from a recombinant-enzyme colorimetric assay and from a cell-based assay, and
they are different quantities. The same paper reports both -- CHEMBL2086255 gives CDKQBMPFADMQPE as
46 nM on recombinant TG2 and 1600 nM on TG2 in HEK cells -- so a de-duplicator that averages them
invents a number no experiment produced, and a conflict detector that compares them reports a
contradiction that does not exist.

The family is keyed on the **readout and substrate**, which is what decides comparability, not on
the target or the endpoint. `unspecified` is a real answer and the commonest one: every BindingDB
row records only the target's name (`Protein-glutamine gamma-glutamyltransferase 2`), so it carries
no assay information at all. Two `unspecified` measurements are *not* comparable to each other --
they are two unknowns -- which is why `comparable` refuses them.

`cell_based` is tested first: a fluorescent transamidation assay run in HEK cells is a cell assay,
and matching it to a cell-free one on the shared word "fluorescent" is the error this module exists
to prevent.
"""
import re

# Ordered: the first pattern that matches wins, so the narrower test comes first.
_FAMILIES = (
    # A cell or tissue context overrides the readout: permeability and intracellular Ca2+ make the
    # number incomparable to a cell-free one even with an identical substrate.
    ("cell_based", r"\bin\s+(hek|hrec|caco|huvec|a549|mdck|[a-z0-9-]*\s*cells?)\b|\bcell[- ]based\b|\bwhole[- ]cell\b|\bin\s+situ\b|\bintracellular\b"),
    ("isopeptidase_a101", r"\bisopeptidase\b|\ba101\b"),
    ("biotin_cadaverine", r"biotin[\s-]*x?[\s-]*cadaverine"),
    ("bapa_chip", r"\bbapa\b"),
    ("gdh_coupled", r"gdh[\s-]*coupled|glutamate dehydrogenase"),
    # AL5 is Cbz-Glu(gamma-p-nitrophenyl ester)Gly; its readout is absorbance.
    ("colorimetric_al5", r"\bal5\b|nitrophenyl\s*ester|colorimetric|chromogenic|uv-visible|spectrophotometr"),
    ("fluor_transamidation", r"fluor|zgbc|z-glu\(hmc\)|hmc\)-gly|dansylcadaverine|r-i-cad"),
    ("radiometric", r"\[?1,4-?14c\]?|putrescine-based|radiometric|\bscintillation\b"),
)

#: Families whose members are cell-free enzyme assays, and so eligible for the potency label.
CELL_FREE = ("isopeptidase_a101", "biotin_cadaverine", "bapa_chip", "gdh_coupled",
             "colorimetric_al5", "fluor_transamidation", "radiometric")

UNSPECIFIED = "unspecified"


def family(description):
    """The assay family of one measurement's `assay_description`.

    Returns `unspecified` when the source recorded no assay or only the target's name -- which is
    not a failure to classify but the honest state of that row.
    """
    if not isinstance(description, str) or not description.strip():
        return UNSPECIFIED
    d = description.lower()
    for name, pattern in _FAMILIES:
        if re.search(pattern, d):
            return name
    return UNSPECIFIED


def comparable(a, b):
    """May two measurements be compared directly (ratio'd, or called a contradiction)?

    Only when both name the *same* family. Two `unspecified` rows are two unknowns, not a match:
    treating them as comparable is what inflated the Stage D2 selectivity counts.
    """
    return a == b and a != UNSPECIFIED


def is_cell_free(name):
    return name in CELL_FREE


if __name__ == "__main__":  # a self-check, because every count in Stage D3 rests on these rules
    cases = {
        "Inhibition of human recombinant TG2 by fluorescent transamidation assay": "fluor_transamidation",
        "Inhibition of human TG2 in HEK cells by fluorescent transamidation assay": "cell_based",
        "Inhibition of TGase 2 in HREC (human retinal microvascular endothelial cells) assessed as": "cell_based",
        "Protein-glutamine gamma-glutamyltransferase 2": UNSPECIFIED,
        "Coagulation factor XIII A chain": UNSPECIFIED,
        "Inhibition of human transglutaminase 2 using Cbz-Gln-Gly as a substrate by GDH-coupled assay": "gdh_coupled",
        "Inhibition of TG2 (unknown origin) using Cbz-Glu(gamma-p-nitrophenyl ester)Gly (AL5) as substrate and measured by colorimetric assay": "colorimetric_al5",
        "Isopeptidase Assay for Estimating Inhibitor Potency: FXIIIa activity has been determined using substrate A101": "isopeptidase_a101",
        "Inhibition of recombinant human tissue transglutaminase-mediated biotin X-cadaverine incorporation into N,N'-dimethylcasein after 1 hr": "biotin_cadaverine",
        "Inhibition of TGase 2 (unknown origin) activity assessed as incorporation of BAPA into fibrinogen array": "bapa_chip",
        "Inhibition of TGase 2 (unknown origin) by [1,4-14C] putrescine-based assay": "radiometric",
        "Irreversible inhibition of transglutaminase 2": UNSPECIFIED,
        "Inhibition of guinea pig liver transglutaminase": UNSPECIFIED,
        "": UNSPECIFIED,
        None: UNSPECIFIED,
    }
    bad = [(d, family(d), want) for d, want in cases.items() if family(d) != want]
    for d, got, want in bad:
        print(f"FAIL {got!r} != {want!r}: {str(d)[:80]}")
    assert not comparable(UNSPECIFIED, UNSPECIFIED), "two unknowns must not match"
    assert comparable("fluor_transamidation", "fluor_transamidation")
    assert not comparable("cell_based", "fluor_transamidation")
    print("FAIL" if bad else f"OK: {len(cases)} descriptions classified, comparability rules hold")
