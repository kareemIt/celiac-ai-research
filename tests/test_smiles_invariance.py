"""The invariance measurement is only evidence if a variant is the same molecule.

If `variants_of` ever returned a different compound, the measurement would silently stop being an
invariance test and become a chemistry test -- and it would look exactly the same in the output.
These tests pin that property and the determinism the document claims.
"""
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402

from scripts.rescore_smiles_invariance import variants_of  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
# one of the project's own molecules, to exercise something bigger than a textbook example
REAL = "C=CC(=O)NC1CCN(S(=O)(=O)c2ccc(C(=O)NCCc3cccc4c3OCO4)cc2)CC1"


@pytest.mark.parametrize("smi", [ASPIRIN, REAL])
def test_every_variant_is_the_same_molecule(smi):
    vs = variants_of(smi, 4)
    assert len(vs) >= 2, "too few variants to measure anything"
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
    for v in vs:
        m = Chem.MolFromSmiles(v)
        assert m is not None, f"variant does not parse: {v}"
        assert Chem.MolToSmiles(m) == canon, f"variant is a different molecule: {v}"


@pytest.mark.parametrize("smi", [ASPIRIN, REAL])
def test_variants_are_distinct_and_not_the_input(smi):
    """A variant equal to the canonical string would dilute the effect toward zero."""
    vs = variants_of(smi, 4)
    assert len(set(vs)) == len(vs)
    assert smi not in vs


def test_generation_is_deterministic():
    """The document claims the measurement reproduces exactly; that requires no hidden RNG."""
    assert variants_of(REAL, 4) == variants_of(REAL, 4)


def test_unparseable_input_yields_nothing_rather_than_raising():
    assert variants_of("not-a-molecule", 4) == []


def test_single_atom_molecule_is_handled():
    """Methane has one atom and no alternative rooting; it must not raise or loop."""
    assert variants_of("C", 4) == []
