"""The weighted-baseline experiment's machinery, pinned where a silent change would fake a result.

Three things are worth a test here: the arms differ only in the weight vector, the sensitivity
analysis touches the training fold and nothing else, and the merge-on-key output semantics do not
delete earlier seeds (the ordinal runner needed exactly that fix after a near-miss).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_arm_a_passes_no_weights_and_the_others_differ_only_in_the_vector():
    import run_weighted_baselines as rw
    paper = np.array(["A"] * 10 + ["B"] * 10, dtype=object)
    y = np.array([1] * 8 + [0] * 2 + [1] * 2 + [0] * 8)
    assert rw.arm_weights("A_unweighted", paper, y, 0) is None
    e = rw.arm_weights("E_balanced", paper, y, 0)
    f = rw.arm_weights("F_permuted", paper, y, 0)
    assert np.allclose(np.sort(e), np.sort(f))      # same multiset: matched by construction
    assert not np.allclose(e, f)
    with pytest.raises(ValueError):
        rw.arm_weights("nonsense", paper, y, 0)


def test_dropping_a_publication_touches_only_the_training_fold():
    """The sensitivity analysis must be scored on exactly the same molecules as the primary."""
    import run_weighted_baselines as rw
    smiles = ["C" * (i + 1) for i in range(30)]        # alkanes: real SMILES, distinct molecules
    paper = ["P1"] * 10 + ["P2"] * 10 + ["P1"] * 10
    fold = {"seed": 0, "smiles": smiles, "y": np.array([1, 0] * 15),
            "idx": (np.arange(20), np.arange(20, 25), np.arange(25, 30)),
            "papers": paper}

    seen = {}

    def fake_fit(model, X, y, tr, va, te, w, cfg, seed):
        seen["tr"], seen["va"], seen["te"], seen["w"] = tr, va, te, w
        return 0.9, np.full(len(te), 0.5)

    orig = rw.fit_one
    rw.fit_one = fake_fit
    try:
        row, preds, _ = rw.run_arm("rf", fold, "E_balanced", "shared", "P1", {"n_estimators": 1})
    finally:
        rw.fit_one = orig

    assert set(seen["tr"]) == set(range(10, 20))            # only P2 molecules remain in train
    assert list(seen["va"]) == list(range(20, 25))          # valid untouched
    assert list(seen["te"]) == list(range(25, 30))          # test untouched
    assert len(preds) == 5 and row["train_n"] == 10
    assert list(preds.paper) == paper[25:30]


def test_no_paper_mass_share_is_reported_and_is_unchanged_by_balancing():
    """Item 7: the unattributable third keeps its share of the training mass, by design."""
    from src.training import pub_weights as pw
    paper = np.array([None] * 10 + ["A"] * 10, dtype=object)
    y = np.array([1] * 5 + [0] * 5 + [1] * 8 + [0] * 2)
    w = pw.weights(paper, y)
    nop = pd.isna(paper)
    assert w[nop].sum() / w.sum() == pytest.approx(nop.mean(), abs=1e-9)


def test_write_csv_merges_instead_of_overwriting(tmp_path, monkeypatch):
    import run_weighted_baselines as rw
    monkeypatch.setattr(rw, "RESULTS", tmp_path)
    cols = {"arm": "A_unweighted", "model": "rf", "tuning": "shared", "drop": ""}
    rw.write_csv(pd.DataFrame([{**cols, "seed": s, "auroc": 0.5} for s in (0, 1)]), "x")
    rw.write_csv(pd.DataFrame([{**cols, "seed": 1, "auroc": 0.9},
                               {**cols, "seed": 2, "auroc": 0.7}]), "x")
    got = pd.read_csv(tmp_path / "x.csv", keep_default_na=False).set_index("seed").auroc
    assert sorted(got.index) == [0, 1, 2]       # seed 0 survived the second write
    assert got[1] == 0.9                        # seed 1 was replaced, not duplicated


def test_drop_rows_are_kept_separate_from_the_primary(tmp_path, monkeypatch):
    """A sensitivity run must not overwrite the primary's rows: `drop` is part of the key."""
    import run_weighted_baselines as rw
    monkeypatch.setattr(rw, "RESULTS", tmp_path)
    base = {"arm": "E_balanced", "model": "rf", "seed": 0, "tuning": "shared"}
    rw.write_csv(pd.DataFrame([{**base, "drop": "", "auroc": 0.80}]), "y")
    rw.write_csv(pd.DataFrame([{**base, "drop": "CHEMBL5729393", "auroc": 0.70}]), "y")
    got = pd.read_csv(tmp_path / "y.csv", keep_default_na=False)
    assert len(got) == 2 and set(got.auroc) == {0.80, 0.70}
