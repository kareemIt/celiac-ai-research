"""Persistence and split integrity for the baselines' validation-fold predictions.

docs/baseline_validation_prediction_storage_2026-11-17.md added a second prediction file to
scripts/run_sota.py. The failure modes that would make it worse than not having it are a validation
row read as a test row, rows that do not line up with the split they claim, and a re-run that leaves
two configurations' predictions side by side in one file. Each is pinned here.

Everything runs on a 30-molecule synthetic split written to tmp_path, with a one-configuration grid,
so no committed result is read or written and nothing here re-runs the real baselines.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_sota  # noqa: E402

MODELS = ["logreg", "rf", "xgb"]
TINY = {"rf": {"n_estimators": [8], "max_depth": [3], "n_jobs": [1]},
        "xgb": {"n_estimators": [8], "max_depth": [2], "tree_method": ["hist"]},
        "logreg": {"C": [1.0], "max_iter": [200]}}


def split_file(tmp_path, seeds=(0, 1)):
    """A deterministic train/valid/test split in the exact layout export_splits.py writes."""
    smiles = ["C" * (i + 1) for i in range(30)]
    rows = []
    for seed in seeds:
        folds = ["train"] * 18 + ["valid"] * 6 + ["test"] * 6
        y = [(i + seed) % 2 for i in range(30)]
        rows.append(pd.DataFrame({"split_kind": "scaffold", "seed": seed, "fold": folds,
                                  "smiles": smiles, "y": y, "held_out_paper": "",
                                  "paper": [f"P{i % 3}" for i in range(30)]}))
    path = tmp_path / "splits_tiny.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return str(path)


def fold_of(path, seed, fold):
    d = pd.read_csv(path)
    d = d[(d.seed == seed) & (d.fold == fold)]
    return d.smiles.tolist(), d.y.tolist()


@pytest.mark.parametrize("model", MODELS)
def test_validation_predictions_align_with_the_validation_split(tmp_path, model):
    path = split_file(tmp_path, seeds=(0,))
    fold = next(run_sota.load_folds("scaffold", None, path))
    _, info = run_sota.fit_sklearn(model, fold, 0, params=TINY[model])
    pv = info["p_valid"]
    smiles, y = fold_of(path, 0, "valid")
    assert len(pv) == len(smiles), "one probability per validation molecule"
    assert ((pv >= 0) & (pv <= 1)).all()
    # the molecules and labels the harness will pair them with are the split's valid rows, in order
    va = fold["idx"][1]
    assert [fold["smiles"][i] for i in va] == smiles
    assert fold["y"][va].tolist() == y


@pytest.mark.parametrize("model", MODELS)
def test_every_expected_seed_and_model_is_recorded(tmp_path, monkeypatch, model):
    path = split_file(tmp_path, seeds=(0, 1))
    monkeypatch.setitem(run_sota.ENTRANTS, model,
                        lambda name, fold, seed: run_sota.fit_sklearn(name, fold, seed,
                                                                      params=TINY[name]))
    rows, preds, valid = run_sota.run(model, "scaffold", None, path)
    assert sorted(valid.seed.unique()) == [0, 1]
    assert set(valid.model) == {model}
    assert len(rows) == 2
    for seed in (0, 1):
        smiles, y = fold_of(path, seed, "valid")
        g = valid[valid.seed == seed]
        assert g.smiles.tolist() == smiles
        assert g.y.tolist() == y


def test_validation_and_test_rows_cannot_be_confused(tmp_path, monkeypatch):
    path = split_file(tmp_path, seeds=(0,))
    monkeypatch.setitem(run_sota.ENTRANTS, "rf",
                        lambda name, fold, seed: run_sota.fit_sklearn(name, fold, seed,
                                                                      params=TINY["rf"]))
    _, preds, valid = run_sota.run("rf", "scaffold", None, path)
    # the test file's format is unchanged -- no fold column at all -- so a careless concat of the
    # two leaves visible NaNs instead of a silent mixture
    assert list(preds.columns) == ["model", "split", "seed", "smiles", "y", "p"]
    assert "fold" not in preds.columns
    assert set(valid.fold) == {"valid"}
    joined = pd.concat([preds, valid], ignore_index=True)
    assert joined.fold.isna().sum() == len(preds)


def test_no_validation_test_overlap_within_a_fold(tmp_path, monkeypatch):
    path = split_file(tmp_path, seeds=(0, 1))
    monkeypatch.setitem(run_sota.ENTRANTS, "rf",
                        lambda name, fold, seed: run_sota.fit_sklearn(name, fold, seed,
                                                                      params=TINY["rf"]))
    _, preds, valid = run_sota.run("rf", "scaffold", None, path)
    for seed in (0, 1):
        v = set(valid[valid.seed == seed].smiles)
        t = set(preds[preds.seed == seed].smiles)
        assert v and t
        assert not (v & t), f"seed {seed} has a molecule in both validation and test"


def test_required_columns_are_present(tmp_path, monkeypatch):
    path = split_file(tmp_path, seeds=(0,))
    monkeypatch.setitem(run_sota.ENTRANTS, "rf",
                        lambda name, fold, seed: run_sota.fit_sklearn(name, fold, seed,
                                                                      params=TINY["rf"]))
    _, _, valid = run_sota.run("rf", "scaffold", None, path)
    for col in ("model", "split", "seed", "fold", "smiles", "y", "p", "threshold",
                "selection_metric", "config", "n_configs", "features"):
        assert col in valid.columns, col
    assert (valid.threshold == 0.5).all()
    assert (valid.selection_metric == "valid_auroc").all()
    assert valid.config.notna().all()


def test_a_rerun_replaces_a_configuration_rather_than_appending_it(tmp_path):
    out = tmp_path / "valid_preds.csv"
    keys = ["model", "split", "seed"]
    first = pd.DataFrame({"model": "rf", "split": "scaffold", "seed": 0, "fold": "valid",
                          "smiles": list("ABC"), "y": [0, 1, 0], "p": [0.1, 0.9, 0.2],
                          "config": "n_estimators=8"})
    run_sota.merge(str(out), first, keys)
    second = first.assign(p=[0.3, 0.7, 0.4], config="n_estimators=800")
    run_sota.merge(str(out), second, keys)
    got = pd.read_csv(out)
    assert len(got) == 3, "the earlier configuration's rows must be gone, not kept alongside"
    assert set(got.config) == {"n_estimators=800"}
    # and another seed's rows survive a re-run of seed 0
    run_sota.merge(str(out), first.assign(seed=1), keys)
    run_sota.merge(str(out), second, keys)
    got = pd.read_csv(out)
    assert sorted(got.seed.unique()) == [0, 1] and len(got) == 6


def test_an_entrant_that_supplies_nothing_writes_nothing(tmp_path, monkeypatch):
    # Most entrants cannot hand back validation predictions yet. That must leave an empty frame, not
    # a half-written file and not a crash.
    path = split_file(tmp_path, seeds=(0,))
    monkeypatch.setitem(run_sota.ENTRANTS, "rf",
                        lambda name, fold, seed: (np.full(6, 0.5), {"config": "x"}))
    rows, preds, valid = run_sota.run("rf", "scaffold", None, path)
    assert len(rows) == 1 and len(preds) == 6
    assert valid.empty


def test_a_wrong_length_validation_vector_is_rejected(tmp_path, monkeypatch):
    path = split_file(tmp_path, seeds=(0,))
    monkeypatch.setitem(run_sota.ENTRANTS, "rf",
                        lambda name, fold, seed: (np.full(6, 0.5),
                                                  {"config": "x", "p_valid": np.full(5, 0.5)}))
    with pytest.raises(RuntimeError, match="validation probabilities"):
        run_sota.run("rf", "scaffold", None, path)


def test_the_committed_test_prediction_files_are_untouched():
    # The whole change is additive. If a validation row ever lands in one of these, the historical
    # results stop describing what they say they describe.
    for name in ("sota_preds.csv", "sota_preds_tg2v2.csv"):
        p = ROOT / "results" / name
        if not p.exists():
            continue
        cols = pd.read_csv(p, nrows=1).columns.tolist()
        assert cols == ["model", "split", "seed", "smiles", "y", "p"], (name, cols)


def test_the_validation_path_is_distinct_for_every_target():
    seen = {t: run_sota.valid_preds_path(t) for t in ("tg2", "tg2v2", "cdk2", "maob")}
    assert len(set(seen.values())) == 4
    for t, path in seen.items():
        assert path != run_sota.paths(t)[2], f"{t} would overwrite its own test predictions"
