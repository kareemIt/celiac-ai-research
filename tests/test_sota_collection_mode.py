"""`--no-test-preds`: the guard that lets the validation sweep be re-run without losing history.

docs/baseline_validation_prediction_storage_2026-11-17.md section 6 names the hazard: run_sota's
merge() replaces rows by (model, split, seed), so a run done only to collect validation predictions
would also replace the committed test predictions -- which are not bit-reproducible across row
orders, so they would differ in their last digits with nothing to mark it.

No model is fitted here. Every test drives main() with a stub entrant returning fixed arrays, so the
flag's wiring is tested without any inference at all.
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

N = 30
SPLIT_SIZES = {"train": 18, "valid": 6, "test": 6}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """A tmp_path world: a tiny split file, scratch output paths, and a stub entrant.

    merge() is wrapped rather than replaced, so it still writes for real while every call is
    recorded -- the byte-unchanged assertion needs the real function and the not-called assertion
    needs the record.
    """
    smiles = ["C" * (i + 1) for i in range(N)]
    folds = ["train"] * 18 + ["valid"] * 6 + ["test"] * 6
    pd.DataFrame({"split_kind": "scaffold", "seed": 0, "fold": folds, "smiles": smiles,
                  "y": [i % 2 for i in range(N)], "held_out_paper": "",
                  "paper": [f"P{i % 3}" for i in range(N)]}).to_csv(
        tmp_path / "splits.csv", index=False)

    preds_path = tmp_path / "sota_preds_tg2v2.csv"
    # a pre-existing committed-style test-prediction file, which must survive collection mode
    pd.DataFrame({"model": "rf", "split": "scaffold", "seed": 0,
                  "smiles": smiles[-6:], "y": [1, 0, 1, 0, 1, 0],
                  "p": [0.11, 0.22, 0.33, 0.44, 0.55, 0.66]}).to_csv(preds_path, index=False)

    valid_path = tmp_path / "sota_valid_preds_tg2v2.csv"
    out_path = tmp_path / "sota_tg2v2.csv"
    monkeypatch.setattr(run_sota, "paths",
                        lambda target: (str(tmp_path / "splits.csv"), str(out_path),
                                        str(preds_path)))
    monkeypatch.setattr(run_sota, "valid_preds_path", lambda target: str(valid_path))

    def stub(name, fold, seed):
        va = fold["idx"][1]
        return (np.linspace(0.2, 0.8, len(fold["idx"][2])),
                {"config": "n_estimators=8", "n_configs": 1, "features": "morgan",
                 "valid_auroc": 0.75, "valid_brier": 0.2,
                 "p_valid": np.linspace(0.1, 0.9, len(va))})

    monkeypatch.setitem(run_sota.ENTRANTS, "rf", stub)

    calls = []
    real = run_sota.merge

    def spy(path, new, keys):
        calls.append(str(path))
        return real(path, new, keys)

    monkeypatch.setattr(run_sota, "merge", spy)
    return {"tmp": tmp_path, "preds": preds_path, "valid": valid_path, "out": out_path,
            "calls": calls}


def invoke(monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["run_sota.py", "--model", "rf", "--target", "tg2v2",
                                      *extra])
    run_sota.main()


def test_collection_mode_leaves_the_test_prediction_file_byte_for_byte_unchanged(harness,
                                                                                monkeypatch):
    before = harness["preds"].read_bytes()
    invoke(monkeypatch, "--no-test-preds")
    assert harness["preds"].read_bytes() == before


def test_collection_mode_still_writes_the_validation_predictions(harness, monkeypatch):
    invoke(monkeypatch, "--no-test-preds")
    got = pd.read_csv(harness["valid"])
    assert len(got) == SPLIT_SIZES["valid"]
    assert set(got.fold) == {"valid"}
    assert set(got.model) == {"rf"}
    assert got.p.between(0, 1).all()


def test_merge_is_never_called_on_the_test_prediction_path_in_collection_mode(harness,
                                                                             monkeypatch):
    invoke(monkeypatch, "--no-test-preds")
    assert str(harness["preds"]) not in harness["calls"]
    assert str(harness["valid"]) in harness["calls"]


def test_an_ordinary_run_still_merges_the_test_predictions(harness, monkeypatch):
    before = harness["preds"].read_bytes()
    invoke(monkeypatch)
    assert str(harness["preds"]) in harness["calls"]
    assert harness["preds"].read_bytes() != before
    got = pd.read_csv(harness["preds"])
    assert len(got) == SPLIT_SIZES["test"], "the stale rows for this model/split/seed are replaced"
    assert set(got.columns) == {"model", "split", "seed", "smiles", "y", "p"}


def test_an_ordinary_run_also_writes_the_validation_predictions(harness, monkeypatch):
    invoke(monkeypatch)
    assert len(pd.read_csv(harness["valid"])) == SPLIT_SIZES["valid"]


def test_the_flag_is_off_by_default_and_parsed_when_given():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-test-preds", action="store_true", help="x")
    assert ap.parse_args([]).no_test_preds is False
    assert ap.parse_args(["--no-test-preds"]).no_test_preds is True
    # and it is a real flag on the real parser, documented in both help and the module docstring
    src = (ROOT / "scripts" / "run_sota.py").read_text(encoding="utf-8")
    assert '"--no-test-preds"' in src
    assert "--no-test-preds" in run_sota.__doc__
    assert "collection mode" in src


def test_collection_mode_does_not_suppress_the_metrics_file(harness, monkeypatch):
    # Deliberate, and the reason the documented procedure pairs the flag with --out: the flag is
    # named for the test predictions and protects only those. If this ever changes, the procedure
    # in the storage report has to change with it.
    invoke(monkeypatch, "--no-test-preds")
    assert harness["out"].exists()
    assert str(harness["out"]) in harness["calls"]
