"""The checkpoint-selection switch added for the deterministic 20-seed arm.

`run_jev_qlora.py` historically selected the epoch with the best validation Brier. The arm in force
is `src/evaluation/epoch_rule.py` (`valid_auroc`), so the runner now takes `--select`. Two things
would silently ruin the new experiment and are pinned here:

  * the default changing, which would alter what a re-run of a committed configuration produces;
  * the rule being handed epoch 0, the untrained adapter, which `epoch_rule.select` must refuse.

The GPU training path itself is not exercised -- these tests run the selection arithmetic only, on
synthetic validation folds, so they need no GPU and no model.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import epoch_rule  # noqa: E402


def test_the_default_selection_is_still_brier():
    # If this flips, a re-run of any committed configuration stops reproducing it.
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_jev_qlora.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "--select" in out.stdout
    assert "'brier' is the historical behaviour" in " ".join(out.stdout.split())


def test_the_rule_is_offered_by_its_frozen_name():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_jev_qlora.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert epoch_rule.NAME in out.stdout


def test_the_rule_picks_the_highest_validation_auroc():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    inverted = np.array([0.9, 0.8, 0.2, 0.1])
    assert epoch_rule.select([1, 2, 3], [y, y, y], [inverted, perfect, inverted]) == 2


def test_ties_go_to_the_earliest_epoch():
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    assert epoch_rule.select([1, 2, 3], [y] * 3, [p] * 3) == 1


def test_epoch_zero_is_refused_as_a_checkpoint():
    # The untrained adapter must never be selectable: "no training at all" is not a checkpoint any
    # run would ship, and the runner accumulates candidates from epoch 1 for this reason.
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])
    with pytest.raises(ValueError, match="epoch 0"):
        epoch_rule.select([0, 1], [y, y], [p, p])


def test_a_single_class_validation_fold_falls_back_to_the_last_epoch():
    y = np.array([1, 1, 1])
    p = np.array([0.3, 0.5, 0.7])
    assert epoch_rule.select([1, 2, 3], [y] * 3, [p] * 3) == 3


def test_the_runner_records_the_selection_rule_and_environment():
    """The metrics row must carry its own provenance, which is what §4.6 of the feasibility
    report found missing on both committed arms."""
    src = (ROOT / "scripts" / "run_jev_qlora.py").read_text(encoding="utf-8")
    for field in ('"select_rule"', '"epochs_budget"', '"policy"', '"deterministic"'):
        assert field in src, f"metrics row lost {field}"
    assert "jev_qlora_provenance_" in src, "the provenance sidecar is no longer written"
    assert "epoch-budget check" in src, "the final-epoch diagnostic is no longer reported"
