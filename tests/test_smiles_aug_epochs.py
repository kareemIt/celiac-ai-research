"""The matched-epoch diagnostic has two jobs that a typo would silently break: pairing arms by
seed at the SAME epoch, and refusing to call two arms comparable when their base-model rows differ.
Both are checked here on synthetic frames, so no trained adapter or GPU is needed.
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.analyse_smiles_aug_epochs import (  # noqa: E402
    check_base_model_agrees, epoch_metrics, matched_epoch,
)


def frame(arm, seed_offsets, epochs=(0, 1, 2, 3)):
    """A tiny valid/test frame whose log-odds separate the classes by a known amount per epoch."""
    rows = []
    for seed, off in seed_offsets.items():
        for epoch in epochs:
            for fold in ("valid", "test"):
                for i in range(8):
                    y = i % 2
                    rows.append({"arm": arm, "seed": seed, "epoch": epoch, "fold": fold,
                                 "smiles": f"C{i}", "y": y,
                                 "logodds": (y * 2 - 1) * (epoch + off) + 0.01 * i})
    return pd.DataFrame(rows)


def test_base_model_rows_must_agree_across_arms():
    a = frame("A", {0: 0.0})
    b = frame("B", {0: 0.0})
    chk = check_base_model_agrees(pd.concat([a, b]))
    assert chk.ok.all(), chk.to_string()


def test_a_differing_base_model_is_reported_not_ignored():
    a = frame("A", {0: 0.0})
    b = frame("B", {0: 0.0})
    # perturb one epoch-0 row only: the arms did not share the base model after all
    b.loc[(b.epoch == 0) & (b.fold == "test"), "logodds"] += 0.5
    chk = check_base_model_agrees(pd.concat([a, b]))
    assert not chk.ok.all()
    assert "max |diff|" in chk.detail.iloc[0]


def test_mismatched_molecules_do_not_pass_as_agreement():
    a = frame("A", {0: 0.0})
    b = frame("B", {0: 0.0})
    b = b[b.smiles != "C7"]        # arm B is missing a molecule entirely
    chk = check_base_model_agrees(pd.concat([a, b]))
    assert not chk.ok.all()
    assert "differ" in chk.detail.iloc[0]


def test_matched_epoch_pairs_by_seed_and_skips_the_base_model():
    em = epoch_metrics(pd.concat([frame("A", {0: 0.0, 1: 0.0}), frame("B", {0: 1.0, 1: 1.0})]))
    mm = matched_epoch(em, "A", "B")
    assert 0 not in set(mm.epoch), "epoch 0 is the shared base model and must not be compared"
    assert set(mm.epoch) == {1, 2, 3}
    assert set(mm.fold) == {"valid", "test"}
    assert (mm.seeds == 2).all()


def test_matched_epoch_reports_every_epoch_not_the_best_one():
    """Guards against anyone reducing this to a single 'best epoch' row, which would be selection
    on test labels rather than a diagnostic."""
    em = epoch_metrics(pd.concat([frame("A", {0: 0.0}), frame("B", {0: 1.0})]))
    mm = matched_epoch(em, "A", "B")
    per_metric = mm[(mm.fold == "test") & (mm.metric == "auroc")]
    assert len(per_metric) == 3


def test_epoch_metrics_skips_single_class_groups():
    d = frame("A", {0: 0.0})
    d.loc[d.fold == "valid", "y"] = 1          # no negatives left in valid
    em = epoch_metrics(d)
    assert set(em.fold) == {"test"}


def test_epoch_metrics_reports_confidence_scale():
    """mean_abs_logodds is what separates 'more consistent' from 'less decisive', so it must be
    present and must track the injected offset."""
    em = epoch_metrics(pd.concat([frame("A", {0: 0.0}), frame("B", {0: 5.0})]))
    test = em[(em.fold == "test") & (em.epoch == 1)].set_index("arm").mean_abs_logodds
    assert test["B"] > test["A"] + 4


@pytest.mark.parametrize("col", ["auroc", "auprc", "brier", "ece", "logloss"])
def test_every_reported_metric_is_finite(col):
    em = epoch_metrics(frame("A", {0: 0.0}))
    assert em[col].notna().all()
