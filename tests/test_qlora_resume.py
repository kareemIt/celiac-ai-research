"""`--resume` decides which seeds are skipped, so it is the one place where a bug silently
changes the dataset: a seed wrongly treated as done is never trained and never appears, and a
seed wrongly treated as missing is retrained and duplicated.

The resume arithmetic is tested without a GPU by running the same set algebra the runner uses on
the real `tg2v2_det20` artifacts, which is the case it was written for -- a 20-seed run that a
machine reboot cut off at seed 13.

Importing `run_jev_qlora` loads torch and bitsandbytes, so these tests read the resume block out
of the source and exercise an extracted copy instead. The copy is kept honest by
`test_the_resume_block_still_looks_like_the_tested_logic`.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SRC = (ROOT / "scripts" / "run_jev_qlora.py").read_text(encoding="utf-8")


def completed_seeds(out_csv, preds_csv, epochs_csv, ckpt_dir):
    """The runner's rule: a seed is done only where all three tables and its adapter exist."""
    have = [pd.read_csv(p) if os.path.exists(p) else None for p in (out_csv, preds_csv, epochs_csv)]
    if not all(h is not None for h in have):
        return set()
    return {int(s) for s in set.intersection(*(set(h["seed"].unique()) for h in have))
            if os.path.isdir(f"{ckpt_dir}/seed{s}")}


def _write(tmp_path, metric_seeds, pred_seeds, epoch_seeds, adapter_seeds):
    for name, seeds in (("tg2", metric_seeds), ("preds", pred_seeds), ("epochs", epoch_seeds)):
        pd.DataFrame({"seed": list(seeds), "x": 1.0}).to_csv(tmp_path / f"{name}.csv", index=False)
    for s in adapter_seeds:
        (tmp_path / "ckpt" / f"seed{s}").mkdir(parents=True, exist_ok=True)
    (tmp_path / "ckpt").mkdir(exist_ok=True)
    return completed_seeds(*(str(tmp_path / f"{n}.csv") for n in ("tg2", "preds", "epochs")),
                           str(tmp_path / "ckpt"))


def test_a_seed_missing_from_any_table_is_retrained(tmp_path):
    # The dangerous direction: counting seed 3 as done when its predictions were never written
    # would leave a hole no later analysis could detect.
    assert _write(tmp_path, [0, 1, 2, 3], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 3]) == {0, 1, 2}


def test_a_seed_without_its_adapter_is_retrained(tmp_path):
    # The adapter is a deliverable of the brief, so a seed whose adapter never got written is not
    # complete even though its numbers are all present.
    assert _write(tmp_path, [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1]) == {0, 1}


def test_nothing_is_skipped_when_a_table_is_absent(tmp_path):
    (tmp_path / "ckpt").mkdir()
    pd.DataFrame({"seed": [0, 1], "x": 1.0}).to_csv(tmp_path / "tg2.csv", index=False)
    assert completed_seeds(str(tmp_path / "tg2.csv"), str(tmp_path / "missing_preds.csv"),
                           str(tmp_path / "missing_epochs.csv"), str(tmp_path / "ckpt")) == set()


def test_a_fresh_tag_resumes_nothing(tmp_path):
    (tmp_path / "ckpt").mkdir()
    assert completed_seeds(*(str(tmp_path / f"{n}.csv") for n in ("a", "b", "c")),
                           str(tmp_path / "ckpt")) == set()


@pytest.mark.skipif(not (RESULTS / "jev_qlora_tg2_tg2v2_det20.csv").exists(),
                    reason="the det20 arm has not been run here")
def test_the_interrupted_det20_run_resumes_exactly_the_missing_seeds():
    """The real case: a reboot killed the 20-seed run partway, and resuming must re-run precisely
    the seeds that are absent -- no fewer (a hole) and no more (duplicated training)."""
    done = completed_seeds(str(RESULTS / "jev_qlora_tg2_tg2v2_det20.csv"),
                           str(RESULTS / "jev_qlora_preds_tg2v2_det20.csv"),
                           str(RESULTS / "jev_qlora_epochs_tg2v2_det20.csv"),
                           str(ROOT / "checkpoints" / "jev_qlora_tg2v2_det20"))
    assert done, "no seed of the det20 arm looks complete"
    assert done == set(range(len(done))), f"the completed seeds are not a prefix: {sorted(done)}"
    assert set(range(20)) - done == set(range(len(done), 20))


def test_the_resume_block_still_looks_like_the_tested_logic():
    """These tests exercise a copy of the runner's set algebra, so they are only evidence while
    the runner still computes it the same way."""
    assert "set.intersection(*(set(h[\"seed\"].unique()) for h in have))" in SRC
    assert 'os.path.isdir(f"{ckpt_dir}/seed{s}")' in SRC
    assert "if seed in done:" in SRC and "continue" in SRC


def test_the_provenance_sidecar_appends_rather_than_overwrites():
    """A resumed run must not erase the record of the invocation that produced the seeds it keeps."""
    assert "prior" in SRC and "isinstance(prior, dict)" in SRC, \
        "the provenance sidecar no longer preserves earlier invocations"
