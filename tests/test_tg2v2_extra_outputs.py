"""A merged (`--extra`) run of analyse_tg2v2.py must not write the sweep's own output files.

results/tg2v2_ranking.csv and results/tg2v2_paired.csv are committed and describe exactly the ten
entrants run_sota.py ran; check_paper.py reads the AUROC means out of them. An entrant merged in
from elsewhere has its own fold count, so a merged run belongs in its own files.
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SWEEP_OUT = ("results/tg2v2_ranking.csv", "results/tg2v2_paired.csv")


def run(*args):
    r = subprocess.run([sys.executable, "scripts/analyse_tg2v2.py", *args],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


def test_merged_run_leaves_the_sweeps_own_files_untouched():
    extra = ROOT / "results" / "jev_qlora_tg2_tg2v2.csv"
    if not extra.exists():
        import pytest
        pytest.skip("the corrected-set QLoRA fit has not been run here")
    before = {p: (ROOT / p).read_bytes() for p in SWEEP_OUT}
    out = run("--metric", "auprc", "--extra", "results/jev_qlora_tg2_tg2v2.csv")
    for p, b in before.items():
        assert (ROOT / p).read_bytes() == b, f"{p} was overwritten by a merged run"
    assert "tg2v2_ranking_auprc_with_extra.csv" in out
    merged = pd.read_csv(ROOT / "results" / "tg2v2_ranking_auprc_with_extra.csv")
    assert "jev_qlora_kl0" in set(merged.model)
    # The merged entrant has fewer folds, so the printed means are not a like-for-like ranking.
    assert "WARNING: not a like-for-like ranking" in out
