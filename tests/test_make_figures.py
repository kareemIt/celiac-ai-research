"""The figure script is the one piece of the pipeline nothing else runs.

It sat broken for ten days -- the two figures added on 2026-11-13 were defined below the
`__main__` block, so every invocation died with NameError before writing anything, and the files
on disk quietly stayed at their 2026-11-03 versions. Nothing failed, because nothing called it.

These tests call it. They also pin the two input choices that would silently reintroduce a
withdrawn number or an incomparable one into a headline figure.
"""
import io
import os

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from scripts import make_figures as mf

FIGURES = [mf.fig_similarity, mf.fig_models, mf.fig_conformal, mf.fig_selective,
           mf.fig_forgetting, mf.fig_rank_distribution, mf.fig_paired_differences]


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(mf, "OUT", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("fn", FIGURES, ids=lambda f: f.__name__)
def test_every_figure_draws(fn, out_dir):
    """Each figure runs on the committed tables and writes both formats."""
    fn()
    written = {p.suffix for p in out_dir.iterdir()}
    assert written == {".png", ".pdf"}, f"{fn.__name__} wrote {written}"
    assert all(p.stat().st_size > 0 for p in out_dir.iterdir())


def test_main_runs_every_figure():
    """The NameError guard: the entry point must reference figures that exist, in a runnable order."""
    src = io.open(mf.__file__, encoding="utf-8").read()
    body = src[src.index('if __name__ == "__main__":'):]
    for fn in FIGURES:
        assert fn.__name__ in body, f"{fn.__name__} is not in the entry point"
        assert src.index(f"def {fn.__name__}") < src.index('if __name__ == "__main__":'), (
            f"{fn.__name__} is defined after __main__, so running the script raises NameError")


def test_model_comparison_does_not_read_the_superseded_qwen_draw():
    """results/jev_qlora_tg2_combined.csv is one nondeterministic draw, replaced by the det20 arm."""
    src = io.open(mf.__file__, encoding="utf-8").read()
    code = src[src.index("def fig_models"):src.index("def fig_conformal")]
    assert "jev_qlora_tg2_combined" not in code
    assert "jev_qlora_tg2_tg2v2_det20" in code


def test_figure_2_never_reads_the_incomparable_ensemble_file():
    """uncertainty_ensemble_tg2v2.csv is a different split construction, not a different seed set.

    run_uncertainty.py re-derives its scaffold split; run_sota.py reads the committed one. The two
    disagree by 0.044 of AUROC on random forest alone, so the first file's rows can never share an
    axis with the second's. The ensemble that figure 2 plots was re-run onto the frozen folds.
    """
    pd = pytest.importorskip("pandas")
    for f in ("results/sota_tg2v2.csv", "results/uncertainty_ensemble_tg2v2.csv"):
        if not os.path.exists(f):
            pytest.skip(f"{f} not present")
    s = pd.read_csv("results/sota_tg2v2.csv")
    e = pd.read_csv("results/uncertainty_ensemble_tg2v2.csv")
    sr = s[(s.split == "scaffold") & (s.model == "rf")].set_index("seed").auroc.sort_index()
    er = e[(e.split == "scaffold") & (e.model == "rf")].set_index("seed").auroc.sort_index()
    a, b = sr.align(er, join="inner")
    assert len(a) and not (a - b).abs().lt(1e-9).all(), (
        "the two files now agree on rf; this test's premise is gone and figure 2 can be revisited")

    src = io.open(mf.__file__, encoding="utf-8").read()
    code = src[src.index("def fig_models"):src.index("def fig_conformal")]
    body = code.split('"""')[2]
    assert "uncertainty_ensemble" not in body, "fig_models reads the incomparable ensemble file"


def test_ensemble_sits_on_the_same_folds_as_the_other_entrants():
    """It is in sota_tg2v2.csv, on 20 seeds, with the same test folds as every other model."""
    pd = pytest.importorskip("pandas")
    if not os.path.exists("results/sota_tg2v2.csv"):
        pytest.skip("results/sota_tg2v2.csv not present")
    s = pd.read_csv("results/sota_tg2v2.csv")
    s = s[s.split == "scaffold"]
    assert (s.model == "ensemble").sum() == 20
    sizes = s.pivot_table(index="seed", columns="model", values="n_test")
    assert (sizes.nunique(axis=1) == 1).all(), "entrants disagree on fold size for some seed"


def test_ensemble_is_the_mean_of_its_three_members():
    """Not a separately configured model: the stored rows must reproduce from the members' rows."""
    pd = pytest.importorskip("pandas")
    if not os.path.exists("results/sota_preds_tg2v2.csv"):
        pytest.skip("results/sota_preds_tg2v2.csv not present")
    d = pd.read_csv("results/sota_preds_tg2v2.csv")
    d = d[d.split == "scaffold"]
    w = d.pivot_table(index=["seed", "smiles"], columns="model", values="p")
    members = [m for m in ("logreg", "rf", "xgb") if m in w]
    assert len(members) == 3 and "ensemble" in w
    gap = (w[members].mean(axis=1) - w["ensemble"]).abs()
    assert len(gap) > 1000 and gap.max() < 1e-9, f"worst gap {gap.max()}"
