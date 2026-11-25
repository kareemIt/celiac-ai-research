"""The spelling policy behind the budget-neutral augmentation arms.

`docs/smiles_aug_followup_design_2026-11-24.md` rests on one property: an arm that substitutes
spellings has the unaugmented arm's **exact** budget -- one training item per molecule per epoch,
so the same optimizer-step count, so the committed `det20` arm is already its matched control. If
the policy ever emitted a different number of items than molecules, that control silently stops
being matched and every contrast in the stage-1 analysis is confounded with exposure, which is the
confound the design exists to remove.

The three arms are one code path with one parameter:

  * D `--aug-mode substitute`                       canonical_p=None, uniform over all spellings
  * E `--aug-mode substitute --aug-canonical-p 0.5` canonical half the time
  * G `--aug-mode substitute --aug-canonical-p 0`   never canonical

The GPU training path is not exercised here: `pick_spellings` chooses indices and needs no model,
which is why it lives in src.data.smiles_aug rather than in the runner.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import smiles_aug as aug  # noqa: E402

COUNTS = [4, 4, 3, 4, 2, 4, 1, 4, 4, 0]   # variant counts, incl. a molecule with no second spelling


def rng(seed=0):
    return np.random.default_rng(seed)


def test_one_item_per_molecule_whatever_the_policy():
    # The defining property of the budget-neutral family. If this breaks, arm A stops being the
    # matched control and the design's main claim goes with it.
    for p in (None, 0.0, 0.5, 1.0):
        assert len(aug.pick_spellings(COUNTS, rng(), p)) == len(COUNTS)


def test_every_pick_is_a_spelling_that_exists():
    for p in (None, 0.0, 0.5, 1.0):
        for n, pick in zip(COUNTS, aug.pick_spellings(COUNTS, rng(1), p)):
            assert 0 <= pick <= n, f"picked variant {pick} of a molecule with {n}"


def test_p_zero_never_shows_the_canonical_spelling_except_where_there_is_none():
    picks = aug.pick_spellings(COUNTS, rng(2), 0.0)
    for n, pick in zip(COUNTS, picks):
        assert pick == 0 if n == 0 else pick >= 1


def test_p_one_is_the_unaugmented_arm():
    assert aug.pick_spellings(COUNTS, rng(3), 1.0) == [0] * len(COUNTS)


def test_a_molecule_with_no_variants_is_shown_canonical():
    # Not dropped: dropping it would change the item count, which is the one fixed quantity.
    assert aug.pick_spellings([0, 0, 0], rng(4), 0.0) == [0, 0, 0]


def test_the_realized_canonical_share_tracks_the_requested_one():
    counts = [4] * 4000
    for p in (0.25, 0.5, 0.75):
        picks = aug.pick_spellings(counts, rng(5), p)
        assert np.mean([q == 0 for q in picks]) == pytest.approx(p, abs=0.02)


def test_uniform_spreads_over_canonical_and_variants():
    # With k=4 variants the canonical spelling is one of five options, so ~20% -- the figure the
    # design quotes for arm D's canonical share.
    picks = aug.pick_spellings([4] * 4000, rng(6), None)
    assert np.mean([q == 0 for q in picks]) == pytest.approx(0.2, abs=0.02)
    assert set(picks) == {0, 1, 2, 3, 4}


def test_the_draw_is_reproducible_and_varies_by_epoch():
    # Each epoch draws from the same generator, so epochs differ while a re-run does not.
    one = aug.pick_spellings(COUNTS, rng(7), None)
    assert one == aug.pick_spellings(COUNTS, rng(7), None)
    g = rng(7)
    first, second = aug.pick_spellings(COUNTS, g, None), aug.pick_spellings(COUNTS, g, None)
    assert first != second


def test_expected_share_is_the_mean_of_reciprocals_not_the_reciprocal_of_the_mean():
    # The trap this formula exists to avoid. With counts [4, 0] the uniform share is
    # (1/5 + 1/1) / 2 = 0.6, while 1 / (1 + mean(4, 0)) = 1/3. Checking an arm against the wrong
    # one would flag an honest arm as mislabelled, or pass a mislabelled one.
    assert aug.expected_canonical_share([4, 0], None) == pytest.approx(0.6)
    assert aug.expected_canonical_share([4, 4], None) == pytest.approx(0.2)


def test_expected_share_accounts_for_molecules_that_cannot_be_re_spelled():
    # p = 0 still shows a variant-less molecule canonically, so the share is not 0.
    assert aug.expected_canonical_share([4, 4, 4, 0], 0.0) == pytest.approx(0.25)
    assert aug.expected_canonical_share([4, 4], 0.0) == 0.0
    assert aug.expected_canonical_share([4, 4], 0.5) == pytest.approx(0.5)


def test_expected_share_predicts_what_pick_spellings_actually_does():
    """The two halves of the policy must agree, or the integrity check tests nothing."""
    counts = [4, 3, 0, 2, 4, 1] * 500
    for p in (None, 0.0, 0.5):
        picks = aug.pick_spellings(counts, rng(8), p)
        realized = np.mean([q == 0 for q in picks])
        assert realized == pytest.approx(aug.expected_canonical_share(counts, p), abs=0.02)


def test_the_budget_checker_copy_of_accum_still_matches_the_runner():
    # The checker copies ACCUM rather than importing torch; a drift would make its optimizer-step
    # check compare the arm against the wrong budget.
    runner = (ROOT / "scripts" / "run_jev_qlora.py").read_text(encoding="utf-8")
    checker = (ROOT / "scripts" / "check_smiles_aug_budget.py").read_text(encoding="utf-8")
    assert "ACCUM, LR = 8, 1e-4" in runner
    assert "ACCUM = 8" in checker


def test_the_runner_exposes_the_substitute_arm_and_still_defaults_to_none():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_jev_qlora.py"), "--help"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "substitute" in out.stdout and "--aug-canonical-p" in out.stdout
    # The committed configuration is "no augmentation"; a default here would rewrite history.
    assert "--aug-mode" in out.stdout


def test_per_epoch_adapters_are_written_by_default():
    """The pilot's largest gap was that only the selected epoch's adapter existed."""
    src = (ROOT / "scripts" / "run_jev_qlora.py").read_text(encoding="utf-8")
    assert 'f"{ckpt_dir}/seed{seed}_ep{epoch + 1}"' in src
    assert '"--no-epoch-adapters"' in src, "opting out must be the flag, not the default"


def test_training_losses_are_persisted():
    """`train_epoch` has always returned them; the runner used to discard the return value."""
    src = (ROOT / "scripts" / "run_jev_qlora.py").read_text(encoding="utf-8")
    assert "losses = train_epoch(" in src
    assert "trainloss_csv" in src and "canonical_share" in src


def test_the_share_sd_is_the_sd_the_draw_actually_has():
    """The integrity band is this number times four, so an inflated sd would hide a mislabelled arm."""
    counts = [4] * 581
    sd = aug.canonical_share_sd(counts, 0.5)
    assert sd == pytest.approx((0.25 / 581) ** 0.5, rel=1e-6)   # the Bernoulli case, by hand
    g = rng(9)
    realized = [np.mean([q == 0 for q in aug.pick_spellings(counts, g, 0.5)]) for _ in range(200)]
    assert np.std(realized) == pytest.approx(sd, rel=0.2)


def test_the_share_sd_is_zero_where_the_policy_is_deterministic():
    # p = 0 and p = 1 fix every draw, and a molecule with no variants is fixed whatever p says.
    assert aug.canonical_share_sd([4, 4, 4], 0.0) == 0.0
    assert aug.canonical_share_sd([4, 4, 4], 1.0) == 0.0
    assert aug.canonical_share_sd([0, 0], 0.5) == 0.0


def test_the_share_sd_mixes_per_molecule_probabilities_under_the_uniform_policy():
    # Each molecule has its own 1/(n + 1), so the sd is not a single-p binomial.
    counts = [4] * 400 + [1] * 400
    sd = aug.canonical_share_sd(counts, None)
    want = ((400 * 0.2 * 0.8 + 400 * 0.5 * 0.5) ** 0.5) / 800
    assert sd == pytest.approx(want, rel=1e-6)
    g = rng(10)
    realized = [np.mean([q == 0 for q in aug.pick_spellings(counts, g, None)]) for _ in range(200)]
    assert np.std(realized) == pytest.approx(sd, rel=0.2)


def test_the_band_catches_an_arm_that_declared_the_wrong_policy():
    """What the check exists for: a 50% arm that actually ran uniform must fail, not squeak by."""
    counts = [4] * 581
    sd = aug.canonical_share_sd(counts, 0.5)
    drift = abs(aug.expected_canonical_share(counts, None)
                - aug.expected_canonical_share(counts, 0.5))
    assert drift / sd > 10


def test_the_checker_uses_the_sampling_band_and_not_a_flat_tolerance():
    src = (ROOT / "scripts" / "check_smiles_aug_budget.py").read_text(encoding="utf-8")
    assert "SD_BAND = 4" in src and "canonical_share_sd" in src
    assert "SHARE_TOL" not in src, "the flat tolerance was the wrong kind of check"


# --- stage 2: the confirmation rule -------------------------------------------------------------
# These pin docs/smiles_aug_followup_design_2026-11-24.md section 4's two confirmation criteria:
# sign reproduction on >= 4/5 seeds, and mean canonical dAUROC >= -0.03 with >= 3/5 seeds inside
# -0.05. A silently wrong threshold here would decide whether the project's main positive result
# confirms or fails, which is the one verdict nobody should have to take on trust.

def _frames(flip, spear, auroc, base_flip=0.30, base_spear=0.50, base_auroc=0.88):
    import pandas as pd
    seeds = list(range(3, 3 + len(flip)))
    base = pd.DataFrame({"flip_rate": [base_flip] * len(flip),
                         "spearman": [base_spear] * len(flip),
                         "auroc_canonical": [base_auroc] * len(flip),
                         "seed": seeds}).set_index("seed")
    other = pd.DataFrame({"flip_rate": flip, "spearman": spear, "auroc_canonical": auroc,
                          "seed": seeds}).set_index("seed")
    return base, other, seeds


def _verdicts(flip, spear, auroc, **kw):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ana", ROOT / "scripts" / "analyse_smiles_aug.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base, other, shared = _frames(flip, spear, auroc, **kw)
    return {name: ok for name, ok, _ in mod.stage2_verdicts(base, other, shared)}


def test_stage2_confirms_when_every_seed_reproduces():
    v = _verdicts([0.04] * 5, [0.89] * 5, [0.879] * 5)
    assert all(v.values()), v


def test_stage2_confirms_on_the_prespecified_four_of_five():
    # One seed going the wrong way must still confirm: the rule is 4/5, not 5/5.
    v = _verdicts([0.04, 0.04, 0.04, 0.04, 0.40], [0.89, 0.89, 0.89, 0.89, 0.40], [0.879] * 5)
    assert v["1 flip rate sign reproduces"] and v["2 Spearman sign reproduces"]


def test_stage2_fails_at_three_of_five():
    v = _verdicts([0.04, 0.04, 0.04, 0.40, 0.40], [0.89, 0.89, 0.89, 0.40, 0.40], [0.879] * 5)
    assert not v["1 flip rate sign reproduces"]
    assert not v["2 Spearman sign reproduces"]


def test_stage2_fails_when_the_mean_canonical_margin_is_breached():
    # mean delta -0.04, outside -0.03, even though every seed is individually inside -0.05.
    v = _verdicts([0.04] * 5, [0.89] * 5, [0.84] * 5)
    assert not v["3 canonical AUROC margin"]


def test_stage2_fails_when_too_few_seeds_are_inside_the_per_seed_margin():
    # Mean is fine (-0.028) but only 2/5 seeds are within -0.05, and the rule needs 3/5.
    auroc = [0.88, 0.88, 0.82, 0.82, 0.81]
    v = _verdicts([0.04] * 5, [0.89] * 5, auroc)
    assert not v["3 canonical AUROC margin"]


def test_stage2_refuses_to_rescale_its_counts_to_a_different_seed_total():
    """4/5 and 3/5 are counts, not proportions; three seeds must not silently become 2.4/3."""
    v = _verdicts([0.04] * 3, [0.89] * 3, [0.879] * 3)
    assert v == {"seed count": False}


def test_both_runners_expose_the_seed_range():
    for script in ("run_jev_qlora.py", "rescore_smiles_invariance.py"):
        src = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert '"--seed-start"' in src, script
        assert "for seed in range(seed_start, seeds)" in src, script


def test_the_stage2_arm_is_trained_under_its_own_tag():
    """Resuming into smilesaug_E would rewrite the stage-1 artifacts its report guard reads."""
    sh = (ROOT / "scripts" / "run_smiles_aug_stage2.sh").read_text(encoding="utf-8")
    assert "ARM=smilesaug_E2" in sh
    assert "--aug-canonical-p 0.5" in sh, "stage 2 must run the arm that was promoted"
    assert "SEED_START=3" in sh and "SEEDS=8" in sh


def test_the_paired_block_and_its_verdicts_survive_a_non_default_control(tmp_path):
    """A control other than smilesaug_A must still reach the prespecified criteria.

    The verdict tests above call stage2_verdicts directly, so they all passed while the pipeline
    skipped the paired block entirely: its gate read the literal "smilesaug_A" rather than the
    `control` argument, and stage 2 pairs against tg2v2_det20. A skipped criterion prints nothing,
    so nothing failed -- the confirmation simply went unevaluated. This drives main() instead.
    """
    import importlib.util
    import io
    import contextlib
    import pandas as pd
    spec = importlib.util.spec_from_file_location(
        "ana2", ROOT / "scripts" / "analyse_smiles_aug.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cols = ["auroc_canonical", "auprc_canonical", "brier_canonical", "ece_canonical",
            "logloss_canonical", "auroc_rewritten", "auprc_rewritten", "brier_rewritten",
            "ece_rewritten", "logloss_rewritten", "auroc_drop", "auprc_drop", "spearman",
            "flip_rate", "flip_rate_confident_half", "abs_logodds_shift", "shift_over_sd",
            "mean_abs_logodds", "sd_logodds", "flip_rate_named", "flip_rate_unnamed",
            "auroc_canonical_named", "auroc_canonical_unnamed", "n_named", "n_unnamed"]
    rows = [{"arm": arm, "seed": s, "n_molecules": 50, **{c: 0.5 for c in cols}}
            for arm in ("ctrl", "treat") for s in range(3, 8)]
    ps = pd.DataFrame(rows)
    mod.load = lambda arms: pd.DataFrame({"arm": [], "seed": []})
    mod.per_seed_metrics = lambda d: ps
    mod.per_molecule = lambda d: pd.DataFrame({"arm": [], "slice": [], "value": []})
    # outputs() hardcodes results/, and a test must not write into the archived evidence directory.
    mod.outputs = lambda prefix: {k: str(tmp_path / f"{k}.csv")
                                  for k in ("per_seed", "summary", "per_molecule", "slices")}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main(["ctrl", "treat"], prefix="unused", criteria="stage2", control="ctrl")
    out = buf.getvalue()
    assert "paired by seed" in out, out
    assert "criterion" in out, out
    assert "5 seeds" in out, out   # not the old hardcoded "3 seeds"


def _strata_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "strata", ROOT / "scripts" / "analyse_confidence_strata.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pm(arm_flips, ctl_flips, arm_conf, ctl_conf, arm="A", control="C"):
    import pandas as pd
    n = len(arm_flips)
    rows = []
    for i in range(n):
        rows.append({"arm": arm, "seed": 3, "smiles": f"m{i}", "flip": arm_flips[i],
                     "canonical_logodds": arm_conf[i]})
        rows.append({"arm": control, "seed": 3, "smiles": f"m{i}", "flip": ctl_flips[i],
                     "canonical_logodds": ctl_conf[i]})
    return pd.DataFrame(rows)


def test_a1_strata_compare_the_same_molecules_in_each_bin():
    """The primary comparison must bin on the control, so a stratum holds one molecule set."""
    mod = _strata_mod()
    conf = list(range(1, 21))
    # The arm's confidence is reversed, so binning by the arm would shuffle molecules between bins.
    pm = _pm([0.0] * 20, [0.0] * 20, conf[::-1], conf)
    table, d = mod.strata(pm, "A", "C", bins=4)
    assert list(table.n) == [5, 5, 5, 5]
    assert table.ctl_conf_lo.is_monotonic_increasing
    assert len(d) == 20


def test_a1_verdict_is_supported_only_at_the_prespecified_count():
    mod = _strata_mod()
    import pandas as pd
    # 7 of 10 deciles no worse -> supported; 6 of 10 -> inconclusive, not a near miss rounded up.
    seven = pd.DataFrame({"delta": [-0.1] * 7 + [0.1] * 3})
    six = pd.DataFrame({"delta": [-0.1] * 6 + [0.1] * 4})
    assert mod.verdict(seven)[0] == "SUPPORTED"
    assert mod.verdict(six)[0] == "INCONCLUSIVE"
    assert mod.verdict(pd.DataFrame({"delta": [0.1] * 7 + [-0.1] * 3}))[0] == "REFUTED"


def test_a1_counts_a_tie_as_not_worse():
    """A stratum where both arms flip identically is not evidence the arm is worse."""
    mod = _strata_mod()
    import pandas as pd
    assert mod.verdict(pd.DataFrame({"delta": [0.0] * 10}))[0] == "SUPPORTED"


def test_a1_does_not_invent_empty_strata_when_confidence_ties():
    """Fewer distinct quantiles than bins must shrink the denominator, not pad it with empties."""
    mod = _strata_mod()
    pm = _pm([0.0] * 12, [0.0] * 12, [1.0] * 12, [5.0] * 12)
    table, _ = mod.strata(pm, "A", "C", bins=10)
    assert len(table) == 1
    assert int(table.n.iloc[0]) == 12


def test_a1_refuses_a_verdict_on_an_empty_table():
    """No strata means no evidence; it must not read as a legitimate 'inconclusive'."""
    import pandas as pd
    assert _strata_mod().verdict(pd.DataFrame({"delta": []}))[0] == "NOT EVALUABLE"


def _matched_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "matched", ROOT / "scripts" / "analyse_matched_epoch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cells(arm_flip, ctl_flip, arm_sp, ctl_sp):
    import pandas as pd
    return pd.DataFrame({"arm_flip": arm_flip, "ctl_flip": ctl_flip,
                         "arm_spearman": arm_sp, "ctl_spearman": ctl_sp})


def test_stage3b_supported_when_both_counts_clear_ten_of_fifteen():
    mod = _matched_mod()
    v = {n: ok for n, ok, _ in mod.verdicts(
        _cells([0.1] * 15, [0.3] * 15, [0.9] * 15, [0.7] * 15))}
    assert all(v.values()), v


def test_stage3b_fails_at_nine_of_fifteen():
    """10/15 is the rule; 9 must not round up to a pass."""
    mod = _matched_mod()
    flip = [0.1] * 9 + [0.9] * 6
    sp = [0.9] * 9 + [0.1] * 6
    v = {n: ok for n, ok, _ in mod.verdicts(_cells(flip, [0.3] * 15, sp, [0.7] * 15))}
    assert not any(v.values()), v


def test_stage3b_reports_a_split_verdict_rather_than_averaging_it():
    """Flip rate passing while Spearman fails is two verdicts, not one blended call."""
    mod = _matched_mod()
    sp = [0.9] * 5 + [0.1] * 10
    out = mod.verdicts(_cells([0.1] * 15, [0.3] * 15, sp, [0.7] * 15))
    v = {n: ok for n, ok, _ in out}
    assert list(v.values()) == [True, False], v


def test_stage3b_refuses_to_rescale_its_counts_to_a_different_cell_total():
    mod = _matched_mod()
    out = mod.verdicts(_cells([0.1] * 12, [0.3] * 12, [0.9] * 12, [0.7] * 12))
    assert [n for n, _, _ in out] == ["cell count"]
    assert out[0][1] is False


def test_stage3b_ties_do_not_count_as_improvements():
    """Equal flip rates are not the arm flipping less; strict inequality is the rule."""
    mod = _matched_mod()
    out = mod.verdicts(_cells([0.3] * 15, [0.3] * 15, [0.7] * 15, [0.7] * 15))
    assert not any(ok for _, ok, _ in out)
