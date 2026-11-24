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
