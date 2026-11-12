"""No script may ask the TG2 loader for a molecule set without saying which one it means.

`tg2.BLANK_DEFAULT` became "exact" when the blank-qualifier defect was fixed
(docs/label_policy_fix_2026-11-11.md), which took the TG2 set from 631 molecules to 720. Every
committed file in results/ holds the 631. So any call site that inherits the default now computes
on 720 molecules and, in about thirty scripts, writes the answer into a file describing the 631 --
silently, with no error and no visible change but the numbers. docs/tg2v2_sweep_2026-11-11.md §6
named that as the open risk the sweep exposed; this is the gate that closes it.

The rule is mechanical and checked by reading the source, not by running it: every call to
tg2.combined / tg2.classification / tg2.regression outside the loader passes `blank_qualifier`
explicitly. A script may pass a literal, or `tg2.policy_for(target)` where it has a target to key
on. Tests and the audit scripts that exist precisely to compare the two policies are exempt by
path, and the exemption list is asserted to be exactly what it claims.

If this fails on a new script, the fix is one keyword argument, and the thing to think about first
is which output files that script writes.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDED = {"combined", "classification", "regression"}

# The one path whose job is to compare the policies against each other, so it passes both by
# construction and a single pinned policy would defeat it. `compare_label_policy.py` is *not* here:
# it compares our labels to Wichka & Lai's, under one policy of ours at a time.
EXEMPT = {"scripts/audit_label_policy_fix.py"}


def call_sites():
    """Every tg2.<guarded>(...) call in scripts/ and src/, with its file, line and keywords."""
    for path in sorted(list((ROOT / "scripts").rglob("*.py")) + list((ROOT / "src").rglob("*.py"))):
        rel = path.relative_to(ROOT).as_posix()
        if rel == "src/data/tg2.py":          # the loader defines the default; it may use it
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in GUARDED:
                continue
            owner = node.func.value
            if not (isinstance(owner, ast.Name) and owner.id == "tg2"):
                continue
            yield rel, node.lineno, {kw.arg for kw in node.keywords}


def test_there_are_call_sites_to_check():
    """A collector that silently finds nothing would make every assertion below vacuous."""
    assert sum(1 for _ in call_sites()) >= 25


@pytest.mark.parametrize("rel,lineno,kwargs", list(call_sites()),
                         ids=lambda v: str(v) if not isinstance(v, set) else "")
def test_every_call_site_pins_a_label_policy(rel, lineno, kwargs):
    if rel in EXEMPT:
        return
    assert "blank_qualifier" in kwargs, (
        f"{rel}:{lineno} inherits tg2.BLANK_DEFAULT (now 'exact', 720 molecules). Pass "
        f"blank_qualifier= explicitly -- a literal, or tg2.policy_for(target) -- and check which "
        f"results/ files this script writes before choosing."
    )


def test_the_exemptions_are_the_policy_comparison_scripts_and_still_exist():
    for rel in EXEMPT:
        assert (ROOT / rel).exists(), f"stale exemption: {rel}"
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert '"drop"' in src and '"exact"' in src, (
            f"{rel} is exempt because it compares both policies; it no longer names both")


def test_policy_for_maps_the_two_targets_and_refuses_anything_else():
    tg2 = pytest.importorskip("src.data.tg2")
    assert tg2.policy_for("tg2") == "drop"
    assert tg2.policy_for("tg2v2") == "exact"
    with pytest.raises(ValueError, match="no label policy"):
        tg2.policy_for("tg2v3")


def test_require_tag_refuses_a_corrected_run_that_would_write_the_committed_paths():
    tg2 = pytest.importorskip("src.data.tg2")
    assert tg2.require_tag("drop", None) == "drop"        # the v1 run needs no tag
    assert tg2.require_tag("exact", "tg2v2") == "exact"   # tagged: its own output files
    with pytest.raises(SystemExit, match="720-molecule"):
        tg2.require_tag("exact", None)


def test_a_tagged_probe_run_cannot_write_the_committed_score_cache_or_output():
    """With require_tag forcing a tag for the corrected policy, `paths` must then separate both
    files -- otherwise the two guards together still leave the committed files reachable."""
    from scripts import run_jev_probe
    scores, probe = run_jev_probe.paths("tg2v2")
    assert (scores, probe) != run_jev_probe.paths(None)
    assert scores.endswith("_tg2v2.csv") and probe.endswith("_tg2v2.csv")


def test_the_qlora_baseline_comparison_is_skipped_by_policy_not_by_a_flag():
    """The comparison reads 631-molecule files. Relying on the operator to pass --no-compare is
    the silent-mixing hazard; it must key off the policy itself."""
    import inspect

    from scripts import run_jev_qlora
    src = inspect.getsource(run_jev_qlora.main)
    guard = 'if policy != "drop":'
    assert guard in src, "the corrected-policy guard on the baseline comparison is gone"
    assert src.index(guard) < src.index("if not compare:"), (
        "the policy guard must come before the --no-compare guard, or a corrected run with "
        "compare=True still prints a 631-molecule comparison")


def test_the_two_policies_still_differ_by_the_documented_molecule_counts():
    """The gate above is only worth having while the policies really do select different sets."""
    tg2 = pytest.importorskip("src.data.tg2")
    counts = {p: len(tg2.combined("classification", blank_qualifier=p)) for p in ("drop", "exact")}
    assert counts == {"drop": 631, "exact": 720}
