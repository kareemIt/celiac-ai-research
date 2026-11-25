"""Does every count in the Stage D2 report still match the data it came from?

Same contract as scripts/check_paper.py and scripts/check_discovery_report.py, pointed at
docs/discovery_stage_d2_2026-11-25.md. The Stage D2 argument is almost entirely counts, and the
stage itself produced three different "new molecule" totals under three identity rules -- which is
exactly the kind of drift a guard exists to catch.

Only recomputable numbers are checked. Figures from publications, patents, clinical trials or
vendor pages are cited in the report and are not in any file here; they are marked in the report
instead.

Usage: python scripts/check_stage_d2_report.py
"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from check_paper import locate  # noqa: E402

REPORT = "docs/discovery_stage_d2_2026-11-25.md"
STRUCT = "data/discovery/processed/tg2_discovery_v2_structures.csv"
MEAS = "data/discovery/processed/tg2_discovery_v2_measurements.csv"


def claims():
    out = []
    rec = pd.read_csv("results/discovery_reconciliation.csv").set_index("quantity")["count"]
    for q, label in (("committed rows (tg2v2 classification table)", "committed rows"),
                     ("committed structures", "committed structures"),
                     ("committed constitutions", "committed constitutions"),
                     ("committed flat SMILES", "committed flat"),
                     ("discovery structures (human TG2)", "discovery structures"),
                     ("discovery constitutions (human TG2)", "discovery constitutions"),
                     ("shared structures", "shared structures"),
                     ("new structures", "new structures"),
                     ("new structures, flat-matched", "new flat-matched"),
                     ("committed structures absent from the discovery pull", "not re-found"),
                     ("discovery measurements (human TG2)", "discovery measurements")):
        if q in rec.index:
            out.append((label, int(rec[q]), 0))

    ident = pd.read_csv("results/discovery_identity.csv").set_index("target")
    t = ident.loc["tgm2"]
    for col, label in (("tier_fully_specified", "tier fully specified"),
                       ("tier_achiral", "tier achiral"),
                       ("tier_unspecified", "tier unspecified"),
                       ("tier_partially_specified", "tier partially specified"),
                       ("rel_genuine_stereoisomers", "genuine stereoisomer groups"),
                       ("rel_stereo_refinement", "stereo refinement groups"),
                       ("duplicate_across_sources", "duplicate across sources"),
                       ("with_conflict", "structures with a conflict")):
        out.append((label, int(t[col]), 0))

    ep = pd.read_csv("results/discovery_endpoints.csv")
    e = ep[ep.target == "tgm2"].set_index("endpoint")
    for name in ("IC50", "Ki", "Kinact", "Ratio", "Kd"):
        if name in e.index:
            r = e.loc[name]
            out.append((f"{name} structures", int(r.structures), 0))
            out.append((f"{name} exact structures", int(r.exact_structures), 0))
            out.append((f"{name} new vs 720", int(r.new_structures_vs_720), 0))
            out.append((f"{name} references", int(r.references), 0))

    sel = "results/discovery_benchmark_selectivity.csv"
    if os.path.exists(sel):
        s = pd.read_csv(sel)
        for fam, ep_ in (("f13a1", "IC50"), ("tgm1", "IC50"), ("tgm3", "IC50")):
            r = s[(s.family_target == fam) & (s.endpoint == ep_)]
            if len(r):
                out.append((f"{fam} {ep_} pairs", int(r.paired_structures.iloc[0]), 0))

    dom = "results/discovery_domain_summary.csv"
    if os.path.exists(dom):
        d = pd.read_csv(dom).set_index("descriptor")
        for desc in ("atom_pair_2048", "maccs_166"):
            if desc in d.index:
                out.append((f"{desc} inside", int(d.loc[desc].inside_this), 0))
                out.append((f"{desc} disagree", int(d.loc[desc].disagree), 0))
        out.append(("morgan inside", int(d.inside_base.iloc[0]), 0))

    err = "results/domain_vs_error_summary.csv"
    if os.path.exists(err):
        d = pd.read_csv(err).set_index("descriptor")
        for desc in d.index:
            out.append((f"{desc} auroc inside", float(d.loc[desc].auroc_inside), 3))
            if pd.notna(d.loc[desc].auroc_outside):
                out.append((f"{desc} auroc outside", float(d.loc[desc].auroc_outside), 3))
            out.append((f"{desc} spearman", float(
                d.loc[desc].spearman_similarity_vs_abs_error), 3))

    sp = "results/discovery_split_summary.csv"
    if os.path.exists(sp):
        d = pd.read_csv(sp)
        for r in d.itertuples():
            out.append((f"{r.protocol} {r.endpoint} usable", int(r.structures_usable), 0))
            out.append((f"{r.protocol} {r.endpoint} folds", int(r.folds), 0))
            out.append((f"{r.protocol} {r.endpoint} leaks",
                        int(r.constitutions_crossing_a_boundary), 0))

    pt = "data/discovery/raw/patents/WO2025008627A1_tables.csv"
    if os.path.exists(pt):
        d = pd.read_csv(pt)
        out.append(("patent transcribed measurements", len(d), 0))
        tg2 = d[d.target == "TG2"]
        out.append(("patent TG2 compounds", int(tg2.compound.nunique()), 0))
        out.append(("patent TG2 min IC50", float(tg2.value_nM.min()), 0))
        out.append(("patent TG2 max IC50", float(tg2.value_nM.max()), 0))

    pc = "data/discovery/processed/patent_compounds.csv"
    if os.path.exists(pc):
        d = pd.read_csv(pc)
        out.append(("patent compounds unresolved", int((~d.structure_resolved.astype(bool)).sum()),
                    0))

    op = "data/discovery/processed/opsin_resolved.csv"
    if os.path.exists(op):
        d = pd.read_csv(op)
        out.append(("opsin validated", int(d.validated.astype(str).str.lower().eq("true").sum()),
                    0))

    pm = "data/discovery/processed/pubchem_measurements.csv"
    if os.path.exists(pm):
        d = pd.read_csv(pm, low_memory=False)
        out.append(("pubchem typed measurements", len(d), 0))
        ic = d[d.endpoint == "IC50"]
        out.append(("pubchem IC50 rows", len(ic), 0))
        out.append(("pubchem IC50 cids", int(ic.CID.nunique()), 0))

    lt = "results/literature_tables.csv"
    if os.path.exists(lt):
        d = pd.read_csv(lt)
        out.append(("literature tables", len(d), 0))
        out.append(("literature tables with an endpoint",
                    int(d.endpoint_columns.fillna("").ne("").sum()), 0))
    lp = "results/literature_potency.csv"
    if os.path.exists(lp):
        d = pd.read_csv(lp, low_memory=False)
        out.append(("literature endpoint cells", len(d), 0))
        num = d[d.value.notna()]
        out.append(("literature numeric cells", len(num), 0))
        tg2 = num[num.about_tg2.astype(str).str.lower() == "true"]
        out.append(("literature TG2 values", len(tg2), 0))
        out.append(("literature TG2 compound labels", int(tg2.compound_label.nunique()), 0))
    return out


def main():
    text = io.open(REPORT, encoding="utf-8").read()
    bad = []
    print(f"{'claim':<46}{'computed':>12}  hits  verdict")
    for c in claims():
        needle, hits, _ = locate(c, text)
        print(f"{c[0]:<46}{needle:>12}  {hits:>4}  "
              f"{'MISSING' if not hits else ('weak' if hits > 2 or len(needle) <= 3 else 'ok')}")
        if not hits:
            bad.append((c[0], needle))
    if bad:
        print("\nFAIL: these computed values do not appear in the report:")
        for label, s in bad:
            print(f"  {label} = {s}")
        return 1
    print(f"\nOK: all {len(claims())} recomputed values appear in {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
