"""Does every count and metric in the Stage D3 report still match the files it came from?

Same contract as `scripts/check_paper.py`, `check_discovery_report.py` and
`check_stage_d2_report.py`, pointed at `docs/discovery_stage_d3_2026-11-25.md`: each claim is
recomputed from the data or the results, and the report must contain that number. A claim may name
the report section that has to carry it, so a figure cannot "pass" against an unrelated number
elsewhere in the document.

Stage D3's argument rests on the gap between two protocols and on several intervals, so the
intervals are checked too, not only the point estimates. A report that said AUROC 0.709 while the
file said [0.616, 0.812] about something else would be exactly the drift this guard exists to catch.

Only recomputable numbers are checked. Figures from publications (ZED1227's 53 nM, the patent's
assay conditions) are cited in the report and live in no file here.

Usage: python scripts/check_stage_d3_report.py
"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from check_paper import locate  # noqa: E402

REPORT = "docs/discovery_stage_d3_2026-11-25.md"
LABELS = "data/discovery/processed/tg2_master_labels.csv"
MEAS = "data/discovery/processed/tg2_master_measurements.csv"


def _row(df, **where):
    """The single row matching every keyword, or None. Refuses an ambiguous match rather than
    silently taking the first: two rows would mean the claim is not identified by these keys."""
    m = df
    for k, v in where.items():
        m = m[m[k] == v]
    return m.iloc[0] if len(m) == 1 else None


def claims():
    out = []

    def add(label, value, dp=0, anchor=None):
        if value is not None and pd.notna(value):
            out.append((label, float(value), dp) + ((anchor,) if anchor else ()))

    # ---- section 1: the master dataset -------------------------------------------------------
    if os.path.exists(MEAS):
        m = pd.read_csv(MEAS, low_memory=False)
        t = m[m.target == "tgm2"]
        comm = set(t.loc[t.origin.astype(str).str.startswith("committed"), "structure_id"])
        disc = set(t.loc[t.origin == "discovery", "structure_id"])
        add("union of structures", len(comm | disc))
        add("committed measurement pool", len(comm))
        add("discovery structures", len(disc))
        add("shared structures", len(comm & disc))
        add("committed-only (the 214)", len(comm - disc))
        add("discovery-only", len(disc - comm))

    if os.path.exists(LABELS):
        d = pd.read_csv(LABELS, low_memory=False)
        ic = d[d.endpoint == "IC50"]
        ki = d[d.endpoint == "Ki"]
        add("IC50 structures", ic.structure_id.nunique())
        add("IC50 labelled", int(ic.y.notna().sum()))
        add("IC50 potent", int(ic.y.fillna(0).sum()))
        add("IC50 with a reference", int(ic.eligible_publication_split.sum()))
        add("IC50 assay-matched", int(ic.eligible_assay_matched.sum()))
        add("IC50 regression-usable", int(ic.eligible_regression.sum()))
        add("Ki labelled", int(ki.y.notna().sum()))
        add("Ki potent at 1 uM", int(ki.y.fillna(0).sum()))
        add("IC50 multi-assay-family structures", int(ic.n_assay_families.gt(1).sum()))
        add("IC50 with a cell-based family", int(ic[ic.n_assay_families.gt(1)].has_cell_based.sum()))
        for note, label in (("irreducible_conflict", "irreducible conflicts"),
                            ("censored_bound_only", "censored-bound labels"),
                            ("no_usable_value", "no usable value"),
                            ("cell_based_only", "cell-based only")):
            add(label, int(ic.label_note.eq(note).sum()))

    aud = "results/discovery_original_only_audit.csv"
    if os.path.exists(aud):
        a = pd.read_csv(aud)
        add("the 214, audited", len(a))
        add("the 214 with an IC50 label", int(a.y.notna().sum()))
        add("the 214 eligible for assay-matched work", int(a.eligible_assay_matched.sum()))

    # ---- section 2: the expansion comparison -------------------------------------------------
    exp = "results/discovery_d3_expansion_summary.csv"
    if os.path.exists(exp):
        e = pd.read_csv(exp)
        pub = e[(e.protocol == "publication-held-out") & (e.metric == "auroc")]
        add("publication-held-out comparisons",
            int((e.protocol == "publication-held-out").sum()), 0, "2.")
        for model, desc in (("rf", "atom_pair_2048"), ("rf", "morgan_r2_2048"),
                            ("xgb", "atom_pair_2048"), ("xgb", "morgan_r2_2048"),
                            ("logreg", "morgan_r2_2048"), ("logreg", "atom_pair_2048")):
            r = _row(pub, model=model, descriptor=desc)
            if r is None:
                continue
            tag = f"{model}/{desc.split('_')[0]}"
            add(f"expansion {tag} original", r.original, 3, "2.")
            add(f"expansion {tag} expanded", r.expanded, 3, "2.")
        add("expansion indistinguishable verdicts",
            int(e.verdict.eq("indistinguishable").sum()), 0, "2.")
        add("expansion too-few-fold verdicts",
            int(e.verdict.str.startswith("too few").sum()), 0, "2.")

    # ---- section 3: model choice -------------------------------------------------------------
    gate = "results/discovery_d3_models_gate.csv"
    if os.path.exists(gate):
        g = pd.read_csv(gate)
        for model, desc, tag in (("rf", "atom_pair_2048", "rf/atom"),
                                 ("rf", "morgan_r2_2048", "rf/morgan"),
                                 ("xgb", "morgan_r2_2048", "xgb/morgan"),
                                 ("logreg", "morgan_r2_2048", "logreg/morgan"),
                                 ("logreg", "atom_pair_2048", "logreg/atom"),
                                 ("xgb", "atom_pair_2048", "xgb/atom")):
            r = _row(g, protocol="publication-held-out", model=model, descriptor=desc)
            if r is None:
                continue
            add(f"pub-held {tag} P@10", r.p_at_10, 3, "3.1")
            add(f"pub-held {tag} P@10 lo", r.p10_lo, 3, "3.1")
            add(f"pub-held {tag} P@10 hi", r.p10_hi, 3, "3.1")
            add(f"pub-held {tag} AUROC", r.auroc, 3, "3.1")
            add(f"pub-held {tag} AUROC lo", r.auroc_lo, 3, "3.1")
            add(f"pub-held {tag} AUROC hi", r.auroc_hi, 3, "3.1")
        r = _row(g, protocol="publication-held-out", model="prior", descriptor="morgan_r2_2048")
        if r is not None:
            add("class prior", r.class_prior, 3, "3.1")
        for model, desc, tag in (("rf", "morgan_r2_2048", "rf/morgan"),
                                 ("rf", "atom_pair_2048", "rf/atom"),
                                 ("xgb", "morgan_r2_2048", "xgb/morgan")):
            r = _row(g, protocol="scaffold-held-out", model=model, descriptor=desc)
            if r is not None:
                add(f"scaffold {tag} AUROC", r.auroc, 3, "3.2")
        r = _row(g, protocol="temporal", model="logreg", descriptor="morgan_r2_2048")
        if r is not None:
            add("temporal logreg AUROC", r.auroc, 3, "3.3")
            add("temporal class prior", r.class_prior, 3, "3.3")
        r = _row(g, protocol="temporal", model="rf", descriptor="morgan_r2_2048")
        if r is not None:
            add("temporal rf AUROC", r.auroc, 3, "3.3")

    reg = "results/discovery_d3_regression_summary.csv"
    if os.path.exists(reg):
        rr = pd.read_csv(reg)
        for model, desc, tag in (("xgb", "morgan_r2_2048", "xgb/morgan"),
                                 ("rf", "atom_pair_2048", "rf/atom"),
                                 ("rf", "morgan_r2_2048", "rf/morgan"),
                                 ("mean", "morgan_r2_2048", "dummy")):
            for metric, dp in (("spearman", 3), ("rmse", 3)):
                r = _row(rr, protocol="publication-held-out", model=model,
                         descriptor=desc, metric=metric)
                if r is not None:
                    add(f"regression {tag} {metric}", r["mean"], dp, "3.4")

    cal = "results/discovery_d3_calibration.csv"
    if os.path.exists(cal):
        c = pd.read_csv(cal).groupby("calibrator")[["auroc", "ece", "brier", "logloss"]].mean()
        for kind in ("none", "temperature", "platt", "isotonic"):
            if kind in c.index:
                add(f"calibration {kind} auroc", c.loc[kind, "auroc"], 3, "3.5")
                add(f"calibration {kind} ece", c.loc[kind, "ece"], 3, "3.5")

    # ---- section 4: selectivity --------------------------------------------------------------
    pairs = "results/discovery_d3_selectivity_pairs.csv"
    if os.path.exists(pairs):
        p = pd.read_csv(pairs)
        for _, r in p.iterrows():
            add(f"{r.off_target} exact-value pairs", r.endpoint_name_pairs, 0, "4.1")
            add(f"{r.off_target} assay-matched pairs", r.same_named_family, 0, "4.1")
            add(f"{r.off_target} constitutions", r.constitutions, 0, "4.1")

    sel = "results/discovery_d3_selectivity_summary.csv"
    if os.path.exists(sel) and os.path.getsize(sel) > 10:
        s = pd.read_csv(sel)
        for tgt in ("FXIII-A", "TGM1"):
            for model in ("independent", "multitask", "classifier_10x"):
                r = _row(s, off_target=tgt, protocol="scaffold-held-out", model=model)
                if r is None:
                    continue
                add(f"selectivity {tgt}/{model} spearman", r.spearman, 3, "4.3")
                add(f"selectivity {tgt}/{model} auroc", r.auroc_10x, 3, "4.3")

    # ---- section 5: the Ki audit -------------------------------------------------------------
    kia = "results/discovery_d3_ki_audit.csv"
    if os.path.exists(kia):
        k = pd.read_csv(kia)
        r = _row(k, protocol="publication-held-out", scope="whole Ki set")
        if r is not None:
            add("Ki frozen protocol folds", r.folds, 0, "5.")

    # ---- section 6: structure recovery -------------------------------------------------------
    res = "data/discovery/processed/literature_resolved.csv"
    if os.path.exists(res):
        rv = pd.read_csv(res)
        w = rv[rv.has_potency_value]
        add("literature names extracted", len(rv), 0, "6.1")
        add("validated structures", int(rv.validated.sum()), 0, "6.1")
        add("potency labels", len(w), 0, "6.1")
        add("potency labels validated", int(w.validated.sum()), 0, "6.1")
        for pmc in ("PMC12560834", "PMC12631574"):
            g = w[w.pmcid == pmc]
            if len(g):
                add(f"{pmc} validated", int(g.validated.sum()), 0, "6.1")
        if "name_spelling_used" in rv:
            add("resolved from a normalised spelling",
                int(rv.name_spelling_used.eq("normalised spelling").sum()), 0, "6.1")
        v = rv[rv.validated]
        if "stereo_tier" in v:
            add("validated and achiral", int(v.stereo_tier.eq("achiral").sum()), 0, "6.1")
            add("validated and stereo-unspecified",
                int(v.stereo_tier.eq("unspecified").sum()), 0, "6.1")
        if os.path.exists(LABELS):
            have = set(pd.read_csv(LABELS, low_memory=False).constitution_id.dropna())
            add("new constitutions", int((~v.constitution_id.isin(have)).sum()), 0, "6.1")

    names = "data/discovery/processed/literature_names.csv"
    if os.path.exists(names):
        n = pd.read_csv(names)
        add("names with a neutral formula", int(n.formula.notna().sum()), 0, "6.1")
        add("names with an [M+H]+ mass", int(n.mh_plus.notna().sum()), 0, "6.1")

    # ---- section 7: the applicability domain -------------------------------------------------
    thr = "results/discovery_d3_domain_thresholds.csv"
    if os.path.exists(thr):
        t = pd.read_csv(thr)
        r = _row(t, descriptor="morgan_r2_2048", threshold=0.4)
        if r is not None:
            add("morgan r2 at 0.4 AUROC above", r.auroc_above, 3, "7.1")
            add("morgan r2 at 0.4 lower bound", r.above_lo, 3, "7.1")
        r = _row(t, descriptor="atom_pair_2048", threshold=0.6)
        if r is not None:
            add("atom pair at 0.6 above", r.auroc_above, 3, "7.1")
            add("atom pair at 0.6 above lo", r.above_lo, 3, "7.1")
            add("atom pair at 0.6 above hi", r.above_hi, 3, "7.1")
            add("atom pair at 0.6 below", r.auroc_below, 3, "7.1")
            add("atom pair at 0.6 n above", r.n_above, 0, "7.1")
            add("atom pair at 0.6 n below", r.n_below, 0, "7.1")
        for v, label in (("unsupported", "gates unsupported"), ("above-only", "gates above-only"),
                         ("vacuous", "gates vacuous")):
            add(label, int(t.verdict.eq(v).sum()), 0, "7.1")
        add("candidate thresholds", len(t), 0, "7.1")

    unc = "results/discovery_d3_uncertainty.csv"
    if os.path.exists(unc):
        from src.evaluation import metrics
        u = pd.read_csv(unc)
        for desc in sorted(u.descriptor.unique()):
            g = u[u.descriptor == desc]
            r = metrics.cluster_ci(g.spearman_spread_vs_error.to_numpy(), g.fold.to_numpy())
            add(f"uncertainty {desc} rho", r[0], 3, "7.2")
            add(f"uncertainty {desc} lo", r[1], 3, "7.2")
            add(f"uncertainty {desc} hi", r[2], 3, "7.2")

    spec = "results/discovery_d3_ranking_spec.csv"
    if os.path.exists(spec):
        sp = pd.read_csv(spec)
        add("ranking axes", len(sp), 0, "7.3")
        for ev in ("predicted", "measured", "unknown"):
            add(f"ranking axes {ev}", int(sp.evidence.eq(ev).sum()), 0, "7.3")

    return out


def main():
    if not os.path.exists(REPORT):
        print(f"FAIL: {REPORT} does not exist")
        return 1
    text = io.open(REPORT, encoding="utf-8").read()
    cs = claims()
    if not cs:
        print("FAIL: no claims could be recomputed -- are the results files present?")
        return 1
    bad, weak = [], 0
    print(f"{'claim':<52}{'computed':>10} {'scope':>6}  hits  verdict")
    for c in cs:
        needle, hits, scope = locate(c, text)
        verdict = "MISSING" if not hits else ("weak" if hits > 2 or len(needle) <= 3 else "ok")
        weak += verdict == "weak"
        print(f"{c[0]:<52}{needle:>10} {scope:>6}  {hits:>4}  {verdict}")
        if not hits:
            bad.append((c[0], needle, scope))
    if bad:
        print(f"\nFAIL: {len(bad)} computed values do not appear in {REPORT}:")
        for label, s, scope in bad:
            print(f"  {label} = {s}" + (f"  (expected in section {scope})" if scope else ""))
        return 1
    print(f"\nOK: all {len(cs)} recomputed values appear in {REPORT} "
          f"({weak} matched weakly -- short digit strings or repeated values)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
