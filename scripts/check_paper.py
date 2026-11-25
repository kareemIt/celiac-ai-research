"""Does every headline number in docs/paper.md still match the result tables it came from?

A paper is a cache of numbers computed elsewhere, and caches go stale -- one already did in this
project, when a figure was rebuilt from a superseded table. This recomputes the claims that carry
the argument straight from results/ and fails loudly on any disagreement.

Usage: python scripts/check_paper.py
"""
import io
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

PAPER = "docs/paper.md"


def claims():
    """(label, computed value, decimals) for every number recomputed from a result table."""
    out = []

    t = pd.read_csv("results/tuned_baselines_tg2.csv")
    rf = t[t.model == "rf_tuned"].auroc
    out.append(("tuned RF AUROC", rf.mean(), 3))
    out.append(("tuned RF AUROC sd", rf.std(ddof=1), 3))
    out.append(("tuned XGB AUROC", t[t.model == "xgb_tuned"].auroc.mean(), 3))

    k = pd.read_csv("results/kl_compare_det_kl.csv")
    sel = k[k.epoch.astype(str) == "selected"]
    out.append(("KL lambda=0 selected AUROC", sel[sel.lam == 0].overall_auroc.iloc[0], 3))
    out.append(("KL lambda=1 selected AUROC", sel[sel.lam == 1].overall_auroc.iloc[0], 3))
    out.append(("KL lambda=0 selected novel", sel[sel.lam == 0].novel_auroc.iloc[0], 3))
    out.append(("KL lambda=1 selected novel", sel[sel.lam == 1].novel_auroc.iloc[0], 3))
    cmp_ = sel[sel.comparison.notna()].iloc[0]
    out.append(("KL d_overall", cmp_.d_overall, 3))
    out.append(("KL p_ttest", cmp_.p_ttest, 3))
    out.append(("KL d_novel", cmp_.d_novel, 3))
    out.append(("KL d_novel CI lo", cmp_.novel_lo, 3))
    out.append(("KL d_novel CI hi", cmp_.novel_hi, 3))

    s = pd.read_csv("results/selectivity.csv").set_index("task")
    for task, label in [("TG2 potency", "selectivity: TG2 potency AUROC"),
                        ("FXIII-A potency", "selectivity: FXIII-A AUROC"),
                        ("selectivity (fingerprint)", "selectivity scaffold-split AUROC"),
                        ("selectivity (paper held out)", "selectivity paper-split AUROC"),
                        ("selectivity via TG2 potency", "selectivity via TG2 potency AUROC")]:
        out.append((label, s.loc[task].auroc, 3))
    out.append(("selectivity paper-split CI lo", s.loc["selectivity (paper held out)"].lo, 3))
    out.append(("selectivity paper-split CI hi", s.loc["selectivity (paper held out)"].hi, 3))

    c = pd.read_csv("results/covalent.csv")
    pap = c[c.split == "paper"].set_index("model")
    for m, label in [("mean", "covalent mean RMSE"), ("n_heavy", "covalent size RMSE"),
                     ("ridge", "covalent ridge RMSE"), ("rf", "covalent rf RMSE")]:
        out.append((label, pap.loc[m].rmse, 3))
    out.append(("covalent rf-mean paired", pap.loc["rf - mean (paired)"].rmse, 3))
    out.append(("covalent paired CI lo", pap.loc["rf - mean (paired)"].rmse_lo, 3))
    out.append(("covalent paired CI hi", pap.loc["rf - mean (paired)"].rmse_hi, 3))
    out.append(("covalent rf within-paper rho", pap.loc["rf"].mean_within_group_spearman, 3))
    scaf = c[c.split == "scaffold"].set_index("model")
    out.append(("covalent rf scaffold RMSE", scaf.loc["rf"].rmse, 3))

    a = pd.read_csv("results/covalent_audit.csv")
    u = a[(a.section == "usable")].iloc[0]
    out.append(("covalent molecules", u.molecules, 0))
    out.append(("covalent papers", u.papers, 0))
    out.append(("covalent scaffolds", u.scaffolds, 0))
    comp = a[a.section == "comparability"].iloc[0]
    out.append(("covalent between-paper SD", comp.between_paper_sd, 2))
    out.append(("covalent within-paper SD", comp.within_paper_sd, 2))
    out.append(("covalent acrylamides",
                a[(a.section == "warhead") & (a.quantity == "acrylamide")].molecules.iloc[0], 0))

    for tgt, label in (("cdk2", "CDK2"), ("maob", "MAO-B")):
        s2 = pd.read_csv(f"results/second_target_{tgt}_splits.csv")
        rf2 = s2[s2.model == "rf"].set_index("split")
        for k in ("random", "scaffold", "paper"):
            out.append((f"{label} {k}-split RF AUROC", rf2.loc[k].auroc, 3))
            out.append((f"{label} {k}-split ECE", rf2.loc[k].ece, 3))
        lk = pd.read_csv(f"results/second_target_{tgt}_leakage.csv").set_index("split")
        out.append((f"{label} scaffold shared papers", lk.loc["scaffold"].shared_papers, 1))
        out.append((f"{label} random identical frac", lk.loc["random"].frac_identical * 100, 1))
        nv = pd.read_csv(f"results/second_target_{tgt}_novelty.csv").set_index("tanimoto_bin")
        out.append((f"{label} AUROC below 0.4 Tanimoto", nv.loc["0.0-0.4"].auroc, 3))
        out.append((f"{label} molecules below 0.4", nv.loc["0.0-0.4"].molecules, 0))
        # The split penalties are what the argument rests on, so check them, not just the levels.
        out.append((f"{label} random->scaffold penalty",
                    rf2.loc["scaffold"].auroc - rf2.loc["random"].auroc, 3))
        out.append((f"{label} scaffold->paper penalty",
                    rf2.loc["paper"].auroc - rf2.loc["scaffold"].auroc, 3))

    f = pd.read_csv("results/tg_family_audit.csv")
    pairs = f[f.section == "pairs"].set_index("target")
    out.append(("FXIII-A shared molecules", pairs.loc["f13a1"].shared, 0))
    out.append(("FXIII-A dual-active", pairs.loc["f13a1"].dual, 0))
    out.append(("FXIII-A TG2-selective", pairs.loc["f13a1"].selective, 0))

    # --- §5.13/§5.14: the aggregation, novelty and conformal claims -------------------------
    # These were added 2026-11-05. Everything above was already covered; the sections written
    # after the replication campaign were not, which is how §5.14 came to quote the
    # unmatched-molecule rows of its own result table while calling them matched.
    g = pd.read_csv("results/protocol_gap.csv")
    arms = g[g.penalty.isna() & g.macro_unweighted.notna()].set_index(["target", "split", "model"])
    for split, lbl in (("paper_lopo", "LOPO"), ("paper_grouped", "grouped")):
        r = arms.loc[("cdk2", split, "rf")]
        out.append((f"CDK2 rf {lbl} macro", r.macro_unweighted, 3, "5.14"))
        out.append((f"CDK2 rf {lbl} pooled", r.pooled_molecule, 3, "5.14"))
    # the re-aggregation check: the grouped arm's own predictions, averaged by publication
    reagg = g[g.within_pub_macro.notna() & g.penalty.isna()].set_index(["target", "split", "model"])
    for m in ("rf", "logreg", "xgb"):
        out.append((f"CDK2 {m} grouped re-aggregated by publication",
                    reagg.loc[("cdk2", "paper_grouped", m)].within_pub_macro, 3, "5.14"))
        out.append((f"CDK2 {m} LOPO macro",
                    reagg.loc[("cdk2", "paper_lopo", m)].within_pub_macro, 3, "5.14"))
    out.append(("MAO-B rf pooled protocol gap on shared molecules",
                arms.loc[("maob", "paper_grouped", "rf")].pooled_molecule_shared_set
                - arms.loc[("maob", "paper_lopo", "rf")].pooled_molecule_shared_set, 3, "5.14"))

    # The matched comparison. same_molecules=True is the one that is actually matched: the other
    # scores a publication's whole set in the publication arm against only the part of it the
    # scaffold arm tested (CDK2: 1,052 molecules against 810).
    mt = g.dropna(subset=["penalty"])
    mt = mt[mt.same_molecules == True]                                             # noqa: E712
    for tgt, label in (("cdk2", "CDK2"), ("maob", "MAO-B")):
        d = mt[mt.target == tgt]
        out.append((f"{label} matched penalty min", d.penalty.min(), 3, "5.14"))
        out.append((f"{label} matched penalty max", d.penalty.max(), 3, "5.14"))
        out.append((f"{label} matched publications", d.publications.iloc[0], 0, "5.14"))
        # the claim that the molecule sets are identical is the point of this variant
        assert (d.molecules_scaffold == d.molecules_publication).all(), \
            f"{tgt}: same_molecules rows are not molecule-matched"

    # The six-model mean penalty per target, and the molecule count each arm actually covers.
    # "TG2, 394 molecules" stood in §5.14 until 2026-11-05; the matched set is 428 (the whole
    # scaffold_pub arm, which is a subset of the 444-molecule publication arm).
    six = ["rf", "xgb", "logreg", "chemeleon", "chemberta_ft", "chemberta_frozen"]
    for tgt, label in (("tg2", "TG2"), ("cdk2", "CDK2"), ("maob", "MAO-B")):
        sp = pd.read_csv(f"results/split_penalty_{tgt}.csv")
        out.append((f"{label} six-model mean penalty",
                    sp[sp.model.isin(six)].penalty.mean(), 3, "5.14"))
    pr = pd.read_csv("results/sota_preds.csv")
    arms_mol = {s: set(g.smiles) for s, g in pr.groupby("split")}
    out.append(("TG2 matched molecules (scaffold_pub n paper_lopo)",
                len(arms_mol["scaffold_pub"] & arms_mol["paper_lopo"]), 0, "5.14"))

    nv = pd.read_csv("results/novelty_share.csv")
    nv = nv[(nv.band_set == "published_5") & nv.share.notna()]
    for tgt, label in (("cdk2", "CDK2"), ("maob", "MAO-B")):
        d = nv[nv.target == tgt]
        out.append((f"{label} novelty share min pct", d.share.min() * 100, 0, "5.14"))
        out.append((f"{label} novelty share max pct", d.share.max() * 100, 0, "5.14"))

    # Conformal coverage, pooled over molecules exactly as §5.13's table reports it.
    def coverage(path, regime, alpha, mondrian=False):
        c = pd.read_csv(path)
        c = c[(c.section == "conformal") & (c.regime == regime) & (c.alpha == alpha)
              & (c.mondrian == mondrian)]
        return (c.coverage * c.n_test).sum() / c.n_test.sum()

    # --- 5.16: the three-method conformal comparison -------------------------------------
    if os.path.exists("results/hcp_comparison.csv"):
        h = pd.read_csv("results/hcp_comparison.csv")
        h["tc"] = 1 - h.alpha
        for m, lbl in (("hcp", "HCP"), ("grouped_pooled", "ours")):
            d = h[h.method == m]
            out.append((f"{lbl} runs holding the coverage floor",
                        int((d.coverage >= d.tc).sum()), 0, "5.16"))
        w = h[(h.design == "within") & (h.method == "grouped_pooled")]
        out.append(("ours within-design runs holding the floor",
                    int((w.coverage >= w.tc).sum()), 0, "5.16"))
        # the headline row of the comparison table: MAO-B within-fold, random forest, alpha=0.1
        for m, lbl in (("grouped_pooled", "ours"), ("hcp", "HCP")):
            r = h[(h.target == "maob") & (h.design == "within") & (h.alpha == 0.1)
                  & (h.model == "rf") & (h.method == m)].iloc[0]
            out.append((f"MAO-B within rf a=0.1 {lbl} coverage", r.coverage, 3, "5.16"))
            out.append((f"MAO-B within rf a=0.1 {lbl} singleton", r.singleton_frac, 3, "5.16"))
        pr = pd.read_csv("results/hcp_paired.csv")
        out.append(("paired comparisons", len(pr), 0, "5.16"))
        out.append(("paired comparisons excluding zero", int((pr.ci_lo > 0).sum()), 0, "5.16"))
        sw = pd.read_csv("results/hcp_k1_sweep.csv")
        hs = sw[sw.method.str.startswith("HCP")].sort_values("K1")
        for _, r in hs.iterrows():
            out.append((f"K1={int(r.K1)} HCP coverage", r.coverage, 3, "5.16"))

    conf = {"TG2": "results/lopo_conformal_summary.csv",
            "CDK2": "results/conformal_cdk2_paper_grouped_summary.csv",
            "MAO-B": "results/conformal_maob_paper_grouped_summary.csv"}
    for label, path in conf.items():
        for alpha in (0.1, 0.2):
            for regime in ("iid", "group"):
                out.append((f"{label} {regime} coverage a={alpha}",
                            coverage(path, regime, alpha), 3, "5.13"))

    # --- 5.17: per-class rates under publication shift, on the publication unit -----------
    if os.path.exists("results/per_class_shift_tests.csv"):
        st = pd.read_csv("results/per_class_shift_tests.csv")
        st = st[st.unit == "publication"]
        for tgt, label in (("tg2", "TG2"), ("cdk2", "CDK2"), ("maob", "MAO-B")):
            for rate in ("sensitivity", "specificity"):
                d = st[(st.target == tgt) & (st.rate == rate)]
                if d.empty:
                    continue
                out.append((f"{label} {rate} mean shift delta", d.delta.mean(), 3, "5.17"))
                out.append((f"{label} {rate} sign-test p", d.sign_test_p.iloc[0], 3, "5.17"))
            # the paper quotes one best-case p per target, across both rates
            both = st[st.target == tgt]
            if not both.empty:
                out.append((f"{label} best p_holm, either rate", both.p_holm.min(), 3, "5.17"))
        for model, rate in (("rf", "sensitivity"), ("rf", "specificity")):
            r = st[(st.target == "tg2") & (st.model == model) & (st.rate == rate)].iloc[0]
            out.append((f"TG2 {model} {rate} reference arm", r.mean_ref, 3, "5.17"))
            out.append((f"TG2 {model} {rate} shifted arm", r.mean_shifted, 3, "5.17"))
        for rate in ("sensitivity", "specificity"):
            r = st[(st.target == "tg2") & (st.model == "xgb") & (st.rate == rate)].iloc[0]
            out.append((f"TG2 xgb {rate} shift delta", r.delta, 3, "5.17"))

        s = pd.read_csv("results/per_class_tg2_summary.csv")
        cp = s[(s.model == "chemprop") & (s.split == "paper_lopo")
               & (s.threshold_kind == "t050")].iloc[0]
        out.append(("Chemprop TG2 LOPO accuracy", cp.accuracy_mean, 3, "5.17"))
        out.append(("Chemprop TG2 LOPO AUROC", cp.auroc_mean, 3, "5.17"))
        out.append(("Chemprop TG2 LOPO balanced accuracy", cp.balanced_accuracy_mean, 3, "5.17"))
        rf_lopo = s[(s.model == "rf") & (s.split == "paper_lopo")].set_index("threshold_kind")
        for kind, lbl in (("oracle", "oracle"), ("t050", "0.5 cut"), ("prior", "prevalence cut")):
            out.append((f"TG2 rf LOPO balanced accuracy, {lbl}",
                        rf_lopo.loc[kind].balanced_accuracy_mean, 3, "5.17"))

    # --- 5.18: activity cliffs, MoleculeACE's full three-test definition ------------------
    if os.path.exists("results/cliff_ranking_tg2_tests.csv"):
        ct = pd.concat([pd.read_csv(f"results/cliff_ranking_{t}_tests.csv")
                        for t in ("tg2", "cdk2", "maob")], ignore_index=True)
        ct = ct[ct.definition == "three_test"]
        out.append(("cliff comparisons", len(ct), 0, "5.18"))
        out.append(("cliff comparisons where cliffs are worse", int((ct.delta < 0).sum()), 0, "5.18"))
        out.append(("cliff comparisons significant after Holm",
                    int((ct.p_holm < 0.05).sum()), 0, "5.18"))
        for tgt, model in (("tg2", "chemprop"), ("tg2", "rf"), ("cdk2", "rf"), ("maob", "logreg")):
            r = ct[(ct.target == tgt) & (ct.split == "scaffold_pub") & (ct.model == model)].iloc[0]
            lbl = f"{tgt} {model} scaffold_pub cliff"
            out.append((f"{lbl} accuracy", r.acc_cliff, 3, "5.18"))
            out.append((f"{lbl} distant accuracy", r.acc_distant, 3, "5.18"))
            out.append((f"{lbl} delta", r.delta, 3, "5.18"))
            out.append((f"{lbl} p_holm", r.p_holm, 3, "5.18"))
        for tgt, arm in (("tg2", "scaffold"), ("cdk2", "scaffold_pub"), ("maob", "scaffold_pub")):
            r = ct[(ct.target == tgt) & (ct.split == arm)].iloc[0]
            out.append((f"{tgt} {arm} cliff rank rho", r.rank_rho_models, 3, "5.18"))
            out.append((f"{tgt} {arm} cliff rank rho p", r.rank_rho_p, 3, "5.18"))
        pairs = pd.read_csv("results/cliff_pairs_tg2.csv")
        out.append(("TG2 pairs admitted by the scaffold test", int(pairs.by_scaffold.sum()), 0, "5.18"))
        out.append(("TG2 pairs admitted by the morgan test", int(pairs.by_morgan.sum()), 0, "5.18"))

    # --- 5.17 addenda: the pooled estimator and the single-class decomposition ------------
    if os.path.exists("results/per_class_pooled_rates.csv"):
        po = pd.read_csv("results/per_class_pooled_rates.csv")
        shift = {"tg2": "paper_lopo", "cdk2": "paper_grouped", "maob": "paper_grouped"}
        rf = po[po.model == "rf"].set_index(["target", "split"])
        out.append(("pooled TG2 rf sensitivity, reference arm",
                    rf.loc[("tg2", "scaffold_pub")].sensitivity, 3, "5.17"))
        out.append(("pooled TG2 rf sensitivity, shifted arm",
                    rf.loc[("tg2", "paper_lopo")].sensitivity, 3, "5.17"))
        for tgt, arm in shift.items():
            a = po[(po.target == tgt) & (po.split == "scaffold_pub")].set_index("model")
            b = po[(po.target == tgt) & (po.split == arm)].set_index("model")
            both = a.index.intersection(b.index)
            for rate in ("sensitivity", "specificity"):
                d = b.loc[both, rate] - a.loc[both, rate]
                out.append((f"pooled {tgt} {rate} models falling", int((d < 0).sum()), 0, "5.17"))
                out.append((f"pooled {tgt} {rate} mean delta", d.mean(), 3, "5.17"))
        au = pd.read_csv("results/per_class_single_class_audit.csv").set_index(["target", "split"])
        for tgt in ("tg2", "cdk2", "maob"):
            out.append((f"{tgt} scaffold_pub single-class publications pct",
                        au.loc[(tgt, "scaffold_pub")].pub_single_class_frac * 100, 0, "5.17"))

    # --- 5.18 addendum: the fingerprint-only sensitivity analysis -------------------------
    if os.path.exists("results/cliff_ranking_tg2_tests.csv"):
        ct = pd.concat([pd.read_csv(f"results/cliff_ranking_{t}_tests.csv")
                        for t in ("tg2", "cdk2", "maob")], ignore_index=True)
        strict = ct[ct.definition == "morgan_only_0.9"]
        out.append(("strict-similarity comparisons", len(strict), 0, "5.18"))
        out.append(("strict-similarity comparisons where cliffs are worse",
                    int((strict.delta < 0).sum()), 0, "5.18"))
        for defn in ("morgan_only_0.7", "morgan_only_0.8"):
            d = ct[(ct.definition == defn) & (ct.target == "cdk2")]
            out.append((f"CDK2 {defn} Holm-significant", int((d.p_holm < 0.05).sum()), 0, "5.18"))
        d = ct[(ct.definition == "morgan_only_0.7") & (ct.target == "maob")]
        out.append(("MAO-B morgan_only_0.7 Holm-significant",
                    int((d.p_holm < 0.05).sum()), 0, "5.18"))

    # --- 5.20: where the errors live ------------------------------------------------------
    if os.path.exists("results/error_concordance.csv"):
        ec = pd.read_csv("results/error_concordance.csv")
        conc = ec[ec.kind == "model_concordance"].set_index(["target", "split"])
        perm = ec[ec.kind == "publication_permutation"].set_index(["target", "split"])
        for tgt, arm in (("tg2", "scaffold_pub"), ("cdk2", "scaffold_pub"), ("maob", "scaffold_pub")):
            r = conc.loc[(tgt, arm)]
            out.append((f"{tgt} molecules almost all models miss, pct",
                        r.frac_molecules_almost_all_models_wrong * 100, 1, "5.20"))
            out.append((f"{tgt} that null expectation, pct", r.null_expectation_all * 100, 1, "5.20"))
        r = conc.loc[("tg2", "scaffold_pub")]
        out.append(("TG2 molecules no model misses, pct",
                    r.frac_molecules_no_model_wrong * 100, 1, "5.20"))
        out.append(("TG2 that null expectation, pct", r.null_expectation_none * 100, 1, "5.20"))
        for tgt, arm in (("tg2", "scaffold_pub"), ("cdk2", "paper_grouped"), ("maob", "paper_grouped")):
            r = perm.loc[(tgt, arm)]
            out.append((f"{tgt} publication error spread", r.observed_spread, 3, "5.20"))
            out.append((f"{tgt} publication error spread null", r.null_spread_mean, 3, "5.20"))
        bal = pd.concat([pd.read_csv(f"results/error_balance_{t}.csv")
                         for t in ("tg2", "cdk2", "maob")], ignore_index=True)
        b = bal.set_index(["target", "split", "rate"])
        for tgt, arm in (("tg2", "scaffold_pub"), ("cdk2", "scaffold_pub"),
                         ("maob", "scaffold_pub"), ("cdk2", "paper_grouped"),
                         ("maob", "paper_grouped")):
            for rate in ("fn_rate", "fp_rate"):
                out.append((f"{tgt} {arm} {rate} vs active fraction",
                            b.loc[(tgt, arm, rate)].spearman_vs_active_frac, 3, "5.20"))
        ch = pd.concat([pd.read_csv(f"results/error_chemistry_{t}.csv")
                        for t in ("tg2", "cdk2", "maob")], ignore_index=True)
        novel = ch[(ch.variable == "max Tanimoto to training") & (ch.band == "[0.0, 0.4)")]
        # MAO-B is quoted as a percentage in §5.20, TG2 and CDK2 as decimals; the claim has to
        # match the form the sentence uses, since locate() searches for the digit string.
        for tgt, arm, as_pct in (("tg2", "paper_lopo", False), ("cdk2", "paper_grouped", False),
                                 ("maob", "paper_lopo", True)):
            r = novel[(novel.target == tgt) & (novel.split == arm)].iloc[0]
            scale, dp = (100, 1) if as_pct else (1, 3)
            out.append((f"{tgt} novel-band FN rate", r.fn_rate * scale, dp, "5.20"))
            out.append((f"{tgt} novel-band FP rate", r.fp_rate * scale, dp, "5.20"))
        cut = ch[ch.variable == "distance to 1 uM cut"]
        for tgt, arm in (("tg2", "scaffold_pub"), ("cdk2", "scaffold_pub"), ("maob", "scaffold_pub")):
            d = cut[(cut.target == tgt) & (cut.split == arm)].set_index("band")
            out.append((f"{tgt} error rate nearest the cut", d.loc["[0.0, 0.25)"].error_rate, 3, "5.20"))
            out.append((f"{tgt} error rate a log from the cut",
                        d.loc["[1.0, 2.0)"].error_rate, 3, "5.20"))

    # --- 5.19: the validation-fold class balance null -------------------------------------
    if os.path.exists("results/fold_balance_slopes.csv"):
        sl = pd.read_csv("results/fold_balance_slopes.csv")
        out.append(("fold balance largest TG2 r2", sl[sl.target == "tg2"].r2.max(), 3, "5.19"))
        out.append(("fold balance control mean slope",
                    sl[sl.group == "control"].slope.mean(), 3, "5.19"))
        out.append(("fold balance early-stopping mean slope",
                    sl[sl.group == "uses_valid_for_training"].slope.mean(), 3, "5.19"))
        v = pd.read_csv("results/fold_balance_variance.csv").set_index(["target", "split"])
        for (tgt, arm) in (("tg2", "scaffold"), ("tg2", "scaffold_pub"), ("maob", "scaffold_pub")):
            out.append((f"{tgt} {arm} skill-vs-variance r",
                        v.loc[(tgt, arm)].r_mean_vs_sd, 3, "5.19"))

    # --- 8: the random-forest bit-reproducibility limitation ------------------------------
    # The two AUROCs are quoted to seven decimals deliberately: fewer digits would not show
    # that they differ, which is the whole point of the limitation.
    if os.path.exists("results/rf_determinism.csv"):
        d = pd.read_csv("results/rf_determinism.csv").iloc[0]
        out.append(("rf determinism lower auroc", d.auroc_low, 7, "8"))
        out.append(("rf determinism upper auroc", d.auroc_high, 7, "8"))
        out.append(("rf determinism pos-neg pairs", d.pairs, 0, "8"))

    # --- 5.21: the overfitting decomposition -----------------------------------------------
    # The cell file carries bootstrap intervals; the fold counts and means come from the raw
    # per-fold output so that a resampling seed cannot move a number the paper states.
    if os.path.exists("results/overfitting_tier1.csv"):
        f = pd.read_csv("results/overfitting_tier1.csv")
        scored = f.dropna(subset=["test_small"])
        lopo = scored[scored.target.isin(["cdk2", "maob"]) & (scored.split == "paper_lopo")]
        out.append(("5.21 folds measured", len(f), 0, "5.21"))
        out.append(("5.21 folds with a committed score", len(scored), 0, "5.21"))
        out.append(("5.21 folds with one test class", len(f) - len(scored), 0, "5.21"))
        out.append(("5.21 cdk2+maob lopo folds", len(lopo), 0, "5.21"))
        out.append(("5.21 cdk2+maob lopo shift_gap", lopo.shift_gap.mean(), 3, "5.21"))
        out.append(("5.21 cdk2+maob lopo size_effect", lopo.size_effect.mean(), 3, "5.21"))
        out.append(("5.21 cdk2+maob lopo folds positive", int((lopo.shift_gap > 0).sum()), 0, "5.21"))
        for m, med in scored.groupby("model").in_sample.median().items():
            out.append((f"5.21 {m} median in-sample", med, 3, "5.21"))
    # --- 8: the reproduction of the prior TG2 model and the comparison against it ------------
    if os.path.exists("results/wichka_phase2_armB.csv"):
        b = pd.read_csv("results/wichka_phase2_armB.csv")
        w = b.pivot(index="seed", columns="selection", values="auroc")
        out.append(("wichka arm B scaffold auroc", b[b.selection == "contained"].auroc.mean(),
                    3, "8"))
        out.append(("wichka arm B contained-minus-global", (w["contained"] - w["global"]).mean(),
                    3, "8"))
        out.append(("wichka arm B sd of that difference", (w["contained"] - w["global"]).std(),
                    3, "8"))
        out.append(("wichka arm B folds", b.seed.nunique(), 0, "8"))
    if os.path.exists("results/wichka_phase2_paired.csv"):
        p = pd.read_csv("results/wichka_phase2_paired.csv").set_index("split")
        for split in ("scaffold", "scaffold_pub", "paper_lopo"):
            if split not in p.index:
                continue
            r = p.loc[split]
            out.append((f"wichka {split} theirs auroc", r.auroc_theirs, 3, "8"))
            out.append((f"wichka {split} our rf auroc", r.auroc_rf, 3, "8"))
            out.append((f"wichka {split} auroc delta", r.auroc_delta, 3, "8"))
        out.append(("wichka lopo theirs sensitivity", p.loc["paper_lopo"].sensitivity_theirs,
                    3, "8"))
        out.append(("wichka lopo our rf sensitivity", p.loc["paper_lopo"].sensitivity_rf, 3, "8"))
    # --- 8: our own label-policy defect ---------------------------------------------------
    if os.path.exists("results/label_policy_fix.csv"):
        lf = pd.read_csv("results/label_policy_fix.csv")
        out.append(("label fix molecules added", int((lf.change == "added by the fix").sum()),
                    0, "8"))
        out.append(("label fix labels flipped",
                    int(lf.change.str.startswith("label flipped").sum()), 0, "8"))
        out.append(("label fix new total", int(lf.new_y.notna().sum()), 0, "8"))
        out.append(("label fix old total", int(lf.old_y.notna().sum()), 0, "8"))
        out.append(("label fix wide-spread molecules", int((lf.spread_log >= 1.5).sum()), 0, "8"))
        out.append(("label fix widest spread", lf.spread_log.max(), 2, "8"))
    if os.path.exists("results/pretrained_evaluation.csv"):
        pe = pd.read_csv("results/pretrained_evaluation.csv").set_index("features")
        t = pe.loc["training_cols"]
        out.append(("pretrained auroc", t.auroc, 3, "8"))
        out.append(("pretrained pr_auc", t.pr_auc, 3, "8"))
        out.append(("pretrained false positives", t.fp, 0, "8"))
        out.append(("pretrained estimators fitted", t.estimators_fitted, 0, "8"))
        # The paper quotes the cost of the serving bug, not the two AUROCs either side of it.
        out.append(("pretrained features.py auroc cost",
                    t.auroc - pe.loc["features_py_cols"].auroc, 3, "8"))
    if os.path.exists("results/overfitting_wichka.csv"):
        ow = pd.read_csv("results/overfitting_wichka.csv").dropna(subset=["test_small"])
        g = ow.groupby("split")
        out.append(("wichka in-sample floor", ow.in_sample.min(), 4, "8"))
        out.append(("wichka folds at in-sample 1", int((ow.in_sample == 1.0).sum()), 0, "8"))
        out.append(("wichka lopo overfit_gap", g.overfit_gap.mean()["paper_lopo"], 3, "8"))
        for split in ("scaffold", "scaffold_pub", "paper_lopo"):
            out.append((f"wichka {split} shift_gap", g.shift_gap.mean()[split], 3, "8"))
        lopo = ow[ow.split == "paper_lopo"]
        out.append(("wichka lopo oof", lopo.oof.mean(), 3, "8"))
        out.append(("wichka lopo oof-minus-test", (lopo.oof - lopo.test).mean(), 3, "8"))
    if os.path.exists("results/wichka_phase3_provenance.csv"):
        p3 = pd.read_csv("results/wichka_phase3_provenance.csv").set_index("negatives")
        out.append(("wichka phase3 ki auroc", p3.loc["Ki against an IC50 threshold"].auroc, 3, "8"))
        out.append(("wichka phase3 censored auroc", p3.loc["censored lower bound"].auroc, 3, "8"))
        out.append(("wichka phase3 exact ic50 auroc", p3.loc["exact IC50"].auroc, 3, "8"))
    if os.path.exists("results/wichka_phase3_strict.csv"):
        st = pd.read_csv("results/wichka_phase3_strict.csv")
        out.append(("wichka phase3 strict auroc", st.auroc.mean(), 3, "8"))
    if os.path.exists("results/label_policy_summary.csv"):
        s = pd.read_csv("results/label_policy_summary.csv").set_index("quantity").value
        out.append(("wichka negatives from a Ki", s["their negatives selected on a Ki value"],
                    0, "8"))
        out.append(("wichka negatives with no value", s["their negatives with no value at all"],
                    0, "8"))
        out.append(("wichka negatives censored", s["their negatives that are censored '>' bounds"],
                    0, "8"))
    if os.path.exists("results/overfitting_tier1_cells.csv"):
        c = pd.read_csv("results/overfitting_tier1_cells.csv").set_index("target")
        out.append(("5.21 tg2 lopo pooled shift_gap", c.loc["tg2 paper_lopo pooled"].shift_gap, 3, "5.21"))
        out.append(("5.21 tg2 lopo pooled size_effect", c.loc["tg2 paper_lopo pooled"].size_effect, 3, "5.21"))
    # --- 5.22: the corrected-label sweep ---------------------------------------------------
    if os.path.exists("results/tg2v2_ranking.csv"):
        r = pd.read_csv("results/tg2v2_ranking.csv").set_index(["split", "model"])
        for model in ("xgb", "rf", "logreg", "chemprop"):
            out.append((f"5.22 scaffold {model} auroc", r.loc[("scaffold", model)]["mean"], 3, "5.22"))
        out.append(("5.22 scaffold_pub rf auroc", r.loc[("scaffold_pub", "rf")]["mean"], 3, "5.22"))
        out.append(("5.22 lopo top auroc", r.loc[("paper_lopo", "chemberta_frozen")]["mean"], 3, "5.22"))
    if os.path.exists("results/tg2v2_paired.csv"):
        p = pd.read_csv("results/tg2v2_paired.csv")
        out.append(("5.22 significant pairs", int(p.significant.sum()), 0, "5.22"))
        out.append(("5.22 pairs tested", len(p), 0, "5.22"))
    if os.path.exists("results/tg2v2_errors.csv"):
        e = pd.read_csv("results/tg2v2_errors.csv").set_index(["group", "model"])
        out.append(("5.22 flipped rf error rate", e.loc[("flipped", "rf")].error_rate, 3, "5.22"))
        out.append(("5.22 flipped rf vs carried", e.loc[("flipped", "rf")].vs_carried, 3, "5.22"))
        out.append(("5.22 flipped false positives",
                    int(e.loc["flipped"].fp.sum()), 0, "5.22"))
    # --- 5.25 the ensemble on the frozen folds ---------------------------------------------------
    # Every number in 5.25 is recomputed here, including the bootstrap interval, which uses the
    # project's own convention (BOOT=4000, seed 0) so that it reproduces exactly rather than
    # approximately. The point of the section is that two scaffold splits of the same molecules
    # are not the same folds, so the cross-file gap is checked too.
    if os.path.exists("results/sota_tg2v2.csv"):
        import numpy as np
        from scipy import stats
        s = pd.read_csv("results/sota_tg2v2.csv")
        w = s[s.split == "scaffold"].pivot_table(index="seed", columns="model", values="auroc")
        out.append(("5.25 ensemble auroc", w.ensemble.mean(), 3, "5.25"))
        out.append(("5.25 ensemble sd", w.ensemble.std(ddof=1), 3, "5.25"))
        out.append(("5.25 ensemble seeds", int(w.ensemble.notna().sum()), 0, "5.25"))
        out.append(("5.25 xgb auroc", w.xgb.mean(), 3, "5.25"))
        d = (w.ensemble - w.xgb).dropna()
        rng = np.random.default_rng(0)
        b = rng.choice(np.asarray(d, float), (4000, len(d)), replace=True).mean(1)
        out.append(("5.25 ensemble vs xgb", d.mean(), 4, "5.25"))
        out.append(("5.25 ensemble vs xgb ci lo", float(np.percentile(b, 2.5)), 3, "5.25"))
        out.append(("5.25 ensemble vs xgb ci hi", float(np.percentile(b, 97.5)), 3, "5.25"))
        out.append(("5.25 ensemble vs xgb better seeds", int((d > 0).sum()), 0, "5.25"))
        out.append(("5.25 ensemble vs xgb p", stats.wilcoxon(d).pvalue, 2, "5.25"))
        for m in ("rf", "logreg"):
            dm = (w.ensemble - w[m]).dropna()
            out.append((f"5.25 ensemble vs {m}", dm.mean(), 3, "5.25"))
            out.append((f"5.25 ensemble vs {m} p", stats.wilcoxon(dm).pvalue, 2, "5.25"))
        bri = s[s.split == "scaffold"].pivot_table(index="seed", columns="model", values="brier")
        out.append(("5.25 ensemble brier", bri.ensemble.mean(), 3, "5.25"))
        out.append(("5.25 rf brier", bri.rf.mean(), 3, "5.25"))
        out.append(("5.25 committed-split rf auroc", w.rf.mean(), 3, "5.25"))
        if os.path.exists("results/uncertainty_ensemble_tg2v2.csv"):
            e = pd.read_csv("results/uncertainty_ensemble_tg2v2.csv")
            e = e[e.split == "scaffold"]
            out.append(("5.25 re-derived-split rf auroc",
                        e[e.model == "rf"].auroc.mean(), 3, "5.25"))
            out.append(("5.25 rf gap between the two splits",
                        e[e.model == "rf"].auroc.mean() - w.rf.mean(), 3, "5.25"))

    # The Qwen re-fit shares only 10 of the sweep's 20 scaffold seeds, so its claims come from the
    # merged files (--extra), never from the sweep's own ranking.
    if os.path.exists("results/tg2v2_ranking_auprc_with_extra.csv"):
        q = pd.read_csv("results/tg2v2_ranking_auprc_with_extra.csv").set_index(["split", "model"])
        out.append(("5.22 qwen scaffold auprc", q.loc[("scaffold", "jev_qlora_kl0")]["mean"],
                    3, "5.22"))
    if os.path.exists("results/jev_qlora_tg2_tg2v2.csv") and os.path.exists("results/sota_tg2v2.csv"):
        q = pd.read_csv("results/jev_qlora_tg2_tg2v2.csv")
        s = pd.read_csv("results/sota_tg2v2.csv")
        s = s[(s.split == "scaffold") & s.seed.isin(q.seed)]
        out.append(("5.22 xgb auprc on qwen's seeds", s[s.model == "xgb"].auprc.mean(), 3, "5.22"))
    # --- 5.6 re-run on the corrected labels (sweep doc §11) -------------------------------------
    if os.path.exists("results/sota_tg2v2_bands_scaffold.csv"):
        b = pd.read_csv("results/sota_tg2v2_bands_scaffold.csv")
        lo = b[b.band == "[0.0, 0.4)"]
        out.append(("5.6 v2 lowest band at or below chance", int((lo.auroc <= 0.5).sum()), 0, "5.6"))
        out.append(("5.6 v2 lowest band median auroc", lo.auroc.median(), 3, "5.6"))
        out.append(("5.6 v2 tabpfn lowest band",
                    lo.set_index("model").loc["tabpfn"].auroc, 3, "5.6"))
        out.append(("5.6 v2 lowest band n", int(lo.n_molecules.iloc[0]), 0, "5.6"))
    if os.path.exists("results/uncertainty_conformal_tg2v2.csv"):
        c = pd.read_csv("results/uncertainty_conformal_tg2v2.csv")
        c = c[(c.split == "scaffold") & (c.alpha == 0.1) & (~c.mondrian)]
        out.append(("5.6 v2 conformal coverage", c.coverage.mean(), 3, "5.6"))
        out.append(("5.6 v2 conformal set size", c.mean_set_size.mean(), 3, "5.6"))
        out.append(("5.6 v2 conformal singleton pct", 100 * c.singleton.mean(), 1, "5.6"))
    if os.path.exists("results/uncertainty_selective_tg2v2.csv"):
        sel = pd.read_csv("results/uncertainty_selective_tg2v2.csv")
        sel = sel[sel.split == "scaffold"].groupby(["criterion", "coverage"]).error.mean()
        for crit in ("agreement", "similarity", "random"):
            out.append((f"5.6 v2 selective {crit} at 0.1",
                        sel.loc[(crit, 0.1)], 3, "5.6"))
        out.append(("5.6 v2 selective full coverage", sel.loc[("agreement", 1.0)], 3, "5.6"))
    if os.path.exists("results/calibration_qlora_tg2v2.csv"):
        q = pd.read_csv("results/calibration_qlora_tg2v2.csv")
        base = q[q.calibration == "none"].set_index("seed")
        temp = q[q.calibration == "temperature"].set_index("seed")
        out.append(("5.6 v2 qlora temperature dece", (temp.ece - base.ece).mean(), 3, "5.6"))
        out.append(("5.6 v2 qlora fitted temperature mean", base.temperature.mean(), 2, "5.6"))
        out.append(("5.6 v2 qlora fitted temperature sd", base.temperature.std(), 2, "5.6"))
    for metric in ("auroc", "auprc"):
        f = f"results/tg2v2_paired_{metric}_with_extra.csv"
        if not os.path.exists(f):
            continue
        p = pd.read_csv(f)
        row = p[(p.model_a == "jev_qlora_kl0") & (p.model_b == "xgb")]
        assert len(row) == 1, f"{f}: qwen-vs-xgb row is not unique"
        row = row.iloc[0]
        out.append((f"5.22 qwen vs xgb {metric}", row.delta, 3, "5.22"))
        out.append((f"5.22 qwen folds lost to xgb {metric}",
                    int(row.folds - row.a_wins_folds), 0, "5.22"))
    # --- 5.23: the deterministic 20-seed arm -----------------------------------------------
    # The paper's previous headline QLoRA value had no entry here at all (§10.3), so it was quoted
    # for weeks without ever being recomputed. The arm that replaces it as the primary Qwen result
    # is checked from the start, including the determinism flag that the old arms lacked.
    if os.path.exists("results/jev_qlora_tg2_tg2v2_det20.csv"):
        q = pd.read_csv("results/jev_qlora_tg2_tg2v2_det20.csv")
        assert len(q) == 20, f"the det20 arm has {len(q)} seeds, not 20"
        assert q.deterministic.all(), "a det20 seed was not trained in deterministic mode"
        assert (q.select_rule == "valid_auroc").all(), "a det20 seed used another selection rule"
        out.append(("5.23 det20 qwen auroc", q.auroc.mean(), 3, "5.23"))
        out.append(("5.23 det20 qwen auroc sd", q.auroc.std(), 3, "5.23"))
        out.append(("5.23 det20 qwen auprc", q.auprc.mean(), 3, "5.23"))
        out.append(("5.23 det20 qwen brier", q.brier.mean(), 3, "5.23"))
        out.append(("5.23 det20 qwen ece", q.ece.mean(), 3, "5.23"))
        # Reported as a limitation rather than retuned, so it must stay honest in the paper.
        out.append(("5.23 det20 seeds at the epoch budget",
                    int((q.best_epoch == q.epochs_budget).sum()), 0, "5.23"))
    if os.path.exists("results/det20_standing.csv"):
        s = pd.read_csv("results/det20_standing.csv")
        t = s[s.fold == "test"].set_index("model")
        # The whole §5.23 table, not just the AUROC column: a table is a set of claims, and the
        # ones left unchecked are the ones that drift.
        for model in ("xgb", "rf", "logreg", "qwen_det20"):
            r = t.loc[model]
            out.append((f"5.23 det20 {model} auroc", r.auroc_mean, 3, "5.23"))
            out.append((f"5.23 det20 {model} auroc sd", r.auroc_sd, 3, "5.23"))
            for col, name in (("auprc_mean", "auprc"), ("brier_mean", "brier"),
                              ("ece_mean", "ece")):
                out.append((f"5.23 det20 {model} {name}", r[col], 3, "5.23"))
        # The paired deltas the section quotes, and the seed counts behind them.
        for model in ("xgb", "rf", "logreg"):
            r = t.loc[model]
            out.append((f"5.23 det20 d auroc vs {model}", r.d_auroc, 3, "5.23"))
            out.append((f"5.23 det20 qwen better seeds auroc vs {model}",
                        int(r.qwen_better_seeds_auroc), 0, "5.23"))
        # The Brier deficit is quoted as a range across the three baselines, so the range is what
        # gets checked -- checking each value would demand digits the paper does not print.
        d_brier = t.loc[["xgb", "rf", "logreg"], "d_brier"]
        out.append(("5.23 det20 d brier smallest", d_brier.max(), 3, "5.23"))
        out.append(("5.23 det20 d brier largest", d_brier.min(), 3, "5.23"))
    if os.path.exists("results/det20_aurc.csv"):
        a = pd.read_csv("results/det20_aurc.csv")
        a = a[a.fold == "test"].groupby("model").aurc.mean()
        for model in ("xgb", "rf", "logreg", "qwen_det20"):
            out.append((f"5.23 det20 {model} aurc", a.loc[model], 3, "5.23"))
    if os.path.exists("results/det20_overlap.csv"):
        o = pd.read_csv("results/det20_overlap.csv")
        # §5.23 and §7.1 quote this as a range; both ends are checked.
        out.append(("5.23 det20 phi errors min", o.phi_errors_mean.min(), 2, "5.23"))
        out.append(("5.23 det20 phi errors max", o.phi_errors_mean.max(), 2, "5.23"))
    if os.path.exists("results/det20_draw_delta.csv"):
        d = pd.read_csv("results/det20_draw_delta.csv").set_index("metric")
        # The headline of 5.23: nondeterminism does not bias the mean but moves single seeds by
        # several times the effect the paper compares.
        out.append(("5.23 draw delta auroc max", d.loc["auroc"].d_abs_max, 3, "5.23"))
        # 4 dp: at 3 this value sits on a rounding boundary (0.0315), and the paper should quote a
        # figure that recomputes exactly rather than one that depends on the rounding mode.
        out.append(("5.23 draw delta auroc mean abs", d.loc["auroc"].d_abs_mean, 4, "5.23"))
    # --- 5.24: post-hoc calibration of the deterministic arm --------------------------------
    if os.path.exists("results/calibration_det20/per_seed.csv"):
        c = pd.read_csv("results/calibration_det20/per_seed.csv")
        t = c[c.fold == "test"]
        assert t.seed.nunique() == 20, f"calibration covers {t.seed.nunique()} seeds, not 20"
        for kind in ("none", "temperature", "platt", "isotonic", "selected"):
            g = t[t.calibration == kind]
            for metric in ("brier", "ece", "logloss"):
                out.append((f"5.24 {kind} {metric}", g[metric].mean(), 4, "5.24"))
            out.append((f"5.24 {kind} auroc", g.auroc.mean(), 4, "5.24"))
        # The construction check the section leans on: a monotone calibrator cannot move AUROC.
        base = t[t.calibration == "none"].set_index("seed").auroc
        for kind in ("temperature", "platt"):
            moved = (t[t.calibration == kind].set_index("seed").auroc - base).abs().max()
            assert moved == 0, f"{kind} moved AUROC by {moved}; §5.24 claims exactly zero"
    if os.path.exists("results/calibration_det20/summary.csv"):
        s = pd.read_csv("results/calibration_det20/summary.csv")
        s = s[s.fold == "test"].set_index(["calibration", "metric"])
        for kind, metric in (("selected", "brier"), ("selected", "logloss"), ("selected", "ece"),
                             ("temperature", "brier"), ("isotonic", "logloss")):
            r = s.loc[(kind, metric)]
            out.append((f"5.24 d {kind} {metric}", r.d_mean, 4, "5.24"))
            out.append((f"5.24 improved seeds {kind} {metric}", int(r.improved_seeds), 0, "5.24"))
        # Stated in §5.24 as the honest qualification; if it ever becomes significant the section
        # is wrong, so the assertion is here rather than left to a reader.
        assert s.loc[("selected", "ece")].p_holm > 0.05, \
            "§5.24 says the ECE improvement is not significant, but it now is"
        assert s.loc[("selected", "brier")].p_holm < 0.05, \
            "§5.24 says the Brier improvement survives Holm, but it no longer does"
    if os.path.exists("results/calibration_det20/selection.csv"):
        ch = pd.read_csv("results/calibration_det20/selection.csv")
        out.append(("5.24 fitted temperature mean", ch.temperature.mean(), 2, "5.24"))
        out.append(("5.24 fitted temperature sd", ch.temperature.std(), 2, "5.24"))
        out.append(("5.24 seeds choosing no calibration",
                    int((ch.chosen == "none").sum()), 0, "5.24"))
    # The resolution floor of docs/determinism_2026-11-11.md. Recomputed here because §5.22 and §8
    # now quote it in place of the bit-reproducibility tolerance, and because the whole point of
    # that document is that these are measurements rather than an account of noise.
    if os.path.exists("results/rf_repeats_paper_lopo.csv"):
        r = pd.read_csv("results/rf_repeats_paper_lopo.csv")
        per_fold = r.groupby(["seed", "arm"]).auroc.agg(lambda s: s.max() - s.min()).unstack()
        for arm in ("permute", "reseed"):
            means = r[r.arm == arm].groupby("repeat").auroc.mean()
            out.append((f"rf {arm} mean spread", means.max() - means.min(), 4, "8"))
            out.append((f"rf {arm} worst fold spread", per_fold[arm].max(), 4, "8"))
        out.append(("rf repeat mean", r[r.arm == "repeat"].groupby("repeat").auroc.mean().mean(),
                    4, "8"))
        assert float(per_fold["repeat"].max()) == 0.0, (
            "the repeat arm is no longer bit-exact; determinism_2026-11-11.md's control is gone")
        pm = r[r.arm == "permute"].groupby("repeat").auroc.mean()
        out.append(("rf permute mean low", pm.min(), 4, "8"))
        out.append(("rf permute mean high", pm.max(), 4, "8"))
    out += claims_526()
    out += claims_stereo_dupes()
    return out


def claims_stereo_dupes():
    """§3.4's repeated-constitution counts, recomputed. The leakage count is the load-bearing one:
    it is 0, and if it ever stops being 0 the section is wrong and a result may be inflated."""
    from rdkit import Chem

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.data import tg2

    df = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))

    def flat(s):
        m = Chem.MolFromSmiles(s)
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m)

    df["flat"] = [flat(s) for s in df.smiles]
    size = df.groupby("flat").size()
    rep = size[size > 1]
    out = [("3.4 distinct constitutions", df.flat.nunique(), 0, "3.4"),
           ("3.4 repeated constitutions", len(rep), 0, "3.4"),
           ("3.4 rows in repeated groups", int(rep.sum()), 0, "3.4"),
           ("3.4 groups with both labels", int((df.groupby("flat").y.nunique() > 1).sum()), 0,
            "3.4")]

    def stereo(s):
        return any(t in s for t in ("@", "/", "\\"))

    pure = sum(1 for _, g in df.groupby("flat")
               if len(g) > 1 and len({s for s in g.smiles if stereo(s)}) < 2)
    out.append(("3.4 pure duplicate groups", pure, 0, "3.4"))
    out.append(("3.4 genuine isomer groups", len(rep) - pure, 0, "3.4"))
    if os.path.exists("results/stereo_dupes.csv"):
        d = pd.read_csv("results/stereo_dupes.csv")
        assert int(d.dup_groups_straddling_test.max()) == 0, (
            "a repeated constitution now straddles a fold boundary; paper section 3.4 says 0 and "
            "a result may be leakage-inflated")
        out.append(("3.4 straddling pairs", int(d.dup_groups_straddling_test.max()), 0, "3.4"))
        out.append(("3.4 seeds checked", int(d.seed.nunique()), 0, "3.4"))
    return out


def claims_526():
    """§5.26: SMILES invariance and the augmentation thread, recomputed from the rescores.

    Every stage of this thread already has its own report guard (check_smiles_aug_*.py), but those
    check the stage reports, not the manuscript, and §10.3's standing lesson is that the number
    nothing recomputes is the number that goes stale. The metric definitions are imported from
    analyse_smiles_aug rather than reimplemented, so this cannot drift from the reports by
    redefining a flip.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from analyse_smiles_aug import per_molecule, per_seed_metrics

    out = []

    # --- the v1 measurement (docs/qwen_smiles_invariance_2026-11-23.md) -------------------------
    # That report averages its flip rate and log-odds shift over the twelve (seed, variant) groups,
    # which is the unit its Wilcoxon test uses; the augmentation reports average over molecules
    # instead. The two differ (16.4% against 16.8% on the same rows), §5.26 quotes both and says
    # so, and both are recomputed here.
    grouped = {}
    for tag, path in (("finetuned", "results/qwen_smiles_invariance.csv"),
                      ("base", "results/qwen_smiles_invariance_base.csv")):
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        d["arm"] = tag
        m = per_seed_metrics(d).mean(numeric_only=True)
        out.append((f"5.26 v1 {tag} spearman", m.spearman, 3, "5.26"))
        out.append((f"5.26 v1 {tag} canonical auroc", m.auroc_canonical, 3, "5.26"))
        out.append((f"5.26 v1 {tag} rewritten auroc", m.auroc_rewritten, 3, "5.26"))
        canon = d[d.variant == 0].set_index(["seed", "smiles"]).logodds
        v = d[d.variant > 0]
        ref = canon.loc[list(zip(v.seed, v.smiles))].to_numpy()
        # "dlo", not "shift": a column named shift would shadow DataFrameGroupBy.shift.
        v = v.assign(flip=(v.logodds > 0).to_numpy() != (ref > 0),
                     dlo=abs(v.logodds.to_numpy() - ref))
        g = v.groupby(["seed", "variant"])
        grouped[tag] = g.flip.mean()
        out.append((f"5.26 v1 {tag} flip % over groups", 100 * grouped[tag].mean(), 1, "5.26"))
        out.append((f"5.26 v1 {tag} logodds shift over groups", g.dlo.mean().mean(), 3, "5.26"))
        if tag == "finetuned":
            out.append(("5.26 v1 per-molecule flip %",
                        100 * per_molecule(d).flip.mean(), 1, "5.26"))
            out.append(("5.26 v1 molecules", d.smiles.nunique(), 0, "5.26"))
            out.append(("5.26 v1 variant scorings", len(v), 0, "5.26"))
    if len(grouped) == 2:
        d = grouped["finetuned"] - grouped["base"]
        out.append(("5.26 v1 paired flip gap pp", 100 * d.mean(), 1, "5.26"))
        assert len(d) == 12, f"the paired comparison now has {len(d)} groups, not 12"

    # --- the pilot and stages 1-2, from the committed per-seed tables ---------------------------
    pilot = pd.read_csv("results/smiles_aug_per_seed.csv").groupby("arm").mean(numeric_only=True)
    for tag, name in (("smilesaug_A", "A"), ("smilesaug_C", "C")):
        r = pilot.loc[tag]
        out.append((f"5.26 pilot {name} flip %", 100 * r.flip_rate, 1, "5.26"))
        out.append((f"5.26 pilot {name} spearman", r.spearman, 3, "5.26"))
        out.append((f"5.26 pilot {name} canonical auroc", r.auroc_canonical, 3, "5.26"))
        out.append((f"5.26 pilot {name} rewritten auroc", r.auroc_rewritten, 3, "5.26"))
        out.append((f"5.26 pilot {name} confident-half flip %",
                    100 * r.flip_rate_confident_half, 1, "5.26"))
        out.append((f"5.26 pilot {name} mean abs logodds", r.mean_abs_logodds, 2, "5.26"))

    s1 = pd.read_csv("results/smiles_aug_stage1_per_seed.csv").groupby("arm").mean(
        numeric_only=True)
    out.append(("5.26 stage1 E flip %", 100 * s1.loc["smilesaug_E"].flip_rate, 1, "5.26"))
    out.append(("5.26 stage1 E spearman", s1.loc["smilesaug_E"].spearman, 3, "5.26"))

    s2 = pd.read_csv("results/smiles_aug_stage2_per_seed.csv").set_index(["arm", "seed"])
    ctl, arm = s2.loc["tg2v2_det20"], s2.loc["smilesaug_E2"]
    out.append(("5.26 stage2 control flip %", 100 * ctl.flip_rate.mean(), 1, "5.26"))
    out.append(("5.26 stage2 E2 flip %", 100 * arm.flip_rate.mean(), 1, "5.26"))
    out.append(("5.26 stage2 canonical auroc delta",
                (arm.auroc_canonical - ctl.auroc_canonical).mean(), 3, "5.26"))
    out.append(("5.26 stage2 rewritten auroc delta",
                (arm.auroc_rewritten - ctl.auroc_rewritten).mean(), 3, "5.26"))

    # --- step A's epoch curve ------------------------------------------------------------------
    s3 = pd.read_csv("results/smiles_aug_stage3a_per_seed.csv").groupby("arm").mean(
        numeric_only=True)
    for ep in (1, 2, 3):
        r = s3.loc[f"smilesaug_E2_ep{ep}"]
        out.append((f"5.26 stepA epoch {ep} canonical auroc", r.auroc_canonical, 3, "5.26"))
        out.append((f"5.26 stepA epoch {ep} spearman", r.spearman, 3, "5.26"))
    out.append(("5.26 stepA epoch 1 flip %",
                100 * s3.loc["smilesaug_E2_ep1"].flip_rate, 1, "5.26"))

    # --- step B's two prespecified counts, from the same helper the step-B guard uses -----------
    from analyse_matched_epoch import cells
    t = cells()
    out.append(("5.26 stepB cells E2 flip lower", int((t.arm_flip < t.ctl_flip).sum()), 0, "5.26"))
    out.append(("5.26 stepB cells E2 spearman higher",
                int((t.arm_spearman > t.ctl_spearman).sum()), 0, "5.26"))
    return out


def locate(claim, text):
    """(needle, hits, scope_label) for one claim against the paper text.

    Searching the whole paper for a digit string is too weak for a number that also occurs
    elsewhere: every one of 5.14's matched penalties "passed" against an unrelated ridge RMSE, a
    Holm delta and a p-value while the section itself quoted different numbers. A claim may
    therefore name, as its fourth element, the section that must carry it, and then only that
    section is searched. Shared with tests/test_paper.py so both apply the same rule.
    """
    value, dp = claim[1], claim[2]
    anchor = claim[3] if len(claim) > 3 else None
    # Thousands separators are stripped as well as spaces and the Unicode minus, so a claim of
    # 1840 matches a paper that writes "1,840". Stripping can only add matches, never remove one.
    flat = text.replace("−", "-").replace(" ", "").replace(",", "")
    if anchor is None:
        scope, scope_label = flat, ""
    else:
        heads = re.split(r"\n(?=#{2,3} )", text)
        hit = [q for q in heads
               if q.split("\n", 1)[0].lstrip("# ").strip().startswith(anchor)]
        if not hit:
            raise LookupError(f"no section of {PAPER} starts with {anchor!r}")
        scope = hit[0].replace("−", "-").replace(" ", "").replace(",", "")
        scope_label = anchor.split()[0]
    # A value may appear with or without its sign/zero padding; match the digit string.
    needle = f"{float(value):.{dp}f}".lstrip("-")
    return needle, scope.count(needle), scope_label


def main():
    text = io.open(PAPER, encoding="utf-8").read()
    bad = []
    print(f"{'claim':<46}{'computed':>10}  hits  verdict  scope")
    for claim in claims():
        label, value, dp = claim[:3]
        anchor = claim[3] if len(claim) > 3 else None
        needle, hits, scope_label = locate(claim, text)
        s = f"{float(value):.{dp}f}"
        # This is a presence test, not an attribution test: it says the number is somewhere in the
        # paper, not that it is in the sentence that should carry it. A short or repeated digit
        # string can match coincidentally, so the hit count is printed and anything matching in
        # several places is flagged WEAK rather than reported as a clean pass.
        soft = (hits > 2 or len(needle) <= 3) and anchor is None
        verdict = "MISSING" if hits == 0 else ("weak" if soft else "ok")
        print(f"{label:<46}{s:>10}  {hits:>4}  {verdict:<7}  {scope_label}")
        if hits == 0:
            bad.append((label, s))
    if bad:
        print("\nFAIL: these computed values do not appear in the paper:")
        for label, s in bad:
            print(f"  {label} = {s}")
        sys.exit(1)
    print(f"\nOK: all {len(claims())} recomputed values appear in {PAPER}")
    print("'weak' means the digit string matches in several places or is very short, so presence\n"
          "there is not evidence the right sentence carries it. Those need reading, not trusting.")


if __name__ == "__main__":
    main()
