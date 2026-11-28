from pathlib import Path
import json
import sys

import anndata as ad
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "scSurv-main" / "outputs"
FORMAL = OLD / "formal_455_document_validation_20261120"
V5 = OLD / "formal_455_marker_reclustered_20261123_v5"
PREP = OLD / "data_preparation_paper_20261118_corrected"
CLUSTERS = OLD / "end" / "GSE115978_marker聚类重跑_20261123_v2"
PACKAGE = ROOT / "outputs" / "TME_课程交付_20261126"
OUT = PACKAGE / "实验"
sys.path.insert(0, str(PACKAGE / "runtime"))


def bio_validation():
    from gseapy import prerank, __version__

    data = ad.read_h5ad(CLUSTERS / "GSE115978_marker_reclustered.h5ad")
    labels = pd.read_csv(V5 / "cell_state_assignments.csv").set_index("cell_id").loc[data.obs_names]
    names = pd.read_csv(CLUSTERS / "cluster_marker_based_names.csv")
    cluster_names = names.set_index("within_state")
    heldout = json.loads((FORMAL / "patient_pathway_panels.json").read_text(encoding="utf-8"))["panels"]
    lineages = {
        "T.CD4": ["heldout_PD1_signaling"],
        "T.CD8": ["heldout_PD1_signaling"],
        "T.cell": ["heldout_PD1_signaling"],
        "Macrophage": ["heldout_IL10_signaling"],
        "CAF": ["heldout_ECM", "heldout_TGFbeta"],
        "Mal": ["heldout_E2F", "heldout_G2M"],
        "Endo.": ["heldout_angiogenesis", "heldout_VEGF"],
    }
    tests = []
    perm = 2000
    for cluster, same_cluster in labels.groupby("within_state", sort=True):
        lineage = str(cluster_names.loc[cluster, "lineage"])
        if lineage not in lineages:
            continue
        same_lineage = labels[labels["lineage"] == lineage]
        pair_effects = []
        for _, sample in same_lineage.groupby("samples"):
            a = data.obs_names.get_indexer(sample.index[sample["within_state"] == cluster])
            b = data.obs_names.get_indexer(sample.index[sample["within_state"] != cluster])
            if len(a) >= 3 and len(b) >= 3:
                pair_effects.append(np.asarray(data.X[a].mean(0) - data.X[b].mean(0)).ravel())
        matched_panels = {k: list(set(heldout[k]).intersection(data.var_names)) for k in lineages[lineage]}
        matched_panels = {k: sorted(v) for k, v in matched_panels.items()}
        result = {}
        status = "too_few_comparable_samples"
        if len(pair_effects) >= 4:
            effects = np.mean(pair_effects, axis=0)
            ranking = pd.Series(effects[effects != 0], index=data.var_names[effects != 0], name="effect")
            ranking = ranking.sort_index().sort_values(ascending=False, kind="stable")
            if len(ranking) >= 50:
                rank = prerank(rnk=ranking, gene_sets=matched_panels, outdir=None, min_size=8, max_size=1000,
                               permutation_num=perm, threads=1, seed=42, verbose=False, ascending=None)
                result = rank.res2d.set_index("Term").to_dict("index")
                status = "insufficient_detected_pathway_genes"
        for name, genes in matched_panels.items():
            test = {"cluster": cluster, "lineage": lineage, "cells": len(same_cluster),
                    "marker_status": cluster_names.loc[cluster, "review_status"],
                    "marker_candidate": cluster_names.loc[cluster, "candidate_program"],
                    "pathway": name, "paired_samples": len(pair_effects),
                    "genes_in_reference": len(genes), "status": status}
            if name in result:
                r = result[name]
                test.update(status="tested", NES=float(r["NES"]),
                            nominal_p=max(float(r["NOM p-val"]), 1 / (perm + 1)),
                            leading_genes=r["Lead_genes"])
            tests.append(test)
    evidence = pd.DataFrame(tests)
    tested = evidence["status"] == "tested"
    evidence.loc[tested, "q_BH_all_cluster_pathways"] = multipletests(evidence.loc[tested, "nominal_p"], method="fdr_bh")[1]
    evidence["positive_pathway_evidence"] = (evidence["NES"] > 0) & (evidence["q_BH_all_cluster_pathways"] < .05)
    evidence.to_csv(OUT / "P6_细胞小簇与核心通路核对.csv", index=False, encoding="utf-8-sig")
    published = pd.crosstab(labels["state_r06"], labels["cell.types"])
    published.to_csv(OUT / "P6_20状态对照原研究细胞类型.csv", encoding="utf-8-sig")
    meta = {
        "clusters_total": len(names), "cluster_pathway_combinations": len(evidence),
        "tests_with_enough_data": int(tested.sum()),
        "positive_pathways_by_lineage": evidence[evidence["positive_pathway_evidence"]].groupby("lineage").size().to_dict(),
        "tool": f"gseapy {__version__} prerank", "permutations": perm, "seed": 42,
        "matrix": str(CLUSTERS / "GSE115978_marker_reclustered.h5ad"),
        "pathway_source": str(FORMAL / "patient_pathway_panels.json"),
        "comparison": "Average within-sample cluster-versus-rest effect in the same lineage, requiring ≥3 cells on each side in ≥4 samples. Tied effects sorted alphabetically. Gene-set permutations, pooled BH across tested cluster × pathway combinations. The cells are reused from discovery, so pathway results are internal functional support, not independent accuracy.",
    }
    (OUT / "P6_核心状态通路方法.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


def clinical_association():
    predictions = pd.read_csv(V5 / "marker_reclustered_seed0_predictions.csv")
    clinical = pd.read_csv(PREP / "patient_clinical.csv")
    merged = predictions.merge(clinical[["sample_id", "age_years", "sex", "stage_group"]],
                               on="sample_id", how="inner", validate="one_to_one")
    assert len(merged) == 455
    merged = merged.dropna(subset=["age_years", "sex", "stage_group"]).copy()
    merged = merged[merged["stage_group"].isin(["0", "I", "II", "III", "IV"])]
    assert len(merged) == 407
    training = merged.loc[merged.split == "train", "marker_reclustered"]
    merged["score_one_train_SD"] = (merged["marker_reclustered"] - training.mean()) / training.std()
    merged["age_per_10_years"] = merged.age_years / 10
    merged["male"] = (merged.sex == "male").astype(int)
    merged["subtype_2"] = (merged.marker_reclustered_subtype == 2).astype(int)
    rows = []
    for split, group in merged.groupby("split"):
        for covariate in ("score_one_train_SD", "subtype_2"):
            cols = ["survival_times", "event", "stage_group", "age_per_10_years", "male", covariate]
            subset = group.loc[:, cols]
            assert subset[covariate].nunique() > 1
            fit = CoxPHFitter().fit(subset, "survival_times", "event", strata=["stage_group"])
            stats = fit.summary.loc[covariate]
            ph = proportional_hazard_test(fit, subset, time_transform="rank").summary.loc[covariate, "p"]
            rows.append({"split": split, "n": len(group), "events": int(group.event.sum()), "term": covariate,
                         "adjustment": "age and sex; stage strata", "HR": float(stats["exp(coef)"]),
                         "lower_95": float(stats["exp(coef) lower 95%"]), "upper_95": float(stats["exp(coef) upper 95%"]),
                         "wald_p": float(stats["p"]), "schoenfeld_P": float(ph)})
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "P9_20状态风险与亚型调整后关联.csv", index=False, encoding="utf-8-sig")
    print(output.to_string(index=False))


if __name__ == "__main__":
    clinical_association()
    bio_validation()
