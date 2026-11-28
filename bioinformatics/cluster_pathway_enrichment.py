"""Sample-paired cluster contrasts and pre-ranked pathway enrichment."""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def run(expression, assignments, annotations, panels, output):
    from gseapy import prerank, __version__

    data = ad.read_h5ad(expression)
    labels = pd.read_csv(assignments).set_index("cell_id").loc[data.obs_names]
    if not np.array_equal(labels["within_state"].astype(str), data.obs["within_marker_primary"].astype(str)):
        raise ValueError("The expression object and assignment table must use the same within-lineage partition.")
    names = pd.read_csv(annotations)
    cluster_names = names.set_index("within_state")
    heldout = json.loads(panels.read_text(encoding="utf-8"))["panels"]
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
    evidence["q_BH_all_cluster_pathways"] = np.nan
    if tested.any():
        evidence.loc[tested, "q_BH_all_cluster_pathways"] = multipletests(
            evidence.loc[tested, "nominal_p"], method="fdr_bh"
        )[1]
    else:
        evidence["NES"] = np.nan
    evidence["positive_pathway_evidence"] = (evidence["NES"] > 0) & (evidence["q_BH_all_cluster_pathways"] < .05)
    evidence.to_csv(output / "cluster_pathway_evidence.csv", index=False, encoding="utf-8-sig")
    published = pd.crosstab(labels["state_r06"], labels["cell.types"])
    published.to_csv(output / "state_by_published_cell_type.csv", encoding="utf-8-sig")
    meta = {
        "clusters_total": len(names), "cluster_pathway_combinations": len(evidence),
        "tests_with_enough_data": int(tested.sum()),
        "positive_pathways_by_lineage": evidence[evidence["positive_pathway_evidence"]].groupby("lineage").size().to_dict(),
        "tool": f"gseapy {__version__} prerank", "permutations": perm, "seed": 42,
        "matrix": str(expression),
        "pathway_source": str(panels),
        "comparison": "Average within-sample cluster-versus-rest effect in the same lineage, requiring ≥3 cells on each side in ≥4 samples. Tied effects sorted alphabetically. Gene-set permutations, pooled BH across tested cluster × pathway combinations. The cells are reused from discovery, so pathway results are internal functional support, not independent accuracy.",
    }
    (output / "run_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)



def main():
    config = Path(__file__).resolve().parent / "config"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--panels", type=Path, default=config / "patient_pathway_panels.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.expression, args.assignments, args.annotations, args.panels, args.output)


if __name__ == "__main__":
    main()
