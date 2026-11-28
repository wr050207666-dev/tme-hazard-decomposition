"""Check the comparison cell states named in the proposal without relabeling cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

import reaudit_historical_document_validation_20261119 as pathways
import review_cell_states as review
from evaluate_research_baseline import save_json


def check(annotation, document_folder):
    a = sc.read_h5ad(annotation / "cell_states_and_latent.h5ad")
    expression = sc.read_h5ad(pathways.ROOT / a.uns["annotation_expression_source"])
    assert a.obs_names.equals(expression.obs_names)
    for name in ("lineage", "within_state", "total_counts_5mad_flag", "n_genes_by_counts_5mad_flag"):
        expression.obs[name] = a.obs[name]
    anchors = review.add_identity_scores(expression)
    metadata = review.state_metadata(expression, "within_state", anchors)
    markers, panels, _ = pathways.panels()
    programs = {
        "Mal": ["proliferation", "heldout_E2F", "heldout_G2M", "heldout_DNA_replication"],
        "Endo.": ["angiogenic_endothelial_candidate", "heldout_angiogenesis", "heldout_VEGF", "heldout_vasculature_development"],
    }
    gene_sets = {name: (markers | panels)[name] for group in programs.values() for name in group}
    pathways.score(expression, gene_sets)
    selected_genes = set().union(*map(set, gene_sets.values()))
    reference = expression[:, expression.var_names.isin(selected_genes)].copy()
    for label in gene_sets:
        reference.obs[label] = -reference.obs[label]
    reference.X.data *= -1
    thresholds = review.get_json(annotation / "frozen_review_protocol.json")
    evidence = review.evidence(reference, "within_state", gene_sets, metadata, thresholds,
                               program_map=programs, include_pathways=False)
    group_map = {(e["state_id"], e["program"]): e for e in evidence}
    candidate = {}
    for lineage, required in programs.items():
        eligible = [row["state_id"] for row in metadata if row["lineage"] == lineage and not row["identity_review_flag"]]
        candidate[lineage] = [cluster for cluster in eligible if all(group_map[cluster, name]["passes_exploratory_review"] for name in required)]

    annotations = pd.read_csv(document_folder / "state_annotation_and_aggregation_map.csv", keep_default_na=False)
    primary = annotations.loc[annotations.resolution.eq("r06")]
    cytotoxic = primary.loc[primary.supporting_programs.str.contains("cytotoxic_program"), ["source_cluster", "lineage"]]
    b_cells = a.obs.lineage.eq("B.cell")
    assert b_cells.any()
    b_genes = markers["B_lineage"]
    b = expression[b_cells, b_genes].X
    positive = np.asarray((b > 0).sum(axis=1)).ravel()
    result = {
        "scope": "Frozen reference expression and seed-0 Leiden labels. Same-lineage paired contrasts use the frozen marker rules with the direction reversed for lower activity. Neither patient outcomes nor risk model fits are used.",
        "cytotoxic_T_NK_clusters": cytotoxic.to_dict(orient="records"),
        "B_lineage_cells": int(b_cells.sum()),
        "B_lineage_cells_detecting_at_least_two_B_markers": int((positive >= 2).sum()),
        "lower_proliferation_tumor_candidates": candidate["Mal"],
        "lower_angiogenesis_Endo_candidates": candidate["Endo."],
        "normal_endothelial_control": "The reference comprises tumor samples. Relative angiogenesis levels alone cannot establish identity as normal-tissue endothelium.",
        "lower_direction_paired_evidence": evidence,
    }
    save_json(document_folder / "document_reference_state_checks.json", result)
    print({k: v for k, v in result.items() if k != "lower_direction_paired_evidence"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("document_folder", type=Path)
    args = parser.parse_args()
    check(args.annotation, args.document_folder)
