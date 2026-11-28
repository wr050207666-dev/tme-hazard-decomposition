"""Reaggregate the frozen formal 455-patient scSurv run using the 2026-11-23 GSE marker reclustering.

The original formal output is read-only. This script writes a separate versioned output directory.
The VAE, deconvolution weights, patient split, and seed-0 Cox baseline remain frozen; only cell-state
membership is changed, after which state-abundance Cox and dependent patient profiles are refit.
"""
from __future__ import annotations

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "2"

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / ".analysis_deps")]

import scanpy as sc
import torch
from lifelines.statistics import proportional_hazard_test
from sklearn.preprocessing import StandardScaler

import assemble_document_results as assembly
import audit_historical_state_resolution_20261119 as audit
import continue_historical_document_robustness_20261119 as robustness
import explore_historical_423_20261118 as model_utils
import validate_document_results as validation
from evaluate_research_baseline import save_json, safe_cindex, bootstrap_cindex

PREP = ROOT / "outputs/data_preparation_paper_20261118_corrected"
BASELINE = ROOT / "outputs/scsurv_paper_reproduction_20261118_corrected_100runs/seed_000/attempt_01"
FORMAL = ROOT / "outputs/formal_455_document_validation_20261120"
RECLUSTER = ROOT / "outputs/end/GSE115978_marker聚类重跑_20261123_v2"
FULL_CV = FORMAL / "full_model_cross_validation"
OUT = ROOT / "outputs/formal_455_marker_reclustered_20261123_v5"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_frame_json(frame: pd.DataFrame, path: Path) -> None:
    frame.to_json(path, orient="table", indent=2)


def prepare_assignments(model_input: sc.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_cell = pd.read_csv(RECLUSTER / "per_cell_original_and_reclustered_labels.csv", dtype={"cell_id": str})
    marker_calls = pd.read_csv(RECLUSTER / "cluster_marker_based_names.csv")
    formal_cells = pd.read_csv(FORMAL / "cell_state_assignments.csv", dtype={"cell_id": str})
    ids = model_input.obs_names.astype(str).to_numpy()
    assert per_cell.cell_id.astype(str).tolist() == ids.tolist(), "recluster cells do not exactly match formal reference order"
    assert formal_cells.cell_id.astype(str).tolist() == ids.tolist(), "formal cell table order does not match model reference"
    supported = marker_calls.loc[
        marker_calls.review_status.eq("marker_supported_exploratory_candidate")
    ].set_index("within_state")
    assert len(supported) == 14 and marker_calls.within_state.nunique() == 60
    mapping = {}
    rows = []
    for _, row in marker_calls.iterrows():
        cluster = str(row.within_state)
        lineage = str(row.lineage)
        if row.review_status == "marker_supported_exploratory_candidate":
            state = f"{lineage}__{row.candidate_program}"
            call = "marker-supported candidate"
        else:
            state = "Undefined__unassigned" if lineage == "Undefined" else f"{lineage}__unresolved"
            call = "retained in broad lineage; substate unresolved"
        mapping[cluster] = state
        rows.append({
            "reclustered_cluster": cluster, "lineage": lineage, "cells": int(row.n_cells),
            "source_samples": int(row.n_samples), "review_status": str(row.review_status),
            "candidate_program": None if pd.isna(row.candidate_program) else str(row.candidate_program),
            "q_BH": None if pd.isna(row.q_BH) else float(row.q_BH),
            "aggregation_state": state, "aggregation_rule": call,
        })
    per_cell["lineage"] = per_cell["lineage"].astype(str)
    per_cell["within_state"] = per_cell["within_marker_primary"].astype(str)
    per_cell["state_r06"] = per_cell.within_state.map(mapping)
    assert per_cell.state_r06.notna().all()
    per_cell = per_cell.set_index("cell_id", drop=True)
    per_cell.index = per_cell.index.astype(str)
    assert per_cell.index.tolist() == ids.tolist()
    per_cell.to_csv(OUT / "cell_state_assignments.csv", index_label="cell_id", encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(OUT / "cluster_to_risk_state_map.csv", index=False, encoding="utf-8-sig")
    counts = per_cell.state_r06.value_counts().sort_index()
    save_json(OUT / "state_counts.json", {
        "cells": len(per_cell), "reclustered_clusters": len(marker_calls), "marker_supported_candidate_clusters": len(supported),
        "unresolved_clusters": int(len(marker_calls) - len(supported)), "risk_aggregation_states": int(len(counts)),
        "state_cell_counts": counts.to_dict(),
        "rule": "The 14 exploratory marker-supported clusters retain candidate program labels; remaining cells are retained under their broad lineage, and undefined cells remain unassigned.",
        "important_limit": "Candidate evidence uses the same GSE115978 data used for clustering; it is internal expression support, not independent ground truth.",
    })
    return per_cell, pd.DataFrame(rows)


def pathway_check(patients: pd.DataFrame, profiles: dict[str, np.ndarray]) -> None:
    bulk = sc.read_h5ad(PREP / "bulk_model_counts.h5ad")
    assert bulk.obs_names.astype(str).tolist() == patients.index.astype(str).tolist()
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    panels = json.loads((FORMAL / "patient_pathway_panels.json").read_text(encoding="utf-8"))["panels"]
    scores = pd.DataFrame(index=patients.index)
    panel_coverage = {}
    for name, genes in panels.items():
        available = [gene for gene in genes if gene in bulk.var_names]
        panel_coverage[name] = {"panel_genes": len(genes), "available_genes": len(available), "available": available}
        if available:
            sc.tl.score_genes(bulk, available, score_name=name, random_state=42, use_raw=False)
            scores[name] = bulk.obs[name].to_numpy()
    for name, prefixes in {
        "T_fraction": ["T.CD4__", "T.CD8__", "T.cell__"], "NK_fraction": ["NK__"],
        "B_fraction": ["B.cell__"], "Macrophage_fraction": ["Macrophage__"],
        "CAF_fraction": ["CAF__"], "Mal_fraction": ["Mal__"],
    }.items():
        mask = np.array([any(str(state).startswith(prefix) for prefix in prefixes) for state in profiles["state_ids"]])
        scores[name] = profiles["abundance"][:, mask].sum(axis=1)
    for gene in ["PDCD1", "LAG3", "HAVCR2", "CTLA4", "TIGIT"]:
        if gene in bulk.var_names:
            scores[f"gene_{gene}"] = np.asarray(bulk[:, gene].X.toarray()).ravel()
    scores["subtype"] = patients.document_subtype.to_numpy()
    scores["split"] = patients.split.to_numpy()
    scores.to_csv(OUT / "patient_subtype_pathway_and_marker_scores.csv", index_label="sample_id", encoding="utf-8-sig")
    train = scores.split.eq("train")
    tests = []
    for feature in [c for c in scores if c not in {"subtype", "split"}]:
        by = scores.loc[train].groupby("subtype")[feature]
        groups = [v.dropna().to_numpy() for _, v in by]
        p = None
        if len(groups) >= 2 and min(map(len, groups)) >= 2 and np.ptp(np.concatenate(groups)) > 0:
            from scipy.stats import kruskal
            p = float(kruskal(*groups).pvalue)
        tests.append({"feature": feature, "p": p, "group_mean": by.mean().dropna().to_dict(), "n": by.count().to_dict()})
    valid = [x for x in tests if x["p"] is not None]
    if valid:
        from statsmodels.stats.multitest import multipletests
        for row, q in zip(valid, multipletests([x["p"] for x in valid], method="fdr_bh")[1]):
            row["q_BH"] = float(q)
    save_json(OUT / "patient_subtype_biological_checks.json", {
        "scope": "Training patients only; exploratory comparison of held-out gene-program scores and broad cell fractions across risk-profile subtypes.",
        "not_independent_validation": "Same 455-patient cohort; gene sets and subtypes are not an external biological validation.",
        "bulk_panel_coverage": panel_coverage, "tests": tests,
    })


def tcga_t_marker_check(patients: pd.DataFrame, weights: np.ndarray, cells: pd.DataFrame) -> None:
    """Patient-level bulk T-marker coherence check; TCGA bulk has no single-cell barcodes."""
    bulk = sc.read_h5ad(PREP / "bulk_annotation.h5ad")
    assert bulk.obs_names.astype(str).tolist() == patients.index.astype(str).tolist()
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    genes = [g for g in ["CD3D", "CD3E", "CD3G", "TRAC", "CD4", "CD8A", "CD8B"] if g in bulk.var_names]
    assert len(genes) >= 5
    x = bulk[:, genes].X
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    expression = pd.DataFrame(x, index=patients.index, columns=genes)
    t_lineage = cells.lineage.astype(str).isin(["T.CD4", "T.CD8", "T.cell"]).to_numpy()
    t_weight = weights[:, t_lineage].sum(axis=1)
    top_ix = np.argmax(x, axis=1)
    top = np.array([genes[i] if x[row, i] > 0 else "none_detected" for row, i in enumerate(top_ix)])
    per_patient = pd.DataFrame({"sample_id": patients.index.astype(str), "inferred_T_cell_weight": t_weight,
                                "highest_bulk_T_marker": top, "highest_marker_log1p": x.max(axis=1)},
                               index=patients.index)
    for gene in genes:
        per_patient[f"{gene}_log1p"] = expression[gene].to_numpy()
    per_patient.to_csv(OUT / "TCGA_455患者逐患者Tmarker核对.csv", index=False, encoding="utf-8-sig")
    gene_rows, corr_rows = [], []
    from scipy.stats import spearmanr
    for gene in genes:
        values = expression[gene].to_numpy()
        rho, p = spearmanr(t_weight, values)
        gene_rows.append({"gene": gene, "mean_log1p": float(values.mean()),
                          "patients_detected_fraction": float((values > 0).mean()),
                          "patients_where_highest_marker": int((top == gene).sum())})
        corr_rows.append({"gene": gene, "spearman_rho_with_inferred_T_weight": float(rho),
                          "p_value_descriptive": float(p)})
    gene_table = pd.DataFrame(gene_rows).sort_values("mean_log1p", ascending=False)
    gene_table.to_csv(OUT / "TCGA_Tmarker基因表达排序.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(corr_rows).to_csv(OUT / "TCGA_Tmarker与推断T细胞权重相关.csv", index=False, encoding="utf-8-sig")
    save_json(OUT / "tcga_t_marker_check_scope.json", {
        "patients": len(patients), "markers": genes,
        "top_marker_by_mean_log1p": gene_table.iloc[0].to_dict(),
        "TCGA_has_individual_cells": False,
        "interpretation": "Per-patient bulk expression is compared with the model-inferred T-cell fraction. Because this bulk expression is itself an input to deconvolution, this is an internal coherence check, not independent classification accuracy or per-cell validation.",
        "per_cell_GSE_marker_check": str(ROOT / "outputs/end/逐细胞marker与TCGA核对_20261123/GSE115978_7186个细胞逐细胞marker核对.csv"),
    })


def rerun_fixed_partition_cv(model_input: sc.AnnData, patients: pd.DataFrame,
                             cells: pd.DataFrame, bulk_x: np.ndarray) -> None:
    """Use the saved five formal fold models and refit state Cox on the new fixed state map."""
    fold_root = OUT / "five_fold_new_state_analysis"
    fold_root.mkdir()
    audit.OUT = fold_root
    audit.PARTITIONS = {"marker_reclustered": "state_r06"}
    fold_rows, test_ids = [], []
    for fold in range(1, 6):
        run = FULL_CV / f"fold_{fold:02d}" / "attempt_01"
        verify = json.loads((run / "fold_verification.json").read_text(encoding="utf-8"))
        assert verify.get("passed") is True
        fit = pd.read_csv(run / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
        assert fit.index.equals(patients.index)
        test_ids.extend(fit.index[fit.split.eq("test")].tolist())
        weights, beta = model_utils.full_reference_weights(run, model_input, fit)
        risk = weights @ beta
        audit.evaluate_survival(run, f"fold_{fold:02d}", weights, beta, risk, fit, cells, bulk_x)
        result = json.loads((fold_root / f"fold_{fold:02d}_metrics.json").read_text(encoding="utf-8"))
        metric = result["marker_reclustered"]
        fold_rows.append({"fold": fold, "test_patients": metric["n"], "test_events": metric["events"],
                          "test_C_index": metric["c_index"],
                          "AUC_1y": metric["auc"][0]["auc"], "AUC_3y": metric["auc"][1]["auc"],
                          "AUC_5y": metric["auc"][2]["auc"],
                          "logrank_p_train_median_cut": metric["logrank_p_train_median_cut"],
                          "subtype_k": metric["fixed_beta_subtypes"]["k"],
                          "subtype_logrank_p": metric["fixed_beta_subtypes"]["test_logrank_p"],
                          "random_C_median": metric["random_C_median"],
                          "original_scSurv_C_index": result["original_scSurv_full_reference"]["c_index"],
                          "coarse_cell_type_C_index": result["coarse_cell_type_Cox"]["c_index"]})
    assert len(test_ids) == 455 and len(set(test_ids)) == 455, "5 folds must cover each patient once"
    table = pd.DataFrame(fold_rows)
    table.to_csv(fold_root / "new_state_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary = {"folds": fold_rows,
               "mean_test_C_index": float(table.test_C_index.mean()),
               "mean_test_AUC_1y": float(table.AUC_1y.mean()),
               "mean_test_AUC_3y": float(table.AUC_3y.mean()),
               "mean_test_AUC_5y": float(table.AUC_5y.mean()),
               "folds_above_coarse_type": int((table.test_C_index > table.coarse_cell_type_C_index).sum()),
               "folds_above_random_median": int((table.test_C_index > table.random_C_median).sum()),
               "unique_test_patients": len(set(test_ids)),
               "scope": "Existing five corrected formal fold models; cell-state map fixed from the new GSE115978 marker reclustering; state abundance Cox and its penalty refit within each fold. VAE/deconvolution fold models are not retrained here.",
               "interpretation_limit": "This updates downstream fold evaluation for the new state map; it does not claim a fully nested reclustering-and-model CV."}
    save_json(fold_root / "summary.json", summary)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "fig").mkdir()
    torch.set_num_threads(2)
    model_input = sc.read_h5ad(PREP / "single_cell_model_counts.h5ad")
    patients = pd.read_csv(BASELINE / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    assert len(patients) == 455 and patients.index.is_unique
    cells, mapping = prepare_assignments(model_input)

    weights, neural_beta = model_utils.full_reference_weights(BASELINE, model_input, patients)
    neural_risk = weights @ neural_beta
    formal_predictions = pd.read_csv(FORMAL / "corrected_seed0_predictions.csv", index_col="sample_id",
                                     float_precision="round_trip")
    assert formal_predictions.index.equals(patients.index)
    max_model_risk_error = float(np.max(np.abs(
        neural_risk - formal_predictions.original_scSurv_full_reference.to_numpy(dtype=float))))
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-6)
    assert max_model_risk_error < 1e-5, f"frozen model risk mismatch {max_model_risk_error}"
    state_names = np.unique(cells.state_r06.to_numpy(dtype=str))
    assert state_names[-1] == "Undefined__unassigned"
    membership = audit.indicator(cells.state_r06.to_numpy(dtype=str), state_names)
    abundance = weights @ membership
    neural_contribution = (weights * neural_beta) @ membership
    assert np.allclose(abundance.sum(axis=1), 1, atol=1e-6)
    assert np.allclose(neural_contribution.sum(axis=1), neural_risk, atol=1e-8)

    # Repeat the documented held-out controls with unchanged patient split and frozen model.
    bulk = sc.read_h5ad(PREP / "bulk_model_counts.h5ad")
    assert bulk.obs_names.astype(str).tolist() == patients.index.astype(str).tolist()
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    bulk_x = bulk.X.toarray().astype(float)
    audit.OUT = OUT
    audit.RUN = BASELINE
    audit.BASE = PREP
    audit.PARTITIONS = {"marker_reclustered": "state_r06"}
    audit.evaluate_survival(BASELINE, "marker_reclustered_seed0", weights, neural_beta, neural_risk, patients, cells, bulk_x)
    metrics = json.loads((OUT / "marker_reclustered_seed0_metrics.json").read_text(encoding="utf-8"))
    rerun_fixed_partition_cv(model_input, patients, cells, bulk_x)

    # Refit the state-abundance Cox contribution using training patients, with penalty selected on validation.
    time = patients.survival_times.to_numpy(dtype=float)
    event = patients.event.to_numpy(dtype=int)
    split = patients.split.to_numpy(dtype=str)
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    validation_c, penalty, model, state_risk, design = audit.survival.select_cox(abundance[:, :-1], time, event, train, val)
    active = np.flatnonzero(abundance[train, :-1].std(axis=0) > 1e-8)
    scales = StandardScaler().fit(abundance[train][:, active]).scale_
    fixed_beta = np.zeros(len(state_names), dtype=float)
    fixed_beta[active] = model.params_.to_numpy() / scales
    contributions = abundance * fixed_beta
    offset = state_risk - contributions.sum(axis=1)
    assert float(np.max(np.abs(offset - offset[0]))) < 1e-9
    patients = patients.copy()
    patients["risk_full_reference"] = contributions.sum(axis=1)
    patients["marker_reclustered_risk"] = contributions.sum(axis=1)

    coefficient = pd.DataFrame({"state_id": state_names, "fixed_beta": fixed_beta,
                                "reference_state": state_names == state_names[-1],
                                "fitted": np.isin(np.arange(len(state_names)), active)})
    intervals = model.summary.reset_index(drop=True)
    coefficient.loc[active, "beta_lower_95"] = intervals["coef lower 95%"].to_numpy() / scales
    coefficient.loc[active, "beta_upper_95"] = intervals["coef upper 95%"].to_numpy() / scales
    coefficient.loc[active, "hazard_ratio"] = np.exp(coefficient.loc[active, "fixed_beta"])
    coefficient.loc[active, "penalized_Cox_p"] = intervals["p"].to_numpy()
    coefficient.to_csv(OUT / "state_abundance_cox_coefficients.csv", index=False, encoding="utf-8-sig")
    ph = proportional_hazard_test(model, design.iloc[train], time_transform="rank").summary.reset_index(drop=True)
    ph.insert(0, "state_id", state_names[active])
    from statsmodels.stats.multitest import multipletests
    ph["q_BH"] = multipletests(ph.p, method="fdr_bh")[1]
    ph.to_csv(OUT / "state_abundance_cox_ph_test.csv", index=False, encoding="utf-8-sig")

    profiles = {"patient_ids": patients.index.to_numpy(dtype=str), "state_ids": state_names,
                "abundance": abundance, "contribution_raw": contributions}
    codes = {state: f"S{i + 1:02}" for i, state in enumerate(state_names)}
    assembly.OUT = OUT
    predicted = assembly.patient_profiles(patients, profiles, state_names.tolist(), codes,
                                          fixed_state_coefficients=True,
                                          cohort_scope="Formal corrected 455-patient cohort; frozen seed-0 scSurv/deconvolution; new marker-reclustered state map.")
    profiles_npz = np.load(OUT / "patient_risk_profiles.npz", allow_pickle=False)
    profiles_for_pathway = {k: profiles_npz[k] for k in profiles_npz.files}
    pathway_check(predicted, profiles_for_pathway)
    tcga_t_marker_check(patients, weights, cells)

    # Clinical adjustment of the new state-abundance score on the same frozen split.
    clinical = pd.DataFrame(index=patients.index)
    clinical["age_per10"] = patients.age_years.astype(float) / 10
    clinical["male"] = patients.sex.astype(str).str.lower().map({"male": 1.0, "female": 0.0})
    clinical["stage"] = patients.stage_group.astype(str).where(
        patients.stage_group.astype(str).isin(["I", "II", "III", "IV", "0"]), np.nan)
    score_frame = predicted.loc[:, ["split", "event", "survival_times"]].copy()
    score_frame["r06"] = predicted.marker_reclustered_risk.to_numpy()
    adj = robustness.clinical_adjustment(score_frame, clinical)
    save_json(OUT / "clinical_adjustment_summary.json", adj)

    test = split == "test"
    checks = {
        "patients": len(patients), "reference_cells": len(cells), "states": len(state_names),
        "max_frozen_scSurv_risk_reconstruction_error": max_model_risk_error,
        "max_neural_contribution_sum_error": float(np.max(np.abs(neural_contribution.sum(axis=1) - neural_risk))),
        "max_state_abundance_sum_error": float(np.max(np.abs(abundance.sum(axis=1) - 1))),
        "state_cox_validation_C": float(validation_c), "selected_penalty": float(penalty),
        "test_state_score_C_index": safe_cindex(time[test], event[test], predicted.marker_reclustered_risk.to_numpy()[test]),
        "test_state_score_C_index_bootstrap": bootstrap_cindex(time[test], event[test], predicted.marker_reclustered_risk.to_numpy()[test]),
        "baseline_comparison_metrics": metrics,
        "random_aggregation_control": metrics["marker_reclustered"].get("random_C_median"),
        "interpretation": "This is a downstream reaggregation of the frozen formal seed-0 model, not a new 100-seed baseline. State labels changed; patient split, VAE, deconvolution and original scSurv baseline stayed fixed.",
    }
    save_json(OUT / "reaggregation_validation.json", checks)
    np.savez_compressed(OUT / "original_scsurv_cell_contribution_by_new_state.npz",
                        patient_ids=patients.index.to_numpy(dtype=str), state_ids=state_names,
                        contribution=neural_contribution, abundance=abundance)
    save_json(OUT / "run_manifest.json", {
        "run": "formal 455-patient downstream marker-reclustered reaggregation",
        "created_from": {str(p.relative_to(ROOT)): digest(p) for p in [
            RECLUSTER / "per_cell_original_and_reclustered_labels.csv",
            RECLUSTER / "cluster_marker_based_names.csv",
            PREP / "single_cell_model_counts.h5ad", PREP / "bulk_model_counts.h5ad",
            BASELINE / "scsurv.pt", BASELINE / "patient_risk_scores.csv",
        ]},
        "original_formal_output": str(FORMAL), "new_output": str(OUT),
        "seed": 0, "model_retrained": False, "new_marker_supported_clusters": 14,
        "all_7186_cells_retained": True, "patient_count": len(patients),
        "per_cell_marker_check": str(ROOT / "outputs/end/逐细胞marker与TCGA核对_20261123/GSE115978_7186个细胞逐细胞marker核对.csv"),
        "risk_reconstruction_error": max_model_risk_error,
        "calculation": "fixed scSurv/deconvolution neural scores by new state; refit document state-abundance Cox on original train patients, penalty selected on original validation patients; assess on original test patients",
    })
    # Round-trip and retained-original safeguards.
    assert not (OUT == FORMAL or FORMAL in OUT.parents)
    assert (FORMAL / "patient_risk_profiles.npz").exists()
    print(json.dumps({"out": str(OUT), "patients": len(patients), "cells": len(cells),
                      "states": len(state_names), "frozen_risk_error": max_model_risk_error,
                      "test_C_index": checks["test_state_score_C_index"]}, indent=2), flush=True)


if __name__ == "__main__":
    run()
