"""Refit clustering, state assignments, state Cox and patient subtypes per archived fold."""

import argparse
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "2"

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import audit_historical_state_resolution_20261119 as audit
import improve_historical_document_states_20261119 as improved
import reaudit_historical_document_validation_20261119 as pathways
import review_cell_states as review
from annotate_historical_423_20261118 import save_embedding
from evaluate_research_baseline import evaluate_prediction, save_json
from explore_historical_423_20261118 import full_reference_weights


def run(annotation, primary, model_input, cross_validation):
    torch.set_num_threads(2)
    result = primary / "reclustered_state_cross_validation"
    result.mkdir(exist_ok=True)
    review.OUT = result
    template = sc.read_h5ad(annotation / "cell_states_and_latent.h5ad")
    expression = sc.read_h5ad(audit.ROOT / template.uns["annotation_expression_source"])
    assert template.obs_names.equals(expression.obs_names)
    markers, panels, _ = pathways.panels()
    columns = [*markers, "lineage", "samples", "Cohort", "treatment.group", "total_counts_5mad_flag", "n_genes_by_counts_5mad_flag"]
    for col in columns:
        expression.obs[col] = template.obs[col]
    pathways.score(expression, panels)
    anchors = review.add_identity_scores(expression)
    all_panels = {**markers, **panels}
    genes = set().union(*map(set, all_panels.values()))
    evidence_input = expression[:, expression.var_names.isin(genes)].copy()
    del expression
    features = sc.AnnData(sparse.csr_matrix((template.n_obs, 0)), obs=template.obs[["lineage"]].copy())
    protocol = audit.read(annotation / "frozen_review_protocol.json")
    program_map = {lineage: list(programs) + pathways.ADDITIONAL_BY_LINEAGE.get(lineage, [])
                   for lineage, programs in review.PROGRAMS.items()}
    model_counts = sc.read_h5ad(model_input)
    assert model_counts.obs_names.equals(template.obs_names)
    old_cells = pd.read_csv(primary / "cell_state_assignments.csv", index_col="cell_id")
    old_patients = pd.read_json(primary / "patient_predictions.json", orient="table")
    assert old_cells.index.equals(template.obs_names)
    folds = audit.read(cross_validation / "cross_validation_summary.json")["folds"]
    tested_ids = []
    scores = []
    for row in folds:
        fold = row["fold"]
        fold_output = result / f"fold_{fold:02}"
        fold_output.mkdir(exist_ok=True)
        review.OUT = fold_output
        source = cross_validation / row["path"]
        assert audit.read(source / "fold_verification.json")["passed"]
        embedding = fold_output / "latent.h5ad"
        save_embedding(source, model_input, embedding)
        latent = sc.read_h5ad(embedding)
        assert latent.obs_names.equals(template.obs_names)
        features.obsm["X_scsurv"] = latent.obsm["zl"]
        review.lineage_partitions(features, protocol)
        evidence_input.obs["within_state"] = features.obs.within_state
        metadata = review.state_metadata(evidence_input, "within_state", anchors)
        evidence = review.evidence(evidence_input, "within_state", all_panels, metadata, protocol, program_map=program_map)
        by_program = {(entry["state_id"], entry["program"]): entry for entry in evidence}
        state_map = {}
        for group in metadata:
            cluster, lineage = group["state_id"], group["lineage"]
            _, supported = improved.state_programs(cluster, by_program)
            if supported:
                state_map[cluster] = f"{cluster}__{'__'.join(supported)}"
            else:
                state_map[cluster] = "Undefined__unassigned" if lineage == "Undefined" else f"{lineage}__unresolved"
        labels = features.obs.within_state.map(state_map)
        assert labels.notna().all()
        states = np.unique(labels)
        assert states[-1] == "Undefined__unassigned"
        pd.DataFrame({"cluster": features.obs.within_state, "state": labels}).to_csv(fold_output / "cell_states.csv", index_label="cell_id")
        save_json(fold_output / "state_evidence.json", evidence)

        patients = pd.read_csv(source / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
        assert patients.index.equals(old_patients.index)
        for col in ("event", "survival_times"):
            np.testing.assert_allclose(patients[col], old_patients[col], atol=1e-9, rtol=0)
        train, validation, test = (np.flatnonzero(patients.split.eq(name)) for name in ("train", "validation", "test"))
        assert sorted(np.r_[train, validation, test]) == list(range(len(patients)))
        weight, _ = full_reference_weights(source, model_counts, patients)
        abundance = weight @ audit.indicator(labels.to_numpy(), states)
        assert np.allclose(abundance.sum(axis=1), 1., atol=1e-6)
        x = abundance[:, :-1]
        time, event = patients.survival_times.to_numpy(), patients.event.to_numpy()
        _, penalty, fit, risk, _ = audit.survival.select_cox(x, time, event, train, validation)
        active = np.flatnonzero(x[train].std(axis=0) > 1e-8)
        beta = np.zeros(len(states))
        beta[active] = fit.params_.to_numpy() / StandardScaler().fit(x[train][:, active]).scale_
        h = abundance * beta
        shift = h.sum(axis=1) - risk
        assert np.max(np.abs(shift - shift[0])) < 1e-10
        subtype_metrics, subtypes = audit.evaluate_subtype(h, time, event, train, test)
        state_metrics = evaluate_prediction(time[train], event[train], time[test], event[test], risk[test], float(np.median(risk[train])))
        pd.DataFrame({"partition": patients.split, "risk": risk, "subtype": subtypes + 1}).to_csv(
            fold_output / "patient_predictions.csv", index_label="sample_id")
        save_json(fold_output / "metrics.json", {"state_Cox": state_metrics, "subtypes": subtype_metrics, "L2_penalty": penalty})
        tested_ids.extend(patients.index[test])
        scores.append({"fold": fold, "cell_clusters": int(features.obs.within_state.nunique()), "state_units": len(states),
                       "annotated_clusters": sum(not s.endswith(("__unresolved", "__unassigned")) for s in states),
                       "cell_cluster_ARI_vs_seed0": float(adjusted_rand_score(old_cells.within_state, features.obs.within_state)),
                       "subtype_ARI_vs_seed0_test": float(adjusted_rand_score(old_patients.document_subtype.iloc[test], subtypes[test])),
                       "test_C_index": state_metrics["c_index"], **subtype_metrics})
        print(scores[-1], flush=True)
    assert sorted(tested_ids) == sorted(old_patients.index)
    pd.DataFrame(scores).to_csv(result / "fold_metrics.csv", index=False)
    save_json(result / "summary.json", {
        "scope": "VAE, deconvolution and Cox were independently trained in archived folds. Each fold redoes within-lineage Leiden, marker panel scoring contrasts, state abundance Cox and patient KMeans. Observed reference expression and marker/pathway definitions are shared. Test outcomes only used for assessment. Comparisons to seed 0 are diagnostic.",
        "patients_tested_once": len(tested_ids), "folds": scores,
        "mean_test_C_index": float(np.mean([entry["test_C_index"] for entry in scores])),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotation", "primary", "model_input", "cv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.annotation, args.primary, args.model_input, args.cv)
