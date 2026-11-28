"""Recheck the three saved Leiden resolutions on the historical SKCM cohort."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import reaudit_historical_document_validation_20261119 as pathway_audit
import review_cell_states as review
import validate_research_models as survival
from evaluate_research_baseline import evaluate_prediction, safe_cindex, save_json
from lifelines.statistics import multivariate_logrank_test

ROOT = pathway_audit.ROOT
OLD = pathway_audit.OLD
ANNOTATION = pathway_audit.ANNOTATION
OUT = OLD / "state_resolution_recheck_20261119"
BASE = pathway_audit.BASE
RUN = pathway_audit.RUN
FOLDS = OLD / "full_model_cross_validation"
INFERENCE = OLD / "seed_000_full_reference_inference.npz"
PARTITIONS = {"r03": "within_r03", "r06": "within_state", "r10": "within_r10"}
SPLITS = ("train", "validation", "test")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inputs():
    return {
        "labels": ANNOTATION / "cell_states_and_latent.h5ad",
        "state_review_protocol": ANNOTATION / "frozen_review_protocol.json",
        "full_reference": INFERENCE,
        "patients": RUN / "patient_risk_scores.csv",
        "single_cell_counts": BASE / "single_cell_model_counts.h5ad",
        "bulk_counts": BASE / "bulk_model_counts.h5ad",
        "folds": FOLDS / "experiment_protocol.json",
    }


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    return sha.hexdigest()


def protocol():
    return {
        "partitions": PARTITIONS,
        "historical_patients": 423,
        "reference_cells": 7186,
        "selection": "Compare all saved resolutions; no choice based on test C-index or subtype log-rank.",
        "annotation_evidence": "Same source expression, gene panels and frozen sample-pair rules as archived review. BH within each resolution across all tested programs, including documented supplemental pathways.",
        "patient_comparison": "Original seed 0 and five archived three-stage models. Estimate risk using the full reference per model. Cell assignments remain fixed from the seed-0 VAE, learned from single-cell expression.",
        "survival_fit": "Existing training-only Cox, validation-only penalty grid and bulk PCA selection. Random controls preserve within-lineage group sizes, 30 draws per resolution per partition.",
        "subtype_fit": "Original fixed-beta contribution and training-only feature scaling and silhouette selection, k=2 to 5.",
        "scope": "Resolution sensitivity within a known incomplete historical cohort. All patient outcomes have been studied previously. Internal test folds, no independent cohort. Source samples are not verified independent donors.",
        "source_sha256": {key: digest(path) for key, path in inputs().items()},
    }


def audit_annotations(*, verify_archived=True):
    import scanpy as sc

    labels = sc.read_h5ad(inputs()["labels"])
    expression = sc.read_h5ad(ROOT / labels.uns["annotation_expression_source"])
    assert expression.obs_names.equals(labels.obs_names) and expression.n_obs == 7186
    markers, pathways, _ = pathway_audit.panels()
    use_columns = [*markers, "lineage", "samples", "Cohort", "treatment.group", "total_counts_5mad_flag",
                   "n_genes_by_counts_5mad_flag", "within_seed43", *PARTITIONS.values()]
    for col in use_columns:
        expression.obs[col] = labels.obs[col]
    pathway_audit.score(expression, pathways)
    anchors = review.add_identity_scores(expression)
    gene_sets = {**markers, **pathways}
    panel_genes = set().union(*map(set, gene_sets.values()))
    a = expression[:, expression.var_names.isin(panel_genes)].copy()
    del expression
    program_map = {lineage: programs + pathway_audit.ADDITIONAL_BY_LINEAGE.get(lineage, [])
                   for lineage, programs in review.PROGRAMS.items()}
    thresholds = read(inputs()["state_review_protocol"])
    if verify_archived:
        archived = read(OLD / "document_validation_reaudit_20261119/cell_state_pathway_evidence.json")
        archived_index = {(row["state_id"], row["program"]): row for row in archived}
    compiled, evidence_rows = {}, []
    state_rows, lineage_rows = [], []
    primary = a.obs.within_state
    for name, column in PARTITIONS.items():
        meta = review.state_metadata(a, column, anchors)
        rows = review.evidence(a, column, gene_sets, meta, thresholds, program_map=program_map)
        if name == "r06" and verify_archived:
            assert len(rows) == len(archived_index)
            for row in rows:
                original = archived_index[row["state_id"], row["program"]]
                for field in ("n_pairs", "p", "passes_exploratory_review"):
                    assert row[field] == original[field], (row["state_id"], row["program"], field)
        compiled[name] = rows
        evidence_rows.extend({"resolution": name, **row} for row in rows)
        state_rows.extend({"resolution": name, **row} for row in meta)
        for lineage, group in a.obs.groupby("lineage", observed=True):
            relevant = [row for row in rows if row["lineage"] == lineage]
            meta_group = [row for row in meta if row["lineage"] == lineage]
            lineage_rows.append({
                "resolution": name, "lineage": str(lineage), "source_cells": len(group),
                "source_samples": int(group.samples.nunique()), "clusters": len(meta_group),
                "clusters_with_majority_from_one_sample": sum(row["largest_sample_fraction"] > .5 for row in meta_group),
                "clusters_with_under_30_cells": sum(row["n_cells"] < 30 for row in meta_group),
                "clusters_with_at_least_4_sample_pairs": len({row["state_id"] for row in relevant if row["n_pairs"] >= 4}),
                "clusters_with_passed_marker_panels": len({row["state_id"] for row in relevant
                                                          if row["program"] in markers and row["passes_exploratory_review"]}),
                "clusters_with_passed_pathways": len({row["state_id"] for row in relevant
                                                      if row["program"] in pathways and row["passes_exploratory_review"]}),
                "ARI_vs_primary_within_lineage": float(adjusted_rand_score(primary.loc[group.index], group[column])),
            })
        print(name, len(meta), "groups", flush=True)
    matches = []
    for version, column in (*PARTITIONS.items(), ("r06_seed43", "within_seed43")):
        if column == "within_state":
            continue
        overlap = pd.crosstab(primary, a.obs[column])
        union = overlap.sum(axis=1).to_numpy()[:, None] + overlap.sum(axis=0).to_numpy()[None, :] - overlap.to_numpy()
        jaccard = pd.DataFrame(overlap.to_numpy() / union, index=overlap.index, columns=overlap.columns)
        best = jaccard.idxmax(axis=1)
        evidence = {(row["state_id"], row["program"]): row for row in compiled.get(version, ())}
        for row in compiled["r06"]:
            if not row["passes_exploratory_review"]:
                continue
            state, program = row["state_id"], row["program"]
            other = best[state]
            matched_panel = evidence.get((other, program))
            matches.append({"primary_state": state, "program": program, "comparison": version,
                            "best_matched_state": other, "jaccard": jaccard.loc[state, other],
                            "same_panel_passes": matched_panel["passes_exploratory_review"] if matched_panel else None})
    pd.DataFrame(lineage_rows).to_csv(OUT / "lineage_by_resolution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(state_rows).drop(columns=["anchor_scores", "treatment_counts"]).to_csv(
        OUT / "sample_coverage_by_cluster.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(matches).to_csv(OUT / "cross_resolution_supported_state_matches.csv", index=False, encoding="utf-8-sig")
    save_json(OUT / "paired_marker_pathway_evidence.json", evidence_rows)


def indicator(labels, states):
    return (labels[:, None] == states).astype(float)


def evaluate_subtype(h, time, event, train, test):
    variable = h[train].std(axis=0) > 1e-10
    scaled = StandardScaler().fit(h[train][:, variable]).transform(h[:, variable])
    models = [KMeans(n_clusters=k, random_state=42, n_init=30).fit(scaled[train]) for k in range(2, 6)]
    model = max(models, key=lambda fit: float(silhouette_score(scaled[train], fit.labels_)))
    labels = model.predict(scaled)
    test_labels = labels[test]
    p = None
    if len(set(test_labels)) > 1:
        p = float(multivariate_logrank_test(time[test], test_labels, event[test]).p_value)
    sizes = np.bincount(test_labels, minlength=model.n_clusters).tolist()
    return {"k": model.n_clusters, "test_sizes": sizes, "test_logrank_p": p}, labels


def bulk_cox(x, time, event, train, val):
    from sklearn.decomposition import PCA

    xs = StandardScaler().fit(x[train]).transform(x)
    pcs = PCA(n_components=20, random_state=42).fit(xs[train]).transform(xs)
    fits = [(*survival.select_cox(pcs[:, :n_pc], time, event, train, val), n_pc) for n_pc in (5, 10, 20)]
    validation_c, penalty, _, risk, _, n_pc = max(fits, key=lambda fit: (fit[0], -fit[-1]))
    return risk, {"validation_C": validation_c, "penalty": penalty, "n_pc": n_pc}


def evaluate_survival(run, label, weights, beta, underlying_risk, patients, cell_table, bulk):
    fit_patients = pd.read_csv(run / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    assert fit_patients.index.equals(patients.index)
    for col in ("event", "survival_times"):
        assert np.array_equal(fit_patients[col], patients[col])
    train, val, test = (np.flatnonzero(fit_patients.split.eq(part).to_numpy()) for part in SPLITS)
    assert sorted(np.r_[train, val, test]) == list(range(len(patients)))
    time = patients.survival_times.to_numpy(dtype=float)
    event = patients.event.to_numpy(dtype=int)
    assert np.allclose(weights.sum(axis=1), 1, atol=1e-6)
    assert np.allclose(weights @ beta, underlying_risk, atol=1e-8)

    lineage = cell_table.lineage.to_numpy(dtype=str)
    types = np.unique(lineage)
    coarse = weights @ indicator(lineage, types)
    results, scores, random_runs = {}, {}, []
    subtype_assignments = {}

    def record(name, pred, parameters):
        scores[name] = pred
        results[name] = {
            **parameters,
            **evaluate_prediction(time[train], event[train], time[test], event[test], pred[test],
                                  float(np.median(pred[train]))),
        }

    record("original_scSurv_full_reference", underlying_risk, {})
    record("bulk_PCA_Cox", *bulk_cox(bulk, time, event, train, val))
    c, penalty, _, risk, _ = survival.select_cox(coarse[:, :-1], time, event, train, val)
    record("coarse_cell_type_Cox", risk, {"validation_C": c, "penalty": penalty})
    for version, column in PARTITIONS.items():
        print(label, version, "Cox and random controls", flush=True)
        groups = cell_table[column].to_numpy(dtype=str)
        states = np.unique(groups)
        membership = indicator(groups, states)
        assert states[-1] == "Undefined__unassigned"
        abundance = weights @ membership
        neural_h = (weights * beta) @ membership
        assert np.allclose(neural_h.sum(axis=1), underlying_risk, atol=1e-8)
        x = abundance[:, :-1]
        c, penalty, model, risk, _ = survival.select_cox(x, time, event, train, val)
        active = np.flatnonzero(x[train].std(axis=0) > 1e-8)
        state_beta = np.zeros(len(states))
        state_beta[active] = model.params_.to_numpy() / StandardScaler().fit(x[train][:, active]).scale_
        fixed_h = abundance * state_beta
        shift = fixed_h.sum(axis=1) - risk
        assert np.max(np.abs(shift - shift[0])) < 1e-10
        record(version, risk, {"validation_C": c, "penalty": penalty, "states": len(states)})
        results[version]["fixed_beta_subtypes"], subtype_assignments[version] = evaluate_subtype(
            fixed_h, time, event, train, test
        )
        groups_by_type = [np.flatnonzero(lineage == category) for category in types]
        rng = np.random.default_rng(421)
        null = []
        for trial in range(30):
            shuffled = groups.copy()
            for ix in groups_by_type:
                shuffled[ix] = rng.permutation(groups[ix])
            random_abundance = weights @ indicator(shuffled, states[:-1])
            val_c, p, _, pred, _ = survival.select_cox(random_abundance, time, event, train, val)
            test_c = safe_cindex(time[test], event[test], pred[test])
            null.append(test_c)
            random_runs.append({"fit": label, "resolution": version, "repeat": trial, "penalty": p,
                                "validation_C": val_c, "test_C": test_c})
        results[version]["random_C_median"] = float(np.median(null))
        results[version]["random_at_least_state"] = int((np.asarray(null) >= results[version]["c_index"]).sum())
    if label == "seed0":
        previous = read(OLD / "baseline_controls.json")
        for current, old in [("r06", "biological_state_abundance_Cox"), ("coarse_cell_type_Cox", "coarse_celltype_abundance_Cox"),
                             ("bulk_PCA_Cox", "bulk_PCA_Cox"), ("original_scSurv_full_reference", "scSurv_original")]:
            assert abs(results[current]["c_index"] - previous[old]["test"]["c_index"]) < 1e-12, current
        null = read(OLD / "random_aggregation_control.json")
        assert abs(results["r06"]["random_C_median"] - null["random_test_C_median"]) < 1e-12
        old_subtype = read(OLD / "fixed_beta_document_check/patient_subtype_summary.json")
        assert abs(results["r06"]["fixed_beta_subtypes"]["test_logrank_p"] - old_subtype["test"]["logrank_p"]) < 1e-12
    predictions = fit_patients.loc[:, ["split", "event", "survival_times"]].copy()
    predictions = predictions.assign(**scores, **{f"{key}_subtype": value + 1 for key, value in subtype_assignments.items()})
    predictions.to_csv(OUT / f"{label}_predictions.csv", encoding="utf-8-sig")
    pd.DataFrame(random_runs).to_csv(OUT / f"{label}_random_controls.csv", index=False, encoding="utf-8-sig")
    save_json(OUT / f"{label}_metrics.json", results)


def patient_comparison(selected):
    import scanpy as sc

    labels = sc.read_h5ad(inputs()["labels"])
    patients = pd.read_csv(inputs()["patients"], index_col="sample_id", float_precision="round_trip")
    bulk = sc.read_h5ad(inputs()["bulk_counts"])
    assert bulk.obs_names.equals(patients.index)
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    x = bulk.X.toarray().astype(float)
    del bulk
    with np.load(INFERENCE, allow_pickle=False) as inference:
        assert np.array_equal(inference["patient_ids"], patients.index.to_numpy())
        assert np.array_equal(inference["cell_ids"], labels.obs_names.to_numpy())
        if selected == "seed0":
            evaluate_survival(RUN, selected, inference["weights"], inference["beta"], inference["risk"], patients, labels.obs, x)
            return

    import torch

    torch.set_num_threads(1)
    from explore_historical_423_20261118 import full_reference_weights

    folds = {f"fold{row['fold']}": FOLDS / row["path"] for row in read(FOLDS / "cross_validation_summary.json")["folds"]}
    model_input = sc.read_h5ad(inputs()["single_cell_counts"])
    assert model_input.obs_names.equals(labels.obs_names)
    for label, run in folds.items():
        if label != selected and selected != "folds":
            continue
        assert read(run / "fold_verification.json")["passed"]
        weights, beta = full_reference_weights(run, model_input, patients)
        evaluate_survival(run, label, weights, beta, weights @ beta, patients, labels.obs, x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("annotation", "seed0", "folds", "fold1", "fold2", "fold3", "fold4", "fold5"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    locked = OUT / "audit_protocol.json"
    before = protocol()
    if locked.exists():
        assert read(locked) == before
    else:
        save_json(locked, before)
    if args.part == "annotation":
        audit_annotations()
    else:
        assert (OUT / "lineage_by_resolution.csv").exists()
        patient_comparison(args.part)
    assert before == protocol(), "Frozen input changed during audit"


if __name__ == "__main__":
    main()

