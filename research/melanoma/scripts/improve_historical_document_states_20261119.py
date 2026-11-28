"""Apply marker and pathway evidence before aggregating the archived SKCM cohort."""
import argparse
from pathlib import Path

import audit_historical_state_resolution_20261119 as check
import assemble_document_results as assembly
import reaudit_historical_document_validation_20261119 as supplemental
import validate_document_results as validation

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from lifelines import KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import kruskal
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from evaluate_research_baseline import bootstrap_cindex, safe_cindex, save_json

OLD = check.OLD
OUT = OLD / "document_state_improvement_20261119"
SOURCE = check.OUT
PARTITIONS = {name: f"state_{name}" for name in check.PARTITIONS}
ORIGINAL_PARTITIONS = check.PARTITIONS.copy()
REQUIRED_PATHWAYS = {
    "T_dysfunction_candidate": ("heldout_PD1_signaling",),
    "cytotoxic_program": (),
    "T_memory_stemlike_candidate": (),
    "macrophage_SPP1_candidate": ("heldout_IL10_signaling",),
    "macrophage_C1Q_candidate": ("heldout_IL10_signaling",),
    "macrophage_M2like_candidate": ("heldout_IL10_signaling",),
    "fibroblast_ECM": ("heldout_ECM", "heldout_TGFbeta"),
    "CAF_activation_candidate": ("heldout_ECM", "heldout_TGFbeta"),
    "proliferation": ("heldout_E2F", "heldout_G2M"),
    "angiogenic_endothelial_candidate": ("heldout_angiogenesis", "heldout_VEGF"),
}


def state_programs(cluster, evidence):
    evaluated = {name: evidence[cluster, name] for name in REQUIRED_PATHWAYS if (cluster, name) in evidence}
    nominated = [name for name, row in evaluated.items() if row["passes_exploratory_review"]]
    supported = [name for name in nominated if all(evidence[cluster, pathway]["passes_exploratory_review"]
                                                      for pathway in REQUIRED_PATHWAYS[name])]
    return nominated, supported


def assign_states():
    """Derive one aggregation label per cell using single-cell evidence only."""
    OUT.mkdir(exist_ok=True)
    annotations = check.inputs()["labels"]
    evidence_file = SOURCE / "paired_marker_pathway_evidence.json"
    overlap_file = check.ANNOTATION / "cluster_marker_panel_overlap.csv"
    paths = [annotations, evidence_file, overlap_file, check.inputs()["state_review_protocol"]]
    protocol = {
        "primary_partition": "r06",
        "sensitivity_partitions": ["r03", "r10"],
        "marker_rule": "Use the frozen sample-paired marker panel call, including coordinated gene direction and BH criteria.",
        "top50_overlap": "Record the prior cluster DE/marker overlap for each primary cluster. Absence from the top 50 alone is not used as a negative call.",
        "pathway_gates": REQUIRED_PATHWAYS,
        "cytotoxic_memory_scope": "Expression program annotations use the approved marker score tests; no separate assertion of cellular function.",
        "unresolved_rule": "Pool clusters without marker and required pathway evidence only within their original lineage. Keep the undefined lineage unresolved. Preserve original per-cluster labels in the cell table.",
        "multiple_programs": "Keep the cluster once and report all qualifying programs.",
        "outcomes_used_for_annotations": False,
        "inputs": {str(path.relative_to(check.ROOT)): check.digest(path) for path in paths},
    }
    save_json(OUT / "annotation_protocol.json", protocol)
    cells = sc.read_h5ad(annotations).obs.loc[:, ["lineage", "samples", *ORIGINAL_PARTITIONS.values()]].copy()
    overlap = pd.read_csv(overlap_file).set_index(["state_id", "panel"])
    evidence = check.read(evidence_file)
    rows = []
    for version, source_column in ORIGINAL_PARTITIONS.items():
        reviewed = {(record["state_id"], record["program"]): record for record in evidence
                    if record["resolution"] == version}
        mapping = {}
        for cluster, group in cells.groupby(source_column, observed=True):
            lineage, = group.lineage.unique()
            nominated, passed = state_programs(cluster, reviewed)
            if passed:
                state = f"{cluster}__{'__'.join(passed)}"
            else:
                state = f"{lineage}__unresolved" if lineage != "Undefined" else "Undefined__unassigned"
            mapping[cluster] = state
            marker_overlap = {
                program: str(overlap.loc[(cluster, program), "overlap_genes"])
                for program in nominated if version == "r06" and (cluster, program) in overlap.index
                and pd.notna(overlap.loc[(cluster, program), "overlap_genes"])
            }
            rows.append({
                "resolution": version, "source_cluster": str(cluster), "lineage": str(lineage),
                "cell_count": int(len(group)), "source_sample_count": int(group.samples.nunique()),
                "downstream_state": state, "screened_marker_programs": ";".join(nominated),
                "supporting_programs": ";".join(passed),
                "primary_top50_overlap": ";".join(f"{k}={v}" for k, v in marker_overlap.items()),
                "pathways_passed": ";".join(program for (cluster_id, program), record in reviewed.items()
                                             if cluster_id == cluster and program.startswith("heldout_")
                                             and record["passes_exploratory_review"]),
            })
        cells[PARTITIONS[version]] = cells[source_column].astype(str).map(mapping)
        assert cells[PARTITIONS[version]].notna().all()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "state_annotation_and_aggregation_map.csv", index=False, encoding="utf-8-sig")
    cells.to_csv(OUT / "cell_state_assignments.csv", index_label="cell_id", encoding="utf-8-sig")
    counts = {}
    for key, col in PARTITIONS.items():
        row = table.loc[table.resolution == key]
        passed = row.loc[row.supporting_programs.ne("")]
        counts[key] = {
            "source_clusters": int(len(row)), "evidence_supported_clusters": int(len(passed)),
            "cells_in_supported_clusters": int(passed.cell_count.sum()),
            "patient_profile_columns": int(cells[col].nunique()),
        }
    save_json(OUT / "annotation_summary.json", counts)
    print(counts, flush=True)


def test_subtype_features():
    scores = pd.read_json(OUT / "subtype_biological_features.json", orient="table")
    scores = scores.loc[scores.split.eq("test")]
    rows = []
    for name in scores.columns.difference(["split", "subtype"], sort=False):
        series = scores.groupby("subtype")[name]
        groups = [values.dropna().to_numpy() for _, values in series]
        p = None
        if len(groups) >= 2 and min(map(len, groups)) >= 2 and np.ptp(np.concatenate(groups)) > 0:
            p = float(kruskal(*groups).pvalue)
        rows.append({"feature": name, "p": p, "q_BH": None,
                     "test_group_n": series.count().to_dict(), "test_group_mean": series.mean().dropna().to_dict()})
    valid = [row for row in rows if row["p"] is not None]
    for row, q in zip(valid, multipletests([row["p"] for row in valid], method="fdr_bh")[1]):
        row["q_BH"] = float(q)
    save_json(OUT / "subtype_heldout_biological_tests.json", rows)


def primary_profile(weights, neural_beta, patients, cells, metrics, *, clinical_source=None, cohort_scope=None):
    """Use one fixed Cox coefficient for each annotated or unresolved state."""
    check.survival.OUT = validation.OUT = assembly.OUT = OUT
    (OUT / "fig").mkdir(exist_ok=True)
    labels = cells[PARTITIONS["r06"]].to_numpy(dtype=str)
    names = np.unique(labels)
    assert names[-1] == "Undefined__unassigned"
    membership = check.indicator(labels, names)
    abundance = weights @ membership
    assert np.allclose(abundance.sum(axis=1), 1., atol=1e-6)
    neural_contribution = (weights * neural_beta) @ membership
    assert np.allclose(neural_contribution.sum(axis=1), weights @ neural_beta, atol=1e-8)
    split = patients.split.to_numpy()
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    time = patients.survival_times.to_numpy()
    event = patients.event.to_numpy(dtype=int)

    x = abundance[:, :-1]
    validation_c, penalty, model, risk, frame = check.survival.select_cox(x, time, event, train, val)
    assert validation_c == metrics["r06"]["validation_C"] and penalty == metrics["r06"]["penalty"]
    active = np.flatnonzero(x[train].std(axis=0) > 1e-8)
    scales = StandardScaler().fit(x[train][:, active]).scale_
    beta = np.zeros(len(names))
    beta[active] = model.params_.to_numpy() / scales
    h = abundance * beta
    centered = risk - h.sum(axis=1)
    error = float(np.max(np.abs(centered - centered[0])))
    assert error < 1e-10
    np.savez_compressed(OUT / "original_scsurv_decomposition.npz", patient_ids=patients.index.to_numpy(dtype=str),
                        state_ids=names, contribution=neural_contribution)
    intervals = model.summary.reset_index(drop=True)
    coefficient_table = pd.DataFrame({"state_id": names, "fixed_beta": beta,
                                      "reference": names == names[-1], "fitted": np.isin(np.arange(len(names)), active)})
    coefficient_table.loc[active, "beta_lower_95"] = intervals["coef lower 95%"].to_numpy() / scales
    coefficient_table.loc[active, "beta_upper_95"] = intervals["coef upper 95%"].to_numpy() / scales
    coefficient_table.loc[active, "penalized_Cox_Wald_p"] = intervals["p"].to_numpy()
    coefficient_table.to_csv(OUT / "state_coefficients.csv", index=False, encoding="utf-8-sig")
    ph = proportional_hazard_test(model, frame.iloc[train], time_transform="rank").summary.reset_index(drop=True)
    ph.insert(0, "state_id", names[active])
    ph["q_BH"] = multipletests(ph.p, method="fdr_bh")[1]
    ph.to_csv(OUT / "state_proportional_hazards.csv", index=False, encoding="utf-8-sig")

    patients = patients.assign(risk_full_reference=h.sum(axis=1))
    profiles = {"patient_ids": patients.index.to_numpy(dtype=str), "state_ids": names,
                "abundance": abundance, "contribution_raw": h}
    codes = {state: f"S{i + 1:02}" for i, state in enumerate(names)}
    predictions = assembly.patient_profiles(patients, profiles, names.tolist(), codes,
                                            fixed_state_coefficients=True, cohort_scope=cohort_scope)
    comparison = check.read(OUT / "patient_subtype_summary.json")["test"]
    assert np.isclose(comparison["logrank_p"], metrics["r06"]["fixed_beta_subtypes"]["test_logrank_p"])
    root_clinical = check.read(OLD / "clinical_covariates.json") if clinical_source is None else clinical_source
    save_json(OUT / "clinical_covariates.json", root_clinical)
    check.survival.clinical_adjustment(patients)
    clinical = check.read(OUT / "clinical_adjustment_summary.json")
    clinical["test_fixed_state_risk_only_C_same_patients"] = clinical.pop("test_scSurv_only_C_same_patients")
    clinical["risk_input"] = "Sum of the document state-coefficient contributions"
    save_json(OUT / "clinical_adjustment_summary.json", clinical)
    markers, pathways, _ = supplemental.panels()
    pathways["T_checkpoint_dysfunction_markers"] = markers["T_dysfunction_candidate"]
    save_json(OUT / "patient_pathway_panels.json", {"panels": pathways})
    validation.subtype_features(predictions, profiles, patients[["pathology_tumor_cell_percent"]],
                                bulk_annotation=check.BASE / "bulk_annotation.h5ad",
                                pathway_file=OUT / "patient_pathway_panels.json")
    test_subtype_features()

    fig, ax = plt.subplots(figsize=(8, max(5, len(active) * .29)))
    hr = intervals["exp(coef)"].to_numpy()
    bounds = intervals[["exp(coef) lower 95%", "exp(coef) upper 95%"]].to_numpy().T
    ax.errorbar(hr, np.arange(len(hr)), xerr=[hr - bounds[0], bounds[1] - hr], fmt="o", capsize=3)
    ax.set_yticks(np.arange(len(hr)), [codes[name] + " " + name.split("__")[0] for name in names[active]])
    ax.axvline(1, color="grey", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio per training SD (penalized Cox, approximate 95% interval)")
    fig.tight_layout()
    fig.savefig(OUT / "fig/03_state_Cox_coefficients.png", dpi=150)
    plt.close(fig)

    high = risk[test] >= np.median(risk[train])
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    for selection, label in [(high, "High risk"), (~high, "Low risk")]:
        indices = test[selection]
        if len(indices):
            KaplanMeierFitter().fit(time[indices] / 365.25, event[indices], label=f"{label}, n={len(indices)}").plot(ax=ax)
    ax.set(xlabel="Years", ylabel="Estimated survival", title="Held-out prediction groups (training median)")
    fig.tight_layout()
    fig.savefig(OUT / "fig/01_risk_KM.png", dpi=150)
    plt.close(fig)

    bootstrap = bootstrap_cindex(time[test], event[test], risk[test])
    save_json(OUT / "primary_profile_checks.json", {
        "patients": len(patients), "n_states": len(names), "max_fixed_risk_sum_error_after_centering": error,
        "max_original_risk_sum_error": float(np.max(np.abs(neural_contribution.sum(axis=1) - weights @ neural_beta))),
        "C_index_recomputed": safe_cindex(time[test], event[test], h[test].sum(axis=1)),
        "bootstrap": bootstrap, "PH_count_q_below_0p05": int(ph.q_BH.lt(.05).sum()),
        "coefficient_scope": "Penalized abundance Cox. Approximate intervals and p-values conditional on the state partition and deconvolution; distinct from neural coefficient inference.",
    })


def patient_models(stage):
    check.OUT = OUT
    cells = pd.read_csv(OUT / "cell_state_assignments.csv", index_col="cell_id")
    patients = pd.read_csv(check.inputs()["patients"], index_col="sample_id", float_precision="round_trip")
    bulk = sc.read_h5ad(check.inputs()["bulk_counts"])
    assert patients.index.equals(bulk.obs_names)
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    x = bulk.X.toarray().astype(float)
    del bulk
    if stage in ("seed", "profiles"):
        check.PARTITIONS = PARTITIONS
        with np.load(check.INFERENCE, allow_pickle=False) as data:
            assert data["patient_ids"].tolist() == patients.index.tolist()
            assert data["cell_ids"].tolist() == cells.index.tolist()
            weights, beta, risk = (data[key] for key in ("weights", "beta", "risk"))
        if stage == "seed":
            check.evaluate_survival(check.RUN, "historical_seed0", weights, beta, risk, patients, cells, x)
        metrics = check.read(OUT / "historical_seed0_metrics.json")
        previous = check.read(SOURCE / "seed0_metrics.json")
        for key in ("original_scSurv_full_reference", "bulk_PCA_Cox", "coarse_cell_type_Cox"):
            assert metrics[key]["c_index"] == previous[key]["c_index"], key
        primary_profile(weights, beta, patients, cells, metrics)
        return

    import torch
    torch.set_num_threads(1)
    from explore_historical_423_20261118 import full_reference_weights

    check.PARTITIONS = {"r06": PARTITIONS["r06"]}
    model_input = sc.read_h5ad(check.inputs()["single_cell_counts"])
    assert cells.index.equals(model_input.obs_names)
    for row in check.read(check.FOLDS / "cross_validation_summary.json")["folds"]:
        label = f"fold{row['fold']}"
        if (OUT / f"{label}_metrics.json").exists():
            continue
        run = check.FOLDS / row["path"]
        assert check.read(run / "fold_verification.json")["passed"]
        weights, beta = full_reference_weights(run, model_input, patients)
        check.evaluate_survival(run, label, weights, beta, weights @ beta, patients, cells, x)


def finish():
    """Verify saved predictions and produce the matching document figures."""
    from verify_old_submission_20261119 import concordance, censoring_curve, ipcw_auc, table

    summary = check.read(OUT / "annotation_summary.json")
    state_cells = pd.read_csv(OUT / "cell_state_assignments.csv", index_col="cell_id")
    labels = sc.read_h5ad(check.inputs()["labels"])
    assert state_cells.index.equals(labels.obs_names) and len(state_cells) == 7186
    with np.load(OUT / "patient_risk_profiles.npz", allow_pickle=False) as archive:
        patients = archive["patient_ids"]
        states = archive["state_ids"]
        abundance = archive["abundance"]
        contributions = archive["contribution"]
    coeff = pd.read_csv(OUT / "state_coefficients.csv", float_precision="round_trip").set_index("state_id")
    beta = coeff.loc[states, "fixed_beta"].to_numpy()
    assert np.allclose(contributions, abundance * beta, atol=1e-14)
    assert np.allclose(abundance.sum(axis=1), 1., atol=1e-6)

    fold_config = check.read(check.FOLDS / "experiment_protocol.json")["folds"]
    series = {}
    names = ["original_scSurv_full_reference", "bulk_PCA_Cox", "coarse_cell_type_Cox", "r06"]
    scored = 0
    unique_tests = []
    for identifier in ["historical_seed0", *(f"fold{i}" for i in range(1, 6))]:
        m = check.read(OUT / f"{identifier}_metrics.json")
        scores = table(OUT / f"{identifier}_predictions.csv")
        assert patients.tolist() == scores.index.tolist()
        train = scores.loc[scores.split == "train"]
        test = scores.loc[scores.split == "test"]
        if identifier.startswith("fold"):
            fold = int(identifier[-1])
            spec = next(f for f in fold_config.values() if f["fold"] == fold)
            assert set(test.index) == set(spec["sample_ids"]["test"])
            unique_tests.extend(test.index)
            assert m["coarse_cell_type_Cox"]["c_index"] == check.read(SOURCE / f"fold{fold}_metrics.json")["coarse_cell_type_Cox"]["c_index"]
        censoring = censoring_curve(train.survival_times, train.event)
        for name, metric in m.items():
            c = concordance(test.survival_times, test.event, test[name])
            assert abs(c - metric["c_index"]) < 1e-12
            scored += 1
            for row in metric["auc"]:
                if row["auc"] is not None:
                    auc = ipcw_auc(censoring, test.survival_times, test.event, test[name], row["time_days"])
                    assert abs(auc - row["auc"]) < 1e-12
        series[identifier] = m
    assert sorted(unique_tests) == sorted(patients.tolist())
    seed = series.pop("historical_seed0")
    cvs = {name: float(np.mean([row[name]["c_index"] for row in series.values()])) for name in names}
    cvs["matched_random_Cox"] = float(np.mean([row["r06"]["random_C_median"] for row in series.values()]))

    xy = labels.obsm["X_umap"]
    colours = plt.get_cmap("tab20").colors
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    for col, ax, title in [("lineage", axes[0], "Original cell type"),
                           (PARTITIONS["r06"], axes[1], "Annotated states")]:
        for i, kind in enumerate(sorted(state_cells[col].unique())):
            selected = state_cells[col].eq(kind).to_numpy()
            colour = "#bcc4cc" if kind.endswith(("__unresolved", "__unassigned")) else colours[i % len(colours)]
            ax.scatter(*xy[selected].T, s=4, color=colour, label=kind.split("__")[0], rasterized=True)
        if col == "lineage":
            ax.legend(markerscale=2, ncols=2, fontsize=6, loc="lower left")
        ax.set_title(title)
    cell_beta = state_cells[PARTITIONS["r06"]].map(coeff.fixed_beta).to_numpy()
    extent = max(np.abs(cell_beta).max(), 1e-8)
    mapper = axes[2].scatter(*xy.T, c=cell_beta, s=4, cmap="RdBu_r", vmin=-extent, vmax=extent, rasterized=True)
    fig.colorbar(mapper, ax=axes[2], label="Fixed Cox coefficient")
    axes[2].set_title("State Cox coefficient")
    for ax in axes:
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
    fig.savefig(OUT / "fig/02_latent_type_state_coefficient.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    display = ["Original scSurv", "Bulk PCA Cox", "Coarse cell type", "Annotated states"]
    values = [seed[name]["c_index"] for name in names] + [seed["r06"]["random_C_median"]]
    ax[0].barh(display + ["Matched random median"], np.asarray(values) - .5, left=.5, color=["#52768a"] * 3 + ["#b86536", "#9caabd"])
    ax[0].axvline(.5, ls="--", color="grey")
    ax[0].set(xlim=(.49, .67), xlabel="C-index on held-out patients")
    for name, legend in zip(names, display):
        ax[1].plot([r["years"] for r in seed[name]["auc"]], [r["auc"] for r in seed[name]["auc"]],
                   marker="o", label=legend)
    ax[1].legend(fontsize=8)
    ax[1].set(xticks=[1, 3, 5], ylabel="Time-dependent AUC", xlabel="Years")
    fig.savefig(OUT / "fig/01_C_index_and_AUC.png", dpi=160)
    plt.close(fig)

    old_scores = table(SOURCE / "seed0_predictions.csv")
    new_scores = table(OUT / "historical_seed0_predictions.csv")
    holdout = new_scores.loc[new_scores.split == "test"]
    assert old_scores.loc[old_scores.split == "test"].index.equals(holdout.index)
    times = holdout.survival_times.to_numpy()
    events = holdout.event.to_numpy(dtype=bool)
    risk_new = holdout.r06.to_numpy()
    comparisons = {
        "old_63_groups": old_scores.loc[holdout.index, "r06"].to_numpy(),
        "coarse_cell_type": holdout.coarse_cell_type_Cox.to_numpy(),
    }
    draws = np.random.default_rng(42).integers(0, len(holdout), size=(1000, len(holdout)))
    new_c = np.array([concordance(times[i], events[i], risk_new[i]) for i in draws])
    paired = {}
    for name, risks in comparisons.items():
        previous = np.array([concordance(times[i], events[i], risks[i]) for i in draws])
        paired[name] = {
            "observed_C_index_difference": concordance(times, events, risk_new) - concordance(times, events, risks),
            "paired_percentile_95_interval": np.quantile(new_c - previous, [.025, .975]).tolist(),
        }

    eligible = [row for row in check.read(OUT / "subtype_heldout_biological_tests.json")
                if row["q_BH"] is not None and row["q_BH"] < .05]
    report = {
        "state_map": summary, "primary_holdout_metrics": seed, "five_fold_mean_C_index": cvs,
        "folds_above_coarse": sum(row["r06"]["c_index"] > row["coarse_cell_type_Cox"]["c_index"] for row in series.values()),
        "folds_above_matched_random_median": sum(row["r06"]["c_index"] > row["r06"]["random_C_median"] for row in series.values()),
        "folds_subtype_logrank_p": {key: row["r06"]["fixed_beta_subtypes"]["test_logrank_p"] for key, row in series.items()},
        "heldout_subtype_biological_features_q_below_0p05": [row["feature"] for row in eligible],
        "risk_sum_and_robustness_checks": check.read(OUT / "primary_profile_checks.json"),
        "clinical_adjustment": check.read(OUT / "clinical_adjustment_summary.json"),
        "independently_recomputed_C_indices": scored,
        "paired_C_index_differences_fixed_holdout_predictions": paired,
        "unique_five_fold_test_patients": len(unique_tests),
        "scope": "Historical 423 patients. Fixed single-cell expression annotations are not refit in patient folds. Existing per-fold scSurv models are used, with new state Cox fitted separately per fold. No independent cohort.",
    }
    save_json(OUT / "verification_summary.json", report)
    print(cvs, seed["r06"]["c_index"], seed["r06"]["fixed_beta_subtypes"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("annotation", "seed", "profiles", "folds", "verify"))
    args = parser.parse_args()
    if args.stage == "annotation":
        assign_states()
    elif args.stage == "verify":
        finish()
    else:
        inputs = check.read(OUT / "annotation_protocol.json")["inputs"]
        assert all(check.digest(check.ROOT / path) == value for path, value in inputs.items())
        patient_models(args.stage)
        assert all(check.digest(check.ROOT / path) == value for path, value in inputs.items())


if __name__ == "__main__":
    main()

