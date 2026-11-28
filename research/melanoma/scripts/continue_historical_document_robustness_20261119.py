"""Check document-specified annotation and patient-profile robustness on the old cohort."""
import argparse
import warnings

import audit_historical_state_resolution_20261119 as audit
import improve_historical_document_states_20261119 as improved
import reaudit_historical_document_validation_20261119 as pathways
import review_cell_states as review

import numpy as np
import pandas as pd
import scanpy as sc
from lifelines.exceptions import ConvergenceError, ConvergenceWarning
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from evaluate_research_baseline import save_json
from verify_old_submission_20261119 import concordance

SOURCE = improved.OUT
OUT = SOURCE / "robustness_followup_20261119"


def normalize_annotations():
    """Re-use the prior sqrt library-normalization sensitivity on the same genes and cells."""
    labels = sc.read_h5ad(audit.inputs()["labels"])
    path = audit.ROOT / labels.uns["annotation_expression_source"]
    a = sc.read_h5ad(path.with_name("single_cell_counts.h5ad"))
    assert a.obs_names.equals(labels.obs_names) and a.shape == (7186, 22454)
    a.obs = labels.obs.copy()
    sc.pp.normalize_total(a, target_sum=10000)
    np.sqrt(a.X.data, out=a.X.data)
    markers, gene_sets, _ = pathways.panels()
    all_sets = {**markers, **gene_sets}
    pathways.score(a, all_sets)
    anchors = review.add_identity_scores(a)
    metadata = review.state_metadata(a, "within_state", anchors)
    program_map = {lineage: programs + pathways.ADDITIONAL_BY_LINEAGE.get(lineage, [])
                   for lineage, programs in review.PROGRAMS.items()}
    threshold = audit.read(audit.inputs()["state_review_protocol"])
    evidence = review.evidence(a, "within_state", all_sets, metadata, threshold, program_map=program_map)
    alternate = {(row["state_id"], row["program"]): row for row in evidence}
    old = {(row["state_id"], row["program"]): row for row in audit.read(audit.OUT / "paired_marker_pathway_evidence.json")
           if row["resolution"] == "r06"}
    matches = pd.read_csv(SOURCE / "state_annotation_and_aggregation_map.csv", keep_default_na=False)
    matches = matches.loc[matches.resolution.eq("r06") & matches.supporting_programs.ne("")]
    comparisons = []
    for _, row in matches.iterrows():
        cluster = row.source_cluster
        for marker in row.supporting_programs.split(";"):
            panels = (marker, *improved.REQUIRED_PATHWAYS[marker])
            for panel in panels:
                current = alternate[cluster, panel]
                previous = old[cluster, panel]
                assert previous["passes_exploratory_review"] and current["n_pairs"] == previous["n_pairs"]
                comparisons.append({"cluster": cluster, "program": marker, "panel": panel,
                                    "samples": previous["n_pairs"], "log1p_effect_SD": previous["median_effect_SD"],
                                    "sqrt_effect_SD": current["median_effect_SD"], "sqrt_q": current["q_BH"],
                                    "sqrt_pass": current["passes_exploratory_review"],
                                    "sqrt_reasons": ";".join(current["review_reasons"])})
    frame = pd.DataFrame(comparisons)
    frame.to_csv(OUT / "state_normalization_comparison.csv", index=False, encoding="utf-8-sig")
    save_json(OUT / "sqrt_marker_pathway_evidence.json", evidence)
    programs = frame.groupby(["cluster", "program"]).sqrt_pass.all()
    result = {
        "primary_clusters": int(len(matches)), "primary_cluster_program_calls": int(len(programs)),
        "calls_supported_in_both_transforms": int(programs.sum()),
        "clusters_retaining_at_least_one_program": int(programs.groupby(level=0).any().sum()),
        "calls_not_supported_after_sqrt": [
            {"cluster": cluster, "program": program} for (cluster, program), passed in programs.items() if not passed
        ],
        "scope": "Same cells and genes, saved Leiden labels, library scale 10000, log1p versus sqrt. Existing decision thresholds reused. Same data, log1p retained as primary and transformation sensitivity reported.",
    }
    save_json(OUT / "state_stability.json", result)
    print(result, flush=True)


def fit_profiles(h, train, draws, normalize):
    columns = h[train].std(axis=0) > 1e-10
    values = h[:, columns]
    design = StandardScaler().fit(values[train]).transform(values) if normalize else values
    options = [KMeans(n_clusters=k, random_state=42, n_init=30).fit(design[train]) for k in range(2, 6)]
    best = max(options, key=lambda model: silhouette_score(design[train], model.labels_))
    original = best.predict(design)
    agreements = []
    for draw in draws:
        selected = train[draw]
        sample = StandardScaler().fit(values[selected]).transform(values) if normalize else values
        fit = KMeans(n_clusters=best.n_clusters, random_state=42, n_init=10).fit(sample[selected])
        agreements.append(float(adjusted_rand_score(original[train], fit.predict(sample[train]))))
    return original, {
        "k": best.n_clusters,
        "train_sizes": np.bincount(original[train], minlength=best.n_clusters).tolist(),
        "train_silhouette": float(silhouette_score(design[train], best.labels_)),
        "bootstrap_ARI_median": float(np.median(agreements)),
        "bootstrap_ARI_lower_95": float(np.quantile(agreements, .025)),
    }


def logrank_scores(labels, scores, sel, n_groups):
    ll = labels[sel]
    sizes = np.bincount(ll, minlength=n_groups).tolist()
    group = scores.iloc[sel]
    p = None
    if (np.asarray(sizes) > 0).sum() > 1:
        p = float(multivariate_logrank_test(group.survival_times, ll, group.event).p_value)
    return {"sizes": sizes, "logrank_p": p}


def patient_subtypes(h, scores):
    train = np.flatnonzero(scores.split.eq("train").to_numpy())
    test = np.flatnonzero(scores.split.eq("test").to_numpy())
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(train), size=(200, len(train)))
    scaled, scaled_stats = fit_profiles(h, train, draws, normalize=True)
    raw, raw_stats = fit_profiles(h, train, draws, normalize=False)
    assert np.array_equal(scaled + 1, scores.r06_subtype.to_numpy()), "Published standardized subtype labels must reproduce"
    rule_values = ("bootstrap_ARI_lower_95", "bootstrap_ARI_median")
    differences = [raw_stats[key] - scaled_stats[key] for key in rule_values]
    compare_minimum = min(raw_stats["train_sizes"]) - min(scaled_stats["train_sizes"])
    selection = "raw" if min(differences) >= 0 and compare_minimum >= 0 and max(differences) > 0 else "standardized"
    # No outcome or test-group count participates in choice.
    scaled_stats["test"] = logrank_scores(scaled, scores, test, scaled_stats["k"])
    raw_stats["test"] = logrank_scores(raw, scores, test, raw_stats["k"])
    return pd.DataFrame({"standardized_subtype": scaled + 1, "raw_subtype": raw + 1,
                         "selected_subtype": (raw if selection == "raw" else scaled) + 1}, index=scores.index), {
        "selection_from_training": selection, "standardized": scaled_stats, "raw": raw_stats,
        "test_partition_agreement_ARI": float(adjusted_rand_score(scaled[test], raw[test])),
    }


def select_clinical_cox(x, time, event, train, val):
    """Compare the existing penalty grid using converged clinical fits only."""
    fits, excluded = [], []
    for penalty in (.01, .1, 1., 10.):
        try:
            with warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always", ConvergenceWarning)
                model, risk, design = audit.survival.fit_cox(x, time, event, train, penalty)
        except ConvergenceError:
            excluded.append(penalty)
            continue
        if any(issubclass(item.category, ConvergenceWarning) and
               "failed to converge" in str(item.message).lower() for item in raised):
            excluded.append(penalty)
            continue
        score = concordance(time[val], event[val], risk[val])
        fits.append((score, penalty, model, risk, design))
    if not fits:
        raise RuntimeError("No clinical Cox fit converged")
    return max(fits, key=lambda row: (row[0], row[1])), excluded


def clinical_adjustment(scores, covariates):
    """Compare on identical complete cases, with the standard validation-tuned Cox penalty."""
    joined = scores.join(covariates[["age_per10", "male", "stage"]], how="left")
    fields = ["age_per10", "male", "stage", "r06", "split", "event", "survival_times"]
    data = joined[fields].dropna().copy()
    categories = ["I", "II", "III", "IV", "0"]
    assert set(data.stage.unique()).issubset(categories)
    data["stage"] = pd.Categorical(data.stage, categories=categories)
    data = pd.get_dummies(data, columns=["stage"], drop_first=True, dtype=float)
    split = data.pop("split").to_numpy()
    train, val, test = (np.flatnonzero(split == part) for part in ("train", "validation", "test"))
    time = data.pop("survival_times").to_numpy()
    event = data.pop("event").to_numpy(dtype=int)
    risk = data.pop("r06").to_numpy()
    clinical_x = data.to_numpy(dtype=float)
    joint_x = np.column_stack([clinical_x, risk])
    (joint_c, penalty, joint, pred, design), joint_excluded = select_clinical_cox(joint_x, time, event, train, val)
    (base_c, clinical_penalty, _, clinical_pred, _), base_excluded = select_clinical_cox(clinical_x, time, event, train, val)
    ph = proportional_hazard_test(joint, design.iloc[train], time_transform="rank").summary
    field_names = np.asarray([*data.columns, "state_score"])[joint_x[train].std(axis=0) > 1e-8]
    c_indices = {
        "state_score": concordance(time[test], event[test], risk[test]),
        "state_score_plus_clinical": concordance(time[test], event[test], pred[test]),
        "clinical_only": concordance(time[test], event[test], clinical_pred[test]),
    }
    return {
        "training_cases": len(train), "validation_cases": len(val), "test_cases": len(test),
        "test_events": int(event[test].sum()), "test_C_index": c_indices,
        "penalty_joint": penalty, "penalty_clinical_only": clinical_penalty,
        "validation_C_joint": joint_c, "validation_C_clinical_only": base_c,
        "joint_PH_p_values": dict(zip(field_names.tolist(), ph.p.tolist())),
        "nonconverged_candidate_penalties": {"joint": joint_excluded, "clinical_only": base_excluded},
    }


def evaluate_patients():
    import torch
    torch.set_num_threads(1)
    from explore_historical_423_20261118 import full_reference_weights

    states = pd.read_csv(SOURCE / "cell_state_assignments.csv", index_col="cell_id")
    sparse_counts = sc.read_h5ad(audit.inputs()["single_cell_counts"])
    assert states.index.equals(sparse_counts.obs_names)
    names = np.unique(states.state_r06)
    assert names[-1] == "Undefined__unassigned"
    membership = audit.indicator(states.state_r06.to_numpy(dtype=str), names)
    clinic = pd.DataFrame(audit.read(SOURCE / "clinical_covariates.json")).set_index("sample_id")
    clinic = pd.DataFrame({"age_per10": clinic.age_years / 10, "male": clinic.sex_source.str.lower().map({"male": 1., "female": 0.}),
                           "stage": clinic.stage_group}, index=clinic.index)
    previous = audit.read(SOURCE / "clinical_adjustment_summary.json")
    fit_paths = {f"fold{row['fold']}": audit.FOLDS / row["path"]
                 for row in audit.read(audit.FOLDS / "cross_validation_summary.json")["folds"]}
    reports = {}
    tests = []
    for name in ("historical_seed0", *fit_paths):
        path = SOURCE / f"{name}_predictions.csv"
        scores = pd.read_csv(path, index_col="sample_id", float_precision="round_trip")
        if name == "historical_seed0":
            with np.load(SOURCE / "patient_risk_profiles.npz", allow_pickle=False) as f:
                assert f["patient_ids"].tolist() == scores.index.tolist() and np.array_equal(f["state_ids"], names)
                h = f["contribution"]
        else:
            weights, _ = full_reference_weights(fit_paths[name], sparse_counts, scores)
            abundance = weights @ membership
            x = abundance[:, :-1]
            train = np.flatnonzero(scores.split.eq("train").to_numpy())
            penalty = audit.read(SOURCE / f"{name}_metrics.json")["r06"]["penalty"]
            fitted, pred, _ = audit.survival.fit_cox(x, scores.survival_times.to_numpy(), scores.event.to_numpy(), train, penalty)
            assert np.allclose(pred, scores.r06, atol=1e-10), name
            active = np.flatnonzero(x[train].std(axis=0) > 1e-8)
            beta = np.zeros(len(names))
            beta[active] = fitted.params_.to_numpy() / StandardScaler().fit(x[train][:, active]).scale_
            h = abundance * beta
            offsets = pred - h.sum(axis=1)
            assert np.allclose(offsets, offsets[0], atol=1e-10)
            tests.extend(scores.index[scores.split.eq("test")])
        labels, subtype = patient_subtypes(h, scores)
        adjusted = clinical_adjustment(scores, clinic)
        reports[name] = {"subtypes": subtype, "clinical": adjusted}
        scores[["split", "event", "survival_times", "r06"]].join(labels).to_csv(
            OUT / f"{name}_subtype_comparison.csv", index_label="sample_id", encoding="utf-8-sig"
        )
        print(name, subtype, adjusted["test_C_index"], flush=True)
    assert len(tests) == len(set(tests)) == 423
    folds = [value for key, value in reports.items() if key != "historical_seed0"]
    c_names = reports["historical_seed0"]["clinical"]["test_C_index"]
    mean = {key: float(np.mean([row["clinical"]["test_C_index"][key] for row in folds])) for key in c_names}
    save_json(OUT / "patient_robustness.json", {
        "comparisons": reports, "clinical_mean_test_C_index": mean,
        "folds_joint_beats_state_only": sum(row["clinical"]["test_C_index"]["state_score_plus_clinical"] >
                                          row["clinical"]["test_C_index"]["state_score"] for row in folds),
        "unique_test_patients": len(tests),
        "archived_unpenalized_seed0_clinical": previous,
        "scope": "Archived old cohort. Anchored to its existing per-fold scSurv and annotated state abundance Cox scores. Subtype comparison changes the scale of H used in clustering. Complete-case clinical Cox fitted on each corresponding training part with validation-selected L2 penalties. The unpenalized joint model failed to converge on fold 3. Stage 0 retained as recorded. The risk model was learned using these training outcomes.",
    })


def sensitivity_predictions():
    """Re-evaluate the same state Cox after removing unstable annotation distinctions."""
    import torch
    torch.set_num_threads(1)
    from explore_historical_423_20261118 import full_reference_weights

    comparison = pd.read_csv(OUT / "state_normalization_comparison.csv")
    stable = comparison.groupby(["cluster", "program"]).sqrt_pass.all().to_dict()
    original = pd.read_csv(SOURCE / "state_annotation_and_aggregation_map.csv", keep_default_na=False)
    original = original.loc[original.resolution.eq("r06")].copy()
    updated = {}
    for _, row in original.iterrows():
        passed = [marker for marker in row.supporting_programs.split(";") if stable.get((row.source_cluster, marker))]
        if passed:
            updated[row.source_cluster] = row.source_cluster + "__" + "__".join(passed)
        elif row.lineage == "Undefined":
            updated[row.source_cluster] = "Undefined__unassigned"
        else:
            updated[row.source_cluster] = row.lineage + "__unresolved"
    original["sqrt_robust_state"] = original.source_cluster.map(updated)
    original.to_csv(OUT / "normalization_robust_state_map.csv", index=False, encoding="utf-8-sig")
    cells = pd.read_csv(SOURCE / "cell_state_assignments.csv", index_col="cell_id")
    cells["sqrt_robust"] = cells.within_state.map(updated)
    assert cells.sqrt_robust.notna().all()
    old_n, new_n = cells.state_r06.nunique(), cells.sqrt_robust.nunique()
    assert new_n <= old_n
    print(f"Normalization sensitivity: {old_n} -> {new_n} risk contributions", flush=True)

    patients = pd.read_csv(audit.inputs()["patients"], index_col="sample_id", float_precision="round_trip")
    model_input = sc.read_h5ad(audit.inputs()["single_cell_counts"])
    assert cells.index.equals(model_input.obs_names)
    bulk = sc.read_h5ad(audit.inputs()["bulk_counts"])
    assert patients.index.equals(bulk.obs_names)
    bulk.uns.pop("log1p", None)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    x = bulk.X.toarray().astype(float)
    del bulk

    audit.OUT = OUT
    audit.PARTITIONS = {"sqrt_robust": "sqrt_robust"}
    paths = {"historical_seed0": audit.RUN}
    paths.update({f"fold{row['fold']}": audit.FOLDS / row["path"]
                  for row in audit.read(audit.FOLDS / "cross_validation_summary.json")["folds"]})
    comparisons = {}
    for name, path in paths.items():
        result = OUT / f"robust_{name}_metrics.json"
        if not result.exists():
            if name == "historical_seed0":
                with np.load(audit.INFERENCE, allow_pickle=False) as data:
                    assert data["patient_ids"].tolist() == patients.index.tolist()
                    assert data["cell_ids"].tolist() == cells.index.tolist()
                    weights, beta = data["weights"], data["beta"]
            else:
                weights, beta = full_reference_weights(path, model_input, patients)
            audit.evaluate_survival(path, f"robust_{name}", weights, beta, weights @ beta, patients, cells, x)
        before = audit.read(SOURCE / f"{name}_metrics.json")
        after = audit.read(result)
        for key in ("original_scSurv_full_reference", "coarse_cell_type_Cox", "bulk_PCA_Cox"):
            assert before[key]["c_index"] == after[key]["c_index"], (name, key)
        scores = pd.read_csv(OUT / f"robust_{name}_predictions.csv", index_col="sample_id", float_precision="round_trip")
        archived = pd.read_csv(SOURCE / f"{name}_predictions.csv", index_col="sample_id", float_precision="round_trip")
        pd.testing.assert_frame_equal(scores[["split", "event", "survival_times"]], archived[["split", "event", "survival_times"]])
        test = scores.loc[scores.split.eq("test")]
        assert concordance(test.survival_times, test.event, test.sqrt_robust) == after["sqrt_robust"]["c_index"]
        comparisons[name] = {"primary_C": before["r06"]["c_index"], "normalization_robust_C": after["sqrt_robust"]["c_index"],
                             "coarse_C": after["coarse_cell_type_Cox"]["c_index"],
                             "matched_random_C_median": after["sqrt_robust"]["random_C_median"],
                             "subtypes": after["sqrt_robust"]["fixed_beta_subtypes"]}
    fold_rows = [value for key, value in comparisons.items() if key.startswith("fold")]
    keys = ("primary_C", "normalization_robust_C", "coarse_C", "matched_random_C_median")
    summary = {
        "primary_state_count": int(old_n), "normalization_robust_state_count": int(new_n),
        "scores": comparisons, "five_fold_mean": {k: float(np.mean([r[k] for r in fold_rows])) for k in keys},
        "folds_robust_beats_primary": sum(r["normalization_robust_C"] > r["primary_C"] for r in fold_rows),
        "scope": "Same 423 patients, archived scSurv, and archived splits. State assignment rule based only on the single-cell normalization check. Refit the usual state abundance Cox separately in each split; evaluation is internal and previously examined.",
    }
    save_json(OUT / "normalization_robust_prediction.json", summary)
    print(summary["five_fold_mean"], summary["scores"]["historical_seed0"], flush=True)


def verify_subtype_plot():
    import matplotlib.pyplot as plt
    from lifelines import KaplanMeierFitter
    from scipy.stats import kruskal
    from statsmodels.stats.multitest import multipletests
    from verify_old_submission_20261119 import logrank

    splits = audit.read(OUT / "patient_robustness.json")["comparisons"]
    primary = splits["historical_seed0"]["subtypes"]
    table = pd.read_csv(OUT / "historical_seed0_subtype_comparison.csv", index_col="sample_id")
    test = table.loc[table.split.eq("test")]
    features = pd.read_json(SOURCE / "subtype_biological_features.json", orient="table")
    assert table.index.equals(features.index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    results = []
    for key, ax in zip(("standardized", "raw"), axes):
        column = f"{key}_subtype"
        group = test[column]
        groups = sorted(group.unique())
        if len(groups) == 2:
            p = logrank(test.survival_times, test.event, group.eq(groups[0]))
            assert abs(p - primary[key]["test"]["logrank_p"]) < 1e-12
        for level in groups:
            rows = test[group.eq(level)]
            KaplanMeierFitter().fit(rows.survival_times / 365.25, rows.event, label=f"Group {level}, n={len(rows)}").plot(ax=ax)
        ax.set(title=f"{key.capitalize()} contributions, log-rank p={primary[key]['test']['logrank_p']:.3f}",
               xlabel="Years", ylabel="Estimated survival")
        family = []
        for name in features.columns.difference(["subtype", "split"], sort=False):
            values = [features.loc[group.index[group.eq(level)], name].dropna().to_numpy() for level in groups]
            p = None
            if len(values) >= 2 and min(map(len, values)) >= 2 and np.ptp(np.concatenate(values)) > 0:
                p = float(kruskal(*values).pvalue)
            family.append({"input_scale": key, "feature": name, "p": p, "q_BH": None,
                           "group_sizes": [len(v) for v in values]})
        tested = [row for row in family if row["p"] is not None]
        for row, q in zip(tested, multipletests([r["p"] for r in tested], method="fdr_bh")[1]):
            row["q_BH"] = float(q)
        results.extend(family)
    fig.savefig(OUT / "patient_subtype_KM_raw_vs_standardized.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(results).to_csv(OUT / "heldout_subtype_biology_by_scale.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("single_cell", "patients", "sensitivity", "figures"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    save_json(OUT / "protocol.json", {
        "old_cohort": 423, "reference": "same saved 0.6 Leiden and evidence-backed labels",
        "single_cell": "paired log1p-sqrt score check using previous 10000 library target and previous marker rules",
        "subtype_selection": "Candidate scale adopted only if the training bootstrap lower and median ARI both do not decrease, one strictly rises, and the smaller training group does not shrink. Uses 200 paired bootstrap draws, with k chosen by training silhouette from 2 to 5.",
        "clinical": "existing age, sex, stage and complete cases; compare on identical test cases using the established Cox validation penalty grid after excluding fits with convergence failures. Original unpenalized fit failed in fold 3.",
        "state_robust_variant": "For the targeted sensitivity, retain only the primary label programmes that pass in both normalizations, with unresolved clusters pooled within type.",
    })
    if args.stage == "single_cell":
        normalize_annotations()
    elif args.stage == "patients":
        evaluate_patients()
    elif args.stage == "sensitivity":
        sensitivity_predictions()
    else:
        verify_subtype_plot()


if __name__ == "__main__":
    main()

