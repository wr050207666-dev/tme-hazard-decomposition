"""Apply the proposal's shared state coefficients to the frozen historical cohort.

Reuse the existing abundance Cox comparator and generate its own patient
risk profiles without replacing the archived scSurv decomposition.
"""
import json
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "2"

import assemble_document_results as assembly
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
import validate_document_results as validation
import validate_research_models as controls
from evaluate_research_baseline import safe_cindex, save_json

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "outputs/exploratory_old_423_20261118"
OUT = HISTORY / "fixed_beta_document_check"
BASE = ROOT / "outputs/data_preparation_paper_20261115"
FROZEN = ROOT / "outputs/scsurv_paper_reproduction_20261115_100runs/seed_000/attempt_01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    patients = pd.read_csv(FROZEN / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    with np.load(HISTORY / "patient_risk_profiles.npz", allow_pickle=False) as old_profiles:
        abundance = old_profiles["abundance"]
        states = old_profiles["state_ids"]
        original_score = old_profiles["contribution"].sum(axis=1)
        assert np.array_equal(old_profiles["patient_ids"], patients.index.to_numpy())
    assert abundance.shape == (423, 63) and np.allclose(abundance.sum(axis=1), 1, atol=1e-6)
    split = patients.split.to_numpy()
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    time = patients.survival_times.to_numpy(dtype=float)
    event = patients.event.to_numpy(dtype=int)
    assert len(train) == 257 and len(val) == len(test) == 83 and event.sum() == 219

    previous = read(HISTORY / "baseline_controls.json")["biological_state_abundance_Cox"]
    penalty = previous["parameters"]["penalizer"]
    fitted, predicted, _ = controls.fit_cox(abundance[:, :-1], time, event, train, penalty)
    available = np.flatnonzero(abundance[train, :-1].std(axis=0) > 1e-8)
    scaler = StandardScaler().fit(abundance[train][:, available])
    beta = np.zeros(len(states))
    beta[available] = fitted.params_.to_numpy() / scaler.scale_
    contributions = abundance * beta
    combined_score = contributions.sum(axis=1)
    constant = predicted - combined_score
    reconstruction_error = float(np.max(np.abs(constant - constant[0])))
    assert reconstruction_error < 1e-10
    test_c = safe_cindex(time[test], event[test], combined_score[test])
    assert abs(test_c - previous["test"]["c_index"]) < 1e-12

    (OUT / "fig").mkdir(parents=True, exist_ok=False)
    assembly.OUT = OUT
    controls.OUT = OUT
    validation.OUT = OUT
    pd.DataFrame({"state_id": states, "fixed_beta": beta, "reference": np.arange(len(states)) == len(states) - 1}).to_csv(
        OUT / "state_fixed_coefficients.csv", index=False, encoding="utf-8-sig"
    )
    patients["risk_full_reference"] = combined_score
    patients.assign(archived_scsurv_full_reference_score=original_score, fixed_beta_score=combined_score)[
        ["split", "survival_times", "event", "archived_scsurv_full_reference_score", "fixed_beta_score"]
    ].to_csv(OUT / "patient_scores.csv", index_label="sample_id", encoding="utf-8-sig")
    profiles = {"patient_ids": patients.index.to_numpy(dtype=str), "state_ids": states,
                "abundance": abundance, "contribution_raw": contributions}
    codes = {state: f"S{i + 1:02}" for i, state in enumerate(states)}
    patients = assembly.patient_profiles(patients, profiles, states.tolist(), codes)
    audit = read(OUT / "risk_aggregation_checks.json")
    audit["coefficient_origin"] = "Training-fit fixed state-abundance Cox coefficients on raw abundance scale. Reference state coefficient is zero. Positive shares depend on this reference."
    save_json(OUT / "risk_aggregation_checks.json", audit)
    clinical = read(HISTORY / "clinical_covariates.json")
    save_json(OUT / "clinical_covariates.json", clinical)
    controls.clinical_adjustment(patients)
    validation.subtype_features(
        patients, profiles, patients[["pathology_tumor_cell_percent"]],
        bulk_annotation=BASE / "bulk_annotation.h5ad",
        pathway_file=HISTORY / "cell_state_annotation/heldout_pathway_panels.json",
    )
    summary = read(OUT / "patient_subtype_summary.json")
    models = read(OUT / "clinical_adjustment_summary.json")
    clinical_c = models["test_scSurv_only_C_same_patients"]
    models["test_fixed_state_score_only_C_same_patients"] = clinical_c
    del models["test_scSurv_only_C_same_patients"]
    models["risk_input"] = "Fixed state-abundance Cox score (sum of H), not the archived scSurv score."
    models["inference_limitation"] = "State coefficients and adjusted Cox reused training outcomes; evaluate incremental prediction with saved test cases."
    save_json(OUT / "clinical_adjustment_summary.json", models)
    save_json(OUT / "summary.json", {
        "historical_cohort_patients": len(patients),
        "state_count": len(states),
        "shared_beta_rule": "Same joint Cox used as the preserved state-abundance comparator. Fixed training-fit coefficient per state on original abundance scale.",
        "reference_state": str(states[-1]),
        "validation_selected_penalizer_from_archive": penalty,
        "fit_participants": len(train),
        "parts": {"training": len(train), "validation": len(val), "test": len(test)},
        "H_equals_fixed_beta_times_abundance": True,
        "max_reconstruction_error_after_Cox_centering": reconstruction_error,
        "test_C_index": test_c,
        "test_spearman_vs_archived_scsurv": float(spearmanr(original_score[test], combined_score[test]).statistic),
        "number_of_subtypes": summary["k"],
        "subtype_test_logrank_p": summary["test"]["logrank_p"],
        "clinical_adjustment": models,
        "pathway_tests": [item for item in read(OUT / "subtype_biological_tests.json")["tests"]
                          if item["feature"].startswith("heldout_")],
        "scope": "Historical exploratory 423-patient data. The sum reconstructs this abundance-Cox score, a separately estimated predictor. No neural coefficient inference or new scSurv training.",
    })
    print(OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
