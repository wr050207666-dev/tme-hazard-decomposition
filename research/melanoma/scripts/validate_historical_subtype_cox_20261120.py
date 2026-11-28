"""Estimate adjusted survival differences for the saved historical SKCM subtypes."""

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
from lifelines.statistics import proportional_hazard_test


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/exploratory_old_423_20261118/document_state_improvement_20261119"
ARCHIVE = ROOT / "outputs/scsurv_paper_reproduction_20261115_100runs/seed_000/attempt_01"
SPLITS = ("train", "validation", "test")


def adjusted_comparison(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = CoxPHFitter().fit(data, duration_col="time", event_col="event", strata="stage")
    summary = model.summary
    ph = proportional_hazard_test(model, data, time_transform="rank").summary
    result = {
        "n": len(data),
        "events": int(data.event.sum()),
        "estimated_effects": {
            name: {
                "hr": float(row["exp(coef)"]),
                "ci95": [float(row["exp(coef) lower 95%"]), float(row["exp(coef) upper 95%"])],
                "wald_p": float(row["p"]),
                "rank_schoenfeld_p": float(ph.loc[name, "p"]),
            }
            for name, row in summary.iterrows()
        },
    }
    if "S2_vs_S1" in data:
        groups = data.groupby("S2_vs_S1")["event"].agg(["size", "sum"])
        result["groups"] = {
            label: {"n": int(groups.loc[code, "size"]), "events": int(groups.loc[code, "sum"])}
            for code, label in enumerate(("S1", "S2"))
        }
    return result


def main():
    paths = {
        "archive": ARCHIVE / "patient_risk_scores.csv",
        "predictions": SOURCE / "patient_predictions.json",
        "replayed_predictions": SOURCE / "historical_seed0_predictions.csv",
        "clinical": SOURCE / "clinical_covariates.json",
    }
    archive = pd.read_csv(paths["archive"], index_col="sample_id", float_precision="round_trip")
    predictions = pd.read_json(paths["predictions"], orient="table")
    replay = pd.read_csv(paths["replayed_predictions"], index_col="sample_id")
    clinical = pd.read_json(paths["clinical"]).set_index("sample_id")
    assert len(archive) == 423 and archive.index.is_unique
    assert archive.index.equals(predictions.index) and archive.index.equals(replay.index)
    assert clinical.index.is_unique and set(clinical.index) == set(archive.index)
    assert set(archive.split) == set(SPLITS) and set(archive.event) == {0, 1}
    assert archive.survival_times.notna().all() and archive.survival_times.ge(0).all()
    for field in ("split", "event"):
        np.testing.assert_array_equal(archive[field], predictions[field])
        np.testing.assert_array_equal(archive[field], replay[field])
    np.testing.assert_allclose(archive.survival_times, predictions.survival_times, rtol=0, atol=1e-9)
    assert set(predictions.document_subtype) == {"S1", "S2"}
    np.testing.assert_array_equal(predictions.document_subtype, replay.r06_subtype.map({1: "S1", 2: "S2"}))

    clinical = clinical.reindex(archive.index)
    assert set(clinical.stage_group.dropna()) <= {"0", "I", "II", "III", "IV"}
    design = pd.DataFrame({
        "time": archive.survival_times,
        "event": archive.event,
        "S2_vs_S1": predictions.document_subtype.eq("S2").astype(int),
        "age_per_10_years": clinical.age_years / 10,
        "male_vs_female": clinical.sex_source.str.lower().map({"male": 1, "female": 0}),
        "stage": clinical.stage_group,
    })
    complete = design.dropna()
    prior_clinical = json.loads((SOURCE / "clinical_adjustment_summary.json").read_text(encoding="utf-8"))
    assert len(complete) == prior_clinical["complete_cases_all"]

    results = {}
    for split in SPLITS:
        split_ids = archive.index[archive.split.eq(split)]
        data = complete.loc[split_ids.intersection(complete.index)]
        results[split] = {**adjusted_comparison(data), "excluded_missing_clinical": len(split_ids) - len(data)}
    output = {
        "cohort": "Historical 423-patient SKCM cohort and archived seed-0 split; exploratory follow-up on previously inspected data.",
        "subtype_assignment": "Saved 21-state standardized risk-profile clusters. Original training partition defined both subtypes and all assignments are fixed.",
        "model": "Unpenalized stage-stratified Cox proportional hazards on overall survival, adjusting for age and sex; Efron handling of tied events. A separate association model is fit within each partition, with test results primary.",
        "stratification_reason": "Stage 0 has one complete case each in validation and test, triggering unstable estimation when fit as a dummy covariate. Stratification retains the recorded stages as risk sets without estimating individual stage coefficients.",
        "clinical_complete_cases": len(complete),
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        "results": results,
    }
    destination = SOURCE / "subtype_clinical_cox_20261120.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(destination)
    for split, result in results.items():
        print(split, result["n"], result["estimated_effects"]["S2_vs_S1"])


if __name__ == "__main__":
    main()
