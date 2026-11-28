"""Evaluate clinically adjusted risk on the original validation and test splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from validate_historical_subtype_cox_20261120 import adjusted_comparison


def evaluate(folder):
    patients = pd.read_json(folder / "patient_predictions.json", orient="table")
    clinical = pd.read_json(folder / "clinical_covariates.json").set_index("sample_id")
    assert clinical.index.is_unique and patients.index.is_unique and set(clinical.index) == set(patients.index)
    clinical = clinical.reindex(patients.index)
    with np.load(folder / "patient_risk_profiles.npz", allow_pickle=False) as profiles:
        assert np.array_equal(profiles["patient_ids"], patients.index)
        np.testing.assert_allclose(profiles["contribution"].sum(axis=1), patients.risk_full_reference, atol=1e-9, rtol=0)
    assert patients.document_subtype.notna().all()
    stage = clinical.stage_group.where(clinical.stage_group.isin(("0", "I", "II", "III", "IV")))
    design = pd.DataFrame({
        "time": patients.survival_times,
        "event": patients.event,
        "risk": patients.risk_full_reference,
        "age_per_10_years": clinical.age_years / 10,
        "male_vs_female": clinical.sex_source.str.lower().map({"male": 1, "female": 0}),
        "stage": stage,
    }).dropna()
    train = design.loc[patients.loc[design.index, "split"].eq("train"), "risk"]
    risk_sd = float(train.std())
    assert risk_sd > 0
    design["risk_per_training_SD"] = (design.pop("risk") - train.mean()) / risk_sd
    results = {}
    for label in ("train", "validation", "test"):
        sample = design.loc[patients.loc[design.index, "split"].eq(label)]
        types = patients.loc[sample.index, "document_subtype"]
        dummies = pd.get_dummies(types, drop_first=True, dtype=float).rename(columns=lambda name: f"{name}_vs_{min(types)}")
        subtype = sample.drop(columns="risk_per_training_SD").join(dummies)
        results[label] = {"continuous_score": adjusted_comparison(sample),
                          "categorical_subtype": adjusted_comparison(subtype) if dummies.shape[1] else None}
    result = {
        "scope": "Existing fixed risk score and subtype assignments, overall survival, complete clinical cases. Separate Cox association fits in each original split, with age and sex as covariates and stage as strata. Test is internal to this cohort.",
        "risk_per_training_SD": risk_sd,
        "complete_cases": len(design),
        "results": results,
    }
    (folder / "document_adjusted_associations.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = evaluate(args.folder)
    print(json.dumps(summary["results"]["test"], indent=2))
