"""Audit the completed corrected baseline and run the documented downstream analysis."""

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
BATCH = OUTPUTS / "scsurv_paper_reproduction_20261118_corrected_100runs"
PREP = OUTPUTS / "data_preparation_paper_20261118_corrected"
OUT = OUTPUTS / "formal_455_document_validation_20261120"
STATE_COUNTS = PREP / "single_cell_model_counts.h5ad"


def status(phase, **items):
    value = {"phase": phase, "time": datetime.now(timezone(timedelta(hours=8))).isoformat(), **items}
    temp = OUT / "run_status.json.tmp"
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(OUT / "run_status.json")
    print(value, flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def await_baseline(allow_wait):
    last = None
    while True:
        current = read(BATCH / "batch_status.json")
        if current["phase"] == "complete" and current["completed"] == 100:
            return
        if current["phase"] != "running" or not allow_wait:
            raise RuntimeError(f"Baseline prerequisite not complete: {current['phase']} {current['completed']}/100")
        if current["completed"] != last:
            last = current["completed"]
            status("waiting_for_baseline", completed_baselines=last)
        if time.time() - (BATCH / "batch_status.json").stat().st_mtime > 3600:
            raise RuntimeError("Baseline coordinator has not updated for one hour")
        time.sleep(30)


def audit_baseline():
    from run_corrected_paper_scsurv_100_20261118 import verify_contract
    from verify_old_submission_20261119 import table, verify_seed

    frozen = verify_contract()
    cohort = table(PREP / "patient_clinical.csv")
    assert len(cohort) == 455 and int(cohort.event.sum()) == 219
    summary = read(BATCH / "repetition_summary.json")
    assert summary["complete_100_repetitions"] and summary["completed"] == 100
    assert [row["seed"] for row in summary["run_paths"]] == list(range(100))
    tests = []
    aucs, curves = 0, 0
    patient_splits, cell_splits = set(), set()
    for row in summary["run_paths"]:
        seed = row["seed"]
        candidate = BATCH / row["path"]
        run = read(candidate / "run_protocol.json")
        assert read(candidate / "run_status.json")["phase"] == "complete"
        assert run["fresh_initialization"] and not run["old_checkpoint_loaded"] and run["bulk_seed"] == seed
        assert run["input_sha256"] == frozen["input_sha256"] and run["cell_seed"] == 42
        assert all((candidate / x).stat().st_size for x in ("scsurv_1st_end.pt", "scsurv_2nd_end.pt", "scsurv.pt", "baseline_KM.png"))
        patient_splits.add(json.dumps(read(candidate / "patient_split.json")["indices"], sort_keys=True))
        cell_splits.add(json.dumps(read(candidate / "cell_split.json")["indices"], sort_keys=True))
        aucs, curves, test = verify_seed(candidate, cohort, aucs, curves)
        tests.append(test)
    assert len(patient_splits) == 100 and len(cell_splits) == 1
    stored_c = next(x["mean"] for x in summary["results"] if (x["split"], x["metric"]) == ("test", "c_index"))
    assert np.isclose(stored_c, np.mean([test["C_index"] for test in tests]), atol=1e-12, rtol=0)
    means = pd.DataFrame(summary["results"]).query('split == "test"').set_index("metric")["mean"]
    formal = {name: float(means[name]) for name in ("c_index", "AUC_1y", "AUC_3y", "AUC_5y")}
    old_results = read(OUTPUTS / "scsurv_paper_reproduction_20261115_100runs/repetition_summary.json")["results"]
    old_means = pd.DataFrame(old_results).query('split == "test"').set_index("metric")["mean"]
    result = {
        "complete_runs": 100, "patients": 455, "events": 219, "C_index_and_logrank_groups_recalculated": 300,
        "time_dependent_AUC_recalculated": aucs, "KM_curves_recalculated": curves,
        "corrected_test_metrics": formal,
        "old_423_test_metrics": {name: float(old_means[name]) for name in formal},
        "corrected_test_logrank_p_less_than_0p05": sum(x["logrank_p"] is not None and x["logrank_p"] < .05 for x in tests),
        "published_Figure_2C_test_C_index_read_from_plot_approx": .64,
        "paper_comparison_scope": "User-supplied 2024 preprint Figure 2C uses a chart without the SKCM decimal table. Exact historical patient/feature/seed lists and CI construction are not available. AUC and KM/log-rank are evaluations specified in the project document.",
    }
    (OUT / "baseline_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return BATCH / summary["run_paths"][0]["path"]


def main(allow_wait):
    import msvcrt

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "coordinator.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(allow_wait)
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


def run(allow_wait):
    await_baseline(allow_wait)
    status("verifying_100_baselines")
    seed0 = audit_baseline()

    import scanpy as sc
    import torch
    import annotate_prepared_v2_states as annotation
    import audit_historical_state_resolution_20261119 as audit
    import improve_historical_document_states_20261119 as improved
    import continue_historical_document_robustness_20261119 as robustness
    from annotate_historical_423_20261118 import QUEUE, save_embedding
    from check_document_adjusted_associations import evaluate
    from check_tcga_subtype_purity import SOURCE as PURITY, compare_subtypes
    from explore_historical_423_20261118 import full_reference_weights
    from plot_patient_profile_pages import plot_profiles

    torch.set_num_threads(2)
    annotation_dir = OUT / "cell_state_annotation"
    embedding = OUT / "seed_000_saved_latent.h5ad"
    states = OUT / "state_partition_evidence"
    status("7.3_state_annotation")
    if not (annotation_dir / "cell_states_and_latent.h5ad").exists():
        save_embedding(seed0, STATE_COUNTS, embedding)
        annotation.main(trained=embedding, out=annotation_dir,
                        model_sources=[seed0 / "scsurv.pt", seed0 / "split_inference.npz", STATE_COUNTS, QUEUE],
                        scope="Corrected internal 455-patient cohort, predesignated seed 0. Whole 7186-cell reference, quality limitation for mtRNA retained.")
    audit.OUT, audit.ANNOTATION, audit.RUN, audit.BASE = states, annotation_dir, seed0, PREP
    states.mkdir(exist_ok=True)
    audit.audit_annotations(verify_archived=False)
    improved.OUT, improved.SOURCE = OUT, states
    improved.assign_states()

    status("7.4_and_7.5_state_risk_and_profiles")
    patients = pd.read_csv(seed0 / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    cell_table = pd.read_csv(OUT / "cell_state_assignments.csv", index_col="cell_id")
    model_counts = sc.read_h5ad(STATE_COUNTS)
    assert cell_table.index.equals(model_counts.obs_names)
    weights, beta = full_reference_weights(seed0, model_counts, patients)
    bulk = sc.read_h5ad(PREP / "bulk_model_counts.h5ad")
    assert bulk.obs_names.equals(patients.index)
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    x = bulk.X.toarray().astype(float)
    audit.OUT, audit.PARTITIONS = OUT, improved.PARTITIONS
    audit.evaluate_survival(seed0, "corrected_seed0", weights, beta, weights @ beta, patients, cell_table, x)
    metrics = read(OUT / "corrected_seed0_metrics.json")
    clinical = patients[["age_years", "sex", "stage_group"]].rename(columns={"sex": "sex_source"}).reset_index()
    improved.primary_profile(weights, beta, patients, cell_table, metrics,
                             clinical_source=json.loads(clinical.to_json(orient="records")),
                             cohort_scope="Corrected 455-patient cohort. Training fixes the rule; assessment is internal.")
    plot_profiles(OUT)

    status("8.2_to_8.5_adjustment_purity_and_stability")
    evaluate(OUT)
    purity = pd.read_csv(PURITY / "corrected_455_sample_vial_matches.csv", index_col="sample_id").loc[patients.index]
    compare_subtypes(OUT, purity)
    robustness.SOURCE, robustness.OUT = OUT, OUT / "normalization_sensitivity"
    robustness.OUT.mkdir(exist_ok=True)
    audit.OUT, audit.PARTITIONS = states, improved.ORIGINAL_PARTITIONS
    robustness.normalize_annotations()
    status("seed0_sections_complete_cv_pending", patients=len(patients), reference_cells=len(cell_table),
           baseline_runs=100, mitochondrial_QC="pending_same_cell_data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-baseline", action="store_true")
    main(parser.parse_args().wait_for_baseline)
