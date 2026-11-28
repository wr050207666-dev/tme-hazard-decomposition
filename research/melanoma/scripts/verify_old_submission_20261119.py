"""Read-only numerical checks of historical submission results."""
import hashlib
import json
import os
from pathlib import Path
import sys

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "2"

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs/scsurv_paper_reproduction_20261115_100runs"
HISTORY = ROOT / "outputs/exploratory_old_423_20261118"
FIXED = HISTORY / "fixed_beta_document_check"
CV = HISTORY / "full_model_cross_validation"
CUTS = ("train", "validation", "test")
PRESERVATION = ROOT / "outputs/scsurv_paper_reproduction_20261118_corrected_100runs/old_run_preservation_manifest.json"
BASE = ROOT / "outputs/data_preparation_paper_20261115"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    return pd.read_csv(path, index_col="sample_id", float_precision="round_trip")


def concordance(time, event, risk):
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=bool)
    r = np.asarray(risk, dtype=float)
    comp = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & ~e[None, :])
    differences = (r[:, None] - r[None, :])[e[:, None] & comp]
    return float(((differences > 0).sum() + .5 * (differences == 0).sum()) / len(differences))


def logrank(time, event, group):
    t = np.asarray(time)
    e = np.asarray(event, dtype=bool)
    h = np.asarray(group, dtype=bool)
    if h.all() or (~h).all():
        return None
    at = np.unique(t[e])
    alive = t[None, :] >= at[:, None]
    fail = (t[None, :] == at[:, None]) & e[None, :]
    n = alive.sum(axis=1).astype(float)
    n1 = alive[:, h].sum(axis=1)
    d = fail.sum(axis=1)
    d1 = fail[:, h].sum(axis=1)
    variance = np.divide(n1 * (n - n1) * d * (n - d), n ** 2 * (n - 1), out=np.zeros_like(n), where=n > 1)
    statistic = ((d1 - n1 * d / n).sum() ** 2 / variance.sum()) if variance.sum() else 0
    return float(chi2.sf(statistic, 1))


def censoring_curve(time, event):
    t, e = np.asarray(time), np.asarray(event, dtype=bool)
    unique = np.unique(t)
    at_risk = (t[None, :] >= unique[:, None]).sum(axis=1)
    same = t[None, :] == unique[:, None]
    observed = same[:, e].sum(axis=1)
    censoring = same[:, ~e].sum(axis=1)
    fractions = np.divide(censoring, at_risk - observed, out=np.zeros(len(unique)), where=at_risk > observed)
    return unique, np.cumprod(1 - fractions)


def ipcw_auc(censoring, time, event, risk, horizon):
    t, e, r = np.asarray(time), np.asarray(event, dtype=bool), np.asarray(risk)
    cases = (t <= horizon) & e
    controls = t > horizon
    at, probability = censoring
    idx = np.searchsorted(at, t[cases], side="right")
    weights = 1 / np.r_[1., probability][idx]
    delta = r[cases, None] - r[None, controls]
    wins = (delta > 1e-8).sum(axis=1) + .5 * (np.abs(delta) <= 1e-8).sum(axis=1)
    return float(np.average(wins / controls.sum(), weights=weights))


def km(time, event):
    t, e = np.asarray(time, dtype=float) / 365.25, np.asarray(event, dtype=bool)
    at = np.r_[0., np.unique(t)]
    alive = (t[None, :] >= at[:, None]).sum(axis=1)
    failures = ((t[None, :] == at[:, None]) & e[None, :]).sum(axis=1)
    return at, np.cumprod(1 - failures / alive)


def verify_archive():
    manifest = read(PRESERVATION)
    names = {item["path"] for item in manifest["files"]}
    actual = {str(path.relative_to(ROOT)) for path in ARCHIVE.rglob("*") if path.is_file()}
    assert len(names) == manifest["file_count"] == 2327 and names == actual
    for item in manifest["files"]:
        file = ROOT / item["path"]
        assert item["bytes"] == file.stat().st_size
        with file.open("rb") as stream:
            value = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(block)
        assert value.hexdigest() == item["sha256"], file
    return len(names)


def verify_seed(path, cohort, auc_check_count, curve_count):
    d = table(path / "patient_risk_scores.csv")
    assert d.index.equals(cohort.index) and d.index.is_unique
    for column in ("survival_times", "event"):
        np.testing.assert_array_equal(d[column], cohort[column])
    split = read(path / "patient_split.json")["sample_ids"]
    assert all(set(d.index[d.split.eq(key)]) == set(split[key]) for key in CUTS)
    assert read(path / "verification_results.json")["all_passed"]
    assert read(path / "saved_result_verification.json")["passed"]
    assert [s["stage"] for s in read(path / "stage_training_summary.json")] == ["sc", "bulk", "beta_z"]
    stats = read(path / "survival_metrics.json")
    train = d.loc[d.split.eq("train")]
    threshold = float(np.median(train.risk_score))
    assert threshold == stats["threshold_training_median"]
    censor = censoring_curve(train.survival_times, train.event)
    curves = pd.read_csv(path / "KM_curve_points.csv", float_precision="round_trip")
    test_metrics = {}
    for name in CUTS:
        predictions = d.loc[d.split.eq(name)]
        time, event, risk = (predictions[c].to_numpy() for c in ("survival_times", "event", "risk_score"))
        high = risk >= threshold
        measured = stats["results"][name]
        c, p = concordance(time, event, risk), logrank(time, event, high)
        assert (len(time), int(event.sum()), int(high.sum())) == (measured["n"], measured["events"], measured["high_n"])
        assert abs(c - measured["c_index"]) < 1e-12
        if p is None:
            assert measured["logrank_p_train_median_cut"] is None
        else:
            assert np.isclose(p, measured["logrank_p_train_median_cut"], atol=1e-12, rtol=1e-9), (path, name, p, measured["logrank_p_train_median_cut"])
        for value in measured["auc"]:
            if value["status"] == "ok":
                horizon = value["time_days"]
                auc = ipcw_auc(censor, time, event, risk, horizon)
                assert np.isclose(auc, value["auc"], atol=2e-10, rtol=1e-9), (path, name, horizon, auc, value["auc"])
                auc_check_count += 1
        for group, mask in (("Low risk", ~high), ("High risk", high)):
            if not mask.any():
                continue
            expected_times, expected_survival = km(time[mask], event[mask])
            row = curves.loc[curves["split"].eq(name) & curves["group"].eq(group)]
            np.testing.assert_allclose(row.years, expected_times, atol=2e-12, rtol=0)
            np.testing.assert_allclose(row.survival, expected_survival, atol=2e-12, rtol=0)
            curve_count += 1
        if name == "test":
            test_metrics = {"C_index": c, "logrank_p": p, "AUC": [a["auc"] for a in measured["auc"]]}
    return auc_check_count, curve_count, test_metrics


def verify_fixed(cohort):
    scores = table(FIXED / "patient_scores.csv")
    assert scores.index.equals(cohort.index)
    coefficients = pd.read_csv(FIXED / "state_fixed_coefficients.csv", index_col="state_id", float_precision="round_trip")
    with np.load(FIXED / "patient_risk_profiles.npz", allow_pickle=False) as profiles:
        assert profiles["patient_ids"].tolist() == cohort.index.tolist()
        np.testing.assert_array_equal(profiles["state_ids"], coefficients.index.to_numpy())
        expected = profiles["abundance"] * coefficients.fixed_beta.to_numpy()
        np.testing.assert_allclose(expected, profiles["contribution"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(expected.sum(axis=1), scores.fixed_beta_score, atol=1e-14, rtol=0)
    test = scores.loc[scores.split.eq("test")]
    groups = pd.read_json(FIXED / "patient_predictions.json", orient="table")
    assert groups.index.equals(cohort.index)
    test_groups = groups.loc[test.index, "document_subtype"]
    assert sorted(test_groups.value_counts().tolist()) == [5, 78]
    p = logrank(test.survival_times, test.event, test_groups.eq("S2"))
    c = concordance(test.survival_times, test.event, test.fixed_beta_score)
    saved = read(FIXED / "summary.json")
    assert abs(p - saved["subtype_test_logrank_p"]) < 1e-12
    assert abs(c - saved["test_C_index"]) < 1e-12
    return {"contribution_values_checked": expected.size, "test_patients": len(test), "test_C_index": c,
            "subtype_counts": test_groups.value_counts().to_dict(), "subtype_logrank_p": p}


def verify_random():
    import validate_research_models as controls

    scores = table(ARCHIVE / "seed_000/attempt_01/patient_risk_scores.csv")
    split = {label: np.flatnonzero(scores.split.eq(label)) for label in CUTS}
    cells = pd.read_json(HISTORY / "single_cell_state_labels.json", orient="table")
    frozen = read(HISTORY / "random_aggregation_control.json")
    with np.load(HISTORY / "seed_000_full_reference_inference.npz", allow_pickle=False) as data:
        assert scores.index.tolist() == data["patient_ids"].tolist()
        assert cells.index.tolist() == data["cell_ids"].tolist()
        w = data["weights"]
    with np.load(HISTORY / "patient_risk_profiles.npz", allow_pickle=False) as profile:
        state_ids = profile["state_ids"]
        actual = profile["abundance"]
    lineage = cells.lineage.to_numpy(dtype=str)
    labels = cells.state_id.to_numpy(dtype=str)
    assert np.allclose(w @ np.column_stack([labels == s for s in state_ids]), actual, atol=1e-12, rtol=0)
    rng = np.random.default_rng(421)
    time = scores.survival_times.to_numpy(dtype=float)
    event = scores.event.to_numpy(dtype=int)
    values = []
    for row in frozen["runs"]:
        shuffled = labels.copy()
        for lin in sorted(set(lineage)):
            ix = np.flatnonzero(lineage == lin)
            shuffled[ix] = rng.permutation(shuffled[ix])
        ab = w @ np.column_stack([shuffled == s for s in state_ids])
        _, pred, _ = controls.fit_cox(ab[:, :-1], time, event, split["train"], row["penalizer"])
        for cut in ("validation", "test"):
            ix = split[cut]
            c = concordance(time[ix], event[ix], pred[ix])
            assert abs(c - row[cut + "_C"]) < 1e-12, (row["repeat"], cut, c)
        values.append(c)
    assert abs(np.median(values) - frozen["random_test_C_median"]) < 1e-12
    assert len(values) == 30
    return {"n_common_test_patients":len(split["test"]), "matched_refits": len(values),
            "median_test_C": float(np.median(values)), "state_abundance_test_C": frozen["biological_state_test_C"],
            "n_shuffles_at_or_above_actual": sum(v >= frozen["biological_state_test_C"] for v in values)}


def main():
    hashes = verify_archive()
    print("Historical archive files verified:", hashes, flush=True)
    cohort = table(BASE / "patient_clinical.csv")
    assert len(cohort) == 423 and cohort.event.sum() == 219
    paths = read(ARCHIVE / "repetition_summary.json")["run_paths"]
    seeds = [x["seed"] for x in paths]
    assert sorted(seeds) == list(range(100))
    auc, curves, test_results = 0, 0, []
    for record in paths:
        auc, curves, stats = verify_seed(ARCHIVE / record["path"], cohort, auc, curves)
        test_results.append(stats)
    test_c = float(np.mean([s["C_index"] for s in test_results]))
    assert abs(test_c - 0.6297) < .00005
    print("Checked archived 100-run metrics:", auc, "AUCs;", curves, "KM curves", flush=True)
    fixed = verify_fixed(cohort)
    sys.path.insert(0, str(ROOT / ".analysis_deps"))
    random = verify_random()
    summary = {"archived_files_sha256_verified": hashes, "model_runs": len(paths), "patient_splits_checked": len(paths) * 3,
               "C_index_and_logrank_independently_recomputed": True, "AUC_estimates_recomputed": auc,
               "KM_curve_series_recomputed": curves, "old_test_C_index_mean": test_c,
               "old_test_logrank_p_below_0_05": sum(row["logrank_p"] is not None and row["logrank_p"] < .05 for row in test_results),
               "fixed_state_formula": fixed, "random_aggregation_refit": random,
               "scope": "Historical cohort only; independent saved-output arithmetic and matched refits. The 32 missing follow-up rows and MT QC are separate known preparation limitations."}
    out = HISTORY / "submission_reaudit_20261119.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
