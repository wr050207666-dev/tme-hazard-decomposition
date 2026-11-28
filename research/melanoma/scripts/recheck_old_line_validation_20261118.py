"""Recompute old-line labels and validation in a scratch directory."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '4'
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from anndata import read_h5ad
from lifelines.statistics import multivariate_logrank_test
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import torch

import explore_historical_423_20261118 as old
import validate_research_models as controls
import validate_document_results as validation
from evaluate_research_baseline import bootstrap_cindex, safe_cindex, save_json


def compare_json(actual, expected, location=''):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), location
        for key in expected:
            compare_json(actual[key], expected[key], f'{location}/{key}')
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), location
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_json(a, b, f'{location}/{i}')
    elif isinstance(expected, (float,int)) and not isinstance(expected, bool):
        assert np.isclose(actual, expected, rtol=1e-9, atol=1e-12), (location, actual, expected)
    else:
        assert actual == expected, (location, actual, expected)


def main():
    out, base = old.OUT, old.BASE
    records = old.read(old.EXPERIMENT/'repetition_summary.json')['run_paths']
    run = old.EXPERIMENT / next(r['path'] for r in records if r['seed'] == 0)
    original = pd.read_csv(run/'patient_risk_scores.csv', index_col='sample_id', float_precision='round_trip')
    cohort = pd.read_csv(base/'patient_clinical.csv', index_col='sample_id')
    patients = pd.read_json(out/'patient_predictions.json', orient='table')
    assert cohort.index.equals(original.index) and cohort.index.equals(patients.index)
    assert len(cohort) == 423
    for column in ['case_id','survival_times','event','vital_status','age_years','sex','stage_group']:
        np.testing.assert_array_equal(cohort[column], patients[column])
    for column in ['risk_score','split']:
        if column == 'risk_score':
            np.testing.assert_allclose(original[column], patients[column], rtol=0, atol=5.1e-11)
        else:
            np.testing.assert_array_equal(original[column], patients[column])
    cell_input = read_h5ad(base/'single_cell_model_counts.h5ad')
    annotated = read_h5ad(old.ANNOTATION/'cell_states_and_latent.h5ad')
    assert annotated.obs_names.equals(cell_input.obs_names)
    profile_data = np.load(out/'patient_risk_profiles.npz', allow_pickle=False)
    profiles = {k:profile_data[k] for k in ['state_ids','abundance','contribution']}
    inference = np.load(out/'seed_000_full_reference_inference.npz', allow_pickle=False)
    split_data = np.load(run/'split_inference.npz', allow_pickle=False)
    for split in old.SPLITS:
        np.testing.assert_array_equal(annotated.obsm['X_scsurv'][split_data[f'{split}_cells']], split_data[f'{split}_latent_mean'])
        np.testing.assert_array_equal(np.sort(split_data[f'{split}_patients']), np.flatnonzero(original.split==split))
    torch.set_num_threads(4)
    weights, beta = old.full_reference_weights(run, cell_input, patients)
    np.testing.assert_array_equal(weights, inference['weights'])
    np.testing.assert_array_equal(beta, inference['beta'])
    np.testing.assert_allclose(weights @ beta, patients.risk_full_reference, rtol=0, atol=5.1e-11)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    # The checkpoint computes softmax in float32 over 7,186 cells.
    max_weight_sum_error = float(np.max(np.abs(weights.sum(axis=1) - 1)))
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-5)
    # Restore unrounded inference values for metric and Cox recomputations.
    patients['risk_full_reference'] = inference['risk']
    train = patients.split.eq('train').to_numpy()
    h = profiles['contribution']
    x = h[:,h[train].std(axis=0)>1e-10]
    scaled = StandardScaler().fit(x[train]).transform(x)
    models = {k:KMeans(n_clusters=k, random_state=42, n_init=30).fit(scaled[train]) for k in range(2,6)}
    scores = {k:silhouette_score(scaled[train], m.labels_) for k,m in models.items()}
    k = max(scores, key=scores.get)
    labels = [f'S{i+1}' for i in models[k].predict(scaled)]
    summary = old.read(out/'patient_subtype_summary.json')
    assert k == summary['k'] and labels == patients.document_subtype.tolist()
    for split in old.SPLITS:
        rows = patients.loc[patients.split.eq(split)]
        found = multivariate_logrank_test(rows.survival_times, rows.document_subtype, rows.event).p_value
        np.testing.assert_allclose(found, summary[split]['logrank_p'], rtol=1e-10)
    test = patients.loc[patients.split.eq('test')]
    recorded = old.read(out/'risk_reference_comparison.json')
    np.testing.assert_allclose(safe_cindex(test.survival_times, test.event, test.risk_full_reference), recorded['full_reference_test_C'])
    np.testing.assert_allclose(safe_cindex(test.survival_times, test.event, original.loc[test.index,'risk_score']), recorded['official_split_test_C'])
    boot = bootstrap_cindex(test.survival_times.to_numpy(), test.event.to_numpy(), test.risk_full_reference.to_numpy())
    compare_json(boot, old.read(out/'frozen_full_reference_test_cindex_bootstrap.json'), 'bootstrap')
    audited = ['baseline_controls.json','random_aggregation_control.json','conditional_feature_model_cv.json',
               'clinical_adjustment_summary.json','clinical_cox_coefficients.json','clinical_ph_test.json','subtype_biological_tests.json']
    with TemporaryDirectory(prefix='old_line_validation_', dir=out) as folder:
        scratch = Path(folder)
        assert scratch.resolve().parent == out.resolve()
        (scratch/'fig').mkdir()
        for name in ('single_cell_state_labels.json','clinical_covariates.json'):
            shutil.copyfile(out/name, scratch/name)
        controls.OUT = validation.OUT = scratch
        controls.control_models(patients, profiles, reference_weights=weights.T,
                                reference_lineage=annotated.obs.lineage.to_numpy(dtype=str),
                                bulk_counts=base/'bulk_model_counts.h5ad')
        controls.clinical_adjustment(patients)
        validation.subtype_features(patients, profiles, patients[['pathology_tumor_cell_percent']],
                                    bulk_annotation=base/'bulk_annotation.h5ad',
                                    pathway_file=old.ANNOTATION/'heldout_pathway_panels.json')
        for name in audited:
            compare_json(old.read(scratch/name), old.read(out/name), name)
    save_json(out/'validation_recheck_20261118.json', {
        'old_423_cohort_endpoints_match':True,'saved_latent_matches_seed_0':True,
        'saved_checkpoint_reproduces_joint_weights_and_coefficients_exactly':True,
        'max_float32_weight_sum_error':max_weight_sum_error,
        'subtype_assignments_and_logrank_recomputed':True,'bootstrap_recomputed':True,
        'recomputed_validation_artifacts_match':audited,
        'model_training_performed':False,
        'cross_validation_scope':'Five-fold Cox on fixed features. Full scSurv refits were not performed.'
    })
    print('Old line validation recomputation passed.')


if __name__ == '__main__':
    main()
