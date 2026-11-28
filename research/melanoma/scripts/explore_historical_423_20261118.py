"""Continue proposal 7.4–8 on the old, erroneous cohort, using frozen weights."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '4'
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / '.analysis_deps')]

import numpy as np
import pandas as pd
from anndata import read_h5ad
import torch
from scipy.stats import spearmanr
from scsurv.modules import scSurv
import assemble_document_results as assembly
import validate_document_results as validation
import validate_research_models as controls
from evaluate_research_baseline import bootstrap_cindex, safe_cindex, save_json

OUT = ROOT / 'outputs/exploratory_old_423_20261118'
ANNOTATION = OUT / 'cell_state_annotation'
EXPERIMENT = ROOT / 'outputs/scsurv_paper_reproduction_20261115_100runs'
BASE = ROOT / 'outputs/data_preparation_paper_20261115'
SPLITS = ('train', 'validation', 'test')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def progress(phase):
    save_json(OUT / 'downstream_status.json', {'phase':phase, 'old_cohort':423, 'new_model_training':False})
    print(phase, flush=True)


def full_reference_weights(run, model_input, patients):
    """One joint draw for weights and coefficients over the same cell reference."""
    params = read(run / 'model_params.json')
    assert params['n_obs_bulk'] == len(patients)
    architecture = {k:params[k] for k in ['x_dim','z_dim','h_dim','num_enc_z_layers',
                                        'num_dec_z_layers','num_dec_p_layers','num_dec_b_layers']}
    model = scSurv(bulk_num=len(patients), spatial_num=0,
                   batch_onehot_dim=model_input.obsm['batch_onehot'].shape[1], **architecture).cpu()
    model.load_state_dict(torch.load(run / 'scsurv.pt', weights_only=True, map_location='cpu'))
    model.eval()
    torch.manual_seed(42)
    batch = torch.as_tensor(model_input.obsm['batch_onehot'], dtype=torch.float32)
    counts = torch.as_tensor(model_input.X.toarray(), dtype=torch.float32)
    with torch.inference_mode():
        z, _ = model.enc_z(torch.cat([counts, batch], dim=1))
        weights = model.dec_z2p_bulk(z).numpy().astype(np.float64)
        beta = model.dec_beta_z(z).squeeze().numpy().astype(np.float64)
    assert weights.shape == (len(patients), model_input.n_obs) and beta.shape == (model_input.n_obs,)
    return weights, beta


def compare_existing_runs(labels, names, run_paths, patient_ids):
    """Hold cell classes fixed and aggregate weights saved with each test score."""
    indicator = np.column_stack([labels == name for name in names]).astype(float)
    contributions = []
    run_checks = []
    all_seeds = set()
    for record in run_paths:
        seed = record['seed']
        run = EXPERIMENT / record['path']
        assert read(run / 'run_status.json')['phase'] == 'complete'
        assert seed not in all_seeds
        all_seeds.add(seed)
        with np.load(run / 'split_inference.npz', allow_pickle=False) as f:
            for split in SPLITS:
                ix = f[f'{split}_patients']
                cell_mask = indicator[f[f'{split}_cells']]
                weights = f[f'{split}_weights'].astype(float)
                coef = f[f'{split}_beta'].astype(float)
                state_h = (weights * coef) @ cell_mask
                error = float(np.max(np.abs(state_h.sum(axis=1) - f[f'{split}_risk'])))
                assert error < 1e-5, (seed, split, error)
                run_checks.append({'seed':seed,'split':split,'n_patients':len(ix),'max_risk_sum_error':error})
                if split == 'test':
                    table = pd.DataFrame(state_h, columns=names)
                    table.insert(0, 'sample_id', patient_ids[ix])
                    table.insert(0, 'seed', seed)
                    contributions.append(table)
    assert all_seeds == set(range(100))
    pd.DataFrame(run_checks).to_csv(OUT / 'all_100_saved_risk_additivity.csv', index=False)
    long = pd.concat(contributions, ignore_index=True)
    long.to_csv(OUT / 'all_100_test_state_contributions.csv.gz', index=False, compression='gzip')
    # Explicitly describe the strongest signed contribution by absolute size, with frozen labels.
    # The coefficient offset can vary across models, so this is a description, not an identifiable biological ranking.
    strongest = long[names].abs().idxmax(axis=1)
    votes = long.assign(largest_absolute_contributor=strongest).groupby('sample_id').largest_absolute_contributor
    stability = pd.DataFrame({'test_appearances':votes.size(), 'most_frequent_state':votes.agg(lambda s:s.value_counts().index[0]),
                              'modal_fraction':votes.agg(lambda s:s.value_counts(normalize=True).max())})
    stability.to_csv(OUT / 'all_100_test_top_contributor_agreement.csv')
    result = {'runs':len(all_seeds),'verified_split_results':len(run_checks),'test_patient_run_rows':len(long),
              'test_unique_patients':len(stability),'max_saved_risk_sum_error':max(x['max_risk_sum_error'] for x in run_checks),
              'test_top_absolute_contributor_modal_fraction_median':float(stability.modal_fraction.median()),
              'scope':'Fixed seed-0 cell groups, each saved run’s test-reference cells. Across-run coefficient origin, patient split and training can vary.'}
    save_json(OUT / 'all_100_risk_aggregation_summary.json', result)
    return result


def main():
    assert read(ANNOTATION / 'verification_results.json')['all_consistency_checks_passed']
    (OUT / 'fig').mkdir(exist_ok=True)
    assembly.OUT = OUT
    validation.OUT = OUT
    controls.OUT = OUT
    torch.set_num_threads(4)
    run_paths = read(EXPERIMENT / 'repetition_summary.json')['run_paths']
    run = EXPERIMENT / next(x['path'] for x in run_paths if x['seed']==0)
    data = read_h5ad(BASE / 'single_cell_model_counts.h5ad')
    cell_states = read_h5ad(ANNOTATION / 'cell_states_and_latent.h5ad')
    patients = pd.read_csv(run / 'patient_risk_scores.csv', index_col='sample_id', float_precision='round_trip')
    assert patients.index.tolist() == pd.read_csv(BASE/'patient_clinical.csv', index_col=0).index.tolist()
    assert cell_states.obs_names.equals(data.obs_names)
    labels = cell_states.obs.within_state.to_numpy(dtype=str)
    lineages = cell_states.obs.lineage.to_numpy(dtype=str)
    names = sorted(set(labels))
    codes = {name:f'S{i+1:02}' for i,name in enumerate(names)}
    cell_states.obs.assign(state_id=labels).to_json(OUT / 'single_cell_state_labels.json', orient='table')
    progress('risk_aggregation')
    aggregate = compare_existing_runs(labels, names, run_paths, patients.index.to_numpy())

    weights, beta = full_reference_weights(run, data, patients)
    mask = np.column_stack([labels==name for name in names]).astype(float)
    contributions = (weights*beta) @ mask
    abundance = weights @ mask
    risk = weights @ beta
    assert np.allclose(abundance.sum(axis=1), 1, atol=1e-6)
    assert np.max(np.abs(contributions.sum(axis=1)-risk)) < 1e-8
    patients['risk_full_reference'] = risk
    np.savez_compressed(OUT / 'seed_000_full_reference_inference.npz', patient_ids=patients.index.to_numpy(dtype=str),
                        cell_ids=data.obs_names.to_numpy(dtype=str), weights=weights, beta=beta, risk=risk)
    save_json(OUT / 'analysis_protocol.json', {
        'scope':'Exploratory extension of old 423-patient outputs with omitted clinical follow-up records',
        'seed':0, 'seed_choice':'Baseline example designated before results', 'full_reference_inference_torch_seed':42,
        'state_representation':'Saved posterior means from the original seed-0 split outputs',
        'full_reference_patient_profiles':'All 7186 reference cells. Fixed seed-0 weights, one joint latent draw.',
        'official_reproduction_risk':'Original per-split reference used in the 100-run report. Preserved separately.',
        'comparison':'Use the same full-reference scores and weights for the exploratory controls and patient subtypes.',
        'aggregation':'Sum cell weights times coefficients within each state. Effective beta is the patient-specific weighted mean.',
        'old_models_retrained':False,'corrected_models_available':False,'MT_QC_completed':False
    })
    profiles = {'patient_ids':patients.index.to_numpy(dtype=str), 'state_ids':np.array(names),
                'abundance':abundance,'contribution_raw':contributions}
    progress('patient_risk_profiles_and_subtypes')
    patients = assembly.patient_profiles(patients, profiles, names, codes)
    assembly.state_cox_associations(patients, profiles, names, codes)
    save_json(OUT/'risk_reference_comparison.json',{
        'official_split_test_C':safe_cindex(patients.loc[patients.split=='test','survival_times'],
                                           patients.loc[patients.split=='test','event'],
                                           patients.loc[patients.split=='test','risk_score']),
        'full_reference_test_C':safe_cindex(patients.loc[patients.split=='test','survival_times'],
                                            patients.loc[patients.split=='test','event'],
                                            patients.loc[patients.split=='test','risk_full_reference']),
        'test_risk_rank_spearman':float(spearmanr(patients.loc[patients.split=='test','risk_score'],
                                                patients.loc[patients.split=='test','risk_full_reference']).statistic),
        'meaning':'Same old model/seed/test patients with different reference cells and latent draw; not the effect of the missing 32 patients.'
    })
    progress('controls_and_clinical_validation')
    clinical = patients[['age_years','sex','stage_group']].rename(columns={'sex':'sex_source'})
    clinical['stage_group'] = clinical.stage_group.replace('unknown',np.nan)
    clinical.reset_index().to_json(OUT / 'clinical_covariates.json', orient='records', indent=2)
    controls.clinical_adjustment(patients)
    test = patients.loc[patients.split=='test']
    save_json(OUT / 'frozen_full_reference_test_cindex_bootstrap.json',
              bootstrap_cindex(test.survival_times.to_numpy(), test.event.to_numpy(), test.risk_full_reference.to_numpy()))
    validation.subtype_features(patients, profiles, patients[['pathology_tumor_cell_percent']],
                                bulk_annotation=BASE/'bulk_annotation.h5ad',
                                pathway_file=ANNOTATION/'heldout_pathway_panels.json')
    controls.control_models(patients, profiles, reference_weights=weights.T, reference_lineage=lineages,
                            bulk_counts=BASE/'bulk_model_counts.h5ad')
    save_json(OUT/'exploratory_summary.json',{'patients':len(patients),'cells':len(labels),'states':len(names),
              'saved_runs_aggregation':aggregate,'subtypes':read(OUT/'patient_subtype_summary.json'),
              'old_followup_selection_error':True,'MT_QC_completed':False,
              'cross_validation_scope':'Feature Cox models, frozen scSurv. Landmark clinical and state-abundance PH tests saved.'})
    progress('complete')


if __name__ == '__main__':
    main()
