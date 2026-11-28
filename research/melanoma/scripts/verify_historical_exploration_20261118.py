"""Verify patient/state outputs, ID joins and preservation of the old experiments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/exploratory_old_423_20261118'
OLD = ROOT / 'outputs/scsurv_paper_reproduction_20261115_100runs'
PRESERVATION = ROOT / 'outputs/scsurv_paper_reproduction_20261118_corrected_100runs/old_run_preservation_manifest.json'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def preserved(record):
    path = ROOT / record['path']
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20), b''):
            digest.update(chunk)
    return path.stat().st_size == record['bytes'] and digest.hexdigest() == record['sha256']


def main():
    c = sc.read_h5ad(OUT / 'cell_state_annotation/cell_states_and_latent.h5ad')
    profiles = np.load(OUT / 'patient_risk_profiles.npz', allow_pickle=False)
    infer = np.load(OUT / 'seed_000_full_reference_inference.npz', allow_pickle=False)
    patient = pd.read_json(OUT / 'patient_predictions.json', orient='table')
    ids = profiles['patient_ids'].tolist()
    states = profiles['state_ids'].tolist()
    check = read(OUT/'all_100_risk_aggregation_summary.json')
    assert check['runs'] == 100 and check['verified_split_results'] == 300
    assert ids == infer['patient_ids'].tolist() == patient.index.tolist()
    assert c.obs_names.tolist() == infer['cell_ids'].tolist()
    # Compare by identifiers for every run and split before interpreting test-row agreement.
    for rec in read(OLD / 'repetition_summary.json')['run_paths']:
        d = OLD / rec['path']
        p = read(d/'patient_split.json')
        x = read(d/'cell_split.json')
        for split in ('train','validation','test'):
            assert [ids[i] for i in p['indices'][split]] == p['sample_ids'][split]
            assert c.obs_names[x['indices'][split]].tolist() == x['cell_ids'][split]
    h = profiles['contribution']
    a = profiles['abundance']
    independent = pd.DataFrame((infer['weights'] * infer['beta']).T).groupby(c.obs.within_state.to_numpy()).sum()
    assert np.allclose(h, independent.loc[states].to_numpy().T, atol=1e-12)
    assert np.allclose(h.sum(axis=1), infer['risk'], atol=1e-12)
    assert np.allclose(profiles['effective_beta'] * a, h, atol=1e-12)
    assert np.allclose(profiles['positive_share'].sum(axis=1), 1)
    assert len(read(OUT/'random_aggregation_control.json')['runs']) == 30
    assert len(read(OUT/'conditional_feature_model_cv.json')['folds']) == 15
    assert len(read(OUT/'state_abundance_PH_tests.json')['rows']) == len(states)
    assert len(patient)==423 and len(c)==7186
    inventory = read(PRESERVATION)['files']
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(preserved, inventory))
    c.obs['raw_cell_beta'] = infer['beta']
    codes = {s:f'S{i+1:02d}' for i,s in enumerate(states)}
    c.obs['state_plot_code'] = c.obs.within_state.map(codes).astype('category')
    state_beta = c.obs.groupby('within_state',observed=True).raw_cell_beta.agg(['size','mean','median','min','max'])
    state_beta['plot_code'] = [codes[s] for s in state_beta.index]
    state_beta.sort_values('mean',ascending=False).to_csv(OUT/'state_neural_coefficient_description.csv')
    fig, axes = plt.subplots(1,3,figsize=(18,5.4),layout='constrained')
    for ax,col,title in zip(axes, ['lineage','state_plot_code','raw_cell_beta'],
                            ['Original type', 'Leiden state codes', 'Original scSurv cell coefficient']):
        sc.pl.umap(c,color=col,ax=ax,show=False,frameon=False,
                   legend_loc='on data' if col=='state_plot_code' else 'right margin',
                   legend_fontsize=5 if col=='state_plot_code' else 7,title=title,
                   cmap='coolwarm' if col=='raw_cell_beta' else None)
    fig.suptitle('Old 423-patient cohort, seed 0 — exploratory')
    fig.savefig(OUT / 'fig/02_latent_type_state_coefficient.png', dpi=170)
    plt.close(fig)
    results = {'verified':True,'historical_files_unchanged':len(inventory),'patient_profiles_shape':[len(patient),len(states)],
               'risk_formula_recomputed_from_original_cell_weights':True,'saved_split_patient_and_cell_IDs_checked':300,
               'validation_artifacts_present':True,'new_scsurv_models_trained':0}
    (OUT / 'verification_results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results),flush=True)


if __name__ == '__main__':
    main()
