"""Run proposal 7.3 on the predesignated seed 0 from the old cohort."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from anndata import AnnData, read_h5ad
import annotate_prepared_v2_states as states

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/exploratory_old_423_20261118'
RUN = ROOT / 'outputs/scsurv_paper_reproduction_20261115_100runs/seed_000/attempt_01'
MODEL = ROOT / 'outputs/data_preparation_paper_20261115/single_cell_model_counts.h5ad'
QUEUE = ROOT / 'outputs/reference_cell_qc_audit_20261112/review_queue.csv'


def save_embedding(run, reference_counts, embedding):
    assert json.loads((run / 'run_status.json').read_text())['phase'] == 'complete'
    reference = read_h5ad(reference_counts, backed='r')
    obs = reference.obs.copy()
    reference.file.close()
    obs['source_identity_review_flag'] = obs.index.isin(pd.read_csv(QUEUE).cell_id)
    split_info = json.loads((run / 'cell_split.json').read_text())
    latent = np.full((len(obs), 20), np.nan, dtype=np.float32)
    with np.load(run / 'split_inference.npz', allow_pickle=False) as saved:
        for split in ('train', 'validation', 'test'):
            cells = saved[f'{split}_cells']
            assert np.isnan(latent[cells]).all()
            assert obs.index[cells].tolist() == split_info['cell_ids'][split]
            latent[cells] = saved[f'{split}_latent_mean']
    assert np.isfinite(latent).all()
    AnnData(X=sparse.csr_matrix((len(obs), 0)), obs=obs, obsm={'zl':latent}).write_h5ad(embedding)


def main():
    OUT.mkdir(exist_ok=True)
    stage = OUT / 'cell_state_annotation'
    stage.mkdir(exist_ok=True)
    embedding = OUT / 'seed_000_saved_latent.h5ad'
    if embedding.exists() or (stage / 'run_protocol.json').exists():
        raise FileExistsError('Historical annotation already exists')
    save_embedding(RUN, MODEL, embedding)
    states.main(trained=embedding, out=stage,
                model_sources=[RUN/'scsurv.pt', RUN/'split_inference.npz', MODEL, QUEUE],
                scope='Exploratory analysis of predesignated seed 0, old 423-patient cohort with known follow-up omission')


if __name__ == '__main__':
    main()
