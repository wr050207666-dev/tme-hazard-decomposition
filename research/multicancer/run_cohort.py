import argparse
import random
import traceback

from cohort_inputs import ROOT, PROJECTS, SOURCE, SCOPE, prepare, read_json, write_json
import numpy as np
import pandas as pd


def train(project, data_dir, output):
    import anndata as ad
    import torch
    from scsurv import workflow
    from scsurv.dataset import BulkDataManager

    meta=read_json(data_dir/'inputs.json')
    patients=read_json(data_dir/'patient_input.json')['patients']
    cells=pd.read_csv(data_dir/'reference_cells.csv',index_col='cell_id',dtype=str)
    patient_frame=pd.DataFrame(patients).set_index('patient')
    if meta['patient_order']!=patient_frame.index.tolist() or meta['cell_order']!=cells.index.tolist():
        raise ValueError('Counts and annotation row order differ.')
    bulk=np.load(data_dir/'bulk_counts.npy')
    reference=np.load(data_dir/'sc_counts.npy')
    if list(bulk.shape)!=meta['bulk_shape'] or list(reference.shape)!=meta['sc_shape']:
        raise ValueError('Saved matrix dimensions differ from their manifests.')
    bulk_adata=ad.AnnData(bulk,obs=patient_frame)
    sc_adata=ad.AnnData(reference,obs=cells)
    bulk_adata.var_names=meta['genes']
    sc_adata.var_names=meta['genes']

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    # Only the data loader transport changes on Windows; the sampler and batches stay the same.
    loader=torch.utils.data.DataLoader
    def local_loader(*args,**kwargs):
        if kwargs.get('num_workers')==8:
            kwargs.update(num_workers=0,pin_memory=False)
        return loader(*args,**kwargs)
    torch.utils.data.DataLoader=local_loader

    event=patient_frame['event'].to_numpy()
    split=BulkDataManager(torch.from_numpy(bulk),torch.from_numpy(patient_frame['survival_times'].to_numpy()),
                           torch.from_numpy(event))
    split.bulk_split(0,.2,.2,event)
    groups={group:getattr(split,group+'_idx').tolist() for group in ('train','validation','test')}
    if sorted(i for members in groups.values() for i in members)!=list(range(len(patients))):
        raise ValueError('Train, validation and test must partition the eligible patients exactly once.')
    manifest=[]
    for group,indices in groups.items():
        if not len(indices) or not event[indices].any():
            raise ValueError(f'{group} group needs at least one recorded event.')
        for i in indices:
            manifest.append(dict(split=group,matrix_row_zero_based=i,**patients[i]))
    pd.DataFrame(manifest).to_csv(output/'patient_splits.csv',index=False,encoding='utf-8-sig')
    del split
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    settings=dict(project=project,reference=SOURCE[project],source_limits=SCOPE.get(project),
                  sc_shape=meta['sc_shape'],bulk_shape=meta['bulk_shape'],
                  epoch_ceiling=10000,seed=0,
                  split_rule='Official BulkDataManager, 20% validation and 20% test within event groups (rounded down); remaining patients train.',
                  split_scope='Cox outcome sets. Author workflow fits expression deconvolution across bulk samples before outcome splitting.',
                  loader='Windows CPU loader uses the author sampler and batch sizes with zero worker processes.',
                  model_file=str(ROOT/'src'/'scsurv'/'workflow.py'),inputs=str(data_dir),
                  evaluation='Author concordance formula on the held-out bulk outcomes and held-out reference cells.')
    report=output/'result.json'
    write_json(report,dict(settings,status='training'))
    try:
        _,_,parameters,_,experiment=workflow.run_scSurv(
            sc_adata,bulk_adata,str(output/'scsurv_checkpoint.pt'),10000,'samples',bulk_seed=0)
        manager=experiment.bulk_data_manager
        if experiment.scsurv.mode!='beta_z':
            raise ValueError('Expected final Cox stage.')
        for group,expected in groups.items():
            if getattr(manager,group+'_idx').cpu().tolist()!=expected:
                raise ValueError(f'Model {group} patients differ from manifest.')
        scores={'train':-experiment.evaluate_train(),'validation':-experiment.evaluate(mode='val'),
                'test':-experiment.evaluate(mode='test')}
        if not all(np.isfinite(s) and 0<=s<=1 for s in scores.values()):
            raise ValueError(f'Invalid concordance values: {scores}')
        detail={group:dict(c_index=float(scores[group]),patients=len(ids),
                           events=int(event[ids].sum())) for group,ids in groups.items()}
        write_json(report,dict(settings,status='completed',official_parameters=parameters,groups=detail))
        print('TEST_C_INDEX',scores['test'],flush=True)
    except Exception as exc:
        write_json(report,dict(settings,status='failed',error=str(exc),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','train'))
    parser.add_argument('project',choices=PROJECTS)
    parser.add_argument('data_dir')
    parser.add_argument('--attempt-dir')
    args=parser.parse_args()
    from pathlib import Path
    data_dir=Path(args.data_dir).resolve()
    if args.action=='prepare':
        prepare(args.project,data_dir)
    else:
        train(args.project,data_dir,Path(args.attempt_dir).resolve())

