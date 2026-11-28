"""Fresh three-stage scSurv run on frozen preparation v2 (no old weights).

Original workflow/model/loss/early stopping retained. Runtime-only DataLoader
worker change (8 -> 0) avoids Windows process copies; instrumentation adds logs.
"""
from pathlib import Path
import os
import sys
import json
import time
import random
import hashlib
import traceback
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import torch
import scanpy as sc
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/data_preparation_v2/bulk_common'
OUT=ROOT/'outputs/scsurv_reproduction_20261112_v2'
START=time.perf_counter()
STAGES=[]
TRACE=[]


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def save(name,obj):
    p=OUT/name
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(p)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def progress(phase,**kw):
    save('run_status.json',{'updated_Asia_Shanghai':stamp(),'phase':phase,
        'elapsed_seconds':time.perf_counter()-START,'completed_stages':STAGES,**kw})


def configure_runtime():
    import scsurv.dataset as dataset
    import scsurv.exp as experiment
    import scsurv.workflow as workflow
    OriginalManager=dataset.ScDataManager
    OriginalExperiment=experiment.scSurvExperiment

    class SingleProcessManager(OriginalManager):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.initialize_loader(kw.get('batch_size',args[1] if len(args)>1 else 1000))

        def initialize_loader(self,batch_size):
            self.train_loader=torch.utils.data.DataLoader(self.train_eds,
                batch_size=batch_size,shuffle=True,num_workers=0,drop_last=True,pin_memory=False)

    class RecordedExperiment(OriginalExperiment):
        def train_total(self,epoch_num,patience):
            self.logged_epoch=0
            self.stage_start=time.perf_counter()
            self.latest_log=0.
            progress('training',stage=self.scsurv.mode,epoch=0)
            result=super().train_total(epoch_num,patience)
            rows=[r for r in TRACE if r['stage']==self.scsurv.mode]
            STAGES.append({'stage':self.scsurv.mode,'epochs_run':result+1,
                'elapsed_seconds':time.perf_counter()-self.stage_start,
                'hit_max_epochs':result+1==epoch_num,
                'all_losses_finite':bool(all(np.isfinite(r['train_loss']) and np.isfinite(r['validation_metric']) for r in rows))})
            save('stage_training_summary.json',STAGES)
            pd.DataFrame(TRACE).to_csv(OUT/'training_history.csv',index=False)
            progress('stage_completed',stage=self.scsurv.mode)
            return result

        def train_epoch(self):
            value=super().train_epoch()
            if not np.isfinite(value): raise FloatingPointError('Nonfinite training loss')
            self.last_training_loss=float(value)
            return value

        def evaluate(self,mode='test'):
            value=super().evaluate(mode)
            if not np.isfinite(value): raise FloatingPointError('Nonfinite evaluation metric')
            if mode=='validation':
                row={'stage':self.scsurv.mode,'epoch':self.logged_epoch,
                     'train_loss':self.last_training_loss,'validation_metric':float(value),
                     'elapsed_seconds':time.perf_counter()-START}
                TRACE.append(row)
                with (OUT/'training_history.jsonl').open('a',encoding='utf8') as f:
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                if time.perf_counter()-self.latest_log>=20 or self.logged_epoch==0:
                    print('PROGRESS '+json.dumps(row),flush=True)
                    self.latest_log=time.perf_counter()
                progress('training',stage=self.scsurv.mode,epoch=self.logged_epoch,
                         train_loss=self.last_training_loss,validation_metric=float(value))
                self.logged_epoch+=1
            return value

    experiment.ScDataManager=SingleProcessManager
    workflow.scSurvExperiment=RecordedExperiment
    return workflow


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'run_protocol.json').exists():
        raise RuntimeError('Run directory already has a protocol; refuse to overwrite an existing run.')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261112)
    np.random.seed(20261112)
    random.seed(20261112)
    paths=[BASE/'single_cell_model_counts.h5ad',BASE/'bulk_model_counts.h5ad']
    sca=sc.read_h5ad(paths[0]);bulk=sc.read_h5ad(paths[1])
    assert sca.shape==(7186,5000) and bulk.shape==(423,5000)
    assert sca.var_names.equals(bulk.var_names)
    for obj in [sca,bulk]:
        vals=obj.X.data if sparse.issparse(obj.X) else obj.X
        assert np.isfinite(vals).all() and (vals>=0).all() and (vals==np.floor(vals)).all()
        assert (np.asarray(obj.X.sum(axis=1)).ravel()>0).all()
    assert bulk.obs.time_days.gt(0).all() and bulk.obs.event.isin([0,1]).all()
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    queue=pd.read_csv(ROOT/'outputs/reference_cell_qc_audit_20261112/review_queue.csv')
    sca.obs['source_identity_review_flag']=sca.obs_names.isin(queue.cell_id)
    assert int(sca.obs.source_identity_review_flag.sum())==59
    code_files=[ROOT/'src/scsurv'/f for f in ['workflow.py','dataset.py','exp.py','modules.py','utils.py']]
    protocol={'started_Asia_Shanghai':stamp(),'input_version':'data_preparation_v2/bulk_common',
        'fresh_initialization':True,'old_checkpoint_loaded':False,
        'input_sha256':hashes,'code_sha256':{str(p.relative_to(ROOT)):digest(p) for p in code_files},
        'run_script_sha256':digest(Path(__file__)),
        'sc_cells':7186,'patients':423,'genes':5000,'source_samples':32,
        'cell_labels_used_for_training':False,'identity_review_cells_retained':59,
        'torch_seed':20261112,'bulk_split_seed':0,'single_cell_split_seed':42,
        'max_epochs_per_stage':10000,'patience':10,'CPU_threads':4,'DataLoader_workers':0,
        'runtime_note':'Worker 8->0 and pin_memory=False for CPU Windows; original workflow/model/loss/early stopping unchanged.',
        'torch_version':torch.__version__,'cuda_available':torch.cuda.is_available(),
        'all_data_preparation_requirements_fulfilled':False,
        'reproduction_permitted_with_documented_limits':True,
        'limits':['MT QC unavailable; original housekeeping not independently recomputed.',
            'Original cell labels retained; 59 cells flagged for review, no malignancy inference.',
            'Gene selection frozen to A; no claim optimal.',
            'All patient expression participates in unsupervised deconvolution; survival split is transductive.',
            'Tissue collection timing versus diagnosis-origin OS unresolved.',
            'Deconvolution composition accuracy not independently validated.']}
    save('run_protocol.json',protocol)
    progress('inputs_checked')
    workflow=configure_runtime()
    print('Fresh three-stage training; CPU 4 threads; no old checkpoint.',flush=True)
    sca,bulk,params,_,exp=workflow.run_scSurv(sca,bulk,
        param_save_path=str(OUT/'scsurv.pt'),epoch=10000,batch_key='samples',
        bulk_seed=0,survival_time_label='time_days')
    save('model_params.json',{k:(v.item() if isinstance(v,np.generic) else v) for k,v in params.items()})
    splits={name:getattr(exp.bulk_data_manager,attr).cpu().numpy().tolist()
            for name,attr in [('train','train_idx'),('validation','validation_idx'),('test','test_idx')]}
    save('patient_split.json',{'indices':splits,'sample_ids':{k:bulk.obs_names[v].tolist() for k,v in splits.items()}})
    save('cell_split.json',{name:getattr(exp.x_data_manager,attr).cpu().numpy().tolist()
         for name,attr in [('train','train_idx'),('validation','validation_idx'),('test','test_idx')]})
    progress('postprocessing')
    sca,bulk,_=workflow.post_process(exp,sca,bulk,save_memory=False)
    weights=np.asarray(sca.obsm['map2bulk'],dtype=np.float64)
    beta=sca.obs.raw_beta_z.to_numpy(dtype=float)
    risk=weights.T@beta
    assert weights.shape==(7186,423) and np.isfinite(weights).all() and (weights>=0).all()
    assert np.max(np.abs(weights.sum(axis=0)-1))<1e-5 and np.isfinite(risk).all()
    bulk.obs['risk_score']=risk
    bulk.obs['survival_times']=bulk.obs.time_days
    sca.write_h5ad(OUT/'single_cell_after_scsurv.h5ad',compression='gzip')
    bulk.write_h5ad(OUT/'bulk_after_scsurv.h5ad',compression='gzip')
    progress('evaluating')
    # Reuse the existing explicit AUC and training-threshold evaluation protocol.
    sys.path.insert(0,str(ROOT/'.analysis_deps'))
    from evaluate_research_baseline import evaluate_prediction
    time_days=bulk.obs.time_days.to_numpy(float)
    event=bulk.obs.event.to_numpy(int)
    train=np.array(splits['train'],dtype=int)
    threshold=float(np.median(risk[train]))
    metrics={k:evaluate_prediction(time_days[train],event[train],time_days[v],event[v],risk[v],threshold)
             for k,v in splits.items()}
    save('survival_metrics.json',{'risk_definition':'full-reference sum of deconvolution weight times mean cell beta',
         'threshold_training_median':threshold,'results':metrics,'limits':protocol['limits']})
    scores=bulk.obs.copy()
    scores['split']=''
    for k,v in splits.items(): scores.iloc[v,scores.columns.get_loc('split')]=k
    scores['high_risk_train_median']=risk>=threshold
    scores.to_csv(OUT/'patient_risk_scores.csv',index_label='sample_id',encoding='utf-8-sig')
    after={str(p.relative_to(ROOT)):digest(p) for p in paths}
    assert after==hashes
    save('verification_results.json',{'passed':True,'inputs_unchanged':True,
        'fresh_three_stage_training':True,'stage_count':len(STAGES),
        'all_stages_early_stopped':all(not v['hit_max_epochs'] for v in STAGES),
        'all_training_metrics_finite':all(v['all_losses_finite'] for v in STAGES),
        'weights_sum_error':float(np.max(np.abs(weights.sum(axis=0)-1))),
        'patients_with_risk':len(risk),'identity_review_cells_retained':59,
        'patient_split_sizes':{k:len(v) for k,v in splits.items()}})
    progress('complete',metrics=metrics)
    print('COMPLETE '+json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if OUT.exists():
            progress('failed',error=repr(exc),traceback=traceback.format_exc())
        raise
