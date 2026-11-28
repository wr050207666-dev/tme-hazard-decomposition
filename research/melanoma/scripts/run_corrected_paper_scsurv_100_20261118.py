"""100 independent original scSurv runs, using the user's 2024 preprint.

Core model, loss, splits and training are imported unchanged. CPU Windows
DataLoader workers are the sole runtime override. Each seed has a separate
process and checkpoints. No reuse of an earlier seed's unsupervised stages.
"""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='4'
import argparse,ast,hashlib,json,random,subprocess,sys,time,traceback
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/data_preparation_paper_20261118_corrected'
OUT=ROOT/'outputs/scsurv_paper_reproduction_20261118_corrected_100runs'
PAPER=ROOT/'data/research_sources/scsurv_method_review_20261115/user_original_2024_preprint.pdf'
UP=ROOT/'src/scsurv/data/3254c-scSurv-a9fcaef/src/scsurv'
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'.analysis_deps'))

def stamp():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,value):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
class NoDocs(ast.NodeTransformer):
    def generic_visit(self,node):
        node=super().generic_visit(node)
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body=node.body[1:]
        return node

def initialize():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'experiment_protocol.json').exists():return verify_contract()
    assert sha(PAPER)=='d1d922161c9b9b812ec7f7c08398b20743b4e8d5e2f699ce37d7ad2839d0246e', PAPER
    prep=read(BASE/'preparation_manifest.json')
    assert prep['computable_model_inputs_prepared'] and not prep['training_started']
    assert read(BASE/'saved_data_verification.json')['all_saved_data_checks_passed']
    raw_verification=read(BASE/'independent_raw_source_verification.json')
    assert raw_verification['passed']
    assert raw_verification['raw_STAR_files_independently_read']==473
    assert raw_verification['selected_reason_counts']['retained']==455
    assert raw_verification['raw_GEO_selected_values_exact']
    assert raw_verification['raw_STAR_selected_values_exact_all_455']
    assert raw_verification['patient_order_time_and_events_match_saved_model']
    comparisons={};code_hashes={}
    for name in ['workflow.py','modules.py','exp.py','dataset.py','utils.py']:
        local=ROOT/'src/scsurv'/name;original=UP/name
        same=ast.dump(NoDocs().visit(ast.parse(local.read_text(encoding='utf8'))))==ast.dump(NoDocs().visit(ast.parse(original.read_text(encoding='utf8'))))
        assert same,name
        comparisons[name]={'AST_equal_without_docstrings':same,'upstream_sha256':sha(original)}
        code_hashes[str(local.relative_to(ROOT))]=sha(local)
    for name in ['report_corrected_paper_scsurv_100_20261118.py','evaluate_research_baseline.py']:
        p=ROOT/'scripts'/name;code_hashes[str(p.relative_to(ROOT))]=sha(p)
    inputs={str((BASE/name).relative_to(ROOT)):sha(BASE/name) for name in ['single_cell_model_counts.h5ad','bulk_model_counts.h5ad','patient_clinical.csv','model_gene_order.csv']}
    for relative,digest in inputs.items():
        assert prep['output_sha256'][Path(relative).name]==digest,relative
    for name in ['preparation_manifest.json','saved_data_verification.json','independent_raw_source_verification.json']:
        path=BASE/name
        inputs[str(path.relative_to(ROOT))]=sha(path)
    from importlib.metadata import version
    versions={package:version(package) for package in ['torch','scanpy','anndata','numpy','pandas','lifelines','scikit-survival']}
    versions['python']=sys.version.split()[0]
    protocol={'created_Asia_Shanghai':stamp(),'target_repetitions':100,'bulk_split_seeds':list(range(100)),
        'torch_seed_rule':'2026111500 + bulk_split_seed','cell_split_seed':42,
        'seed_origin':'Same local patient and initialization seeds as the archived 423-patient run; original paper seeds unavailable.',
        'cohort':{'cells':7186,'bulk_patients':455,'events':219,'censored':236,'genes':5000,'recovered_follow_ups':32,'excluded_zero_day_endpoints':5},
        'dependency_versions':versions,
        'cell_seed_note':'Author ScDataManager hard-codes 42. Repeated patient splits vary bulk_seed; no invented per-run cell split modification.',
        'primary_paper_path':str(PAPER),'primary_paper_sha256':sha(PAPER),
        'primary_paper_doi':'10.1101/2024.12.10.627659','primary_paper_version':'v1, posted December 15 2024',
        'primary_method_pages':[8,9,10],'primary_comparison_figure':'Figure 2C, not the later publication Figure 1C',
        'paper_vs_publication':'Core preprocessing, training ratios, learning rates and 100 repeats agree. IBS appears in later publication, not required by this supplied preprint/task.',
        'implementation':'saved author upstream a9fcaef; 2024 exact code snapshot not established',
        'core_code_comparison':comparisons,'code_sha256':code_hashes,'input_sha256':inputs,
        'run_script_sha256':sha(Path(__file__)),
        'fresh_initialization_every_repetition':True,'reuse_unsupervised_stages_between_seeds':False,
        'model':{'latent_dim':20,'hidden_dim':100,'hidden_layers_per_network':1,'activation':'GELU','normalization':'LayerNorm as author code','dropout':0},
        'optimization':{'optimizer':'AdamW','lr_vae':.01,'lr_deconvolution':.01,'lr_cox':.0001,'weight_decay':.01,'betas':[.9,.999],
            'cell_batch_size_vae':1000,'cell_batch_size_deconvolution':1000,'cell_batch_size_cox':500,'max_epochs_each_stage':10000,
            'early_stopping':'10-epoch moving average, 10 consecutive non-improvements','patience':10,'ties':'efron'},
        'evaluation':{'primary_risk':'One joint stochastic forward per split, using that split cells and patients, exactly as upstream evaluate routines. Saved risk reconstructs printed C-index.',
            'patient_split':'event-stratified ~60/20/20','cell_split':'~85/10/5, same cells across three stages',
            'AUC':'Additional requested cumulative/dynamic IPCW AUC at 365.25/1095.75/1826.25 days. Training censoring distribution only; horizon-specific administrative truncation outside horizon.',
            'KM_logrank':'Additional requested evaluation, threshold is training-risk median within each run. No test-outcome threshold selection.',
            'repetition_summary':'All 100 seeds, no selecting best seed. Mean, SD, t-based 95% CI for mean and empirical 2.5/97.5% split range reported separately; paper does not specify exact CI construction.'},
        'runtime':{'device':'CPU','threads':4,'workers':0,'pin_memory':False,'concurrent_training_processes':1,
            'reason':'Windows CPU runtime adaptation only; model/loss/splits/early stopping unchanged'},
        'limits':prep['remaining_limits']+['No independent true cell-composition measurement; expression reconstruction is not composition validation.',
            'Unsupervised deconvolution sees expression of all patients, as author code; outcome supervision is restricted to training patients.',
            'Author exact historical patient/gene list and 2024 code commit unavailable; not bitwise reproduction.',
            'AUC and KM rules are project additions, not claimed to be specified by original paper.']}
    save(OUT/'experiment_protocol.json',protocol)
    save(OUT/'batch_status.json',{'updated_Asia_Shanghai':stamp(),'phase':'prepared','target':100,'completed':0,'training_started':False})
    return protocol

def verify_contract():
    p=read(OUT/'experiment_protocol.json')
    for rel,h in {**p['input_sha256'],**p['code_sha256']}.items():assert sha(ROOT/rel)==h,rel
    assert sha(PAPER)==p['primary_paper_sha256']
    from importlib.metadata import version
    for package,pinned in p['dependency_versions'].items():
        actual=sys.version.split()[0] if package=='python' else version(package)
        assert actual==pinned,(package,actual,pinned)
    assert sha(Path(__file__))==p['run_script_sha256'],'Runner changed after protocol freeze'
    return p

def run_seed(seed,run_dir):
    import numpy as np
    import pandas as pd
    import torch
    import scanpy as sc
    from lifelines.utils import concordance_index
    import scsurv.dataset as dataset
    import scsurv.exp as experiment
    import scsurv.workflow as workflow
    from evaluate_research_baseline import evaluate_prediction
    protocol=verify_contract();assert seed in protocol['bulk_split_seeds']
    run_dir.mkdir(parents=True,exist_ok=True)
    if (run_dir/'run_protocol.json').exists():raise RuntimeError('Refuse to overwrite a run attempt')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    random.seed(2026111500+seed);np.random.seed(2026111500+seed);torch.manual_seed(2026111500+seed)
    started=time.perf_counter();trace=[];stages=[];predictions={};npz={};test_reads=[]
    def progress(phase,**kw):
        save(run_dir/'run_status.json',{'updated_Asia_Shanghai':stamp(),'phase':phase,'seed':seed,
            'elapsed_seconds':time.perf_counter()-started,'completed_stages':stages,**kw})
    def snapshot(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    class CPUManager(dataset.ScDataManager):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.initialize_loader(kwargs.get('batch_size',args[1] if len(args)>1 else 1000))
        def initialize_loader(self,batch_size):
            self.train_loader=torch.utils.data.DataLoader(self.train_eds,batch_size=batch_size,shuffle=True,num_workers=0,drop_last=True,pin_memory=False)
    class Recorded(experiment.scSurvExperiment):
        def train_total(self,epoch_num,patience):
            mode=self.scsurv.mode;self.logging_epoch=True;self.logged_epoch=0;self.last_print=0.;stage_start=time.perf_counter()
            before=snapshot(self.scsurv)
            result=super().train_total(epoch_num,patience)
            self.logging_epoch=False
            allowed={'sc':['enc_z.','dec_z2x.','logtheta_x'],'bulk':['dec_z2p_bulk.','log_bulk_'],'beta_z':['dec_beta_z.']}[mode]
            changed=[k for k,v in self.scsurv.state_dict().items() if not torch.equal(v.cpu(),before[k])]
            assert changed and all(any(k.startswith(prefix) for prefix in allowed) for k in changed),(mode,changed)
            stage={'stage':mode,'epochs_run':result+1,'seconds':time.perf_counter()-stage_start,'hit_epoch_limit':result+1==epoch_num,
                'changed_parameter_keys':changed,'frozen_parameters_unchanged':True}
            stages.append(stage);save(run_dir/'stage_training_summary.json',stages)
            pd.DataFrame(trace).to_csv(run_dir/'training_history.csv',index=False)
            progress('stage_completed',stage=mode);return result
        def train_epoch(self):
            value=super().train_epoch();assert np.isfinite(value);self.last_train_loss=float(value);return value
        def capture_call(self,label,fn):
            capture={}
            def hook(module,inputs,output):
                z,qz,xhat,pbulk,pspatial,bhat,shat,tx,tb,ts,beta=output
                eta=torch.sum(beta*pbulk,dim=1)
                cells=getattr(self.x_data_manager,{'train':'train_idx','validation':'validation_idx','test':'test_idx'}[label]).cpu().numpy()
                patients=getattr(self.bulk_data_manager,{'train':'train_idx','validation':'validation_idx','test':'test_idx'}[label]).cpu().numpy()
                capture.update({'cells':cells,'patients':patients,'risk':eta.detach().cpu().numpy()[patients].copy(),
                    'weights':pbulk[patients].detach().cpu().numpy().copy(),'beta':beta.detach().cpu().numpy().copy(),
                    'latent_mean':qz.loc.detach().cpu().numpy().copy()})
            h=self.scsurv.register_forward_hook(hook)
            try:value=fn()
            finally:h.remove()
            ix=capture['patients'];risk=capture['risk'];t=self.survival_time.cpu().numpy()[ix];e=self.cutting_off_0_1.cpu().numpy()[ix]
            c=float(concordance_index(t,-risk,e));assert np.isclose(-value,c,atol=1e-10)
            w=capture['weights'];beta=capture['beta']
            assert np.isfinite(w).all() and np.isfinite(beta).all() and (w>=0).all()
            assert np.allclose(w.sum(axis=1),1,rtol=1e-5)
            assert np.allclose(w.astype(float)@beta.astype(float),risk,atol=1e-5,rtol=1e-5)
            for k,v in capture.items():npz[label+'_'+k]=v
            predictions[label]={'indices':ix,'risk':risk,'c_index':c}
            return value
        def evaluate(self,mode='test'):
            label='test' if mode=='test' else 'validation'
            if self.scsurv.mode=='beta_z' and not getattr(self,'logging_epoch',False):
                return self.capture_call(label,lambda:super(Recorded,self).evaluate(mode))
            value=super().evaluate(mode);assert np.isfinite(value)
            if mode=='test' and getattr(self,'logging_epoch',False):test_reads.append({'stage':self.scsurv.mode,'epoch':self.logged_epoch})
            if mode=='validation' and getattr(self,'logging_epoch',False):
                row={'stage':self.scsurv.mode,'epoch':self.logged_epoch,'train_loss':self.last_train_loss,'validation_metric':float(value),'elapsed_seconds':time.perf_counter()-started}
                trace.append(row)
                with (run_dir/'training_history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                progress('training',stage=self.scsurv.mode,epoch=self.logged_epoch,train_loss=self.last_train_loss,validation_metric=float(value))
                if time.perf_counter()-self.last_print>=30:
                    print('PROGRESS',json.dumps(row),flush=True);self.last_print=time.perf_counter()
                self.logged_epoch+=1
            return value
        def evaluate_train(self):
            if self.scsurv.mode=='beta_z' and not getattr(self,'logging_epoch',False):
                return self.capture_call('train',lambda:super(Recorded,self).evaluate_train())
            return super().evaluate_train()
    experiment.ScDataManager=CPUManager;workflow.scSurvExperiment=Recorded
    x=sc.read_h5ad(BASE/'single_cell_model_counts.h5ad');b=sc.read_h5ad(BASE/'bulk_model_counts.h5ad')
    assert x.var_names.equals(b.var_names) and x.shape==(7186,5000) and b.shape==(455,5000) and int(b.obs.event.sum())==219
    save(run_dir/'run_protocol.json',{'started_Asia_Shanghai':stamp(),'bulk_seed':seed,'torch_seed':2026111500+seed,'cell_seed':42,
        'input_sha256':protocol['input_sha256'],'fresh_initialization':True,'old_checkpoint_loaded':False,'parent_protocol_sha256':sha(OUT/'experiment_protocol.json')})
    progress('inputs_checked');print('START seed',seed,stamp(),flush=True)
    x,b,params,_,exp=workflow.run_scSurv(x,b,str(run_dir/'scsurv.pt'),epoch=10000,batch_key='samples',bulk_seed=seed,survival_time_label='survival_times',method='efron')
    assert len(stages)==3 and not test_reads
    # The final upstream optimize_scSurv calls are captured, not recomputed with different cells/latent draws.
    assert set(predictions)=={'train','validation','test'}
    split={k:v['indices'].tolist() for k,v in predictions.items()}
    cell_split={k:getattr(exp.x_data_manager,attr).cpu().numpy().tolist() for k,attr in [('train','train_idx'),('validation','validation_idx'),('test','test_idx')]}
    assert len(set(sum(split.values(),[])))==sum(map(len,split.values()))==b.n_obs
    assert len(set(sum(cell_split.values(),[])))==sum(map(len,cell_split.values()))==x.n_obs
    save(run_dir/'patient_split.json',{'indices':split,'sample_ids':{k:b.obs_names[v].tolist() for k,v in split.items()}})
    save(run_dir/'cell_split.json',{'indices':cell_split,'cell_ids':{k:x.obs_names[v].tolist() for k,v in cell_split.items()}})
    save(run_dir/'model_params.json',params)
    np.savez_compressed(run_dir/'split_inference.npz',**npz)
    risk=np.zeros(b.n_obs);membership=np.full(b.n_obs,'',dtype=object)
    for label,v in predictions.items():risk[v['indices']]=v['risk'];membership[v['indices']]=label
    threshold=float(np.median(predictions['train']['risk']));t=b.obs.survival_times.to_numpy(float);e=b.obs.event.to_numpy(int);train=split['train']
    metrics={k:evaluate_prediction(t[train],e[train],t[v],e[v],risk[v],threshold) for k,v in split.items()}
    for k in metrics:assert np.isclose(metrics[k]['c_index'],predictions[k]['c_index'],atol=1e-10)
    scores=b.obs.copy();scores['risk_score']=risk;scores['split']=membership;scores['high_risk_train_median']=risk>=threshold
    scores.to_csv(run_dir/'patient_risk_scores.csv',index_label='sample_id',encoding='utf-8-sig')
    save(run_dir/'survival_metrics.json',{'seed':seed,'risk_definition':protocol['evaluation']['primary_risk'],'threshold_training_median':threshold,'results':metrics})
    verify_contract()
    checks={'three_stages_from_fresh_model':len(stages)==3,'frozen_parameters_unchanged':all(s['frozen_parameters_unchanged'] for s in stages),
        'all_metrics_finite':bool(all(np.isfinite(r['train_loss']) and np.isfinite(r['validation_metric']) for r in trace)),
        'no_test_reads_during_training':not test_reads,'disjoint_exhaustive_patients':True,'disjoint_exhaustive_cells':True,
        'saved_risks_match_upstream_Cindex':True,'same_split_cells_for_all_stages':True,'inputs_and_core_code_unchanged':True}
    save(run_dir/'verification_results.json',{'checks':checks,'all_passed':all(checks.values()),'reached_epoch_limit':any(s['hit_epoch_limit'] for s in stages)})
    # Figures and independent saved-prediction checks are produced before a run counts as complete.
    from report_corrected_paper_scsurv_100_20261118 import report_seed
    report_seed(run_dir)
    progress('complete',test_c_index=metrics['test']['c_index']);print('COMPLETE seed',seed,json.dumps(metrics),flush=True)

def batch():
    protocol=initialize();start=time.perf_counter()
    # Exclusive ownership prevents a second coordinator from duplicating the same seed.
    import msvcrt
    lock=(OUT/'coordinator.lock').open('a+b');lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('Another coordinator owns this experiment')
    for seed in protocol['bulk_split_seeds']:
        parent=OUT/f'seed_{seed:03d}';parent.mkdir(exist_ok=True)
        completed=[p for p in sorted(parent.glob('attempt_*')) if (p/'run_status.json').exists() and read(p/'run_status.json')['phase']=='complete']
        if completed:
            assert len(completed)==1
            continue
        attempts=sorted(parent.glob('attempt_*'))
        # One deterministic retry is allowed after an actual failure, never to improve metrics.
        if len(attempts)>=2:raise RuntimeError(f'Seed {seed} failed twice; inspect logs rather than exclude seed')
        run_dir=parent/f'attempt_{len(attempts)+1:02d}'
        save(OUT/'batch_status.json',{'updated_Asia_Shanghai':stamp(),'phase':'running','target':100,'completed':seed,'current_seed':seed,'current_attempt':run_dir.name,'coordinator_pid':os.getpid(),'training_started':True})
        run_dir.mkdir()
        with (run_dir/'stdout.log').open('w',encoding='utf8') as stdout,(run_dir/'stderr.log').open('w',encoding='utf8') as stderr:
            result=subprocess.run([sys.executable,'-X','utf8','-u',str(Path(__file__)),'--seed',str(seed),'--run-dir',str(run_dir)],cwd=ROOT,stdout=stdout,stderr=stderr)
        if result.returncode!=0:
            save(OUT/'batch_status.json',{'updated_Asia_Shanghai':stamp(),'phase':'failed','target':100,'completed':seed,'failed_seed':seed,'attempt':run_dir.name,'exit_code':result.returncode,'stderr':str(run_dir/'stderr.log')})
            raise RuntimeError(f'Seed {seed} failed, exit {result.returncode}; inspect stderr before resuming')
        from report_corrected_paper_scsurv_100_20261118 import summarize
        summarize(OUT,final=False)
    from report_corrected_paper_scsurv_100_20261118 import summarize
    summarize(OUT,final=True)
    save(OUT/'batch_status.json',{'updated_Asia_Shanghai':stamp(),'phase':'complete','target':100,'completed':100,'coordinator_seconds':time.perf_counter()-start,'training_started':True})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--init',action='store_true');parser.add_argument('--seed',type=int);parser.add_argument('--run-dir',type=Path);args=parser.parse_args()
    try:
        if args.init:initialize();print('Protocol frozen; verified input and upstream code.')
        elif args.seed is not None:run_seed(args.seed,args.run_dir)
        else:batch()
    except Exception as exc:
        if args.run_dir:
            save(args.run_dir/'run_status.json',{'updated_Asia_Shanghai':stamp(),'phase':'failed','seed':args.seed,'error':repr(exc),'traceback':traceback.format_exc()})
        raise
