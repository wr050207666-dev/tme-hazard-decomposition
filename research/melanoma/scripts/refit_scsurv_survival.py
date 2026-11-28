"""Refit the original scSurv hazard decoder for patient CV and bootstrap.

Same decoder, Adam, learning rate, stochastic cell mini-batches and Efron Cox
objective. The frozen encoder posterior is cached; unused expression decoders
are not evaluated. This is conditional survival-head refitting, NOT complete
VAE/deconvolution retraining or independent external validation.
"""
from pathlib import Path
import sys
import json
import time
import hashlib
import argparse
from collections import deque
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold,train_test_split
from statsmodels.stats.multitest import multipletests
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scsurv.modules import scSurv
from evaluate_research_baseline import save_json,evaluate_prediction

OUT=ROOT / "outputs/document_pipeline_v1/survival_refit"
DOC=OUT.parent
UNSUP=ROOT / "outputs/SKCM/SKCM_scsurv_2nd_end.pt"
FINAL=ROOT / "outputs/SKCM/SKCM_scsurv.pt"


class EfronLoss:
    """Vectorized original Efron partial likelihood, including bootstrap ties."""
    def __init__(self,time_values,event_values):
        t=np.asarray(time_values);e=np.asarray(event_values,dtype=bool)
        self.event_ix=torch.tensor(np.where(e)[0],dtype=torch.long)
        if len(self.event_ix)==0:
            raise ValueError("No events in training sample")
        et=t[e]
        self.risk_mask=torch.tensor(t[None,:]>=et[:,None],dtype=torch.float32)
        self.tie_mask=torch.tensor((t[None,:]==et[:,None])&e[None,:],dtype=torch.float32)
        fractions=[];seen={}
        for v in et:
            rank=seen.get(float(v),0);seen[float(v)]=rank+1
            fractions.append(rank/int(((t==v)&e).sum()))
        self.fraction=torch.tensor(fractions,dtype=torch.float32)

    def __call__(self,eta):
        shift=eta.max();hazard=torch.exp(eta-shift)
        denom=self.risk_mask@hazard-self.fraction*(self.tie_mask@hazard)
        return -(eta[self.event_ix]-shift-torch.log(denom.clamp_min(1e-8))).sum()


def make_model(state,n_genes,n_batches,n_patients):
    model=scSurv(bulk_num=n_patients,spatial_num=0,batch_onehot_dim=n_batches,x_dim=n_genes,
        z_dim=20,h_dim=100,num_enc_z_layers=1,num_dec_z_layers=1,num_dec_p_layers=1,num_dec_b_layers=1)
    model.load_state_dict(state);model.hazard_beta_z_mode();return model


def load_frozen():
    torch.set_num_threads(4)
    state=torch.load(UNSUP,map_location="cpu",weights_only=True)
    final=torch.load(FINAL,map_location="cpu",weights_only=True)
    changed=[k for k in state if not torch.equal(state[k],final[k])]
    if any(not k.startswith("dec_beta_z.") for k in changed):
        raise ValueError("Features changed after unsupervised checkpoint; cannot reuse saved weights")
    a=sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad")
    original_patients=pd.read_json(DOC / "patient_predictions.json",orient="table")
    labels=pd.read_json(DOC / "single_cell_state_labels.json",orient="table")
    assert labels.index.equals(a.obs_names)
    weights=np.asarray(a.obsm["map2bulk"],dtype=np.float64)
    batches=a.obsm["batch_onehot"]
    model=make_model(state,a.n_vars,batches.shape[1],len(original_patients))
    signature=hashlib.sha256(UNSUP.read_bytes()).hexdigest()
    cache=OUT / "frozen_posterior.npz"
    if cache.exists():
        cached=np.load(cache,allow_pickle=False)
        if str(cached["checkpoint_sha256"])!=signature:
            raise ValueError("Posterior cache checkpoint mismatch")
        np.testing.assert_array_equal(cached["cell_ids"],a.obs_names.to_numpy(dtype=str))
        mu=torch.tensor(cached["mu"]);scale=torch.tensor(cached["scale"])
    else:
        means=[];scales=[]
        with torch.no_grad():
            for start in range(0,a.n_obs,500):
                xx=a.X[start:start+500]
                if hasattr(xx,"toarray"):
                    xx=xx.toarray()
                xb=torch.cat([torch.tensor(np.asarray(xx),dtype=torch.float32),torch.tensor(batches[start:start+500],dtype=torch.float32)],dim=1)
                _,q=model.enc_z(xb);means.append(q.loc);scales.append(q.scale)
        mu=torch.cat(means);scale=torch.cat(scales)
        np.savez_compressed(cache,mu=mu.numpy(),scale=scale.numpy(),cell_ids=a.obs_names.to_numpy(dtype=str),checkpoint_sha256=signature)
    posterior_error=float(np.max(np.abs(mu.numpy()-a.obsm["zl"])))
    if posterior_error>1e-5:
        raise ValueError(f"Saved latent mean mismatch {posterior_error}")
    perm=np.random.RandomState(42).permutation(a.n_obs);nv=int(a.n_obs*.1);nt=int(a.n_obs*.05)
    cell_train=torch.tensor(perm[nv+nt:]);cell_val=torch.tensor(perm[:nv])
    names=sorted(labels.state_id.unique());member=np.column_stack([(labels.state_id==n).to_numpy() for n in names]).astype(float)
    ctx={"state":state,"mu":mu,"scale":scale,"weights":weights,"patients":original_patients,"model_template":model,
        "time":original_patients.survival_times.to_numpy(dtype=float),"event":original_patients.vital_status.eq("Dead").to_numpy(dtype=int),
        "cell_train":cell_train,"cell_val":cell_val,"state_names":names,"membership":member,
        "n_genes":a.n_vars,"n_batches":batches.shape[1],"n_patients":len(original_patients)}
    save_json(OUT / "frozen_feature_checks.json",{"changed_keys_after_unsupervised_training":changed,
        "frozen_features_equal":True,"max_saved_posterior_mean_error":posterior_error,
        "unsupervised_checkpoint_sha256":signature,"saved_mean_weight_column_sum_error":float(np.max(np.abs(weights.sum(axis=0)-1))),
        "scope":"Reference expression/deconvolution uses all cohort expression; no survival outcomes used in frozen feature training"})
    return ctx


def beta_mc(model,ctx,seed,samples=100):
    generator=torch.Generator().manual_seed(seed)
    total=torch.zeros(len(ctx["mu"]),dtype=torch.float64)
    with torch.no_grad():
        for start in range(0,samples,10):
            count=min(10,samples-start)
            z=ctx["mu"][None,:,:]+ctx["scale"][None,:,:]*torch.randn((count,*ctx["mu"].shape),generator=generator)
            beta=model.dec_beta_z(z.reshape(-1,20)).reshape(count,-1)
            total+=beta.double().sum(axis=0)
    return (total/samples).numpy()


def fit_head(ctx,train_ix,val_ix,seed,max_epochs=10000,verbose=False,optimizer_type=torch.optim.Adam):
    torch.manual_seed(seed)
    model=make_model(ctx["state"],ctx["n_genes"],ctx["n_batches"],ctx["n_patients"])
    optimizer=optimizer_type(model.dec_beta_z.parameters(),lr=.0001)
    loss_function=EfronLoss(ctx["time"][train_ix],ctx["event"][train_ix])
    train_tensor=torch.tensor(train_ix,dtype=torch.long)
    history=deque(maxlen=10);best=float("inf");counter=0;best_state=None;best_epoch=-1
    start=time.perf_counter()
    for epoch in range(max_epochs):
        model.train();order=ctx["cell_train"][torch.randperm(len(ctx["cell_train"]))]
        for first in range(0,len(order)-499,500):
            ix=order[first:first+500]
            with torch.no_grad():
                z=ctx["mu"][ix]+ctx["scale"][ix]*torch.randn((len(ix),20))
                p=model.dec_z2p_bulk(z)
            beta=model.dec_beta_z(z).squeeze(-1)
            eta=p@beta
            loss=loss_function(eta[train_tensor])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Cox loss")
            optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            ix=ctx["cell_val"];z=ctx["mu"][ix]+ctx["scale"][ix]*torch.randn((len(ix),20))
            eta=(model.dec_z2p_bulk(z)@model.dec_beta_z(z).squeeze(-1)).numpy()
        c=float(concordance_index(ctx["time"][val_ix],-eta[val_ix],ctx["event"][val_ix]))
        history.append(-c);monitor=float(np.mean(history))
        if monitor<=best:
            best=monitor;counter=0;best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.dec_beta_z.state_dict().items()}
        else:
            counter+=1
        if verbose and epoch%20==0:
            print(f"  epoch {epoch} validation C={c:.4f}, elapsed={time.perf_counter()-start:.1f}s",flush=True)
        if counter>=10:
            break
    if best_state is None:
        raise RuntimeError("No valid checkpoint")
    model.dec_beta_z.load_state_dict(best_state)
    beta=beta_mc(model,ctx,seed+100000)
    risk=ctx["weights"].T@beta
    state_mean=(ctx["membership"].T@beta)/ctx["membership"].sum(axis=0)
    contrast=state_mean-beta.mean()
    return model,risk,contrast,{"epochs_run":epoch+1,"best_epoch":best_epoch,"reached_max_epochs":epoch+1==max_epochs,
        "seconds":time.perf_counter()-start,"monitor":"negative mean of last 10 stochastic validation C-indices; patience 10"}


def cross_validation(ctx,max_epochs):
    target=OUT / "scsurv_head_cross_validation.json"
    if target.exists():
        return
    splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=2026)
    folds=[];predictions=[]
    for fold,(fit_ix,test_ix) in enumerate(splitter.split(np.zeros(len(ctx["time"])),ctx["event"])):
        train_ix,val_ix=train_test_split(fit_ix,test_size=.2,stratify=ctx["event"][fit_ix],random_state=2026+fold)
        print(f"scSurv head CV fold {fold+1}/5",flush=True)
        model,risk,coeff,metadata=fit_head(ctx,train_ix,val_ix,seed=20260+fold,max_epochs=max_epochs,verbose=True)
        torch.save(model.dec_beta_z.state_dict(),OUT / f"fold_{fold+1}_head.pt")
        threshold=float(np.median(risk[train_ix]));metrics=evaluate_prediction(ctx["time"][train_ix],ctx["event"][train_ix],ctx["time"][test_ix],ctx["event"][test_ix],risk[test_ix],threshold)
        folds.append({"fold":fold+1,"train_ids":ctx["patients"].index[train_ix].tolist(),"validation_ids":ctx["patients"].index[val_ix].tolist(),
            "test_ids":ctx["patients"].index[test_ix].tolist(),"metrics":metrics,"training":metadata,"train_risk_median":threshold})
        for i in test_ix:
            predictions.append({"patient_id":ctx["patients"].index[i],"fold":fold+1,"time":float(ctx["time"][i]),"event":int(ctx["event"][i]),
                "risk_raw":float(risk[i]),"high_risk_train_cut":bool(risk[i]>=threshold),
                "risk_training_percentile":float((risk[train_ix]<=risk[i]).mean())})
        save_json(OUT / "progress.json",{"phase":"CV","completed":fold+1,"target":5})
        print(f"  fold complete C={metrics['c_index']:.4f}, epochs={metadata['epochs_run']}, seconds={metadata['seconds']:.1f}",flush=True)
    save_json(target,{"scope":"Original scSurv survival decoder retrained in each fold from unsupervised checkpoint; VAE and deconvolution fixed and transductive; not full-pipeline or external validation",
        "folds":folds,"mean_test_C":float(np.mean([f["metrics"]["c_index"] for f in folds])),
        "fold_test_C_SD":float(np.std([f["metrics"]["c_index"] for f in folds],ddof=1)),
        "pooled_raw_risk_warning":"Separate Cox fits have arbitrary offsets; do not pool raw fold risks as one calibrated score"})
    save_json(OUT / "out_of_fold_predictions.json",predictions)


def bootstrap_coefficients(ctx,repeats,max_epochs,optimizer_type=torch.optim.Adam):
    target=OUT / "coefficient_bootstrap_samples.npz"
    train=np.where(ctx["patients"].split=="train")[0];val=np.where(ctx["patients"].split=="validation")[0]
    if (OUT / "coefficient_point_refit.npz").exists():
        point=np.load(OUT / "coefficient_point_refit.npz",allow_pickle=False)
        theta=point["state_contrast"]
    else:
        print("Original-split coefficient point refit",flush=True)
        model,risk,theta,metadata=fit_head(ctx,train,val,seed=20261108,max_epochs=max_epochs,verbose=True,optimizer_type=optimizer_type)
        np.savez_compressed(OUT / "coefficient_point_refit.npz",state_contrast=theta,risk=risk,state_ids=np.array(ctx["state_names"]))
        save_json(OUT / "coefficient_point_fit.json",metadata)
        torch.save(model.dec_beta_z.state_dict(),OUT / "coefficient_point_head.pt")
    values=[];training=[]
    if target.exists():
        cached=np.load(target,allow_pickle=False);values=list(cached["samples"])
        training=json.loads((OUT / "bootstrap_training.json").read_text(encoding="utf-8"))
    rng=np.random.default_rng(20261108)
    draws=[rng.choice(train,size=len(train),replace=True) for _ in range(repeats)]
    for repeat in range(len(values),repeats):
        model,risk,contrast,metadata=fit_head(ctx,draws[repeat],val,seed=30000+repeat,max_epochs=max_epochs,optimizer_type=optimizer_type)
        values.append(contrast);training.append(metadata)
        np.savez_compressed(target,samples=np.asarray(values),state_ids=np.array(ctx["state_names"]))
        save_json(OUT / "bootstrap_training.json",training)
        save_json(OUT / "progress.json",{"phase":"coefficient_bootstrap","completed":repeat+1,"target":repeats})
        if repeat%10==0 or repeat==repeats-1:
            print(f"Coefficient bootstrap {repeat+1}/{repeats}, latest {metadata['epochs_run']} epochs / {metadata['seconds']:.1f}s",flush=True)
    values=np.asarray(values);se=values.std(axis=0,ddof=1);rows=[]
    for i,name in enumerate(ctx["state_names"]):
        p=float(2*norm.sf(abs(theta[i]/se[i]))) if se[i]>1e-12 else None
        rows.append({"state_id":name,"coefficient_contrast":float(theta[i]),"bootstrap_SE":float(se[i]),
            "Wald_lower95":float(theta[i]-1.96*se[i]),"Wald_upper95":float(theta[i]+1.96*se[i]),
            "percentile_lower95":float(np.quantile(values[:,i],.025)),"percentile_upper95":float(np.quantile(values[:,i],.975)),
            "bootstrap_bias":float(values[:,i].mean()-theta[i]),"p_Wald_bootstrap_SE":p})
    valid=[r for r in rows if r["p_Wald_bootstrap_SE"] is not None]
    for r,q in zip(valid,multipletests([r["p_Wald_bootstrap_SE"] for r in valid],method="fdr_bh")[1]):
        r["q_BH"]=float(q)
    save_json(OUT / "neural_state_coefficient_inference.json",{"bootstrap_repeats":repeats,
        "estimand":"Mean original neural cell coefficient in fixed state minus mean coefficient over all reference cells; explicit origin-invariant contrast",
        "point_estimator":"Same original hazard decoder refitted from unsupervised checkpoint on original training patients; separate from saved main analysis",
        "uncertainty":"Training-patient bootstrap with replacement; original validation set, VAE/deconvolution and state labels fixed; Cox head retrained for each draw",
        "p_method":"Approximate two-sided normal Wald test using bootstrap SE; not exact permutation p-values; BH across states",
        "intervals":"Wald intervals and percentile intervals both supplied; finite bootstrap precision and conditional nature must be reported",
        "rows":rows})


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--bootstrap",type=int,default=100);parser.add_argument("--max-epochs",type=int,default=10000);parser.add_argument("--cv-only",action="store_true");args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={"network":"Unmodified original scSurv hazard decoder from unsupervised checkpoint",
        "CV_folds":5,"CV_seed":2026,"bootstrap":args.bootstrap,"max_epochs":args.max_epochs,"learning_rate":.0001,
        "cell_batch":500,"cell_split_seed":42,"threads":4,"posterior_samples_inference":100,
        "scope":"Conditional survival-head CV and bootstrap, not full VAE/deconvolution retraining; main analysis untouched",
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),UNSUP,ROOT / "src/scsurv/modules.py"]}}
    protocol_path=OUT / "refit_protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8"))!=protocol:
        raise ValueError("Existing refit cache has a different protocol; use a new versioned output directory")
    save_json(protocol_path,protocol)
    ctx=load_frozen()
    cross_validation(ctx,args.max_epochs)
    if not args.cv_only:
        bootstrap_coefficients(ctx,args.bootstrap,args.max_epochs)
    save_json(OUT / "progress.json",{"phase":"complete","CV":True,"bootstrap":0 if args.cv_only else args.bootstrap})
    print("scSurv survival-head refits complete",flush=True)


if __name__=="__main__":
    main()
