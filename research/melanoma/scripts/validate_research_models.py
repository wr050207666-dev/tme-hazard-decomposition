"""Conditional baseline controls, clinical adjustment, and pathway scoring.

All analyses are exploratory within TCGA-SKCM. Frozen representation CV does not
retrain scSurv and must not be presented as full-pipeline cross-validation.
"""
from pathlib import Path
import sys
import json
import warnings
import re
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import kruskal
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import adjusted_rand_score
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_research_baseline import save_json,safe_cindex,evaluate_prediction

OUT=ROOT / "outputs/research_v1"


def fit_cox(x,time,event,train,penalty):
    sd=x[train].std(axis=0)
    use=sd>1e-8
    if not use.any():
        raise ValueError("No variable features")
    scaler=StandardScaler().fit(x[train][:,use])
    z=scaler.transform(x[:,use])
    df=pd.DataFrame(z,columns=[f"x{i}" for i in range(z.shape[1])])
    df["time"]=time;df["event"]=event
    model=CoxPHFitter(penalizer=penalty).fit(df.iloc[train],duration_col="time",event_col="event")
    risk=model.predict_log_partial_hazard(df.drop(columns=["time","event"])).to_numpy()
    return model,risk,df


def select_cox(x,time,event,train,val):
    candidates=[]
    for penalty in [.01,.1,1.,10.]:
        try:
            model,risk,df=fit_cox(x,time,event,train,penalty)
            c=safe_cindex(time[val],event[val],risk[val])
            candidates.append((c,penalty,model,risk,df))
        except (ValueError,np.linalg.LinAlgError) as exc:
            warnings.warn(str(exc))
    if not candidates:
        raise RuntimeError("No Cox candidate converged")
    return max(candidates,key=lambda z:(z[0],z[1]))


def control_models(patients,profiles,*,reference_weights=None,reference_lineage=None,bulk_counts=None):
    time=patients.survival_times.to_numpy(dtype=float);event=patients.vital_status.eq("Dead").to_numpy(dtype=int)
    train=np.where(patients.split=="train")[0];val=np.where(patients.split=="validation")[0];test=np.where(patients.split=="test")[0]
    if reference_weights is None:
        a=sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad")
        reference_lineage=a.obs["cell.types"].astype(str).to_numpy()
        reference_weights=np.asarray(a.obsm["map2bulk"],dtype=np.float64)
    b=sc.read_h5ad(bulk_counts or ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad")
    if bulk_counts is not None:
        assert b.obs_names.equals(patients.index)
    b.uns.pop("log1p",None);sc.pp.normalize_total(b,target_sum=10000);sc.pp.log1p(b)
    x=b.X.toarray() if sparse.issparse(b.X) else np.asarray(b.X)
    x=np.asarray(x,dtype=np.float64)
    scaler=StandardScaler().fit(x[train]);xs=scaler.transform(x)
    pca=PCA(n_components=20,random_state=42).fit(xs[train]);pcs=pca.transform(xs)
    pca_candidates=[]
    for n_pc in [5,10,20]:
        c,p,model,risk,df=select_cox(pcs[:,:n_pc],time,event,train,val)
        pca_candidates.append((c,n_pc,p,model,risk,df))
    c,n_pc,p,model,risk,df=max(pca_candidates,key=lambda v:(v[0],-v[1]))
    selected={"bulk_PCA_Cox":(risk,{"n_pc":n_pc,"penalizer":p,"validation_C":c})}
    lineage=reference_lineage
    types=sorted(set(lineage))
    w=reference_weights
    coarse=w.T@np.column_stack([lineage==v for v in types])
    # Drop one reference column for compositional identifiability.
    c,p,model,risk,df=select_cox(coarse[:,:-1],time,event,train,val)
    selected["coarse_celltype_abundance_Cox"]=(risk,{"penalizer":p,"validation_C":c,"reference_type":types[-1]})
    abundance=profiles["abundance"]
    c,p,model,risk,df=select_cox(abundance[:,:-1],time,event,train,val)
    selected["biological_state_abundance_Cox"]=(risk,{"penalizer":p,"validation_C":c,"purpose":"Additional matched comparator for random state aggregation"})
    biological_state_test=safe_cindex(time[test],event[test],risk[test])
    predictions={"scSurv_original":patients.risk_full_reference.to_numpy()}
    predictions.update({k:v[0] for k,v in selected.items()})
    result={}
    for name,pred in predictions.items():
        threshold=float(np.median(pred[train]))
        result[name]={"parameters":selected[name][1] if name in selected else {"frozen_saved_model":True},
            "test":evaluate_prediction(time[train],event[train],time[test],event[test],pred[test],threshold),
            "validation_C":safe_cindex(time[val],event[val],pred[val])}
    # Random state labels within original lineage, preserving type and state sizes.
    labels=pd.read_json(OUT / "single_cell_state_labels.json",orient="table").state_id.to_numpy(dtype=str)
    assert len(labels)==len(lineage)
    state_ids=profiles["state_ids"].tolist()
    random_runs=[]
    rng=np.random.default_rng(421)
    for repeat in range(30):
        perm=labels.copy()
        for lin in types:
            ix=np.where(lineage==lin)[0];perm[ix]=rng.permutation(perm[ix])
        random_abundance=w.T@np.column_stack([perm==s for s in state_ids])
        c,p,_,pred,_=select_cox(random_abundance[:,:-1],time,event,train,val)
        random_runs.append({"repeat":repeat,"validation_C":c,"penalizer":p,"test_C":safe_cindex(time[test],event[test],pred[test])})
        if repeat%10==0:
            print("Random aggregation control",repeat,flush=True)
    null=np.array([r["test_C"] for r in random_runs])
    save_json(OUT / "random_aggregation_control.json",{"runs":random_runs,"biological_state_test_C":biological_state_test,
        "random_test_C_median":float(np.median(null)),"fraction_random_at_least_biological":float(np.mean(null>=biological_state_test)),
        "scope":"Exploratory comparison, not a calibrated permutation p-value; within-lineage label shuffle preserves state sizes; validation-tuned Cox for each shuffle",
        "why_not_sum_H":"Sum of contributions is invariant to a partition, so it cannot test quality of state definitions"})
    save_json(OUT / "baseline_controls.json",result)
    # Conditional feature-model CV: fit scaling/PCA and tune penalty in inner splits.
    cv=[]
    outer=StratifiedKFold(n_splits=5,shuffle=True,random_state=422)
    for name,features in [("bulk_PCA20",x),("coarse_abundance",coarse[:,:-1]),("state_abundance",abundance[:,:-1])]:
        for fold,(fit_ix,eval_ix) in enumerate(outer.split(features,event)):
            # Inner deterministic event-stratified split for penalty selection.
            from sklearn.model_selection import train_test_split
            inner,inner_val=train_test_split(fit_ix,test_size=.2,stratify=event[fit_ix],random_state=423)
            xx=features
            if name=="bulk_PCA20":
                scaler=StandardScaler().fit(features[inner]);xx=scaler.transform(features)
                pca=PCA(n_components=20,random_state=42).fit(xx[inner]);xx=pca.transform(xx)
            _,penalty,_,_,_=select_cox(xx,time,event,inner,inner_val)
            # Refit unsupervised transforms on all outer training patients only.
            if name=="bulk_PCA20":
                scaler=StandardScaler().fit(features[fit_ix]);xx=scaler.transform(features)
                pca=PCA(n_components=20,random_state=42).fit(xx[fit_ix]);xx=pca.transform(xx)
            _,pred,_=fit_cox(xx,time,event,fit_ix,penalty)
            cv.append({"model":name,"fold":fold,"n_test":len(eval_ix),"penalizer":penalty,
                       "c_index":safe_cindex(time[eval_ix],event[eval_ix],pred[eval_ix])})
    save_json(OUT / "conditional_feature_model_cv.json",{"folds":cv,
        "scope":"Five-fold nested penalty selection for feature Cox models; saved single-cell VAE/deconvolution/partitions frozen; NOT full scSurv CV. Historical test outcomes are used here, so this is an additional exploratory analysis, not a new confirmatory test."})
    fig,ax=plt.subplots(figsize=(10,4.5))
    names=list(result);ax.barh(names,[result[n]["test"]["c_index"] for n in names],color="#4c78a8")
    ax.axvline(.5,color="grey",ls="--");ax.set_xlim(0,1);ax.set_xlabel("Historical test C-index");ax.set_title("Exploratory controls on identical patients")
    fig.tight_layout();fig.savefig(OUT / "fig/06_baseline_controls.png",dpi=150);plt.close(fig)
    print("Controls:",json.dumps(result,ensure_ascii=True),flush=True)


def clinical_adjustment(patients):
    source=pd.DataFrame(json.loads((OUT / "clinical_covariates.json").read_text(encoding="utf-8"))).set_index("sample_id")
    source=source.reindex(patients.index)
    df=pd.DataFrame(index=patients.index)
    df["time"]=patients.survival_times;df["event"]=patients.vital_status.eq("Dead").astype(int)
    df["risk"]=patients.risk_full_reference
    df["age_per10years"]=source.age_years/10
    df["male"]=source.sex_source.str.lower().map({"male":1.,"female":0.})
    df["stage"]=source.stage_group.where(source.stage_group.isin(("0", "I", "II", "III", "IV")))
    complete=df.dropna().copy()
    eligible=complete.index[patients.loc[complete.index,"split"]=="train"]
    ref_sd=float(complete.loc[eligible,"risk"].std())
    complete["risk_per_train_SD"]=(complete.risk-float(complete.loc[eligible,"risk"].mean()))/ref_sd
    complete=complete.drop(columns="risk")
    complete["stage"]=pd.Categorical(complete["stage"],categories=["I","II","III","IV","0"])
    complete=pd.get_dummies(complete,columns=["stage"],drop_first=True,dtype=float)
    fitted=complete.loc[eligible]
    variable=[c for c in fitted.columns if c in ["time","event"] or fitted[c].std()>1e-8]
    fitted=fitted[variable]
    model=CoxPHFitter().fit(fitted,duration_col="time",event_col="event")
    table=model.summary.reset_index().replace([np.inf,-np.inf],np.nan)
    table.to_json(OUT / "clinical_cox_coefficients.json",orient="table",indent=2)
    ph=proportional_hazard_test(model,fitted,time_transform="rank")
    ph.summary.to_json(OUT / "clinical_ph_test.json",orient="table",indent=2)
    forest=model.summary
    fig,ax=plt.subplots(figsize=(8,4.5))
    y=np.arange(len(forest));hr=forest["exp(coef)"]
    ax.errorbar(hr,y,xerr=[hr-forest["exp(coef) lower 95%"],forest["exp(coef) upper 95%"]-hr],fmt="o",capsize=3)
    ax.set_yticks(y,forest.index);ax.axvline(1,color="grey",ls="--");ax.set_xscale("log");ax.set_xlabel("Adjusted hazard ratio (95% CI)");ax.set_title(f"Training complete-case clinical Cox (n={len(fitted)})")
    fig.tight_layout();fig.savefig(OUT / "fig/07_clinical_adjustment.png",dpi=150);plt.close(fig)
    test_ids=complete.index[patients.loc[complete.index,"split"]=="test"]
    pred=model.predict_log_partial_hazard(complete.loc[test_ids,variable]).to_numpy()
    clinical_columns=[c for c in variable if c!="risk_per_train_SD"]
    clinical_only=CoxPHFitter().fit(fitted[clinical_columns],duration_col="time",event_col="event")
    clinical_pred=clinical_only.predict_log_partial_hazard(complete.loc[test_ids,clinical_columns]).to_numpy()
    test_time=complete.loc[test_ids,"time"].to_numpy();test_event=complete.loc[test_ids,"event"].to_numpy()
    save_json(OUT / "clinical_adjustment_summary.json",{"complete_cases_all":len(complete),"training_fit_n":len(fitted),"training_events":int(fitted.event.sum()),
        "test_complete_cases":len(test_ids),"test_adjusted_model_C":safe_cindex(complete.loc[test_ids,"time"].to_numpy(),complete.loc[test_ids,"event"].to_numpy(),pred),
        "test_clinical_only_C_same_patients":safe_cindex(test_time,test_event,clinical_pred),
        "test_scSurv_only_C_same_patients":safe_cindex(test_time,test_event,patients.loc[test_ids,"risk_full_reference"].to_numpy()),
        "inference_limitation":"Risk was trained using these training outcomes: training coefficient p-values do not establish independent out-of-sample prognostic value",
        "risk_SD_reference":ref_sd,"fit_scope":"Training only, complete cases, unpenalized Cox; stage categorical with stage I reference; no imputation",
        "missing_n":len(df)-len(complete),"PH_note":"Per-covariate rank-time Schoenfeld tests; exploratory multiplicity; failure requires interpretation, not automatic replacement"})


def pathway_validation(patients):
    source=ROOT / "data/research_sources/hallmark_2020.gmt.part"
    if not source.exists():
        save_json(OUT / "pathway_status.json",{"status":"not_run","reason":"Hallmark source unavailable"})
        return
    sets={}
    for line in source.read_text(encoding="utf-8").splitlines():
        fields=line.strip().split("\t")
        if len(fields)>5:
            sets[fields[0]]=sorted({g.split(",")[0] for g in fields[2:] if g})
    if len(sets)<40:
        raise ValueError("Incomplete Hallmark gene-set source")
    dest=source.with_suffix("")
    dest.write_text(source.read_text(encoding="utf-8"),encoding="utf-8")
    target=OUT / "bulk_log1p_fullgenes.h5ad"
    if target.exists():
        b=sc.read_h5ad(target)
    else:
        rows=[];gene_order=None
        print("Preparing full-gene bulk expression for descriptive pathway scores",flush=True)
        for sample in patients.index:
            f=ROOT / "data/TCGA-SKCM/star_counts" / f"{sample}.tsv"
            d=pd.read_csv(f,sep="\t",comment="#",usecols=["gene_id","gene_name","unstranded"])
            d=d[~d.gene_id.str.startswith("N_")]
            s=d.groupby("gene_name",sort=False).unstranded.sum()
            if gene_order is None:
                gene_order=s.index.astype(str)
            rows.append(s.reindex(gene_order,fill_value=0).to_numpy(dtype=np.float32))
        from anndata import AnnData
        b=AnnData(sparse.csr_matrix(np.vstack(rows)),obs=pd.DataFrame(index=patients.index),var=pd.DataFrame(index=gene_order))
        sc.pp.normalize_total(b,target_sum=10000);sc.pp.log1p(b)
        b.write_h5ad(target,compression="gzip")
    canonical=lambda s:re.sub(r"[^A-Z0-9]","",s.upper())
    wanted={"E2FTARGETS","G2MCHECKPOINT","TGFBETASIGNALING","EPITHELIALMESENCHYMALTRANSITION","ANGIOGENESIS","INTERFERONGAMMARESPONSE"}
    chosen=[s for s in sets if canonical(s) in wanted]
    if len(chosen)!=6:
        raise ValueError(f"Required pathway names not resolved: {chosen}")
    scores=pd.DataFrame(index=patients.index);coverage={}
    for name in chosen:
        available=[g for g in sets[name] if g in b.var_names]
        coverage[name]={"available":len(available),"total":len(sets[name])}
        sc.tl.score_genes(b,available,score_name=name,random_state=42,use_raw=False)
        scores[name]=b.obs[name]
    scores["subtype"]=patients.exploratory_subtype
    scores.to_json(OUT / "patient_pathway_scores.json",orient="table",indent=2)
    # Discovery cohort only for pathway exploration; all cohort means are descriptive.
    tr=(patients.split=="train").to_numpy()
    tests=[]
    for name in chosen:
        vals=[scores.loc[tr & (scores.subtype==lab),name].to_numpy() for lab in sorted(scores.subtype.unique())]
        vals=[v for v in vals if len(v)>0]
        stat,p=kruskal(*vals)
        tests.append({"pathway":name,"training_kruskal_statistic":float(stat),"p":float(p)})
    for row,q in zip(tests,multipletests([x["p"] for x in tests],method="fdr_bh")[1]):
        row["fdr_bh"]=float(q)
    save_json(OUT / "pathway_validation.json",{"source":"Enrichr MSigDB_Hallmark_2020; retrieved GMT preserved locally",
        "coverage":coverage,"training_tests":tests,
        "scope":"Observed full-gene bulk log-expression scores; exploratory biological coherence, not causality or independent external validation",
        "ECM_note":"EMT Hallmark is an indirect stromal/ECM-related program, not an ECM organization-specific set; Reactome ECM analysis still needed"})
    means=scores.groupby("subtype")[chosen].mean();z=(means-means.mean())/means.std().replace(0,1)
    fig,ax=plt.subplots(figsize=(10,4.5));im=ax.imshow(z,aspect="auto",cmap="RdBu_r",vmin=-2,vmax=2)
    ax.set_yticks(range(len(z)),z.index);ax.set_xticks(range(len(chosen)),chosen,rotation=35,ha="right",fontsize=8)
    ax.set_title("Descriptive subtype pathway scores (z-score by pathway)");fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(OUT / "fig/08_subtype_pathways.png",dpi=150);plt.close(fig)


def main():
    patients=pd.read_json(OUT / "patient_subtypes.json",orient="table")
    if "--pathways-only" in sys.argv:
        pathway_validation(patients)
        return
    if "--clinical-only" in sys.argv:
        clinical_adjustment(patients)
        return
    profiles=np.load(OUT / "patient_state_profiles.npz",allow_pickle=False)
    assert np.array_equal(profiles["patient_ids"],patients.index.to_numpy(dtype=str))
    control_models(patients,profiles)
    clinical_adjustment(patients)
    pathway_validation(patients)
    print("Exploratory validations complete",flush=True)


if __name__=="__main__":
    main()
