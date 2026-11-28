"""Unify proposal-required annotation, exact risk profiles and patient subtypes.

Scope: proposal sections 7.3--7.5 and figures in section 9. Original model is
frozen. Biological categories are not selected using survival outcomes. Earlier
test outcomes were inspected, so all same-cohort follow-up is exploratory.
"""
from pathlib import Path
import sys
import json
import hashlib
import shutil
import textwrap
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from lifelines import KaplanMeierFitter,CoxPHFitter
from lifelines.statistics import multivariate_logrank_test,proportional_hazard_test
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_research_baseline import save_json,bootstrap_cindex

V1=ROOT / "outputs/research_v1"
V2=ROOT / "outputs/research_v2_state_review"
OUT=ROOT / "outputs/document_pipeline_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_inputs():
    OUT.mkdir(parents=True,exist_ok=True);(OUT / "fig").mkdir(exist_ok=True)
    obs=pd.read_json(V2 / "reviewed_cell_labels.json",orient="table")
    profiles=np.load(V2 / "patient_reviewed_state_profiles.npz",allow_pickle=False)
    patients=pd.read_json(V1 / "patient_predictions.json",orient="table")
    assert np.array_equal(profiles["patient_ids"],patients.index.to_numpy(dtype=str))
    assert len(obs)==7186 and obs.index.is_unique
    names=profiles["state_ids"].tolist()
    codes={n:f"D{i+1:02}" for i,n in enumerate(names)}
    a=sc.read_h5ad(V1 / "single_cell_states.h5ad")
    assert a.obs_names.equals(obs.index)
    a.obs=obs
    a.obs["state_id"]=a.obs.reviewed_state.astype(str)
    obs["state_id"]=obs.reviewed_state.astype(str)
    obs.to_json(OUT / "single_cell_state_labels.json",orient="table",indent=2)
    for f in ["clinical_covariates.json","clinical_manifest.json","baseline_metrics.json"]:
        shutil.copyfile(V1 / f,OUT / f)
    shutil.copyfile(V2 / "patient_reviewed_state_profiles.npz",OUT / "patient_state_profiles.npz")
    shutil.copyfile(ROOT / "data/marker_sets_v1.json",OUT / "marker_sets.json")
    np.save(OUT / "latent_coordinates.npy",a.obsm["X_scsurv"])
    rows=[]
    for n in names:
        mask=(obs.state_id==n)
        geneset=obs.loc[mask,"lineage"].astype(str).unique().tolist()
        rows.append({"state_id":n,"plot_code":codes[n],"lineage":geneset[0],"n_cells":int(mask.sum()),
            "n_source_samples":int(obs.loc[mask,"samples"].nunique()),
            "status":obs.loc[mask,"review_status"].astype(str).unique().tolist(),
            "definition":"Reviewed v2 grouping; unresolved/identity-review cells retained, no forced state names"})
    save_json(OUT / "state_annotation_table.json",rows)
    save_json(OUT / "analysis_contract.json",{
        "requirements":"Root research-proposal DOCX plus user's explicit requirement list",
        "state_version":"research_v2_state_review / reviewed_cell_labels.json",
        "primary_contribution":"H[p,k]=sum over c in state k of A[p,c]*beta[c]",
        "formula_correspondence":"Equals abundance[p,k] * abundance-weighted effective_beta[p,k]. The trained cell coefficients differ within a state, so effective beta need not be constant between patients.",
        "positive_share":"max(H,0)/sum(max(H,0)); raw saved coefficient origin is primary, no silent centering",
        "zero_positive_sum":"Undefined: stored as NaN in NPZ and null in JSON",
        "subtype_selection":"Training-only StandardScaler/KMeans; k=2..5 selected by training silhouette, not survival",
        "scope":"Exploratory same-cohort analysis; previous test outcomes already inspected; frozen VAE/deconvolution/Cox weights",
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [V2 / "reviewed_cell_labels.json",V2 / "patient_reviewed_state_profiles.npz",ROOT / "data/marker_sets_v1.json",ROOT / "outputs/SKCM/SKCM_scsurv.pt"]}})
    return a,patients,profiles,names,codes


def annotation_evidence(a,names,codes):
    rows=read(V2 / "v2_sample_paired_evidence.json")
    mapping=read(V2 / "conservative_state_mapping.json")
    original=read(ROOT / "data/marker_sets_v1.json")
    marker_genes={p["id"]:p["genes"] for p in original["sets"]}
    coverage={p["id"]:{"present":[g for g in p["genes"] if g in a.var_names],"missing":[g for g in p["genes"] if g not in a.var_names]} for p in original["sets"]}
    save_json(OUT / "marker_coverage.json",coverage)
    targets=[
        ("exhausted_T","T_dysfunction_candidate",["T.CD8","T.CD4","T.cell"],"Checkpoint/dysfunction-related candidates; CD4 Treg context and parameter sensitivity retained; no functional exhaustion proof"),
        ("suppressive_macrophages","macrophage_M2like_candidate",["Macrophage"],"Macrophage lineage retained; no v2 substate meets the same source-sample review criteria; do not force suppressive label"),
        ("CAF","fibroblast_ECM",["CAF"],"Original CAF identity retained and ECM coherence tested; distinct activated CAF substate not established"),
        ("proliferating_tumor","proliferation",["Mal"],"Candidate proliferation signal was sample-concentrated; no broadly supported substate assigned"),
        ("angiogenic_endothelium","angiogenic_endothelial_candidate",["Endo."],"Endothelial lineage retained; angiogenic-versus-normal state distinction not established"),
        ("cytotoxic_T_NK","cytotoxic_program",["T.CD8","T.CD4","T.cell","NK"],"Some T units supported; NK original identity retained; cytotoxic expression is not a functional killing assay"),
        ("B_cell_control","B_lineage",["B.cell"],"Original B identity retained; no additional state claim"),
        ("normal_endothelial_control","endothelial_lineage",["Endo."],"No independent normal-endothelial label inferred from failure to detect angiogenesis"),
        ("low_proliferation_tumor_control","proliferation",["Mal"],"No confirmed low-proliferation class inferred solely from insufficient high-proliferation evidence")]
    table=[]
    for target,panel,lineages,note in targets:
        possible=[r for r in rows if r["program"]==panel and r["lineage"] in lineages]
        supported=[r for r in possible if r["passes_exploratory_review"]]
        table.append({"document_target":target,"panel":panel,"genes":marker_genes[panel],"coverage":coverage[panel],
            "original_lineage_cells":int(a.obs.lineage.isin(lineages).sum()),
            "supported_candidate_units":[r["state_id"] for r in supported],
            "tested_candidate_units":len(possible),"interpretation":note,
            "evidence":supported})
    save_json(OUT / "document_target_state_evidence.json",table)
    target=OUT / "within_lineage_cluster_markers.json"
    if not target.exists():
        markers=[]
        for lineage in sorted(a.obs.lineage.unique()):
            if lineage=="Undefined":
                continue
            sub=a[a.obs.lineage==lineage].copy()
            counts=sub.obs.within_state.value_counts()
            valid=counts[counts>=2].index
            sub=sub[sub.obs.within_state.isin(valid)].copy()
            if sub.obs.within_state.nunique()<2:
                continue
            print("Document cluster markers:",lineage,flush=True)
            expressed=np.asarray((sub.X>0).sum(axis=0)).ravel()>0
            sc.tl.rank_genes_groups(sub,groupby="within_state",method="wilcoxon",n_genes=30,tie_correct=True,use_raw=False,mask_var=expressed)
            d=sc.get.rank_genes_groups_df(sub,group=None);d["lineage"]=lineage
            markers.append(d)
        pd.concat(markers,ignore_index=True).to_json(target,orient="table",indent=2)
    lines=["# 文档目标状态与最终注释", "", "五类目标及对照逐一核查；候选状态支持不足时保留原类型与未确定标记。注释及其敏感性证据沿用已复核版本，不按生存显著性改变标签。", "", "| 文档目标/对照 | 相关原类型细胞数 | 达到样本复核规则的候选单元数 | 结论 |", "|---|---:|---:|---|"]
    lines.extend(f"| {r['document_target']} | {r['original_lineage_cells']} | {len(r['supported_candidate_units'])} | {r['interpretation']} |" for r in table)
    lines.extend(["", "## 分解类别与图中编号", "", "这些类别包含未确定和身份复核组，并非全部为已验证功能状态。", "", "| 编号 | 类别 | 细胞数 |", "|---|---|---:|"])
    lines.extend(f"| {codes[n]} | {n} | {int((a.obs.state_id==n).sum())} |" for n in names)
    (OUT / "状态注释与文档目标对照.md").write_text("\n".join(lines),encoding="utf-8")
    fig,axes=plt.subplots(1,3,figsize=(20,6))
    for ax,col,title in zip(axes,["lineage","plot_state","raw_beta_z"],["Original cell type","Reviewed state codes","Original cell coefficient (raw beta)"]):
        if col=="plot_state":
            a.obs[col]=a.obs.state_id.map(codes).astype("category")
        sc.pl.umap(a,color=col,ax=ax,show=False,frameon=False,legend_fontsize=7)
        ax.set_title(title)
    fig.tight_layout();fig.savefig(OUT / "fig/02_latent_type_state_coefficient.png",dpi=150,bbox_inches="tight");plt.close(fig)


def patient_profiles(patients,profiles,names,codes,*,fixed_state_coefficients=False,cohort_scope=None):
    if fixed_state_coefficients:
        coefficient_origin = "State-abundance Cox coefficient on the raw abundance scale. Positive shares depend on the omitted reference state."
        profile_basis = "Fixed state Cox coefficient multiplied by state abundance"
        risk_label = "state Cox risk score"
    else:
        coefficient_origin = "Original saved raw_beta_z; positive shares depend on this reference and are not death probabilities"
        profile_basis = "Raw exact state contributions"
        risk_label = "original risk" 
    h=profiles["contribution_raw"];abundance=profiles["abundance"]
    positive=np.maximum(h,0);den=positive.sum(axis=1,keepdims=True)
    shares=np.divide(positive,den,out=np.full_like(positive,np.nan),where=den>0)
    effective_beta=np.divide(h,abundance,out=np.full_like(h,np.nan),where=abundance>0)
    np.savez_compressed(OUT / "patient_risk_profiles.npz",patient_ids=profiles["patient_ids"],state_ids=np.array(names),
        abundance=abundance,contribution=h,positive_share=shares,effective_beta=effective_beta)
    long=[]
    for i,p in enumerate(patients.index):
        for j,n in enumerate(names):
            long.append({"patient_id":p,"state_id":n,"plot_code":codes[n],"abundance":float(abundance[i,j]),
                "contribution":float(h[i,j]),"positive_share":float(shares[i,j]) if np.isfinite(shares[i,j]) else None,
                "effective_beta":float(effective_beta[i,j]) if np.isfinite(effective_beta[i,j]) else None})
    save_json(OUT / "patient_state_contributions.json",long)
    error=float(np.max(np.abs(h.sum(axis=1)-patients.risk_full_reference)))
    assert error<1e-6
    assert np.max(np.abs(np.nansum(shares[den[:,0]>0],axis=1)-1))<1e-12
    save_json(OUT / "risk_aggregation_checks.json",{"max_saved_score_error":error,"positive_share_defined_patients":int((den[:,0]>0).sum()),
        "positive_share_undefined_patients":int((den[:,0]==0).sum()),"n_patients":len(patients),"n_categories":len(names),
        "coefficient_origin":coefficient_origin})
    train=(patients.split=="train").to_numpy()
    use=h[train].std(axis=0)>1e-10
    scaler=StandardScaler().fit(h[train][:,use]);x=scaler.transform(h[:,use])
    models=[]
    for k in range(2,6):
        km=KMeans(n_clusters=k,random_state=42,n_init=30).fit(x[train])
        models.append((float(silhouette_score(x[train],km.labels_)),k,km))
    silhouette,k,km=max(models,key=lambda t:t[0])
    labels=km.predict(x)
    patients=patients.copy();patients["document_subtype"]=[f"S{lab+1}" for lab in labels]
    patients.to_json(OUT / "patient_predictions.json",orient="table",indent=2)
    summary={"k":k,"train_silhouette":silhouette,"k_candidates":{str(v[1]):v[0] for v in models},
        "profile_basis":profile_basis+"; train-only scaling and k selection; not survival-selected",
        "cohort_scope":cohort_scope or "Historical split, previous outcomes inspected; exploratory same-cohort follow-up"}
    for split in ["train","validation","test"]:
        mask=(patients.split==split).to_numpy()
        p=multivariate_logrank_test(patients.survival_times.to_numpy()[mask],labels[mask],patients.vital_status.eq("Dead").to_numpy()[mask]).p_value
        summary[split]={"n":int(mask.sum()),"subtype_counts":patients.loc[mask,"document_subtype"].value_counts().to_dict(),"logrank_p":float(p)}
    descriptors=[]
    for lab in range(k):
        mask=train&(labels==lab)
        delta=h[mask].mean(axis=0)-h[train].mean(axis=0)
        top=np.argsort(delta)[-3:][::-1]
        descriptors.append({"subtype":f"S{lab+1}","train_n":int(mask.sum()),
            "states_with_largest_mean_contribution_increase":[{"state":names[j],"plot_code":codes[names[j]],"delta":float(delta[j])} for j in top],
            "interpretation":"Descriptive contribution pattern; no forced immune-suppressed/proliferative naming"})
    summary["descriptors"]=descriptors
    save_json(OUT / "patient_subtype_summary.json",summary)
    rng=np.random.default_rng(42);bootstrap=[]
    original_labels=labels[train];ht=h[train][:,use]
    for _ in range(200):
        ix=rng.integers(0,len(ht),len(ht));s=StandardScaler().fit(ht[ix]);model=KMeans(n_clusters=k,random_state=42,n_init=10).fit(s.transform(ht[ix]))
        bootstrap.append(float(adjusted_rand_score(original_labels,model.predict(s.transform(ht)))))
    save_json(OUT / "patient_subtype_bootstrap.json",{"resamples":200,"k_fixed":k,"ARI_median":float(np.median(bootstrap)),
        "ARI_2.5pct":float(np.quantile(bootstrap,.025)),"ARI_97.5pct":float(np.quantile(bootstrap,.975)),
        "scope":"Resample training patients and refit scaling/KMeans; original scSurv and state labels fixed"})
    colors=plt.cm.tab20(np.linspace(0,1,len(names)))
    # Select display cases by positions in risk-sorted order, not by outcome.
    order=np.argsort(patients.risk_full_reference.to_numpy());selected=order[np.linspace(0,len(order)-1,6).astype(int)]
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    pos=np.zeros(len(selected));neg=np.zeros(len(selected))
    for j,n in enumerate(names):
        vals=h[selected,j];bottom=np.where(vals>=0,pos,neg)
        axes[0].bar(range(len(selected)),vals,bottom=bottom,color=colors[j],label=codes[n])
        pos+=np.maximum(vals,0);neg+=np.minimum(vals,0)
    axes[0].axhline(0,color="black",lw=.6);axes[0].set_xticks(range(len(selected)),patients.index[selected],rotation=55,ha="right",fontsize=7)
    axes[0].set_ylabel("Contribution to linear risk predictor");axes[0].set_title("Individual examples (selected by risk quantiles)")
    for j,n in enumerate(names):
        bottom=np.nansum(shares[selected,:j],axis=1) if j else np.zeros(len(selected))
        axes[1].bar(range(len(selected)),shares[selected,j],bottom=bottom,color=colors[j],label=codes[n])
    axes[1].set_xticks(range(len(selected)),patients.index[selected],rotation=55,ha="right",fontsize=7)
    axes[1].set_ylabel("Share of positive contribution");axes[1].set_title("Positive shares at original coefficient reference")
    axes[1].legend(ncol=4,fontsize=7,loc="upper left",bbox_to_anchor=(1.01,1))
    fig.tight_layout();fig.savefig(OUT / "fig/04_individual_risk_contributions.png",dpi=150,bbox_inches="tight");plt.close(fig)
    ordering=np.lexsort((patients.risk_full_reference.to_numpy(),labels))
    limit=np.quantile(np.abs(h),.98)
    fig,ax=plt.subplots(figsize=(13,7));im=ax.imshow(h[ordering].T,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
    ax.set_yticks(range(len(names)),[codes[n]+" "+n.split("__")[0] for n in names],fontsize=8)
    ax.set_xlabel("Patients ordered by subtype, then "+risk_label);ax.set_title("Patient cell-state risk profiles ("+profile_basis.lower()+")")
    fig.colorbar(im,ax=ax,label="Contribution");fig.tight_layout();fig.savefig(OUT / "fig/04_patient_risk_heatmap.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    for ax,split in zip(axes,["train","validation","test"]):
        for lab in range(k):
            mask=(patients.split==split).to_numpy()&(labels==lab)
            if mask.any():
                KaplanMeierFitter().fit(patients.loc[mask,"survival_times"]/365.25,patients.loc[mask,"vital_status"].eq("Dead"),label=f"S{lab+1} n={mask.sum()}").plot_survival_function(ax=ax,ci_show=False)
        ax.set_title(f"{split}: log-rank p={summary[split]['logrank_p']:.3g}");ax.set_xlabel("Years");ax.set_ylabel("Estimated survival")
    fig.tight_layout();fig.savefig(OUT / "fig/05_subtype_survival.png",dpi=150);plt.close(fig)
    return patients


def state_cox_associations(patients,profiles,names,codes):
    train=(patients.split=="train").to_numpy();time=patients.survival_times.to_numpy();event=patients.vital_status.eq("Dead").to_numpy()
    rows=[];ph=[]
    for j,n in enumerate(names):
        x=profiles["abundance"][:,j];sd=x[train].std()
        if sd<=1e-12:
            continue
        df=pd.DataFrame({"abundance_per_train_SD":(x[train]-x[train].mean())/sd,"time":time[train],"event":event[train]})
        model=CoxPHFitter().fit(df,duration_col="time",event_col="event")
        r=model.summary.iloc[0]
        rows.append({"state_id":n,"plot_code":codes[n],"coef":float(r["coef"]),"coef_lower95":float(r["coef lower 95%"]),
            "coef_upper95":float(r["coef upper 95%"]),"HR":float(r["exp(coef)"]),"HR_lower95":float(r["exp(coef) lower 95%"]),
            "HR_upper95":float(r["exp(coef) upper 95%"]),"p":float(r["p"]),"training_abundance_SD":float(sd)})
        q=proportional_hazard_test(model,df,time_transform="rank").summary.iloc[0]
        ph.append({"state_id":n,"rank_time_PH_p":float(q["p"])})
    for r,q in zip(rows,multipletests([r["p"] for r in rows],method="fdr_bh")[1]):
        r["q_BH"]=float(q)
    for r,q in zip(ph,multipletests([r["rank_time_PH_p"] for r in ph],method="fdr_bh")[1]):
        r["PH_q_BH"]=float(q)
    save_json(OUT / "state_abundance_cox_associations.json",{"estimand":"Univariable Cox association of state abundance per training SD; training patients only; NOT the neural cell coefficients or exact decomposition weights", "rows":rows})
    save_json(OUT / "state_abundance_PH_tests.json",{"method":"Rank-time Schoenfeld residual test per univariable state-abundance Cox; BH across states","rows":ph})
    rows=sorted(rows,key=lambda r:r["coef"])
    fig,ax=plt.subplots(figsize=(12,8));y=np.arange(len(rows))
    ax.errorbar([r["HR"] for r in rows],y,xerr=[[r["HR"]-r["HR_lower95"] for r in rows],[r["HR_upper95"]-r["HR"] for r in rows]],fmt="o",capsize=3)
    ax.set_yticks(y,[r["plot_code"]+" "+textwrap.shorten(r["state_id"],width=47,placeholder="...") for r in rows],fontsize=8)
    ax.axvline(1,color="grey",ls="--");ax.set_xscale("log");ax.set_xlabel("Univariable HR per training SD of state abundance (95% CI)")
    ax.set_title("State-abundance Cox associations; original scSurv coefficients unchanged")
    fig.tight_layout();fig.savefig(OUT / "fig/03_state_abundance_cox_forest.png",dpi=150);plt.close(fig)


def main():
    a,patients,profiles,names,codes=freeze_inputs()
    annotation_evidence(a,names,codes)
    patients=patient_profiles(patients,profiles,names,codes)
    state_cox_associations(patients,profiles,names,codes)
    save_json(OUT / "assembly_summary.json",{"n_cells":a.n_obs,"n_patients":len(patients),"decomposition_categories":len(names),
        "document_sections":["7.3","7.4","7.5","9 latent map","9 risk profiles","9 state-association forest","9 subtype KM"],
        "status":"Unified annotation/profile/subtype assembly complete; controls/pathway validation and final report are separate next stage"})
    print("Document-aligned annotation, profiles and subtype assembly complete",flush=True)


if __name__=="__main__":
    main()
