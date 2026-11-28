"""Exploratory latent clustering, full-gene marker evidence, exact decomposition.

State IDs are original lineage x latent cluster, not definitive medical labels.
Subtype discovery and scaling use training patients only. All outputs are v1
exploratory analyses of the saved transductive model, not external validation.
"""
from pathlib import Path
import sys
import json
import warnings
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_research_baseline import save_json

OUT = ROOT / "outputs/research_v1"


def frame_json(df, name):
    df.to_json(OUT / name, orient="table", indent=2, force_ascii=False)


def main():
    np.random.seed(42)
    a = sc.read_h5ad(OUT / "single_cell_annotation.h5ad")
    panels = json.loads((ROOT / "data/marker_sets_v1.json").read_text(encoding="utf-8"))["sets"]
    print("Scoring full-gene annotation expression",flush=True)
    for p in panels:
        available = [g for g in p["genes"] if g in a.var_names]
        if len(available) >= 2:
            sc.tl.score_genes(a, available, score_name=p["id"], random_state=42, use_raw=False, ctrl_size=50)
    print("Constructing neighbors and Leiden partitions from saved 20D latent",flush=True)
    sc.pp.neighbors(a,n_neighbors=20,use_rep="X_scsurv",random_state=42)
    for resolution in [.3,.5,1.]:
        sc.tl.leiden(a,resolution=resolution,key_added=f"leiden_{resolution}",random_state=42,flavor="leidenalg",n_iterations=-1)
    sc.tl.umap(a,random_state=42)
    print("Ranking cluster markers using full-gene observed log expression",flush=True)
    expressed=np.asarray((a.X>0).sum(axis=0)).ravel()>0
    sc.tl.rank_genes_groups(a,groupby="leiden_0.5",method="wilcoxon",n_genes=50,use_raw=False,tie_correct=True,mask_var=expressed)
    markers = sc.get.rank_genes_groups_df(a,group=None)
    frame_json(markers,"latent_cluster_top_markers.json")
    lineage = a.obs["cell.types"].replace("?","Undefined").astype(str)
    a.obs["lineage"] = lineage
    # Partition all reference cells exactly once. No overlapping signature groups.
    a.obs["state_id"] = lineage + "__L" + a.obs["leiden_0.5"].astype(str)
    counts = a.obs.state_id.value_counts()
    small = a.obs.state_id.map(counts) < 20
    a.obs.loc[small,"state_id"] = lineage[small] + "__small_unresolved"
    score_cols = [p["id"] for p in panels if p["id"] in a.obs]
    states = []
    candidate_by_lineage = {
        "T.CD8":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
        "T.CD4":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
        "T.cell":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
        "Macrophage":["macrophage_SPP1_candidate","macrophage_C1Q_candidate","macrophage_M2like_candidate","macrophage_IFN_candidate"],
        "CAF":["CAF_activation_candidate","fibroblast_ECM"],
        "Mal":["proliferation","melanoma_melanocytic","melanoma_AXL_candidate"],
        "Endo.":["angiogenic_endothelial_candidate"], "NK":["cytotoxic_program"]}
    for state in sorted(a.obs.state_id.unique()):
        mask = a.obs.state_id == state
        group = a.obs.loc[mask]
        lin = str(group.lineage.iloc[0])
        background = a.obs.loc[a.obs.lineage == lin]
        z = {}
        for col in candidate_by_lineage.get(lin,[]):
            sd = float(background[col].std())
            z[col] = (float(group[col].mean())-float(background[col].mean()))/sd if sd > 0 else 0
        top = max(z,key=z.get) if z else None
        label = top if top and z[top] >= .5 and len(group)>=20 and not state.endswith("small_unresolved") else "unresolved_or_no_enriched_panel"
        states.append({"state_id":state,"lineage":lin,"n_cells":len(group),"n_samples":int(group.samples.nunique()),
            "largest_sample_fraction":float(group.samples.value_counts(normalize=True).max()),
            "candidate_program":label,"candidate_evidence":"Mean panel score >=0.5 within-lineage SD; exploratory, not validated annotation",
            "within_lineage_z":z, "mean_panel_scores":{c:float(group[c].mean()) for c in score_cols}})
    save_json(OUT / "state_annotation_evidence.json",states)
    neighbors = NearestNeighbors(n_neighbors=16).fit(a.obsm["X_scsurv"]).kneighbors(return_distance=False)[:,:15]
    mixing = []
    for lin in sorted(lineage.unique()):
        mask = (lineage == lin).to_numpy()
        if mask.sum() < 10:
            continue
        samples = a.obs.samples.to_numpy()
        own = (samples[neighbors[mask]] == samples[mask,None]).mean()
        expected = (a.obs.loc[mask,"samples"].value_counts(normalize=True)**2).sum()
        mixing.append({"lineage":lin,"n":int(mask.sum()),"neighbor_same_sample_fraction":float(own),
            "within_lineage_random_same_sample_expectation":float(expected),
            "note":"Descriptive diagnostic; sample differences may be biological. Neighbors include all lineages."})
    save_json(OUT / "latent_sample_mixing.json",mixing)
    robustness = []
    for r in [.3,1.]:
        robustness.append({"resolution":r,"n_clusters":int(a.obs[f"leiden_{r}"].nunique()),
            "ARI_vs_0.5":float(adjusted_rand_score(a.obs["leiden_0.5"],a.obs[f"leiden_{r}"])),
            "scope":"Reference-cell cluster membership only; not model retraining stability"})
    save_json(OUT / "clustering_resolution_sensitivity.json",robustness)
    # Slim artifact keeps log-expression and latent results, no duplicate counts layer.
    del a.layers["counts"]
    a.write_h5ad(OUT / "single_cell_states.h5ad",compression="gzip")
    frame_json(a.obs,"single_cell_state_labels.json")
    fig,axes=plt.subplots(1,3,figsize=(19,5.5))
    for ax,color in zip(axes,["cell.types","leiden_0.5","Cohort"]):
        sc.pl.umap(a,color=color,ax=ax,show=False,frameon=False,legend_fontsize=7)
    fig.tight_layout();fig.savefig(OUT / "fig/03_trained_latent_umap.png",dpi=150,bbox_inches="tight");plt.close(fig)
    means=a.obs.groupby("state_id",observed=True)[score_cols].mean()
    z=(means-means.mean())/means.std().replace(0,1)
    fig,ax=plt.subplots(figsize=(12,max(5,len(means)*.19)))
    im=ax.imshow(z,aspect="auto",cmap="RdBu_r",vmin=-2,vmax=2)
    ax.set_yticks(range(len(z)),z.index,fontsize=6);ax.set_xticks(range(len(z.columns)),z.columns,rotation=90,fontsize=7)
    ax.set_title("Candidate panels: mean scores by lineage x latent cluster (column z-score)")
    fig.colorbar(im,ax=ax,shrink=.5);fig.tight_layout();fig.savefig(OUT / "fig/04_state_panel_evidence.png",dpi=150);plt.close(fig)
    aggregate_profiles(a)


def aggregate_profiles(a):
    print("Aggregating patient contributions with exact additivity check",flush=True)
    trained=sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad")
    patients=pd.read_json(OUT / "patient_predictions.json",orient="table")
    assert a.obs_names.equals(trained.obs_names)
    w=np.asarray(trained.obsm["map2bulk"],dtype=np.float64)
    beta=trained.obs.raw_beta_z.to_numpy(dtype=np.float64)
    state_order=sorted(a.obs.state_id.unique())
    membership=np.column_stack([(a.obs.state_id==s).to_numpy() for s in state_order]).astype(float)
    assert (membership.sum(axis=1)==1).all()
    abundance=w.T@membership
    h=(w.T*beta)@membership
    risk=w.T@beta
    reference=float(beta.mean())
    hc=h-reference*abundance
    assert np.max(np.abs(h.sum(axis=1)-risk))<1e-10
    # Saved float32 softmax weights sum to one within ~2e-6, not exactly.
    expected_centered=risk-reference*w.sum(axis=0)
    assert np.max(np.abs(hc.sum(axis=1)-expected_centered))<1e-10
    assert np.max(np.abs(risk-patients.risk_full_reference))<1e-6
    share=np.maximum(hc,0)
    share=np.divide(share,share.sum(axis=1,keepdims=True),out=np.full_like(share,np.nan),where=share.sum(axis=1,keepdims=True)>0)
    np.savez_compressed(OUT / "patient_state_profiles.npz",patient_ids=patients.index.to_numpy(dtype=str),state_ids=np.array(state_order),
        abundance=abundance,contribution_raw=h,contribution_centered=hc,positive_share_centered=share,reference_beta=reference)
    save_json(OUT / "decomposition_checks.json",{"n_states":len(state_order),"n_patients":len(patients),
        "n_reference_cells":len(beta),"max_additivity_error":float(np.max(np.abs(h.sum(axis=1)-risk))),
        "reference_beta":reference,"reference_definition":"Unweighted mean beta across all reference cells; explicitly chosen origin",
        "max_centered_additivity_error":float(np.max(np.abs(hc.sum(axis=1)-expected_centered))),
        "positive_share_note":"Relative to chosen reference; not percentage of death probability or causal responsibility"})
    # Keep zero-variance states out of clustering; train-only scaling and k selection.
    train=(patients.split=="train").to_numpy()
    use=hc[train].std(axis=0)>1e-10
    scaler=StandardScaler().fit(hc[train][:,use]); x=scaler.transform(hc[:,use])
    models=[]
    for k in range(2,6):
        km=KMeans(n_clusters=k,random_state=42,n_init=30).fit(x[train])
        models.append((silhouette_score(x[train],km.labels_),k,km))
    sil,k,km=max(models,key=lambda z:z[0]); labels=km.predict(x)
    patients["exploratory_subtype"]=[f"S{i+1}" for i in labels]
    frame_json(patients,"patient_subtypes.json")
    subtype={"chosen_k":k,"train_silhouette":float(sil),"candidate_silhouettes":{str(v[1]):float(v[0]) for v in models},
        "method":"KMeans; centered risk profiles; scaler/centroids/k selected on training only; no survival used for k selection",
        "validation_scope":"Same cohort and saved transductive model; subtype names provisional"}
    for split in ["train","validation","test"]:
        mask=(patients.split==split).to_numpy()
        p=multivariate_logrank_test(patients.survival_times.to_numpy()[mask],labels[mask],patients.vital_status.eq("Dead").to_numpy()[mask]).p_value
        subtype[split]={"n":int(mask.sum()),"logrank_p_exploratory":float(p),"counts":patients.loc[mask,"exploratory_subtype"].value_counts().to_dict()}
    save_json(OUT / "subtype_summary.json",subtype)
    top=np.argsort(hc[train].std(axis=0))[-20:]
    ordering=np.lexsort((risk,labels))
    fig,axes=plt.subplots(1,2,figsize=(16,6))
    im=axes[0].imshow(hc[ordering][:,top].T,aspect="auto",cmap="RdBu_r",vmin=-np.quantile(np.abs(hc[:,top]),.98),vmax=np.quantile(np.abs(hc[:,top]),.98))
    axes[0].set_yticks(range(len(top)),np.array(state_order)[top],fontsize=7)
    axes[0].set_xlabel("Patients ordered by exploratory subtype, then risk");axes[0].set_title("Centered state contributions (top 20 train SD)");fig.colorbar(im,ax=axes[0],shrink=.6)
    for lab in range(k):
        mask=(labels==lab)&(patients.split=="test").to_numpy()
        if mask.any():
            KaplanMeierFitter().fit(patients.survival_times.to_numpy()[mask]/365.25,patients.vital_status.eq("Dead").to_numpy()[mask],label=f"S{lab+1} n={mask.sum()}").plot_survival_function(ax=axes[1],ci_show=False)
    axes[1].set_xlabel("Years");axes[1].set_ylabel("Estimated survival");axes[1].set_title("Exploratory subtypes: test patients")
    fig.tight_layout();fig.savefig(OUT / "fig/05_patient_profiles.png",dpi=150);plt.close(fig)
    print(json.dumps({"n_states":len(state_order),"subtypes":subtype},ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__":
    if "--resume-profiles" in sys.argv:
        aggregate_profiles(sc.read_h5ad(OUT / "single_cell_states.h5ad"))
    else:
        main()
