"""Proposal sections 8.1--8.5 against the assembled document state version.

Reuses the existing baseline implementations; no new network/loss is introduced.
Pathology percentages are an explicitly labelled histological proxy, not a
transcriptomic or DNA-based purity estimate. Outcomes remain frozen.
"""
from pathlib import Path
import sys
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import validate_research_models as baseline
from evaluate_research_baseline import save_json

OUT=ROOT / "outputs/document_pipeline_v1"
V1=ROOT / "outputs/research_v1"
V2=ROOT / "outputs/research_v2_state_review"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_audit(patients):
    original=read(ROOT / "data/TCGA-SKCM/clinical_cases.json")
    lookup={r["submitter_id"]:r for r in original}
    files=sorted((ROOT / "data/TCGA-SKCM/star_counts").glob("*.tsv"))
    rows=[]
    for f in files:
        sample=f.stem;case=lookup.get(sample[:12],{});d=case.get("demographic") or {}
        vital=d.get("vital_status");death=d.get("days_to_death");follow=None
        for diagnosis in case.get("diagnoses",[]):
            if diagnosis.get("days_to_death") is not None:
                death=diagnosis["days_to_death"]
            if diagnosis.get("days_to_last_follow_up") is not None:
                follow=diagnosis["days_to_last_follow_up"]
        time=death if vital=="Dead" else follow if vital=="Alive" else None
        reason="retained" if sample in patients.index else "duplicate_patient_sample_not_selected"
        if vital not in ["Dead","Alive"]:
            reason="unknown_vital_status"
        elif time is None:
            reason="missing_survival_time"
        elif time<=0:
            reason="nonpositive_survival_time"
        rows.append({"sample":sample,"case":sample[:12],"vital_status":vital,"time_days":time,"reason":reason})
    assert sum(r["reason"]=="retained" for r in rows)==len(patients)
    save_json(OUT / "sample_inclusion_exclusion.json",rows)
    clinical=read(OUT / "clinical_covariates.json")
    alive_discordance=sum((r["current_vital_status"]=="Dead")!=bool(r["event"]) for r in clinical)
    death_discordance=sum(bool(r["event"]==1 and r["death_source_values"] and r["time_days"] not in r["death_source_values"]) for r in clinical)
    pathology=read(ROOT / "data/research_sources/gdc_skcm_pathology.json.part")
    assert len(pathology["data"]["hits"])==pathology["data"]["pagination"]["total"]
    slides={}
    for case in pathology["data"]["hits"]:
        for sample in case.get("samples",[]):
            values=[float(slide["percent_tumor_cells"]) for portion in sample.get("portions",[]) for slide in portion.get("slides",[])
                if isinstance(slide.get("percent_tumor_cells"),(int,float)) and 0<=slide["percent_tumor_cells"]<=100]
            if values:
                slides[sample.get("submitter_id")]=values
    purity=[]
    for sample in patients.index:
        values=slides.get(sample,[])
        purity.append({"sample_id":sample,"pathology_tumor_cell_percent":float(np.median(values)) if values else None,
            "n_slides":len(values),"source_values":values,
            "definition":"Median slide percent_tumor_cells for exact sample barcode; histological proxy, no case-level fallback"})
    save_json(OUT / "pathology_tumor_content.json",purity)
    qc=read(ROOT / "outputs/data_preparation_audit/summary.json")
    save_json(OUT / "data_preparation_audit.json",{"n_bulk_files":len(files),"n_retained_patients":len(patients),
        "inclusion_counts":pd.Series([r["reason"] for r in rows]).value_counts().to_dict(),
        "current_vital_status_discordance":alive_discordance,"current_death_time_discordance":death_discordance,
        "pathology_tumor_content_available":sum(r["pathology_tumor_cell_percent"] is not None for r in purity),
        "model_gene_order_matches":qc["model_gene_order_matches"],"model_genes":5000,"annotation_genes":23686,
        "mt_QC":"Cannot evaluate from supplied matrix: no MT-prefix genes; not recorded as zero or passed",
        "QC_source_status":"Published processed count matrix with annotation; original mitochondrial filtering details not independently verified from accessible primary methods. No fabricated pass.",
        "batch_handling":"Original samples one-hot covariate in VAE; latent/source-sample diagnostics preserved",
        "normalization":"Counts retained for trained model; independent library-normalized log1p annotation matrices",
        "outcome_policy":"Original rule reproduced and source checked, outcomes frozen; tissue collection vs OS origin remains a limitation"})
    return pd.DataFrame(purity).set_index("sample_id")


def subtype_features(patients,profiles,purity,*,bulk_annotation=None,pathway_file=None):
    b=sc.read_h5ad(bulk_annotation or V1 / "bulk_log1p_fullgenes.h5ad")
    assert b.obs_names.equals(patients.index)
    heldout=read(pathway_file or V2 / "heldout_pathway_panels.json")["panels"]
    scores=pd.DataFrame(index=patients.index)
    for name,genes in heldout.items():
        available=[g for g in genes if g in b.var_names]
        sc.tl.score_genes(b,available,score_name=name,random_state=42,use_raw=False)
        scores[name]=b.obs[name]
    # Broad immune pattern directly from estimated reference-cell weights.
    states=profiles["state_ids"].tolist()
    for name,prefixes in {"T_fraction":["T.CD4__","T.CD8__","T.cell__"],"NK_fraction":["NK__"],"B_fraction":["B.cell__"],
                          "Macrophage_fraction":["Macrophage__"],"CAF_fraction":["CAF__"],"Mal_fraction":["Mal__"]}.items():
        mask=np.array([any(s.startswith(prefix) for prefix in prefixes) for s in states])
        scores[name]=profiles["abundance"][:,mask].sum(axis=1)
    for gene in ["PDCD1","LAG3","HAVCR2","CTLA4","TIGIT"]:
        if gene in b.var_names:
            scores["gene_"+gene]=np.asarray(b[:,gene].X.toarray()).ravel()
    scores["pathology_tumor_cell_percent"]=purity.loc[patients.index,"pathology_tumor_cell_percent"]
    scores["subtype"]=patients.document_subtype
    scores["split"]=patients.split
    scores.to_json(OUT / "subtype_biological_features.json",orient="table",indent=2)
    train=(patients.split=="train").to_numpy();subtypes=sorted(scores.subtype.unique())
    tests=[]
    for col in scores.columns:
        if col in ["subtype","split"]:
            continue
        samples=[scores.loc[train&(scores.subtype==s).to_numpy(),col].dropna().to_numpy() for s in subtypes]
        if any(len(x)<2 for x in samples):
            tests.append({"feature":col,"status":"insufficient_nonmissing_training_observations","p":None})
            continue
        try:
            stat,p=kruskal(*samples)
            tests.append({"feature":col,"status":"tested","training_group_n":{s:len(v) for s,v in zip(subtypes,samples)},"statistic":float(stat),"p":float(p)})
        except ValueError as exc:
            tests.append({"feature":col,"status":str(exc),"p":None})
    valid=[r for r in tests if r["p"] is not None]
    for r,q in zip(valid,multipletests([r["p"] for r in valid],method="fdr_bh")[1]):
        r["q_BH"]=float(q)
    save_json(OUT / "subtype_biological_tests.json",{"scope":"Training patients only, Kruskal-Wallis, BH across all tested features; same-cohort coherence not independent mechanistic validation",
        "purity_note":"Pathology tumor-cell percent is a labelled proxy, not RNA/DNA-based purity estimate","tests":tests})
    pathways=[c for c in scores if c.startswith("heldout_")]
    means=scores.loc[train].groupby("subtype")[pathways].mean()
    sd=scores.loc[train,pathways].std().replace(0,1);mu=scores.loc[train,pathways].mean()
    z=(means-mu)/sd
    fig,ax=plt.subplots(figsize=(11,4.2))
    im=ax.imshow(z,aspect="auto",cmap="RdBu_r",vmin=-2,vmax=2)
    ax.set_xticks(range(len(pathways)),pathways,rotation=30,ha="right");ax.set_yticks(range(len(z)),z.index)
    ax.set_title("Subtype pathway programs: training standardized means");fig.colorbar(im,ax=ax,label="Mean score in training SD")
    fig.tight_layout();fig.savefig(OUT / "fig/05_subtype_pathway_heatmap.png",dpi=150);plt.close(fig)
    lookup={r["feature"]:r for r in tests}
    fig,ax=plt.subplots(figsize=(10,4.2))
    xx,yy=np.meshgrid(np.arange(len(pathways)),np.arange(len(z)))
    sizes=np.array([min(8,-np.log10(max(lookup[c].get("q_BH",1),1e-300))) for c in pathways])
    scatter=ax.scatter(xx.ravel(),yy.ravel(),s=np.tile(30+sizes*35,len(z)),c=z.to_numpy().ravel(),cmap="RdBu_r",vmin=-2,vmax=2)
    ax.set_xticks(range(len(pathways)),pathways,rotation=30,ha="right");ax.set_yticks(range(len(z)),z.index)
    ax.set_title("Pathway score comparison: size=-log10 omnibus BH q; color=group mean")
    fig.colorbar(scatter,ax=ax,label="Training standardized mean score");fig.tight_layout();fig.savefig(OUT / "fig/05_subtype_pathway_dotplot.png",dpi=150);plt.close(fig)
    clinical_cols=["T_fraction","NK_fraction","Macrophage_fraction","pathology_tumor_cell_percent"]
    fig,axes=plt.subplots(1,4,figsize=(16,4.5))
    for ax,col in zip(axes,clinical_cols):
        vals=[scores.loc[train&(scores.subtype==s).to_numpy(),col].dropna() for s in subtypes]
        ax.boxplot(vals,tick_labels=subtypes,showfliers=False);ax.set_title(col,fontsize=10)
    fig.suptitle("Training subtype immune patterns and pathology tumor content");fig.tight_layout();fig.savefig(OUT / "fig/05_subtype_immune_pathology.png",dpi=150);plt.close(fig)


def normalization_sensitivity():
    from review_cell_states import evidence,state_metadata,add_identity_scores
    a=sc.read_h5ad(V1 / "single_cell_annotation.h5ad")
    labels=pd.read_json(V2 / "reviewed_cell_labels.json",orient="table")
    assert a.obs_names.equals(labels.index)
    a.obs=labels
    # Alternative annotation transform; trained scSurv still receives original counts.
    a.X=a.layers["counts"].copy();del a.layers["counts"]
    a.uns.pop("log1p",None);sc.pp.normalize_total(a,target_sum=10000);a.X.data=np.sqrt(a.X.data)
    panels={p["id"]:p["genes"] for p in read(ROOT / "data/marker_sets_v1.json")["sets"]}
    panels.update(read(V2 / "heldout_pathway_panels.json")["panels"])
    for name,genes in panels.items():
        available=[g for g in genes if g in a.var_names]
        sc.tl.score_genes(a,available,score_name=name,random_state=42,use_raw=False)
    anchors=add_identity_scores(a);metadata=state_metadata(a,"within_state",anchors)
    result=evidence(a,"within_state",panels,metadata,read(ROOT / "data/state_review_protocol_v2.json"))
    original=read(V2 / "v2_sample_paired_evidence.json")
    lookup={(r["state_id"],r["program"]):r for r in result}
    primary=[r for r in original if r["passes_exploratory_review"] and not r["program"].startswith("heldout_")]
    comparisons=[]
    for r in primary:
        other=lookup[(r["state_id"],r["program"])]
        comparisons.append({"state":r["state_id"],"program":r["program"],"primary_effect_SD":r["median_effect_SD"],
            "sqrt_effect_SD":other["median_effect_SD"],"sqrt_q":other["q_BH"],"sqrt_passes_rules":other["passes_exploratory_review"]})
    save_json(OUT / "annotation_normalization_sensitivity.json",{"primary":"log1p library-normalized counts (target 10000)",
        "alternative":"sqrt library-normalized counts (target 10000)","comparisons":comparisons,
        "scope":"Re-score marker/pathway evidence using frozen partitions; does not retrain VAE/deconvolution/Cox or change primary labels","all_evidence":result})


def main():
    patients=pd.read_json(OUT / "patient_predictions.json",orient="table")
    profiles=np.load(OUT / "patient_state_profiles.npz",allow_pickle=False)
    purity=input_audit(patients)
    baseline.OUT=OUT
    baseline.control_models(patients,profiles)
    baseline.clinical_adjustment(patients)
    subtype_features(patients,profiles,purity)
    print("Annotation normalization sensitivity",flush=True)
    normalization_sensitivity()
    save_json(OUT / "validation_summary.json",{"status":"Document controls, clinical adjustment, subtype/pathway checks and applicable robustness outputs generated",
        "scope":"Frozen scSurv features; five-fold nested feature-Cox CV is not full model retraining CV; no extra architecture or external cohort",
        "missing_or_limited":["Mitochondrial QC unavailable in supplied matrix","State-abundance Cox forest is a supplemental estimand, not neural coefficient inferential CI","Same-cohort test outcomes were previously inspected"]})
    print("Document validation complete",flush=True)


if __name__=="__main__":
    main()
