"""V2: sample-aware review of v1 candidates and within-lineage latent partitions.

Uses no patient survival labels to define states. Original count data and trained
weights remain untouched. Sample-paired score tests are exploratory evidence,
not a substitute for independent donor-level differential-expression validation.
"""
from pathlib import Path
import sys
import json
import re
import math
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import wilcoxon,spearmanr,kruskal
from sklearn.metrics import adjusted_rand_score
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_research_baseline import save_json

OLD=ROOT / "outputs/research_v1"
OUT=ROOT / "outputs/research_v2_state_review"
PROGRAMS={
    "T.CD8":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
    "T.CD4":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
    "T.cell":["T_dysfunction_candidate","cytotoxic_program","T_memory_stemlike_candidate"],
    "NK":["cytotoxic_program"],
    "Macrophage":["macrophage_SPP1_candidate","macrophage_C1Q_candidate","macrophage_M2like_candidate","macrophage_IFN_candidate"],
    "CAF":["CAF_activation_candidate","fibroblast_ECM"],
    "Mal":["proliferation","melanoma_melanocytic","melanoma_AXL_candidate"],
    "Endo.":["angiogenic_endothelial_candidate"]}
ANCHORS={"T":["CD3D","CD3E"],"B":["MS4A1","CD79A","CD79B"],
    "Myeloid":["LST1","TYROBP","AIF1","CD68"],"Fibroblast":["COL1A1","COL1A2","DCN","LUM"],
    "Endothelial":["PECAM1","VWF","CDH5"],"Melanocytic":["MLANA","PMEL","MITF","TYR"],
    "Plasma_candidate":["MZB1","SDC1","PRDM1","CD38"]}
EXPECTED={"T.CD8":"T","T.CD4":"T","T.cell":"T","B.cell":"B","Macrophage":"Myeloid","CAF":"Fibroblast","Endo.":"Endothelial","Mal":"Melanocytic"}


def get_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_gmt(path):
    result={}
    for line in path.read_text(encoding="utf-8").splitlines():
        row=line.split("\t")
        if len(row)<3:
            raise ValueError(f"Incomplete gene-set row in {path}")
        result[row[0]]=sorted({g.split(",")[0] for g in row[2:] if g})
    return result


def prepare_external_panels(a,panels):
    original={p["id"]:p["genes"] for p in panels}
    excluded=set(g for p in panels for g in p["genes"])
    hallmark=read_gmt(ROOT / "data/research_sources/hallmark_2020.gmt")
    reactome_path=ROOT / "data/research_sources/reactome_2022_complete.gmt.part"
    reactome=read_gmt(reactome_path)
    if len(reactome)<1700:
        raise ValueError("Reactome library download is incomplete")
    canonical=lambda x:re.sub("[^A-Z0-9]","",x.upper())
    wanted={"E2FTARGETS":"heldout_E2F","G2MCHECKPOINT":"heldout_G2M","TGFBETASIGNALING":"heldout_TGFbeta","ANGIOGENESIS":"heldout_angiogenesis"}
    extra={}
    coverage={}
    for name,genes in hallmark.items():
        if canonical(name) in wanted:
            key=wanted[canonical(name)]
            extra[key]=[g for g in genes if g not in excluded and g in a.var_names]
            coverage[key]={"source_name":name,"source_gene_count":len(genes),"available_non_annotation_genes":len(extra[key])}
    matches=[n for n in reactome if "R-HSA-1474244" in n]
    if len(matches)!=1:
        raise ValueError(f"ECM stable identifier not uniquely resolved: {matches}")
    name=matches[0];genes=reactome[name]
    extra["heldout_ECM"]=[g for g in genes if g not in excluded and g in a.var_names]
    coverage["heldout_ECM"]={"source_name":name,"source_gene_count":len(genes),"available_non_annotation_genes":len(extra["heldout_ECM"])}
    if set(extra)!={"heldout_E2F","heldout_G2M","heldout_TGFbeta","heldout_angiogenesis","heldout_ECM"}:
        raise ValueError("Missing held-out pathway panels")
    for key,genes in extra.items():
        if len(genes)<10:
            raise ValueError("Insufficient held-out gene coverage")
        sc.tl.score_genes(a,genes,score_name=key,random_state=42,ctrl_size=50,use_raw=False)
    save_json(OUT / "heldout_pathway_panels.json",{"panels":extra,"coverage":coverage,
        "exclusion_rule":"Remove union of all v1 annotation-panel genes; same data and clustering still preclude independent validation",
        "reactome_library_rows":len(reactome),"reactome_sha256":hashlib.sha256(reactome_path.read_bytes()).hexdigest(),
        "primary_pathway_url":"https://reactome.org/content/detail/R-HSA-1474244"})
    return {**original,**extra}


def add_identity_scores(a):
    # Gene-wise standardized log expression; these are audit flags, not classifiers.
    x={}
    for name,genes in ANCHORS.items():
        available=[g for g in genes if g in a.var_names]
        values=a[:,available].X.toarray()
        z=(values-values.mean(axis=0))/np.maximum(values.std(axis=0),1e-8)
        a.obs["anchor_"+name]=z.mean(axis=1)
        x[name]=(available,values)
    return x


def lineage_partitions(a,protocol):
    a.obs["within_state"]="Undefined__unassigned"
    for key in ["within_r03","within_r10","within_seed43"]:
        a.obs[key]="Undefined__unassigned"
    records=[]
    for lineage in sorted(a.obs.lineage.unique()):
        if lineage=="Undefined":
            continue
        mask=(a.obs.lineage==lineage).to_numpy()
        sub=a[mask].copy()
        print("Within-lineage clustering:",lineage,sub.n_obs,flush=True)
        sc.pp.neighbors(sub,n_neighbors=min(protocol["primary_clustering"]["neighbors"],sub.n_obs-1),use_rep="X_scsurv",random_state=42)
        for resolution,key,seed in [(.6,"primary",42),(.3,"r03",42),(1.,"r10",42),(.6,"seed43",43)]:
            sc.tl.leiden(sub,resolution=resolution,key_added=key,random_state=seed,flavor="leidenalg",n_iterations=-1)
            target="within_state" if key=="primary" else "within_"+key
            a.obs.loc[mask,target]=lineage+"__W"+sub.obs[key].astype(str).to_numpy()
        for key in ["r03","r10","seed43"]:
            records.append({"lineage":lineage,"comparison":key,"n_cells":sub.n_obs,
                "primary_clusters":int(sub.obs.primary.nunique()),"comparison_clusters":int(sub.obs[key].nunique()),
                "ARI":float(adjusted_rand_score(sub.obs.primary,sub.obs[key]))})
    save_json(OUT / "within_lineage_clustering_sensitivity.json",records)


def state_metadata(a,key,anchors):
    rows=[]
    for state,frame in a.obs.groupby(key,observed=True):
        lineage=str(frame.lineage.iloc[0]);counts=frame.samples.value_counts()
        # Pandas categorical value_counts retains unused sample categories.
        counts=counts[counts>0]
        shares=counts/counts.sum()
        expected=EXPECTED.get(lineage)
        scores={name:float(frame["anchor_"+name].mean()) for name in ANCHORS}
        alt=max(scores,key=scores.get)
        mask=(a.obs[key]==state).to_numpy()
        genes,values=anchors[alt]
        detecting=int(((values[mask]>0).mean(axis=0)>=.3).sum())
        flag=bool(expected and alt!=expected and scores[alt]>=.8 and scores[alt]-scores[expected]>=.8 and scores[expected]<.2 and detecting>=2)
        rows.append({"state_id":str(state),"lineage":lineage,"n_cells":len(frame),"n_samples":int(len(counts)),
            "samples_with_3_cells":int((counts>=3).sum()),"largest_sample_fraction":float(shares.max()),
            "largest_sample":str(counts.index[0]),"effective_sample_number":float(1/(shares**2).sum()),
            "largest_cohort_fraction":float(frame.Cohort.value_counts(normalize=True).max()),
            "treatment_counts":frame["treatment.group"].value_counts().to_dict(),
            "identity_review_flag":flag,"expected_anchor":expected,"strongest_anchor":alt,
            "anchor_scores":scores,"alternative_anchor_genes_detected_in_30pct_cells":detecting,
            "identity_note":"Flag prompts manual review; no automatic reannotation or doublet call",
            "qc_5mad_fraction":float((frame.total_counts_5mad_flag|frame.n_genes_by_counts_5mad_flag).mean()) if "total_counts_5mad_flag" in frame else None})
    return rows


def paired_contrasts(frame,labels,state,values,min_cells=3):
    temporary=pd.DataFrame({"sample":frame.samples.to_numpy(),"case":labels==state,"value":values})
    grouped=temporary.groupby(["sample","case"],observed=True).value.agg(["mean","size"])
    rows=[]
    for sample in temporary["sample"].unique():
        if (sample,True) in grouped.index and (sample,False) in grouped.index:
            yes,no=grouped.loc[(sample,True)],grouped.loc[(sample,False)]
            if yes["size"]>=min_cells and no["size"]>=min_cells:
                rows.append({"sample":str(sample),"case_cells":int(yes["size"]),"other_cells":int(no["size"]),"difference":float(yes["mean"]-no["mean"])})
    return rows


def contrast_summary(pairs,sd):
    diff=np.array([r["difference"] for r in pairs])
    if len(diff)==0:
        return {"n_pairs":0,"median_effect_SD":None,"positive_sample_fraction":None,"p":None,"leave_one_sample_min_median_SD":None}
    p=float(wilcoxon(diff,alternative="greater",zero_method="wilcox").pvalue) if (diff!=0).any() else 1.
    return {"n_pairs":len(diff),"median_effect_SD":float(np.median(diff)/sd),
        "positive_sample_fraction":float((diff>0).mean()),"p":p,
        "leave_one_sample_min_median_SD":float(min(np.median(np.delete(diff,j))/sd for j in range(len(diff)))) if len(diff)>1 else None}


def evidence(a,key,panel_genes,metadata,protocol,program_map=None,include_pathways=True):
    meta={r["state_id"]:r for r in metadata}
    rows=[]
    extra={"Mal":["heldout_E2F","heldout_G2M"],"CAF":["heldout_ECM","heldout_TGFbeta"],"Endo.":["heldout_angiogenesis"]}
    for lineage in sorted(a.obs.lineage.unique()):
        cols=(PROGRAMS if program_map is None else program_map).get(lineage,[])+(extra.get(lineage,[]) if include_pathways else [])
        if not cols:
            continue
        mask=(a.obs.lineage==lineage).to_numpy()
        frame=a.obs.loc[mask].copy();labels=frame[key].to_numpy()
        for program in cols:
            genes=[g for g in panel_genes[program] if g in a.var_names]
            expr=a[mask,genes].X.toarray()
            scores=frame[program].to_numpy()
            sd=max(float(scores.std()),1e-8)
            for state in sorted(set(labels)):
                pairs=paired_contrasts(frame,labels,state,scores,protocol["min_cells_per_side_per_sample"])
                summary=contrast_summary(pairs,sd)
                if summary["n_pairs"]<protocol["min_paired_samples"]:
                    summary["p"]=None
                # Compute all gene and fixed-control jackknife contrasts together.
                sample_ids=frame.samples.to_numpy()
                diffs=np.vstack([expr[(sample_ids==p["sample"])&(labels==state)].mean(axis=0)
                                 -expr[(sample_ids==p["sample"])&(labels!=state)].mean(axis=0) for p in pairs]) if pairs else np.empty((0,len(genes)))
                gene_positive=[g for g,v in zip(genes,np.median(diffs,axis=0)) if v>0] if pairs else []
                loo_positive=[]
                if pairs and len(genes)>1:
                    score_diffs=np.array([p["difference"] for p in pairs])
                    control_diffs=diffs.mean(axis=1)-score_diffs
                    loo_diffs=(diffs.sum(axis=1,keepdims=True)-diffs)/(len(genes)-1)-control_diffs[:,None]
                    loo_positive=(np.median(loo_diffs,axis=0)>0).tolist()
                m=meta[str(state)]
                rows.append({"state_id":str(state),"lineage":lineage,"program":program,**summary,
                    "n_cells":m["n_cells"],"largest_sample_fraction":m["largest_sample_fraction"],
                    "identity_review_flag":m["identity_review_flag"],"genes_available":genes,
                    "genes_with_positive_median_sample_contrast":gene_positive,
                    "gene_direction_fraction":len(gene_positive)/len(genes),
                    "leave_one_gene_positive_fraction":float(np.mean(loo_positive)) if loo_positive else None,
                    "sample_contrasts":pairs})
    ix=[i for i,r in enumerate(rows) if r["p"] is not None]
    q=multipletests([rows[i]["p"] for i in ix],method="fdr_bh")[1] if ix else []
    for r in rows:
        r["q_BH"]=None
    for i,v in zip(ix,q):
        rows[i]["q_BH"]=float(v)
    for r in rows:
        reasons=[]
        for failed,reason in [
            (r["n_cells"]<protocol["min_state_cells"],"too_few_cells"),
            (r["largest_sample_fraction"]>protocol["max_single_sample_fraction"],"single_sample_dominance"),
            (r["n_pairs"]<protocol["min_paired_samples"],"insufficient_paired_samples"),
            (r["identity_review_flag"],"identity_review_required"),
            (r["median_effect_SD"] is None or r["median_effect_SD"]<protocol["min_median_sample_effect_in_lineage_SD"],"small_or_negative_effect"),
            (r["positive_sample_fraction"] is None or r["positive_sample_fraction"]<protocol["min_positive_sample_fraction"],"inconsistent_sample_direction"),
            (r["q_BH"] is None or r["q_BH"]>protocol["max_exploratory_BH_q"],"no_exploratory_FDR_support"),
            (len(r["genes_with_positive_median_sample_contrast"])<max(protocol["min_coordinated_genes"],math.ceil(protocol["min_coordinated_gene_fraction"]*len(r["genes_available"]))),"insufficient_coordinated_genes"),
            (r["leave_one_gene_positive_fraction"] is None or r["leave_one_gene_positive_fraction"]<protocol["min_leave_one_gene_positive_fraction"],"single_gene_sensitivity")]:
            if failed:
                reasons.append(reason)
        r["passes_exploratory_review"]=not reasons
        r["review_reasons"]=reasons
    return rows


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT / "fig").mkdir(exist_ok=True)
    protocol=get_json(ROOT / "data/state_review_protocol_v2.json")
    save_json(OUT / "frozen_review_protocol.json",protocol)
    a=sc.read_h5ad(OLD / "single_cell_states.h5ad")
    # MAD flags exist in the annotation artifact, not the v1 derived state object.
    annotation=sc.read_h5ad(OLD / "single_cell_annotation.h5ad",backed="r")
    for col in ["total_counts_5mad_flag","n_genes_by_counts_5mad_flag"]:
        a.obs[col]=annotation.obs.loc[a.obs_names,col].to_numpy()
    annotation.file.close()
    panels=get_json(ROOT / "data/marker_sets_v1.json")["sets"]
    panel_genes=prepare_external_panels(a,panels)
    anchors=add_identity_scores(a)
    old_meta=state_metadata(a,"state_id",anchors)
    save_json(OUT / "v1_state_review_metadata.json",old_meta)
    print("Reviewing v1 source-sample contrasts",flush=True)
    old_evidence=evidence(a,"state_id",panel_genes,old_meta,protocol)
    save_json(OUT / "v1_sample_paired_evidence.json",old_evidence)
    lineage_partitions(a,protocol)
    meta=state_metadata(a,"within_state",anchors)
    save_json(OUT / "v2_state_review_metadata.json",meta)
    print("Reviewing v2 source-sample contrasts",flush=True)
    reviewed=evidence(a,"within_state",panel_genes,meta,protocol)
    save_json(OUT / "v2_sample_paired_evidence.json",reviewed)
    a.obs.to_json(OUT / "cell_review_labels.json",orient="table",indent=2,force_ascii=False)
    # Scores and row-aligned matrices are sufficient; full expression is reused from v1.
    save_json(OUT / "review_manifest.json",{"n_cells":a.n_obs,"v1_states":len(old_meta),"v2_states":len(meta),
        "v1_program_pairs_passing":sum(r["passes_exploratory_review"] for r in old_evidence),
        "v2_program_pairs_passing":sum(r["passes_exploratory_review"] for r in reviewed),
        "n_identity_review_v1":sum(r["identity_review_flag"] for r in old_meta),
        "n_identity_review_v2":sum(r["identity_review_flag"] for r in meta),
        "protocol_sha256":hashlib.sha256((ROOT / "data/state_review_protocol_v2.json").read_bytes()).hexdigest(),
        "scope":"Exploratory cross-source-sample evidence; no survival outcomes used to define v2 states; all v1 artifacts preserved"})
    print("State review complete",flush=True)


if __name__=="__main__":
    main()
