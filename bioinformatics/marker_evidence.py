"""Utilities for the original sample-paired marker review."""
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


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


