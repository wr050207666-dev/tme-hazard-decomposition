"""Lenient marker-hint sensitivity and TCGA bulk marker coherence check.

Creates separate exploratory outputs; does not change the strict labels,
patient risk results, or any prior files.
"""
from pathlib import Path
import sys, json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".analysis_deps"))
import numpy as np, pandas as pd, scanpy as sc
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RECLUSTER=ROOT/"outputs/end/GSE115978_marker聚类重跑_20261123_v2"
OUT=ROOT/"outputs/end/宽松marker与TCGA对照_20261123"
MODEL=ROOT/"outputs/SKCM/SKCM_sc_after_scsurv.h5ad"
BULK=ROOT/"outputs/data_preparation_v2/bulk_common/bulk_annotation.h5ad"
PATIENTS=ROOT/"outputs/research_v1/patient_predictions.json"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=json.loads((RECLUSTER/"cluster_marker_sample_paired_evidence.json").read_text(encoding="utf-8"))
    strict=pd.read_csv(RECLUSTER/"cluster_marker_based_names.csv",encoding="utf-8-sig")
    # Explicitly permissive exploratory rule: at least one paired source sample,
    # positive median panel-score contrast, and at least one marker gene with a
    # positive median contrast. No p/q cutoff, minimum-cell rule, or replication claim.
    lenient=[]
    for r in rows:
        passes=(r.get("n_pairs",0)>=1 and (r.get("median_effect_SD") or 0)>0 and
                (r.get("gene_direction_fraction") or 0)>0 and len(r.get("genes_with_positive_median_sample_contrast",[]))>=1)
        if passes:
            lenient.append({"within_state":r["state_id"],"lineage":r["lineage"],"program":r["program"],
                "n_cells":r["n_cells"],"n_comparable_samples":r["n_pairs"],
                "median_sample_effect_in_lineage_SD":r["median_effect_SD"],
                "positive_sample_fraction":r["positive_sample_fraction"],"q_BH_original":r["q_BH"],
                "positive_marker_genes":r["genes_with_positive_median_sample_contrast"],
                "strict_protocol_pass":bool(r["passes_exploratory_review"]),
                "label":"宽松候选：有表达苗头，未通过严格审核" if not r["passes_exploratory_review"] else "严格版也支持"})
    ldf=pd.DataFrame(lenient)
    ldf.to_csv(OUT/"宽松marker候选_逐簇逐程序.csv",index=False,encoding="utf-8-sig")
    by_state={}
    for r in lenient:by_state.setdefault(r["within_state"],[]).append(r)
    summary=strict[["within_state","lineage","n_cells","review_status","candidate_program"]].copy()
    summary["宽松候选程序"] = summary.within_state.map(lambda s:"；".join(x["program"] for x in by_state.get(s,[])))
    summary["宽松候选数"] = summary.within_state.map(lambda s:len(by_state.get(s,[])))
    summary["宽松标签说明"] = np.where(summary["宽松候选数"]>0,"有苗头，供查看，不视为已确认","当前面板下未见正向苗头")
    summary.to_csv(OUT/"严格版与宽松版逐簇对照.csv",index=False,encoding="utf-8-sig")

    # TCGA bulk is used at patient level only; it has no cell IDs.
    cells=sc.read_h5ad(RECLUSTER/"GSE115978_marker_reclustered.h5ad",backed="r")
    model=sc.read_h5ad(MODEL,backed="r")
    if not cells.obs_names.equals(model.obs_names):raise ValueError("GSE and model cell order differs")
    pred=pd.read_json(PATIENTS,orient="table")
    patient_ids=pred.index.astype(str).tolist()
    weights=np.asarray(model.obsm["map2bulk"],dtype=float)
    model.file.close()
    if weights.shape!=(len(cells.obs_names),len(patient_ids)):
        raise ValueError(f"map2bulk dimensions {weights.shape} do not match cell/patient axes")
    bulk=sc.read_h5ad(BULK)
    if not set(patient_ids).issubset(set(bulk.obs_names.astype(str))):raise ValueError("Some patients missing from TCGA bulk expression")
    bulk=bulk[patient_ids,:]
    if list(bulk.obs_names.astype(str))!=patient_ids:raise ValueError("TCGA patient order mismatch")
    tgenes=["CD3D","CD3E","CD3G","TRAC","CD4","CD8A","CD8B"]
    bgenes=["CD79A","CD79B","CD19","MS4A1","CD22","MZB1","SDC1","PRDM1","CD38","XBP1"]
    allgenes=[g for g in dict.fromkeys(tgenes+bgenes) if g in bulk.var_names]
    x=bulk[:,allgenes].X
    x=x.toarray() if hasattr(x,"toarray") else np.asarray(x)
    expr=pd.DataFrame(x,index=patient_ids,columns=allgenes)
    bbar=expr.mean(axis=0); bdet=(expr>0).mean(axis=0)

    obs=cells.obs
    lineage=obs["lineage_marker_adjusted"].astype(str).to_numpy()
    tmask=np.isin(lineage,["T.CD4","T.CD8","T.cell"])
    bmask=lineage=="B.cell"
    candidate_ids=pd.read_csv(RECLUSTER/"45个T标签候选细胞_marker复算.csv",encoding="utf-8-sig")
    candidate_ids=candidate_ids.loc[candidate_ids["复算_MZB1_SDC1阳性且CD3D_CD3E阴性"].astype(bool),"cell_id"].astype(str)
    candmask=np.asarray(cells.obs_names.astype(str).isin(candidate_ids))
    derived={"T_cell_weight":weights[tmask,:].sum(axis=0),
             "B_cell_weight":weights[bmask,:].sum(axis=0),
             "plasma_like_candidate_weight":weights[candmask,:].sum(axis=0)}
    # Marker panel mean scores across patients, on the prepared log1p-normalized bulk matrix.
    t_use=[g for g in tgenes if g in expr.columns]
    b_use=[g for g in bgenes if g in expr.columns]
    tscore=expr[t_use].apply(lambda c:(c-c.mean())/(c.std(ddof=0) or 1)).mean(axis=1).to_numpy()
    bscore=expr[b_use].apply(lambda c:(c-c.mean())/(c.std(ddof=0) or 1)).mean(axis=1).to_numpy()
    bulk_scores=pd.DataFrame({"patient_id":patient_ids,"T_marker_panel_mean_z":tscore,"B_plasma_marker_panel_mean_z":bscore,
        **{k:v for k,v in derived.items()}})
    bulk_scores.to_csv(OUT/"TCGA_patient_level_marker_and_inferred_cell_weights.csv",index=False,encoding="utf-8-sig")
    marker_rows=[]
    for gene in allgenes:
        group="T_cell_marker" if gene in t_use else "B_or_plasma_marker"
        abundance="T_cell_weight" if gene in t_use else "plasma_like_candidate_weight" if gene in ["MZB1","SDC1","PRDM1","CD38","XBP1"] else "B_cell_weight"
        rho,p=spearmanr(derived[abundance],expr[gene].to_numpy())
        marker_rows.append({"gene":gene,"group":group,"mean_bulk_log1p_norm":float(bbar[gene]),
            "bulk_sample_detection_fraction":float(bdet[gene]),"correlated_inferred_component":abundance,
            "spearman_rho":float(rho),"p_value":float(p)})
    q=multipletests([x["p_value"] for x in marker_rows],method="fdr_bh")[1]
    for r,qv in zip(marker_rows,q):r["q_BH"]=float(qv)
    mdf=pd.DataFrame(marker_rows).sort_values(["group","mean_bulk_log1p_norm"],ascending=[True,False])
    mdf.to_csv(OUT/"TCGA_Tcell_B_plasma_markers_expression_and_concordance.csv",index=False,encoding="utf-8-sig")
    panel_rows=[]
    for component,score in [("T_cell_weight",tscore),("B_cell_weight",bscore)]:
        rho,p=spearmanr(derived[component],score)
        panel_rows.append({"inferred_component":component,"bulk_marker_panel":"T-cell" if component.startswith("T") else "B/plasma",
                           "n_patients":len(patient_ids),"spearman_rho":float(rho),"p_value":float(p)})
    q=multipletests([x["p_value"] for x in panel_rows],method="fdr_bh")[1]
    for r,qv in zip(panel_rows,q):r["q_BH"]=float(qv)
    pd.DataFrame(panel_rows).to_csv(OUT/"TCGA_patient_panel_concordance.csv",index=False,encoding="utf-8-sig")

    # Scatterplot shows patient-level bulk consistency; it is not cell-level validation.
    fig,ax=plt.subplots(figsize=(6.5,5))
    ax.scatter(derived["T_cell_weight"],tscore,s=17,alpha=.7,color="#4477AA")
    rho,p=spearmanr(derived["T_cell_weight"],tscore)
    ax.set_xlabel("scSurv-inferred T-cell weight across GSE reference")
    ax.set_ylabel("TCGA-SKCM T-marker panel score (mean gene z-score)")
    ax.set_title(f"423 patients: T-cell marker coherence (Spearman ρ={rho:.2f}, p={p:.2g})")
    fig.tight_layout();fig.savefig(OUT/"TCGA_T_marker_patient_coherence.png",dpi=180);plt.close(fig)

    unresolved_hint=int(((summary.review_status=="unresolved")&(summary["宽松候选数"]>0)).sum())
    unresolved_none=int(((summary.review_status=="unresolved")&(summary["宽松候选数"]==0)).sum())
    report={"lenient_rule":"At least one sample-paired comparison; positive median panel-score contrast; and at least one marker gene with positive median contrast. No q cutoff, minimum cell count, or external validation claim.",
        "lenient_candidate_rows":len(lenient),"clusters_with_any_lenient_hint":len(by_state),
        "strict_clusters_supported":int((strict.review_status=="marker_supported_exploratory_candidate").sum()),
        "strict_unresolved_clusters":int((strict.review_status=="unresolved").sum()),
        "strict_unresolved_clusters_with_lenient_hint":unresolved_hint,
        "strict_unresolved_clusters_still_without_hint":unresolved_none,
        "TCGA_scope":"423 patients; bulk-level gene expression is compared with patient-level inferred cell weights. No single cell exists in the bulk matrix; this cannot validate an individual cell's label.",
        "patients":len(patient_ids),"T_marker_genes_used":t_use,"B_plasma_marker_genes_used":b_use,
        "bulk_transform":"bulk_annotation.h5ad, per-sample total 10,000 then log1p",
        "TCGA_panel_correlations":panel_rows,
        "highest_mean_T_marker_in_bulk":{"gene":str(mdf[mdf.group=="T_cell_marker"].iloc[0].gene),"mean_log1p_norm":float(mdf[mdf.group=="T_cell_marker"].iloc[0].mean_bulk_log1p_norm)},
        "patient_outcomes_used":False,"original_labels_changed":False}
    (OUT/"结果口径与限制.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"README.md").write_text(f"""# 宽松 marker 候选与 TCGA 对照\n\n本目录是单独的探索版，不覆盖严格 marker 结果。\n\n“有苗头”口径：至少有 1 个来源样本可配对比较，面板平均表达差方向为正，且面板至少 1 个基因在样本中位差方向为正；不要求多重校正通过，也不要求多个样本都一致。原来 46 个严格证据不足的簇中，{unresolved_hint} 个出现这种宽松苗头，{unresolved_none} 个仍没有；这些只作为候选线索，不能说分类确认。\n\nTCGA 检查使用 423 位患者的 bulk 表达。比较患者层面的 scSurv 推断 T 细胞/B 细胞权重与 TCGA bulk 的 CD3D/E/G、TRAC、CD4、CD8A/B 等基因表达。T细胞权重与T marker综合分数相关系数为 {panel_rows[0]['spearman_rho']:.3f}；B细胞权重与B/浆细胞marker综合分数相关系数为 {panel_rows[1]['spearman_rho']:.3f}。bulk 是整块肿瘤的混合表达，没有单细胞条码，所以不能逐个检查 GSE 细胞是否分对；这也不是独立验证，因为 scSurv 的反卷积本身用到了这些 TCGA bulk 表达。\n\n本次 TCGA marker 面板中，平均标准化表达最高的是 {mdf[mdf.group=='T_cell_marker'].iloc[0].gene}，但不同基因的数值不能单独当作细胞分类准确率。\n\n查看：`严格版与宽松版逐簇对照.csv`、`TCGA_Tcell_B_plasma_markers_expression_and_concordance.csv`、`TCGA_patient_panel_concordance.csv` 和 `TCGA_T_marker_patient_coherence.png`。\n""",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
