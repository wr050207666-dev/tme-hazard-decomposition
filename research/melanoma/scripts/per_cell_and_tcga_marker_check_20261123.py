"""Per-cell GSE marker audit and patient-level TCGA T-marker comparison.

Produces descriptive evidence only. It does not calculate an accuracy against
ground truth, and it does not modify the clustering or patient risk outputs.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".analysis_deps"))
import numpy as np,pandas as pd,scanpy as sc
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RECLUSTER=ROOT/"outputs/end/GSE115978_marker聚类重跑_20261123_v2"
TCGA_CHECK=ROOT/"outputs/end/宽松marker与TCGA对照_20261123"
OUT=ROOT/"outputs/end/逐细胞marker与TCGA核对_20261123"
MODEL=ROOT/"outputs/SKCM/SKCM_sc_after_scsurv.h5ad"
BULK=ROOT/"outputs/data_preparation_v2/bulk_common/bulk_annotation.h5ad"
PATIENTS=ROOT/"outputs/research_v1/patient_predictions.json"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    a=sc.read_h5ad(RECLUSTER/"GSE115978_marker_reclustered.h5ad")
    nk=[g for g in ["NKG7","GNLY","PRF1"] if g in a.var_names]
    if len(nk)>=2:sc.tl.score_genes(a,nk,score_name="anchor_NK",random_state=42,use_raw=False)
    score_map={"T":"anchor_T","B":"anchor_B","Myeloid":"anchor_Myeloid","Fibroblast":"anchor_Fibroblast",
               "Endothelial":"anchor_Endothelial","Melanocytic":"anchor_Melanocytic","Plasma_candidate":"anchor_Plasma_candidate",
               "NK":"anchor_NK"}
    present={label:col for label,col in score_map.items() if col in a.obs}
    scores=a.obs[[present[k] for k in present]].copy()
    scores.columns=list(present.keys())
    top_class=scores.idxmax(axis=1)
    top_class[scores.max(axis=1)<=0]="No_positive_panel_score"
    obs=a.obs
    original=obs.original_lineage.astype(str)
    revised=obs.lineage_marker_adjusted.astype(str)
    expected={"B.cell":["B","Plasma_candidate"],"CAF":["Fibroblast"],"Endo.":["Endothelial"],
              "Macrophage":["Myeloid"],"Mal":["Melanocytic"],"NK":["NK"],
              "T.CD4":["T"],"T.CD8":["T"],"T.cell":["T"]}
    marker_related=np.zeros(len(a.obs_names),dtype=bool)
    b_ids=pd.read_csv(RECLUSTER/"45个T标签候选细胞_marker复算.csv",encoding="utf-8-sig")
    b_ids=b_ids.loc[b_ids["复算_MZB1_SDC1阳性且CD3D_CD3E阴性"].astype(bool),"cell_id"].astype(str)
    marker_related=a.obs_names.astype(str).isin(b_ids)
    marker_match=np.array([(c in expected.get(l,[])) if l in expected else False for c,l in zip(top_class,revised)],dtype=bool)

    tgenes=[g for g in ["CD3D","CD3E","CD3G","TRAC","CD4","CD8A","CD8B"] if g in a.var_names]
    X=a[:,tgenes].X
    X=X.toarray() if hasattr(X,"toarray") else np.asarray(X)
    tm=pd.DataFrame(X,index=a.obs_names.astype(str),columns=tgenes)
    cell=pd.DataFrame({"cell_id":a.obs_names.astype(str),"source_sample":obs.samples.astype(str).to_numpy(),
        "原始GSE标签":original.to_numpy(),"marker修订后大类":revised.to_numpy(),
        "within_lineage_Leiden簇":obs.within_marker_primary.astype(str).to_numpy(),
        "整体Leiden_r0.5":obs["global_leiden_0.5"].astype(str).to_numpy(),
        "marker分数最高的面板":top_class.to_numpy(),"marker面板是否与大类相符_仅描述":marker_match,
        "是否属于T转浆细胞样候选39个":marker_related})
    for g in tgenes:cell[g+"_log1p"]=tm[g].to_numpy();cell[g+"_检出"]=(tm[g].to_numpy()>0)
    cell["T细胞marker中表达最高的基因"]=[(tgenes[int(i)] if v>0 else "均未检出") for i,v in zip(np.argmax(X,axis=1),X.max(axis=1))]
    cell["T细胞marker最高_log1p"] = X.max(axis=1)
    cell.to_csv(OUT/"GSE115978_7186个细胞逐细胞marker核对.csv",index=False,encoding="utf-8-sig")
    tcell=cell[cell["marker修订后大类"].isin(["T.CD4","T.CD8","T.cell"])].copy()
    top_rows=[]
    for label,group in [("全部T细胞",tcell)]+[(k,v) for k,v in tcell.groupby("marker修订后大类")]:
        counts=group["T细胞marker中表达最高的基因"].value_counts()
        for gene,n in counts.items():top_rows.append({"T细胞组":label,"最高表达Tmarker":gene,"细胞数":int(n),"组内比例":float(n/len(group))})
    pd.DataFrame(top_rows).to_csv(OUT/"GSE_T细胞各组最高表达Tmarker统计.csv",index=False,encoding="utf-8-sig")
    no_cd3=tcell[(tcell["marker修订后大类"]=="T.cell")&(~tcell["CD3D_检出"])&(~tcell["CD3E_检出"])]
    no_cd3.to_csv(OUT/"Tcell大类中CD3D_E均未检出_逐细胞待复核.csv",index=False,encoding="utf-8-sig")

    # Summaries: direct detection of expected lineage markers, plus marker-leading panel.
    broad_rows=[]
    relevant={"T.CD4":["CD3D","CD3E","CD4"],"T.CD8":["CD3D","CD3E","CD8A","CD8B"],
              "T.cell":["CD3D","CD3E"],"B.cell":["CD79A","CD79B","CD19","MS4A1","CD22"],
              "CAF":["COL1A1","COL1A2","DCN","LUM"],"Endo.":["PECAM1","VWF","CDH5"],
              "Macrophage":["LST1","TYROBP","AIF1","CD68"],"Mal":["MLANA","PMEL","MITF","TYR"],
              "NK":["NKG7","GNLY","PRF1"]}
    for lin,group in cell.groupby("marker修订后大类",sort=True):
        gene_list=[g for g in relevant.get(lin,[]) if g in a.var_names]
        vals=a[cell.loc[group.index,"cell_id"].to_list(),gene_list].X if gene_list else np.zeros((len(group),0))
        vals=vals.toarray() if hasattr(vals,"toarray") else np.asarray(vals)
        if len(gene_list):
            detected=(vals>0).mean(axis=0)
            detection_summary={g:float(v) for g,v in zip(gene_list,detected)}
            cells_any=int((vals>0).any(axis=1).sum())
        else:detection_summary={};cells_any=0
        broad_rows.append({"marker修订后大类":lin,"细胞数":len(group),
            "表达面板中至少一个对应marker的细胞数":cells_any,
            "占该类比例":cells_any/len(group) if len(group) else None,
            "各marker检出率":json.dumps(detection_summary,ensure_ascii=False),
            "marker最高面板与预期相符比例_非准确率":float(group["marker面板是否与大类相符_仅描述"].mean())})
    pd.DataFrame(broad_rows).to_csv(OUT/"按修订大类汇总的marker检出.csv",index=False,encoding="utf-8-sig")
    pd.crosstab(cell["marker修订后大类"],cell["marker分数最高的面板"]).to_csv(OUT/"修订大类_vs_marker最高面板_描述性对照.csv",encoding="utf-8-sig")

    # TCGA bulk patient-level table: T-marker values and per-patient highest gene.
    pred=pd.read_json(PATIENTS,orient="table");patient_ids=pred.index.astype(str).tolist()
    model=sc.read_h5ad(MODEL,backed="r")
    if not model.obs_names.equals(a.obs_names):raise ValueError("cell/model rows are not aligned")
    W=np.asarray(model.obsm["map2bulk"],dtype=float);model.file.close()
    if W.shape[1]!=len(patient_ids):raise ValueError("patient axis does not align to patient prediction table")
    tmask=revised.isin(["T.CD4","T.CD8","T.cell"]).to_numpy()
    t_weight=W[tmask].sum(axis=0)
    bulk=sc.read_h5ad(BULK)
    bulk=bulk[patient_ids,:]
    tgenes_bulk=[g for g in ["CD3D","CD3E","CD3G","TRAC","CD4","CD8A","CD8B"] if g in bulk.var_names]
    bx=bulk[:,tgenes_bulk].X
    bx=bx.toarray() if hasattr(bx,"toarray") else np.asarray(bx)
    bdf=pd.DataFrame(bx,index=patient_ids,columns=tgenes_bulk)
    top_i=np.argmax(bx,axis=1)
    patient=pd.DataFrame({"patient_id":patient_ids,"scSurv推断T细胞权重":t_weight,
        "TCGA_Tmarker表达最高基因":[tgenes_bulk[i] if bx[row,i]>0 else "均未检出" for row,i in enumerate(top_i)],
        "最高Tmarker_log1p":[float(x) for x in bx.max(axis=1)]})
    for g in tgenes_bulk:patient[g+"_log1p_norm"] = bdf[g].to_numpy()
    patient.to_csv(OUT/"TCGA_423位患者逐患者Tmarker核对.csv",index=False,encoding="utf-8-sig")
    gene_summary=pd.DataFrame({"gene":tgenes_bulk,"平均log1p标准化表达":[float(bdf[g].mean()) for g in tgenes_bulk],
        "检出患者比例":[float((bdf[g]>0).mean()) for g in tgenes_bulk],
        "成为患者内最高Tmarker的患者数":[int((patient["TCGA_Tmarker表达最高基因"]==g).sum()) for g in tgenes_bulk]})
    gene_summary=gene_summary.sort_values("平均log1p标准化表达",ascending=False)
    gene_summary.to_csv(OUT/"TCGA_Tmarker基因表达排序.csv",index=False,encoding="utf-8-sig")
    cors=[]
    for g in tgenes_bulk:
        rho,p=spearmanr(t_weight,bdf[g].to_numpy())
        cors.append({"gene":g,"mean_log1p_norm":float(bdf[g].mean()),"detect_fraction":float((bdf[g]>0).mean()),
                     "corr_with_inferred_T_weight_rho":float(rho),"p_value":float(p)})
    pd.DataFrame(cors).to_csv(OUT/"TCGA_Tmarker与推断T细胞权重相关.csv",index=False,encoding="utf-8-sig")

    summary={"GSE_cells":int(len(cell)),"per_cell_marker_rows_saved":True,
        "per_cell_match_is_accuracy":False,"TCGA_patients":len(patient_ids),"TCGA_has_individual_cells":False,
        "top_T_marker_by_TCGA_cohort_mean":gene_summary.iloc[0].to_dict(),
        "TCGA_mean_expression_note":"Compared log1p normalized expression; different genes have different baselines, so the top gene alone is not a cell-type accuracy measure.",
        "within_cell_check":"GSE115978 only: each cell's marker panel scores and T-marker expression are compared with its original/revised cluster label.",
        "TCGA_check":"Patient-level internal coherence of deconvolution-inferred T-cell weight with TCGA bulk T-marker expression; TCGA expression contributed to deconvolution, so this is not independent validation.",
        "accuracy_claim":False,"original_results_modified":False}
    (OUT/"核对范围与限制.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"README.md").write_text("""# 逐细胞 marker 与 TCGA T-cell 对照\n\n此处保存每个 GSE115978 细胞的原标签、新标签、Leiden簇、marker面板最高分、CD3D/E/G、TRAC、CD4、CD8A/B表达和检出情况。可查每个细胞的 T marker 哪个表达最高。逐细胞结果是表达线索，不是正确率：marker面板与聚类来自同一份单细胞表达数据，没有独立真值。\n\n本次复核发现：T.CD4组的CD4在所有细胞中检出，CD3D、CD3E检出率约88%和86%；T.CD8组CD8A约97%、CD8B约77%，CD3D/E各约88%。较宽的T.cell组有51个细胞CD3D和CD3E都未检出，已单独列出待复核；这可能是低表达/检测缺失，也可能提示标签需再检查，不能仅凭未检出就判为错。CD8 T细胞的最高身份面板经常是NK面板，因为两类共享细胞毒相关表达；所以“最高面板”不是分类准确率。\n\nTCGA部分是423位患者逐患者的bulk表达。列出每位患者的T marker表达最高基因，并检查其与模型推断T细胞权重是否一致。TCGA bulk没有细胞条码，不能给每个GSE细胞指定一个TCGA表达值；而且模型反卷积使用了TCGA表达，因此该对照属于内部一致性检查。\n\n本次TCGA T-marker面板中，按跨患者平均log1p标准化表达排序，CD4最高；在377/423位患者中，它也是该面板内数值最高的基因。这只能描述表达量，不能单独证明哪种标签正确。\n""",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
