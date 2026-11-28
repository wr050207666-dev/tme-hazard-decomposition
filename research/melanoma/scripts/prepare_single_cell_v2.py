"""Proposal 7.1 only: explicit GSE115978 preparation, no model fitting.

Rebuilds from the published count matrix, never from a trained latent object.
QC source metrics and metrics recomputed on released features stay separate.
"""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy import sparse
import scanpy as sc
from anndata import AnnData
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/data_preparation_v2/single_cell"
SOURCE=ROOT / "data/research_sources"
RAW=ROOT / "data/GSE115978/GSE115978_counts.csv.gz"
META=ROOT / "data/GSE115978/GSE115978_cell.annotations.csv.gz"
ARTICLE=SOURCE / "gse115978_original_article.pdf"
ARTICLE_URL="https://shaleklab.com/wp-content/uploads/2024/03/1-s2.0-S0092867418311784-main.pdf"
PARAMS={"source_detected_gene_min":1700,"gene_min_cells":3,"annotation_target_sum":10000,
        "hvg_n":5000,"hvg_flavor":"seurat","hvg_batch_key":"samples","mad_flag_multiplier":5}
CANONICAL_MT=["MT-ATP6","MT-ATP8","MT-CO1","MT-CO2","MT-CO3","MT-CYB","MT-ND1","MT-ND2","MT-ND3","MT-ND4","MT-ND4L","MT-ND5","MT-ND6","MT-RNR1","MT-RNR2"]
MT_ALIASES=["MTCO1","MTCO2","MTCO3","MTND1","MTND2","MTND3","MTND4","MTND4L","MTND5","MTND6","MTATP6","MTATP8","MTCYB","COX1","COX2","COX3","ATP6","ATP8","ND1","ND2","ND3","ND4","ND4L","ND5","ND6","CYTB","RNR1","RNR2"]

def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()

def scope():
    doc=next(ROOT.glob("*.docx"))
    with ZipFile(doc) as z: root=ET.fromstring(z.read("word/document.xml"))
    ns={"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    lines=["".join(t.text or "" for t in p.findall(".//w:t",ns)) for p in root.findall(".//w:p",ns)]
    first=next(i for i,t in enumerate(lines) if t.startswith("7.1"))
    end=next(i for i,t in enumerate(lines[first+1:],first+1) if t.startswith("7.2"))
    return {"document":doc.name,"sha256":digest(doc),"section":"7.1","paragraphs":lines[first:end],
            "this_step":"Single-cell preparation only. TCGA and cross-dataset model input preparation are subsequent steps.",
            "parameters":PARAMS,"parameter_origin":"1700 applies to the publication's source metric. min_cells=3 is an explicit project preparation choice, not the paper's expression-Ep filter; not chosen using survival outcomes.",
            "no_training":True}

def load_counts():
    chunks=[];genes=[];cells=None
    for n,chunk in enumerate(pd.read_csv(RAW,index_col=0,chunksize=256)):
        if cells is None: cells=chunk.columns.astype(str)
        elif not chunk.columns.astype(str).equals(cells): raise ValueError("Raw cell order changed between chunks")
        x=chunk.to_numpy(dtype=np.float64)
        if not np.isfinite(x).all() or (x<0).any() or not (x==np.floor(x)).all(): raise ValueError("Invalid raw counts")
        xf=x.astype(np.float32)
        if not np.array_equal(x,xf): raise ValueError("Counts cannot be exactly represented as float32")
        chunks.append(sparse.csr_matrix(xf));genes.extend(chunk.index.astype(str))
        if n%25==0: print(f"Raw genes read: {len(genes)}",flush=True)
    genes=pd.Index(genes)
    if not genes.is_unique or not cells.is_unique: raise ValueError("Duplicate raw feature/cell IDs")
    return sparse.vstack(chunks,format="csr").T.tocsr(),cells,genes

def flags(qc):
    for key in ["matrix_total_counts","matrix_detected_genes"]:
        lv=np.log10(qc[key].clip(lower=1))
        med=lv.groupby(qc.samples,observed=True).transform("median")
        dev=(lv-med).abs();mad=dev.groupby(qc.samples,observed=True).transform("median")
        qc[key+"_5mad_flag"]=dev>PARAMS["mad_flag_multiplier"]*mad.clip(lower=1e-6)
    qc["outlier_review_flag"]=qc.matrix_total_counts_5mad_flag|qc.matrix_detected_genes_5mad_flag

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    save("progress.json",{"phase":"reading_counts"})
    contract=scope();save("scope_and_parameters.json",contract)
    x,cells,genes=load_counts()
    meta=pd.read_csv(META,index_col=0)
    if not meta.index.is_unique or set(meta.index)!=set(cells): raise ValueError("Annotation/raw IDs do not match exactly")
    q=meta.reindex(cells).copy()
    q["source_detected_genes"]=pd.to_numeric(q["no.of.genes"],errors="raise")
    q["source_read_count"]=pd.to_numeric(q["no.of.reads"],errors="raise")
    q["matrix_total_counts"]=np.asarray(x.sum(axis=1,dtype=np.float64)).ravel()
    q["matrix_detected_genes"]=np.diff(x.indptr)
    q["source_gene_count_compatible"]=q.source_detected_genes>=PARAMS["source_detected_gene_min"]
    q["matrix_lt1700_review_only"]=q.matrix_detected_genes<PARAMS["source_detected_gene_min"]
    q["positive_library"]=q.matrix_total_counts>0
    q["positive_detected_genes"]=q.matrix_detected_genes>0
    q["keep_cell"]=q.source_gene_count_compatible&q.positive_library&q.positive_detected_genes
    q["decision_reason"]="retain_source_gene_criterion_and_nonempty_released_counts"
    q.loc[~q.source_gene_count_compatible,"decision_reason"]="exclude_source_detected_genes_below_1700"
    q.loc[~q.positive_library|~q.positive_detected_genes,"decision_reason"]="exclude_empty_released_library"
    flags(q)
    upper=genes.str.upper();mt_mask=upper.str.startswith("MT-")
    aliases=[g for g in MT_ALIASES if g in set(upper)]
    # Alias candidates require disambiguation, not automatic inclusion as mt genes.
    available=bool(mt_mask.any())
    q["pct_counts_mt"]=np.asarray(x[:,mt_mask].sum(axis=1)).ravel()*100/q.matrix_total_counts if available else np.nan
    q["mt_qc_available"]=available
    q["source_minus_matrix_detected_genes"]=q.source_detected_genes-q.matrix_detected_genes
    q.to_csv(OUT / "cell_qc_decisions.csv",encoding="utf-8-sig",index_label="cell_id")
    for key,name in [("samples","sample_qc_summary.csv"),("cell.types","celltype_qc_summary.csv")]:
        group=q.groupby(key,observed=True,dropna=False)
        table=group.agg(cells_before=("keep_cell","size"),cells_after=("keep_cell","sum"),
            median_matrix_genes=("matrix_detected_genes","median"),median_total_counts=("matrix_total_counts","median"),
            review_flags=("outlier_review_flag","sum"),matrix_lt1700=("matrix_lt1700_review_only","sum"))
        table["cells_excluded"]=table.cells_before-table.cells_after
        table.to_csv(OUT/name,encoding="utf-8-sig")
    keep=q.keep_cell.to_numpy();xx=x[keep].copy()
    detection=np.asarray((xx>0).sum(axis=0)).ravel()
    gene_keep=detection>=PARAMS["gene_min_cells"]
    ledger=pd.DataFrame({"n_cells_detected_after_cell_qc":detection,"keep_gene":gene_keep},index=genes)
    ledger["decision_reason"]=np.where(gene_keep,"retain_detected_in_at_least_3_cells","exclude_detected_in_fewer_than_3_cells")
    a=AnnData(xx[:,gene_keep].copy(),obs=q.loc[q.keep_cell].copy(),var=ledger.loc[gene_keep].copy())
    sample_levels=sorted(a.obs.samples.unique())
    a.obsm["batch_onehot"]=np.column_stack([a.obs.samples.eq(s).to_numpy() for s in sample_levels]).astype(np.float32)
    a.uns["batch_sample_levels"]=sample_levels
    a.uns["preparation_version"]="data_preparation_v2/single_cell"
    a.uns["expression_scale"]="Published RSEM counts; integer-valued supplied matrix; not 10x UMI"
    a.uns["QC_limitations"]="MT fraction unavailable when no mitochondrial features. Source housekeeping criterion documented but not independently recomputed. MAD flags are not doublet calls."
    a.uns["source_detected_gene_min"]=PARAMS["source_detected_gene_min"]
    a.uns["gene_filter_min_cells"]=PARAMS["gene_min_cells"]
    a.uns["purpose"]="Candidate count input for subsequent common-gene alignment; no pretrained latent or coefficients attached"
    print(f"Counts after explicit QC: {a.shape}",flush=True)
    a.write_h5ad(OUT / "single_cell_counts.h5ad",compression="gzip")
    sc.pp.normalize_total(a,target_sum=PARAMS["annotation_target_sum"]);sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a,n_top_genes=PARAMS["hvg_n"],batch_key=PARAMS["hvg_batch_key"],flavor=PARAMS["hvg_flavor"])
    a.uns["expression_scale"]="natural log1p library normalized; target_sum=10000 on post-filter genes"
    a.uns["purpose"]="Annotation and batch-aware HVG candidate selection only; not count-reconstruction input"
    a.write_h5ad(OUT / "single_cell_annotation.h5ad",compression="gzip")
    hvg=set(a.var_names[a.var.highly_variable]);ledger["batch_aware_HVG"]=ledger.index.isin(hvg)
    ledger.to_csv(OUT / "gene_filter_decisions.csv",encoding="utf-8-sig",index_label="gene")
    pd.Series(a.var_names[a.var.highly_variable],name="gene").to_csv(OUT / "hvg_5000.csv",index=False)
    panels=json.loads((ROOT / "data/marker_sets_v1.json").read_text(encoding="utf8"))
    coverage=[];full=set(genes);filtered=set(a.var_names)
    for panel in panels["sets"]:
        coverage.append({"panel":panel["id"],"role":panel["role"],"genes":panel["genes"],
            "present_released_matrix":[g for g in panel["genes"] if g in full],
            "missing_released_matrix":[g for g in panel["genes"] if g not in full],
            "removed_by_low_expression_rule":[g for g in panel["genes"] if g in full and g not in filtered],
            "present_annotation":[g for g in panel["genes"] if g in filtered],
            "present_HVG":[g for g in panel["genes"] if g in hvg],
            "note":"Candidate panel coverage, not biological state validation; examine annotation genes beyond HVGs"})
    save("marker_coverage.json",coverage)
    mt={"canonical_symbols_checked":CANONICAL_MT,"aliases_checked":MT_ALIASES,
        "canonical_present":[g for g in CANONICAL_MT if g in set(upper)],"alias_candidates_present":aliases,
        "MT_prefix_features":genes[mt_mask].tolist(),"fraction_available":available,
        "status":"Unavailable in released matrix; do not report zero or QC pass" if not available else "Computed from MT-prefix features",
        "original_methods":"The inspected original scRNA-seq cohort-processing section specifies detected genes and housekeeping expression, not a mitochondrial-percentage threshold. This does not establish that no upstream mitochondrial processing occurred."}
    save("mitochondrial_audit.json",mt)
    source={"article_title":"A Cancer Cell Program Promotes T Cell Exclusion and Resistance to Checkpoint Blockade",
        "doi":"10.1016/j.cell.2018.09.006","url":ARTICLE_URL,"local_pdf":str(ARTICLE.relative_to(ROOT)),
        "sha256":digest(ARTICLE),"PDF_page_1based":19,"printed_page":"e5",
        "section":"QUANTIFICATION AND STATISTICAL ANALYSIS / scRNA-seq cohort processing",
        "upstream_cell_rules":{"detected_genes_min":1700,"mean_housekeeping_expression_min":3,
            "expression_definition":"E=log2(TPM/10+1)","source_gene_metric":"Genes with at least one mapped read"},
        "upstream_gene_rule":"Average expression Ep threshold 4, conditional on analysis subset and cell type; not equivalent to min_cells=3.",
        "replication_status":"Original criteria located. Source no.of.genes checked; housekeeping expression and mapped-read detections cannot be reconstructed independently from supplied rounded/released count table alone.",
        "metric_discrepancy":"Every source no.of.genes exceeds recomputed positive-count genes; cause not established; do not silently substitute metrics.",
        "access_history":["PMC/GEO live article pages challenged automated access", "Europe PMC fullTextXML returned HTTP 500", "Author laboratory PDF successfully downloaded and title/methods verified"]}
    save("original_QC_source.json",source)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    axes[0].scatter(q.source_detected_genes,q.matrix_detected_genes,s=3,alpha=.3)
    lim=[min(q.source_detected_genes.min(),q.matrix_detected_genes.min()),max(q.source_detected_genes.max(),q.matrix_detected_genes.max())]
    axes[0].plot(lim,lim,color="grey",ls="--");axes[0].axhline(1700,color="#e45756",ls=":");axes[0].axvline(1700,color="#e45756",ls=":")
    axes[0].set_xlabel("Published detected-gene annotation");axes[0].set_ylabel("Positive genes in released count matrix")
    axes[0].set_title("Different metrics: do not substitute")
    for flag,color,label in [(False,"#4c78a8","No 5-MAD flag"),(True,"#e45756","Review flag; not auto-excluded")]:
        part=q.loc[q.outlier_review_flag==flag]
        axes[1].scatter(part.matrix_total_counts,part.matrix_detected_genes,s=4,alpha=.35,color=color,label=label)
    axes[1].set_xscale("log");axes[1].set_xlabel("Total supplied counts");axes[1].set_ylabel("Positive genes");axes[1].legend(fontsize=7)
    axes[1].set_title("Within-sample QC review flags")
    n=q.groupby("samples",observed=True).size().sort_values()
    axes[2].barh(n.index,n.values);axes[2].tick_params(axis="y",labelsize=6)
    axes[2].set_xlabel("Released cells");axes[2].set_title("Source samples, not assumed donors")
    fig.tight_layout();fig.savefig(OUT / "single_cell_QC_review.png",dpi=150);plt.close(fig)
    historical=sc.read_h5ad(ROOT / "outputs/SKCM/GSE115978_prepared.h5ad",backed="r")
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"parameters":PARAMS,
        "n_cells_before":len(q),"n_cells_after":a.n_obs,"n_cells_excluded":int((~keep).sum()),
        "genes_before":len(genes),"genes_after":a.n_vars,"genes_excluded":int((~gene_keep).sum()),
        "n_source_samples":len(sample_levels),"hvg_count":int(a.var.highly_variable.sum()),
        "n_source_gene_metric_below1700":int((~q.source_gene_count_compatible).sum()),
        "n_matrix_gene_metric_below1700_review_only":int(q.matrix_lt1700_review_only.sum()),
        "n_gene_metric_discrepancies":int((q.source_detected_genes!=q.matrix_detected_genes).sum()),
        "n_metadata_read_count_equals_count_sum":int((q.source_read_count==q.matrix_total_counts).sum()),
        "n_MAD_review_flags":int(q.outlier_review_flag.sum()),"mitochondrial_fraction_available":available,
        "housekeeping_QC_recomputed":False,"original_QC_methods_located":True,
        "same_cell_order_as_historical":a.obs_names.equals(historical.obs_names),
        "historical_model_gene_overlap_with_new_HVG":len(set(historical.var_names)&hvg),
        "historical_artifacts_overwritten":False,"latent_or_risk_copied":False,
        "status":"Single-cell preparation outputs generated; QC remains partial due to unavailable MT and unrecomputed housekeeping. Not authorization/evidence to call all data QC passed.",
        "next_in_proposal":"TCGA expression/clinical input review and common-gene alignment; no model training in this script",
        "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in [RAW,META,ARTICLE,ROOT / "data/marker_sets_v1.json",Path(__file__)]}}
    historical.file.close();save("preparation_manifest.json",manifest)
    save("progress.json",{"phase":"complete_single_cell_preparation","all_data_preparation_passed":False})
    lines=["# 数据准备第 1 步：GSE115978 单细胞", "", "依据：原方案 7.1 与用户重申的数据准备要求。本轮只处理单细胞准备，尚未推进反卷积、Cox、状态命名或患者分型。", "",
        "## 1 先修正来源与筛选依据", "", "已从原作者实验室取得原论文 PDF，核对第 19 页（印刷页 e5）的 scRNA-seq cohort processing。原研究细胞筛选包含检测基因数至少 1700，以及 housekeeping 平均表达 E 至少 3，E 定义为 log2(TPM/10+1)。这不是 10x UMI 数据的通用 200 基因阈值。来源与哈希见 original_QC_source.json。", "",
        f"原注释 no.of.genes 全部达到 1700，但发布计数矩阵重算有 {manifest['n_matrix_gene_metric_below1700_review_only']} 个细胞低于 1700；全部 {len(q)} 个细胞的两种检测基因数均存在差异。这一差异的原因未确定，不能把两种指标互换后自动删除 34 个细胞。原注释 read count 与当前计数总和在 {manifest['n_metadata_read_count_equals_count_sum']} 个细胞上相等，也不能据此推断所有基因检测口径完全相同。", "",
        "本版本用原注释的检测基因数核对来源筛选条件，再检查当前矩阵非空；housekeeping 条件只定位到了原文，尚未独立重算。保留来源指标与重算指标两列，不把来源筛选相容写成全部 QC 通过。", "",
        "## 2 本次可复查的操作", "", f"- 逐细胞检查原始 count 的有限性、非负性、整数性和注释一一对应。细胞从 {len(q)} 保留为 {a.n_obs}；逐细胞理由见 cell_qc_decisions.csv。", f"- 在样本内对文库量和检测基因数计算 5-MAD 标志，合计 {manifest['n_MAD_review_flags']} 个细胞供审阅；标志不自动删除，也不作 doublet 结论。", f"- 明确低表达过滤：当前准备参数为至少在 3 个保留细胞中有正计数；{len(genes)} 个基因保留 {a.n_vars} 个，删除 {manifest['genes_excluded']} 个。逐基因理由见 gene_filter_decisions.csv。这是本项目明确的准备规则，不冒称原文的 Ep 过滤。", "- 生成独立 count 对象和归一化 log1p 注释对象；后者在过滤后的基因上按每细胞总量 10000 归一化。归一化表达不用于 count 重建损失。", f"- 在注释表达上按 samples 做 batch-aware HVG 选择，得到 {manifest['hvg_count']} 个候选基因；与历史模型 5000 基因重合 {manifest['historical_model_gene_overlap_with_new_HVG']} 个。它们还不是 sc/bulk 对齐后的最终训练基因集。", "- 提供 samples one-hot 和其列顺序，作为方案允许的 sample-level covariate 输入；不声称批次影响已全部消除。", "- 核查候选 marker 在发布矩阵、过滤后表达和 HVG 中的覆盖；不把 marker 不在 HVG 解释为不表达。", "",
        "## 3 仍然不能完成的部分", "", "发布矩阵中没有标准 MT- 基因及已检查的常见别名，线粒体比例记为缺失，不记成 0。已检查的原方法段落没有给出线粒体百分比阈值；这不证明上游从未处理线粒体基因。缺少相应特征时，本地不能执行方案中的高线粒体比例筛选。housekeeping 条件尚未独立重算。因此单细胞 QC 是部分完成，不得写成完整通过。", "",
        "## 4 文件与后续顺序", "", "- single_cell_counts.h5ad：过滤后 count，供下一步共同基因对齐。", "- single_cell_annotation.h5ad：独立 log1p 表达与 batch-aware HVG 标志；没有拷贝旧 latent、系数或患者分组。", "- cell_qc_decisions.csv、sample_qc_summary.csv、celltype_qc_summary.csv：逐细胞与分层统计。", "- gene_filter_decisions.csv、hvg_5000.csv、marker_coverage.json：逐基因记录。", "- 原始文件、历史模型输入和结果保留；新准备对象不能冒称已配套重训模型。", "", "下一步按 7.1 审阅 TCGA 表达与临床数据，再取共同基因、明确两套表达用途。未完成数据准备核对前，不自动重训后续模型。", "", "复跑：python scripts/prepare_single_cell_v2.py；核对：python scripts/test_single_cell_preparation_v2.py。", ""]
    (OUT / "单细胞准备说明.md").write_text("\n".join(lines),encoding="utf8")
    print(json.dumps(manifest,ensure_ascii=True,indent=2),flush=True)

if __name__=="__main__": main()
