"""Proposal 7.1: rebuild TCGA counts/clinical table and common-gene inputs.

Uses frozen local GDC snapshots, records per-file provenance and never fits a
model. Historical outcomes are reproduced and independently source checked.
"""
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse
from prepare_single_cell_v2 import digest

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT / "outputs/data_preparation_v2"
SINGLE=BASE / "single_cell"
OUT=BASE / "bulk_common"
FILES=ROOT / "data/TCGA-SKCM/star_counts"
CLIN=ROOT / "data/TCGA-SKCM/clinical_cases.json"
CURRENT=ROOT / "data/research_sources/gdc_cases_covariates.json"
PATHOLOGY=ROOT / "data/research_sources/gdc_skcm_pathology.json.part"

def read(path): return json.loads(path.read_text(encoding="utf8"))
def save(name,value): (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def historic_endpoint(case):
    demo=case.get("demographic") or {};vital=demo.get("vital_status")
    death=demo.get("days_to_death");follow=None
    for diag in case.get("diagnoses") or []:
        if diag.get("days_to_death") is not None: death=diag["days_to_death"]
        if diag.get("days_to_last_follow_up") is not None: follow=diag["days_to_last_follow_up"]
    return vital,death if vital=="Dead" else follow if vital=="Alive" else None

def stage_group(values):
    groups=set()
    for value in values:
        match=re.fullmatch(r"(?:STAGE\s*)?(IV|III|II|I|0)[ABC]?(?:[0-9])?",value.upper().strip())
        if match: groups.add(match.group(1))
    return next(iter(groups)) if len(groups)==1 else None,len(groups)>1

def numeric_positive(values):
    return sorted({float(v) for v in values if isinstance(v,(int,float)) and np.isfinite(v) and v>0})

def clinical(files):
    old={x["submitter_id"]:x for x in read(CLIN)}
    modern=read(CURRENT)
    if len(modern["data"]["hits"])!=modern["data"]["pagination"]["total"]: raise ValueError("Incomplete GDC covariates")
    current={x["submitter_id"]:x for x in modern["data"]["hits"]}
    rows=[]
    for f in files:
        sample=f.stem;case=sample[:12];vital,time=historic_endpoint(old.get(case,{}))
        reason="eligible"
        if vital not in ["Dead","Alive"]: reason="unknown_vital_status"
        elif time is None: reason="missing_survival_time"
        elif not np.isfinite(time) or time<=0: reason="nonpositive_survival_time"
        rows.append({"sample_id":sample,"case_id":case,"vital_status":vital,"time_days":time,
            "sample_type":sample.split("-")[3][:2],"reason":reason})
    inclusion=pd.DataFrame(rows).set_index("sample_id")
    eligible=inclusion.loc[inclusion.reason.eq("eligible")].copy()
    eligible["priority"]=eligible.sample_type.map({"06":0,"01":1}).fillna(9)
    # Stable sample-name tie-break equals the original sorted STAR-file policy.
    chosen=eligible.reset_index().sort_values(["case_id","priority","sample_id"]).groupby("case_id",sort=False).head(1).sample_id
    inclusion.loc[inclusion.reason.eq("eligible"),"reason"]="duplicate_patient_sample_not_selected"
    inclusion.loc[chosen,"reason"]="retained"
    inclusion.to_csv(OUT / "sample_inclusion_exclusion.csv",encoding="utf-8-sig")
    patients=inclusion.loc[chosen].copy();audits=[]
    pathology=read(PATHOLOGY)
    if len(pathology["data"]["hits"])!=pathology["data"]["pagination"]["total"]: raise ValueError("Incomplete pathology snapshot")
    slide_lookup={}
    for case in pathology["data"]["hits"]:
        for sample in case.get("samples",[]):
            vals=[float(s["percent_tumor_cells"]) for p in sample.get("portions",[]) for s in p.get("slides",[])
                if isinstance(s.get("percent_tumor_cells"),(int,float)) and 0<=s["percent_tumor_cells"]<=100]
            if vals: slide_lookup.setdefault(sample["submitter_id"],[]).extend(vals)
    for sample,row in patients.iterrows():
        c=current.get(row.case_id,{})
        if not c: raise ValueError("Missing source case "+row.case_id)
        demo=c.get("demographic") or {};ds=c.get("diagnoses") or []
        stages=sorted({str(d[k]) for d in ds for k in ["ajcc_pathologic_stage","ajcc_clinical_stage","tumor_stage"] if d.get(k)})
        stage,conflict=stage_group(stages)
        sex=next((demo.get(k) for k in ["sex_at_birth","sex","gender"] if demo.get(k)),None)
        age=demo.get("age_at_index");event=int(row.vital_status=="Dead")
        death=numeric_positive([demo.get("days_to_death")]+[d.get("days_to_death") for d in ds])
        follow=numeric_positive([d.get("days_to_last_follow_up") for d in ds]+[d.get("days_to_follow_up") for d in c.get("follow_ups",[])])
        event_conflict=demo.get("vital_status")!=row.vital_status
        time_conflict=bool(event and death and row.time_days not in death) or bool(not event and follow and row.time_days!=max(follow))
        if event_conflict or time_conflict: raise ValueError("Survival source disagreement requires review: "+sample)
        vals=slide_lookup.get(sample,[])
        patients.loc[sample,"event"]=event
        patients.loc[sample,"age_years"]=float(age) if age is not None else np.nan
        patients.loc[sample,"sex"]=str(sex).lower() if sex else np.nan
        patients.loc[sample,"stage_group"]=stage if stage else np.nan
        patients.loc[sample,"stage_conflict"]=conflict
        patients.loc[sample,"pathology_tumor_cell_percent"]=float(np.median(vals)) if vals else np.nan
        audits.append({"sample_id":sample,"case_id":row.case_id,"stage_source_values":stages,"stage_conflict":conflict,
            "death_values":death,"followup_values":follow,"current_vital_status":demo.get("vital_status"),
            "event_conflict":event_conflict,"time_conflict":time_conflict,"exact_sample_slide_values":vals,
            "endpoint_policy":"Frozen historical OS; positive time and current cached source agreement checked; tissue sampling versus diagnosis timing not established"})
    patients["event"]=patients.event.astype(int);patients["time_days"]=patients.time_days.astype(float)
    patients["stage_conflict"]=patients.stage_conflict.astype(bool)
    patients["tumor_purity_estimate"]=np.nan
    patients["sex"]=patients.sex.fillna("unknown")
    patients["stage_group"]=patients.stage_group.fillna("unknown")
    patients.to_csv(OUT / "patient_clinical.csv",encoding="utf-8-sig")
    save("clinical_source_audit.json",audits)
    return patients,inclusion

def expression(files):
    genes=None;reference_ids=None;reference_names=None;values=[];hashes={};file_rows=[]
    for i,f in enumerate(files):
        frame=pd.read_csv(f,sep="\t",comment="#",usecols=["gene_id","gene_name","unstranded"])
        frame=frame.loc[~frame.gene_id.astype(str).str.startswith("N_")]
        if frame.gene_name.isna().any(): raise ValueError("Missing gene symbol: "+f.name)
        if reference_ids is None:
            reference_ids=frame.gene_id.to_numpy();reference_names=frame.gene_name.to_numpy()
            frame[["gene_id","gene_name"]].to_csv(OUT / "ensembl_to_symbol_mapping.csv",index=False)
        elif not np.array_equal(reference_ids,frame.gene_id) or not np.array_equal(reference_names,frame.gene_name):
            raise ValueError("Gene annotation differs; no silent zero-fill: "+f.name)
        v=frame.unstranded.to_numpy(dtype=np.float64)
        if not np.isfinite(v).all() or (v<0).any() or not np.equal(v,np.floor(v)).all(): raise ValueError("Invalid STAR count: "+f.name)
        grouped=frame.groupby("gene_name",sort=False).unstranded.sum()
        if genes is None: genes=grouped.index.astype(str)
        elif not grouped.index.astype(str).equals(genes): raise ValueError("Symbol order differs: "+f.name)
        values.append(grouped.to_numpy(dtype=np.float64));hashes[str(f.relative_to(ROOT))]=digest(f)
        file_rows.append({"sample_id":f.stem,"gene_rows":len(frame),"unique_symbols":len(grouped),
            "duplicate_symbol_rows_aggregated":len(frame)-len(grouped),"total_counts":float(grouped.sum()),"finite_nonnegative_integer":True})
        if i%75==0: print(f"TCGA source files checked: {i+1}/{len(files)}",flush=True)
    pd.DataFrame(file_rows).to_csv(OUT / "expression_file_audit.csv",index=False)
    return sparse.csr_matrix(np.vstack(values)),genes,hashes

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    save("progress.json",{"phase":"reading_clinical_and_expression"})
    files=sorted(FILES.glob("*.tsv"));patients,inclusion=clinical(files)
    x,genes,file_hashes=expression(files)
    all_samples=pd.Index([f.stem for f in files]);ix=all_samples.get_indexer(patients.index)
    if (ix<0).any(): raise ValueError("Clinical sample without expression")
    b=AnnData(x[ix].copy(),obs=patients.copy(),var=pd.DataFrame(index=genes))
    b.uns["expression_scale"]="GDC STAR unstranded counts; duplicated symbols summed; GENCODE v36 source header"
    b.uns["endpoint_policy"]="Historical OS frozen and source checked; diagnosis-time OS vs tissue collection remains unresolved"
    b.uns["tumor_content_definition"]="Median slide percent_tumor_cells matched by exact sample; histological proxy, not RNA/DNA purity"
    b.write_h5ad(OUT / "bulk_full_counts.h5ad",compression="gzip")
    s=sc.read_h5ad(SINGLE / "single_cell_counts.h5ad")
    common=np.intersect1d(s.var_names,b.var_names)
    ss=s[:,common].copy();bb=b[:,common].copy()
    sc_detection=np.asarray((ss.X>0).sum(axis=0)).ravel();bulk_detection=np.asarray((bb.X>0).sum(axis=0)).ravel()
    sc_min=int(s.n_obs*.01);bulk_min=int(b.n_obs*.01)
    kept=(sc_detection>=sc_min)&(bulk_detection>=bulk_min)
    ledger=pd.DataFrame({"sc_cells_detected":sc_detection,"bulk_samples_detected":bulk_detection,"keep_common_pool":kept},index=common)
    ss=ss[:,kept].copy();bb=bb[:,kept].copy()
    # HVG selection is now explicitly single-cell and sample aware, on the common pool.
    hvg=ss.copy();sc.pp.normalize_total(hvg,target_sum=10000);sc.pp.log1p(hvg)
    sc.pp.highly_variable_genes(hvg,n_top_genes=5000,batch_key="samples",flavor="seurat")
    selected=np.sort(hvg.var_names[hvg.var.highly_variable].to_numpy(dtype=str))
    ledger["selected_model_gene"]=ledger.index.isin(selected)
    ledger.to_csv(OUT / "common_gene_decisions.csv",index_label="gene",encoding="utf-8-sig")
    sm=ss[:,selected].copy();bm=bb[:,selected].copy()
    sm.var["selection_method"]="common_pool_sample_aware_sc_HVG"
    bm.var["selection_method"]="common_pool_sample_aware_sc_HVG"
    for obj in [sm,bm]:
        obj.uns["model_input_version"]="data_preparation_v2/bulk_common"
        obj.uns["pretrained_weights_compatible"]="Not established; gene selection changed; old weights must not be reused as a matching trained result"
    sm.write_h5ad(OUT / "single_cell_model_counts.h5ad",compression="gzip")
    bm.write_h5ad(OUT / "bulk_model_counts.h5ad",compression="gzip")
    hvg.var.to_csv(OUT / "common_pool_HVG_statistics.csv",encoding="utf-8-sig",index_label="gene")
    pd.Series(selected,name="gene").to_csv(OUT / "model_gene_order.csv",index=False)
    # A separate full-gene descriptive expression version, never substituted for counts.
    sc.pp.normalize_total(b,target_sum=10000);sc.pp.log1p(b)
    b.uns["expression_scale"]="natural log1p, library normalized target_sum=10000 on all grouped gene symbols"
    b.uns["purpose"]="Descriptive scoring/annotation only; not count-model training"
    b.write_h5ad(OUT / "bulk_annotation.h5ad",compression="gzip")
    panels=read(ROOT / "data/marker_sets_v1.json");coverage=[]
    for p in panels["sets"]:
        coverage.append({"panel":p["id"],"genes":p["genes"],"present_sc_annotation":[g for g in p["genes"] if g in s.var_names],
            "present_bulk_annotation":[g for g in p["genes"] if g in b.var_names],"present_common_pool":[g for g in p["genes"] if g in ss.var_names],
            "present_model":[g for g in p["genes"] if g in selected],"note":"Model gene absence is not absent expression; use broad annotation matrices for markers"})
    save("marker_cross_dataset_coverage.json",coverage)
    old=sc.read_h5ad(ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad")
    if not bm.obs_names.equals(old.obs_names): raise ValueError("New cohort differs from historical; review before using")
    np.testing.assert_array_equal(bm.obs.time_days,old.obs.survival_times)
    delta=bm[:,np.intersect1d(bm.var_names,old.var_names)].X-old[:,np.intersect1d(bm.var_names,old.var_names)].X
    if delta.nnz: raise ValueError("Shared model-gene count values changed")
    clinical_complete=patients.age_years.notna()&patients.sex.ne("unknown")&patients.stage_group.ne("unknown")
    manifest={"n_source_files":len(files),"n_patients":b.n_obs,"n_grouped_bulk_genes":len(genes),
        "inclusion_counts":inclusion.reason.value_counts().to_dict(),"events":int(patients.event.sum()),
        "alive":int((patients.event==0).sum()),"age_available":int(patients.age_years.notna().sum()),
        "sex_available":int(patients.sex.ne("unknown").sum()),"stage_available":int(patients.stage_group.ne("unknown").sum()),
        "stage_conflicts":int(patients.stage_conflict.sum()),"complete_clinical_cases":int(clinical_complete.sum()),
        "histological_tumor_percent_available":int(patients.pathology_tumor_cell_percent.notna().sum()),
        "molecular_tumor_purity_available":0,"common_genes_before_expression_filter":len(common),
        "common_genes_after_expression_filter":int(kept.sum()),"sc_min_detected_cells":sc_min,"bulk_min_detected_samples":bulk_min,
        "final_model_genes":len(selected),"hvg_method":"Seurat flavor, single-cell, samples batch-aware, within common filtered genes; normalize_total 10000 + log1p for selection; model X stays counts",
        "same_patient_order_and_OS_as_historical":True,"historical_gene_overlap":len(set(selected)&set(old.var_names)),
        "current_cached_source_event_conflicts":0,"current_cached_source_time_conflicts":0,
        "limitations":["Mitochondrial QC unavailable; housekeeping QC not independently recomputed", "Histology percentage is not a molecular purity estimate", "OS diagnosis origin versus metastatic tissue collection time unresolved", "HVG/data preparation uses cohort expression; no claim of strictly prospective preprocessing", "Old weights do not match changed gene selection; no new model fitted"],
        "historical_results_overwritten":False,"all_data_preparation_passed":False,
        "source_sha256":{**file_hashes,**{str(p.relative_to(ROOT)):digest(p) for p in [CLIN,CURRENT,PATHOLOGY,SINGLE / "preparation_manifest.json",SINGLE / "single_cell_counts.h5ad",ROOT / "data/marker_sets_v1.json",Path(__file__)]}}}
    save("preparation_manifest.json",manifest)
    save("progress.json",{"phase":"complete_bulk_common_preparation","all_data_preparation_passed":False})
    lines=["# 数据准备第 2 步：TCGA、临床与共同基因", "", "依据为方案 7.1；使用本地冻结 GDC 快照复查，不因接口更新悄然改变队列。未训练模型。", "",
        f"读取并逐文件核对 {len(files)} 份 STAR 表，检查 gene_id/gene_name 完全对应、unstranded 非负整数；同 gene_name 多条目求和。缺失或变动基因不静默补零。纳排见 sample_inclusion_exclusion.csv；最终 {b.n_obs} 人，每病例优先 06 转移灶，再选 01 原发灶，同优先级以样本名稳定排序。", "",
        "OS 沿用历史规则，逐人核对当前缓存源：死亡时间与源值一致；存活患者时间与可用最长随访一致。缺失、非正时间不纳入。来源与所有分期/随访值见 clinical_source_audit.json。组织采样与诊断起点关系仍未解决，不能据源值一致宣布完全无偏。", "",
        f"年龄/sex 各覆盖 {manifest['age_available']}/{manifest['sex_available']} 人，分期可归组 {manifest['stage_available']} 人；{manifest['stage_conflicts']} 个矛盾分期保留缺失。无插补。精确样本匹配的切片肿瘤细胞百分比覆盖 {manifest['histological_tumor_percent_available']} 人，但它只是组织学指标；tumor_purity_estimate 明确保留缺失。", "",
        f"新单细胞准备对象与 bulk 取交集为 {len(common)} 个基因。训练候选池按历史规则要求单细胞至少 {sc_min} 个细胞、bulk 至少 {bulk_min} 个样本有表达，得到 {int(kept.sum())} 个基因。在该共同候选池中，按单细胞 samples 做 batch-aware HVG 选择，取 {len(selected)} 个，并按相同顺序输出两份 count。", "",
        "这是本次对先前 bulk 选 HVG 与需求中单细胞 HVG 的明确修正；仅准备输入，不覆盖历史输入或权重。共同池基因过滤用于训练特征，marker 可在更宽的独立注释矩阵查看。", "",
        "count 与注释表达严格区分：bulk_full_counts.h5ad 保留全基因 count；bulk_annotation.h5ad 是独立的每样本总量 10000 的 log1p 表达。single_cell_model_counts.h5ad 与 bulk_model_counts.h5ad 是顺序一致的候选模型输入。", "",
        f"新模型基因与历史 5000 基因重合 {manifest['historical_gene_overlap']} 个，因此旧模型权重不能作为新输入配套的训练结果。当前无新 baseline、无新分型。", "",
        "仍有 MT、housekeeping 重算和组织采样时间等限制，all_data_preparation_passed 为 false。文件一致性检查通过不代替这些科学条件。", "",
        "复跑：python scripts/prepare_bulk_common_v2.py；检查：python scripts/test_bulk_common_preparation_v2.py。", ""]
    (OUT / "患者与共同基因准备说明.md").write_text("\n".join(lines),encoding="utf8")
    print(json.dumps({k:v for k,v in manifest.items() if k!="source_sha256"},ensure_ascii=True,indent=2),flush=True)

if __name__=="__main__": main()
