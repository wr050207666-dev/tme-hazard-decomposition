"""Additional state evidence, conditional subtype bootstrap, and Chinese report."""
from pathlib import Path
import sys
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from evaluate_research_baseline import save_json

OUT=ROOT / "outputs/research_v1"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def state_evidence():
    evidence=read("state_annotation_evidence.json")
    for r in evidence:
        if r["state_id"].endswith("small_unresolved"):
            r["candidate_program"]="unresolved_or_no_enriched_panel"
    save_json(OUT / "state_annotation_evidence.json",evidence)
    a=sc.read_h5ad(OUT / "single_cell_states.h5ad")
    target=OUT / "within_lineage_state_markers.json"
    if not target.exists():
        tables=[]
        for lineage in sorted(a.obs.lineage.unique()):
            mask=(a.obs.lineage==lineage)&~a.obs.state_id.str.endswith("small_unresolved")
            if a.obs.loc[mask,"state_id"].nunique()<2:
                continue
            sub=a[mask].copy()
            sub.obs["state_id"]=sub.obs.state_id.astype("category")
            expressed=np.asarray((sub.X>0).sum(axis=0)).ravel()>0
            print("Within-lineage state markers:",lineage,sub.shape,flush=True)
            sc.tl.rank_genes_groups(sub,groupby="state_id",method="wilcoxon",n_genes=30,use_raw=False,tie_correct=True,mask_var=expressed)
            df=sc.get.rank_genes_groups_df(sub,group=None)
            df["lineage"]=lineage
            tables.append(df)
        pd.concat(tables,ignore_index=True).to_json(target,orient="table",indent=2)
    # Data integrity checks that would catch misaligned cell/patient tables.
    profiles=np.load(OUT / "patient_state_profiles.npz",allow_pickle=False)
    patients=pd.read_json(OUT / "patient_subtypes.json",orient="table")
    assert np.array_equal(profiles["patient_ids"],patients.index.to_numpy(dtype=str))
    assert profiles["abundance"].shape==profiles["contribution_raw"].shape==(423,39)
    assert np.max(np.abs(profiles["contribution_raw"].sum(axis=1)-patients.risk_full_reference.to_numpy()))<1e-6
    assert np.isfinite(a.X.data).all()
    assert a.obs_names.is_unique and a.var_names.is_unique
    return profiles,patients


def subtype_bootstrap(profiles,patients):
    target=OUT / "subtype_bootstrap.json"
    if target.exists():
        return
    train=(patients.split=="train").to_numpy()
    h=profiles["contribution_centered"][train]
    use=h.std(axis=0)>1e-10;h=h[:,use]
    k=read("subtype_summary.json")["chosen_k"]
    original=patients.loc[train,"exploratory_subtype"].to_numpy()
    rng=np.random.default_rng(424)
    scores=[]
    for _ in range(100):
        ix=rng.integers(0,len(h),len(h))
        scaler=StandardScaler().fit(h[ix])
        km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(scaler.transform(h[ix]))
        labels=km.predict(scaler.transform(h))
        scores.append(float(adjusted_rand_score(original,labels)))
    save_json(target,{"resamples":100,"k_fixed":k,"ARI_median":float(np.median(scores)),
        "ARI_2.5pct":float(np.quantile(scores,.025)),"ARI_97.5pct":float(np.quantile(scores,.975)),"ARI_values":scores,
        "scope":"Resample training patients, refit scaling and KMeans at fixed k; conditional on saved cell representation, coefficients and state partition. Not scSurv retraining."})


def report():
    b=read("baseline_metrics.json");t=b["metrics"]["test"];ann=read("annotation_manifest.json")
    cli=read("clinical_manifest.json");adj=read("clinical_adjustment_summary.json");control=read("baseline_controls.json")
    sub=read("subtype_summary.json");checks=read("decomposition_checks.json");random=read("random_aggregation_control.json")
    bootstrap=read("subtype_bootstrap.json");cv=read("conditional_feature_model_cv.json")
    pathway=read("pathway_validation.json")
    labels=read("state_annotation_evidence.json")
    names={"scSurv_original":"原 scSurv 保存结果","bulk_PCA_Cox":"bulk PCA + Cox","coarse_celltype_abundance_Cox":"粗粒度细胞比例 + Cox","biological_state_abundance_Cox":"候选状态比例 + Cox（附加匹配对照）"}
    lines=["# 第一轮研究进展与入门讲解", "", "本轮已完成从数据准备到探索性风险分解及对照验证的第一遍实现。已有模型能生成可加和的患者状态风险图谱，但当前测试结果不足以支持稳定的风险亚型或优于 bulk 模型的结论。候选状态仍需人工结合 marker 与跨样本证据审阅。", "",
        "## 1 先理解我们手里是什么", "", "单细胞数据提供细胞表达参考，TCGA 提供患者组织的混合表达和随访。它们不需要逐人配对。模型先学习细胞表达特征，再估计每位患者的参考细胞权重，最后使用生存信息学习风险系数。风险分数用于比较相对风险，不是死亡概率或剩余寿命。", "",
        "## 2 数据准备的实际结果", "", f"注释版保留 {ann['n_cells_after']} 个细胞、{ann['n_genes']} 个基因。X 是总量归一化到 10000 后的 log1p 表达，layers['counts'] 保留原 count。旧训练输入和权重没有被覆盖。", "",
        "当前只排除了零文库或少于 200 检测基因的明确不可用记录，实际排除 0 个；这不是完整 QC 通过声明。按样本的五倍 MAD 标志仅供复核，没有把这些细胞或疑似双细胞自动删除。", "",
        "当前矩阵没有 MT- 前缀基因，线粒体比例不可评估；双细胞检测未完成。需要继续核对原研究过滤信息和按群体审阅异常记录。", "",
        f"额外做了按样本的 5000 HVG 选择，和历史模型 5000 基因仅重合 {ann['historical_model_gene_overlap_with_batch_hvg']} 个。这是不同选择方法的敏感性线索，不表示应直接替换模型基因。", "",
        f"临床补核后，{cli['patients']} 位患者均有年龄和 sex 源字段；{cli['stage_available']} 位有可归组且不冲突的分期，{cli['stage_conflicts']} 位分期存在冲突并按缺失处理。历史生存时间与事件本轮冻结，不偷偷用新数据替换。", "",
        "## 3 模型考试怎么理解", "", "训练集用于学习，验证集用于选配置，测试集用于查看未用于生存拟合的结局。当前表达预处理和反卷积使用了全队列，属于既定队列的 transductive 分析，不能称为外部新患者验证。", "",
        "C-index 衡量风险排序：在可比较的患者对中，模型是否把更早发生事件的人排为更高风险。约 0.5 表示接近随机排序；0.60 不是 60% 的死亡预测准确率。", "",
        f"重建并核对历史 seed=0 划分：训练 257 人、验证 83 人、测试 83 人。统一保存结果后的测试 C-index 为 {t['c_index']:.3f}，固定模型预测的 1000 次患者 bootstrap 95% 区间为 {t['bootstrap_fixed_prediction_ci']['lower']:.3f}–{t['bootstrap_fixed_prediction_ci']['upper']:.3f}。", "",
        f"按训练患者中位数确定高低风险分界，测试组 log-rank p={t['logrank_p_train_median_cut']:.3f}。这次分组没有显示显著生存差异。测试 1/3/5 年 AUC 分别为 " + "、".join(f"{x['auc']:.3f}" for x in t["auc"]) + "；1 年测试事件只有 7 个，结果仍有明显不确定性。", "",
        "全队列 C-index 仍为 0.656。旧日志约 0.588 和本轮完整参考评分约 0.602 的区别来自细胞子集、随机采样与后处理评分口径；不是本轮重新训练提高了模型。", "",
        "## 4 细胞状态做到了什么", "", "Leiden 在本次保存的 20 维 latent 上建立邻居图和聚类，主分辨率 0.5 得到 14 个簇；0.3/1.0 分辨率作为敏感性分析。UMAP 也重新从这个邻居图计算，不再使用官方固定坐标。", "",
        f"将原细胞身份与 latent 簇相交，并合并每个身份内过小的单元，得到 {checks['n_states']} 个候选状态单元。使用 18 组候选 marker 面板打分、全簇及同身份内的差异 marker 提供证据。小单元和不明确结果保持 unresolved，不强行命名。", "",
        "细胞层面的差异表达 p 值用于探索 marker；同一患者的细胞不是独立生物重复，不能把这些 p 值当作完成供者层面验证。还需检查样本集中程度与跨样本重复性。", "",
        "初步候选程序（仅达到面板分数筛查条件）：", ""]
    for r in labels:
        if r["candidate_program"]!="unresolved_or_no_enriched_panel":
            lines.append(f"- {r['state_id']}：{r['candidate_program']}；{r['n_cells']} 个细胞、{r['n_samples']} 个样本，最大单一样本占比 {r['largest_sample_fraction']:.1%}。")
    lines.extend(["", "## 5 风险分解和患者分组", "", "每位患者每个状态的贡献，是该状态内所有参考细胞的权重乘原始系数后求和。它不是把平均系数随意乘一个总比例。", "",
        f"39 个状态贡献之和还原原总分，最大数值误差为 {checks['max_additivity_error']:.2e}。另保存相对明确参考中心的贡献及正向份额；份额不是死亡原因百分比，也不是因果效应。", "",
        f"仅在训练患者上拟合标准化、选择 k 和聚类中心，初步选中 {sub['chosen_k']} 个患者组。训练组 log-rank p={sub['train']['logrank_p_exploratory']:.4g}，验证组 p={sub['validation']['logrank_p_exploratory']:.3f}，测试组 p={sub['test']['logrank_p_exploratory']:.3f}。目前不能把它们称为已验证的预后亚型。", "",
        f"固定 k 的训练患者 bootstrap 聚类 ARI 中位数为 {bootstrap['ARI_median']:.3f}。这是条件于现有模型的分组稳定性，不代表重新训练全模型后的稳定性。", "",
        "## 6 对照和临床分析", "", "所有下表模型使用同一历史测试患者。附加状态比例模型用于与随机状态聚合形成匹配比较。", "", "| 模型 | 测试 C-index |", "|---|---:|"])
    lines.extend([f"| {names[k]} | {v['test']['c_index']:.3f} |" for k,v in control.items()])
    lines.extend(["", f"30 次在同一粗粒度身份内随机打乱状态标签、保留各状态大小，随机状态比例 Cox 的测试 C-index 中位数为 {random['random_test_C_median']:.3f}；本轮生物候选状态比例 Cox 为 {random['biological_state_test_C']:.3f}。当前没有证据说明这套初步状态划分优于随机聚合。这个比较不是严格校准的置换 p 值。", "",
        f"临床多因素 Cox 在 {adj['training_fit_n']} 位临床资料完整的训练患者上拟合，控制年龄、sex 和分期；保留 {adj['test_complete_cases']} 位完整资料测试患者。相同测试患者上，临床单独模型 C={adj['test_clinical_only_C_same_patients']:.3f}，scSurv 单独 C={adj['test_scSurv_only_C_same_patients']:.3f}，临床加风险模型 C={adj['test_adjusted_model_C']:.3f}。这些仍是单次划分的探索结果，尚未对提升幅度做确认性检验。", "",
        "风险分数在训练患者上有显著 Cox 系数，不能单凭这个 p 值宣称独立预后价值，因为风险头本来就用这些训练结局拟合。已输出 Schoenfeld 比例风险假设检验，检验未显著也不能证明假设必然成立。", "",
        "额外完成三类特征 Cox 的 5 折验证，并在内层选择正则化参数。它冻结了单细胞参考、反卷积和状态定义，不是 VAE→反卷积→Cox 的全流程重训练交叉验证。", "",
        "## 7 通路分析", "", "从原始 STAR 文件另建全基因 bulk log 表达，并使用有来源的 Hallmark 基因集对 TGF-beta、E2F、G2-M、EMT、血管生成和 IFN-gamma 程序评分。统计比较使用训练患者，进行 BH 多重检验校正；全队列图仅作描述。", "",
        "EMT 与部分基质/ECM 程序相关，但它不是专门的 ECM organization 基因集；Reactome ECM 的独立验证尚待补做。通路一致性支持解释，不等于证明细胞状态导致患者结局。", "",
        "## 8 已完成与待完成的边界", "", "已完成第一轮实现：数据分层、临床补核、统一 baseline 和 1/3/5 年 AUC、固定预测 bootstrap、latent 聚类与 marker 证据、精确风险分解、探索分型、四类对照框架、临床调整、PH 检验、通路打分、条件交叉验证和部分稳定性分析。", "",
        "尚需：人工审阅并改进细胞状态定义、按样本/治疗组处理 QC 与混杂、补足线粒体来源和双细胞证据、专门 ECM 通路、预设替代 marker 面板的敏感性、每折重新训练 scSurv 的全流程验证、权重不确定性及外部队列验证。现有结果不支持提前宣称模型胜出或分型成功。", "",
        "## 9 可复跑顺序", "", "使用历史训练的 Python 3.10 环境；分析新增的 igraph、leidenalg、texttable、scikit-survival 和 ecos 放在项目 .analysis_deps，未替换原环境包。", "", "```powershell", "python scripts/prepare_research_data.py", "python scripts/evaluate_research_baseline.py", "python scripts/analyze_cell_states.py", "python scripts/validate_research_models.py", "python scripts/summarize_research_progress.py", "```", "",
        "对应图依次保存在 fig/01_data_qc.png 到 fig/08_subtype_pathways.png。机器可读表使用 JSON、NPZ 和 H5AD。", "",
        "## 10 方法与来源", "", "- GDC 临床字段：https://gdc.cancer.gov/clinical-data-table", "- GDC API：clinical_manifest.json 中保存精确请求；原始响应保存在 data/research_sources/gdc_cases_covariates.json", "- Scanpy 聚类和 marker：https://scanpy.scverse.org/en/stable/tutorials/basics/clustering.html", "- IPCW time-dependent AUC：https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.cumulative_dynamic_auc.html", "- Hallmark 来源：Enrichr MSigDB_Hallmark_2020；完整下载保存在 data/research_sources/hallmark_2020.gmt", ""])
    (OUT / "研究进展与入门讲解.md").write_text("\n".join(lines),encoding="utf-8")
    packages={}
    import importlib.metadata as md
    for name in ["numpy","pandas","scanpy","anndata","torch","lifelines","scikit-learn"]:
        packages[name]=md.version(name)
    packages.update({"igraph":"1.0.0 (local .analysis_deps)","leidenalg":"0.12.0 (local .analysis_deps)","scikit-survival":"0.25.0 (local .analysis_deps)"})
    hashes={}
    for p in [ROOT / "outputs/SKCM/SKCM_scsurv.pt",ROOT / "data/marker_sets_v1.json",ROOT / "data/research_sources/gdc_cases_covariates.json",ROOT / "data/research_sources/hallmark_2020.gmt"]:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    save_json(OUT / "reproducibility_manifest.json",{"packages":packages,"sha256":hashes,
        "checks":"Patient and cell order, full-reference weight normalization tolerance, saved-score reconstruction, state additivity, exact historical split reconstruction verified"})
    print("Saved Chinese report and reproducibility manifest",flush=True)


if __name__=="__main__":
    profiles,patients=state_evidence()
    subtype_bootstrap(profiles,patients)
    report()
