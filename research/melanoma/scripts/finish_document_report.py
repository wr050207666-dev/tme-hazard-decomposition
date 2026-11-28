"""Produce the proposal-aligned result index, clear estimands and readable report."""
from pathlib import Path
import sys
import json
import hashlib
import shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / ".analysis_deps"))
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT=ROOT / "outputs/document_pipeline_v1"
V1=ROOT / "outputs/research_v1"
V2=ROOT / "outputs/research_v2_state_review"
from evaluate_research_baseline import save_json


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def display_state(state):
    return state.replace("checkpoint_dysfunction_related","checkpoint-related").replace("checkpoint_Treg_context","checkpoint/Treg-context").replace("memory_naive_related","memory/naive-related").replace("cytotoxic_related","cytotoxic-related").replace("state_unresolved","state unresolved").replace("identity_review","identity review").replace("__"," / ").replace("+"," + ")


def model_and_coefficient_summary(patients,profiles,annotation):
    h=profiles["contribution_raw"];train=(patients.split=="train").to_numpy()
    use=h[train].std(axis=0)>1e-10;mean=h[train][:,use].mean(axis=0);scale=h[train][:,use].std(axis=0)
    x=(h[:,use]-mean)/scale
    label=patients.document_subtype.str[1:].astype(int).to_numpy()-1;k=len(np.unique(label))
    centers=np.vstack([x[train&(label==j)].mean(axis=0) for j in range(k)])
    predicted=((x[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(axis=1)
    assert np.array_equal(label,predicted)
    np.savez_compressed(OUT / "patient_subtype_model.npz",use_features=use,mean=mean,scale=scale,centers=centers,state_ids=profiles["state_ids"])
    trained=sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad",backed="r")
    cells=pd.read_json(OUT / "single_cell_state_labels.json",orient="table")
    assert cells.index.equals(trained.obs_names)
    beta=trained.obs.raw_beta_z.to_numpy(dtype=float)
    stats=[];values=[]
    for row in annotation:
        selected=beta[cells.state_id==row["state_id"]];values.append(selected)
        stats.append({"state_id":row["state_id"],"plot_code":row["plot_code"],"n_cells":len(selected),
            "mean_raw_beta":float(selected.mean()),"median_raw_beta":float(np.median(selected)),
            "cell_distribution_q025":float(np.quantile(selected,.025)),"cell_distribution_q975":float(np.quantile(selected,.975))})
    save_json(OUT / "original_state_coefficient_summary.json",{"estimand":"Distribution of original neural cell coefficients within each state; distribution quantiles are not inferential confidence intervals","rows":stats})
    order=np.argsort([r["median_raw_beta"] for r in stats])
    fig,ax=plt.subplots(figsize=(13,8));ax.boxplot([values[i] for i in order],vert=False,showfliers=False)
    ax.set_yticks(range(1,len(order)+1),[stats[i]["plot_code"]+" "+display_state(stats[i]["state_id"]) for i in order],fontsize=8)
    ax.axvline(0,color="grey",ls="--");ax.set_xlabel("Original raw cell coefficients; box=IQR, whiskers=1.5 IQR")
    ax.set_title("Descriptive original scSurv coefficients by state (not inferential CI)")
    fig.tight_layout();fig.savefig(OUT / "fig/03_original_scsurv_state_coefficients.png",dpi=150);plt.close(fig)
    trained.file.close()
    rows=sorted(read("state_abundance_cox_associations.json")["rows"],key=lambda r:r["coef"])
    fig,ax=plt.subplots(figsize=(13,8));y=np.arange(len(rows))
    ax.errorbar([r["HR"] for r in rows],y,xerr=[[r["HR"]-r["HR_lower95"] for r in rows],[r["HR_upper95"]-r["HR"] for r in rows]],fmt="o",capsize=3)
    ax.set_yticks(y,[r["plot_code"]+" "+display_state(r["state_id"]) for r in rows],fontsize=8)
    ax.axvline(1,color="grey",ls="--");ax.set_xscale("log");ax.set_xlabel("Univariable HR per training SD of state abundance (95% CI)")
    ax.set_title("Supplemental state-abundance Cox associations; not neural coefficient CIs")
    fig.tight_layout();fig.savefig(OUT / "fig/03_state_abundance_cox_forest.png",dpi=150);plt.close(fig)


def pathway_dotplot():
    scores=pd.read_json(OUT / "subtype_biological_features.json",orient="table")
    train=scores.split.eq("train");pathways=[c for c in scores if c.startswith("heldout_")]
    means=scores.loc[train].groupby("subtype")[pathways].mean()
    z=(means-scores.loc[train,pathways].mean())/scores.loc[train,pathways].std().replace(0,1)
    lookup={r["feature"]:r for r in read("subtype_biological_tests.json")["tests"]}
    xx,yy=np.meshgrid(np.arange(len(pathways)),np.arange(len(z)))
    sizes=np.array([min(8,-np.log10(max(lookup[c].get("q_BH",1),1e-300))) for c in pathways])
    fig,ax=plt.subplots(figsize=(11,4.3))
    dot=ax.scatter(xx.ravel(),yy.ravel(),s=np.tile(65+sizes*40,len(z)),c=z.to_numpy().ravel(),cmap="RdBu_r",vmin=-1,vmax=1,edgecolors="#555555",linewidths=.6)
    ax.set_xticks(range(len(pathways)),[p.replace("heldout_","") for p in pathways],rotation=25,ha="right");ax.set_yticks(range(len(z)),z.index)
    ax.set_ylim(-.5,len(z)-.5);ax.set_title("Training subtype programs: color=mean score; size=omnibus BH evidence")
    fig.colorbar(dot,ax=ax,label="Mean score in training SD");fig.tight_layout();fig.savefig(OUT / "fig/05_subtype_pathway_dotplot.png",dpi=150);plt.close(fig)


def report():
    patients=pd.read_json(OUT / "patient_predictions.json",orient="table")
    profiles=np.load(OUT / "patient_state_profiles.npz",allow_pickle=False)
    annotation=read("state_annotation_table.json")
    model_and_coefficient_summary(patients,profiles,annotation)
    pathway_dotplot()
    shutil.copyfile(V1 / "fig/02_baseline_survival.png",OUT / "fig/01_baseline_KM_AUC.png")
    b=read("baseline_metrics.json");c=read("baseline_controls.json");s=read("patient_subtype_summary.json")
    audit=read("data_preparation_audit.json");aggregation=read("risk_aggregation_checks.json")
    normal=read("annotation_normalization_sensitivity.json");clinical=read("clinical_adjustment_summary.json")
    boot=read("patient_subtype_bootstrap.json");random=read("random_aggregation_control.json")
    features=read("subtype_biological_tests.json")["tests"]
    cv=pd.DataFrame(read("conditional_feature_model_cv.json")["folds"])
    ph=read("state_abundance_PH_tests.json")["rows"]
    figures={
        "1_survival_baseline":["01_baseline_KM_AUC.png","06_baseline_controls.png"],
        "2_latent_map":["02_latent_type_state_coefficient.png"],
        "3_state_coefficients":["03_original_scsurv_state_coefficients.png","03_state_abundance_cox_forest.png"],
        "4_patient_profiles":["04_individual_risk_contributions.png","04_patient_risk_heatmap.png"],
        "5_subtypes":["05_subtype_survival.png","04_patient_risk_heatmap.png","05_subtype_pathway_dotplot.png","05_subtype_immune_pathology.png"]}
    refit_path=OUT / "survival_refit/refit_report_summary.json"
    refit=json.loads(refit_path.read_text(encoding="utf-8")) if refit_path.exists() else None
    if refit:
        figures["1_survival_baseline"].append("01_scsurv_head_cv.png")
        figures["3_state_coefficients"].append("03_neural_state_contrast_bootstrap.png")
    save_json(OUT / "document_figure_index.json",figures)
    lines=["# 按文档统一的分析结果与要求核对", "", "执行依据为原研究方案文档及用户重申的全部要求。当前版本统一使用第二轮已复核的 20 个分解类别；没有增加网络结构、训练损失或外部队列。这里报告的是分析完成情况，统计检验未显著或状态证据不足也照实保留。", "",
        "## 1 数据准备", "", f"473 个 bulk 文件中，保留 423 位患者；41 个文件对应缺失生存时间，5 个对应非正生存时间，4 个为未选择的同病例重复样本。与补核源记录比较，事件状态冲突 {audit['current_vital_status_discordance']} 个，已保留死亡患者的死亡时间冲突 {audit['current_death_time_discordance']} 个。", "",
        "单细胞原矩阵 7186 × 23686，历史模型输入为与 bulk 顺序一致的 5000 个共有基因。count 保留用于模型；完整基因的归一化 log1p 表达用于注释。HVG 和样本协变量处理记录已保留。", "",
        "线粒体 QC 的数据限制仍存在：提供矩阵没有 MT- 前缀基因，不能重新计算可靠比例，未把该项写成通过；已计算基因数、文库量和分样本 QC 标志。原研究线粒体筛选细节尚未从可访问的原始方法中独立核实。", "",
        f"年龄、sex 源字段覆盖 423 人，可归组且无冲突分期覆盖 {clinical['complete_cases_all']} 人。本轮还从同一 TCGA 项目的 GDC 样本病理记录取得 {audit['pathology_tumor_content_available']} 个所选样本的切片肿瘤细胞百分比，按完全相同样本条码匹配并对多个切片取中位数。这是病理指标，不能与 RNA/DNA 估计纯度等同。", "",
        "## 2 baseline 和四项预测评估", "", "VAE、反卷积、Cox 原权重和患者划分均保留。原始 scSurv、bulk-only Cox、粗类型比例和随机状态聚合四类对照统一到同一患者版本；额外的状态比例 Cox 用于与随机状态聚合形成匹配比较。", "", "| 模型 | 测试 C-index | 1 年 AUC | 3 年 AUC | 5 年 AUC |", "|---|---:|---:|---:|---:|"]
    for name,r in c.items():
        values=r["test"]
        lines.append(f"| {name} | {values['c_index']:.3f} | "+" | ".join(f"{v['auc']:.3f}" if v['auc'] is not None else "不可评估" for v in values["auc"])+" |")
    t=b["metrics"]["test"]
    lines.extend(["",f"原 scSurv 的测试 KM 分组使用训练中位数阈值，log-rank p={t['logrank_p_train_median_cut']:.3f}；固定预测的 1000 次患者 bootstrap C-index 区间为 {t['bootstrap_fixed_prediction_ci']['lower']:.3f}–{t['bootstrap_fixed_prediction_ci']['upper']:.3f}。这是条件于保存模型的区间。", "",
        f"随机聚合 30 次，均在原粗类型内部打乱状态并保留大小，随机状态比例模型测试 C-index 中位数为 {random['random_test_C_median']:.3f}。这些结果尚不支持方法优于 bulk，也不能把打乱比较的简单比例当作严格置换 p 值。", "",
        "## 3 状态注释与风险聚合", "", "五类目标状态及对照的 marker、覆盖和支持情况逐一放在 状态注释与文档目标对照.md 与 document_target_state_evidence.json。每个实际 latent 类型内簇的 top marker 已保存；功能打分、样本复核和参数敏感性沿用第二轮结果。", "",
        "部分 T 细胞程序有支持。抑制性巨噬细胞、普遍增殖肿瘤和血管生成内皮细分未被当前证据充分确立；CAF 原身份和 ECM 相关证据保留，未强制给出 activated CAF 子状态。normal endothelial 和 low-proliferation tumor 也没有仅凭高状态证据不足就自动命名。", "",
        "按原细胞贡献求和 H[p,k]=Σ A[p,c]β[c]。这与 A[p,k]×β_eff[p,k] 完全等价，其中 β_eff 是患者在该状态内的丰度加权细胞系数；它不必在患者间恒定。这样既对应方案的贡献公式，也不擅自把变化的细胞系数替换为简单平均。", "",
        f"20 类贡献覆盖全部参考细胞，患者总分最大还原误差 {aggregation['max_saved_score_error']:.2e}。423 人均有可定义的正向贡献占比。主版本使用保存的原始系数原点，份额不表示死亡概率或因果责任。", "",
        "## 4 患者图谱、分型与生物学验证", "", f"R(p) 使用原始精确状态贡献，在训练患者上拟合标准化并通过 silhouette 在 2–5 组中选取 {s['k']} 组，再将同一中心用于验证和测试患者。分组选择没有使用生存显著性。", "",
        f"训练 log-rank p={s['train']['logrank_p']:.4g}，验证 p={s['validation']['logrank_p']:.3f}，测试 p={s['test']['logrank_p']:.3f}。因此仅标为探索性 S1/S2，不称已验证的 TME 预后亚型，也不强行给出文档举例中的 CAF/增殖等名称。", "",
        "已比较 ECM、TGF-beta、E2F、G2M、血管生成打分、免疫细胞组成、检查点基因表达和病理肿瘤细胞百分比。统计比较限训练患者并对所有所测特征做 BH 校正；图中描述并不代表独立外部验证。CAF/增殖型是否符合预期通路的假设据实际分型检验，未建立某种亚型时不凭通路得分强行命名。", "", "| 特征 | 训练亚型比较 BH q |", "|---|---:|"])
    for r in features:
        if r["feature"].startswith("heldout_") or r["feature"]=="pathology_tumor_cell_percent":
            lines.append(f"| {r['feature']} | {r.get('q_BH',float('nan')):.3g} |")
    lines.extend(["", "## 5 多因素 Cox 与系数图", "", f"年龄、sex、分期与原风险分数的多因素 Cox 已按训练完整病例拟合（n={clinical['training_fit_n']}），相同 {clinical['test_complete_cases']} 位完整资料测试患者中，临床单独 C={clinical['test_clinical_only_C_same_patients']:.3f}，加入风险 C={clinical['test_adjusted_model_C']:.3f}。训练内风险系数 p 值不能单独证明新的独立预测能力。", "",
        "原神经网络细胞系数按状态给出描述性分布图；其分布分位数不是置信区间。另按训练集逐状态拟合单变量丰度 Cox，提供系数、HR、95% CI、p 值、BH q 和森林图，用于状态级生存关联验证。该补充估计与原神经网络 β 不是同一个量，未替换主风险分数，也未虚构神经网络系数的常规 Cox p 值。", "",
        "## 6 稳健性：逐项交付", "", f"- Bootstrap：固定预测 C-index 1000 次；新版患者分型 200 次，固定组数的 ARI 中位数 {boot['ARI_median']:.3f}，2.5%–97.5% 分位数 {boot['ARI_2.5pct']:.3f}–{boot['ARI_97.5pct']:.3f}。分型 bootstrap 重新拟合标准化与 KMeans，未重新训练 scSurv。", "",
        "- 交叉验证：三类特征 Cox 的 5 折外层验证与内层正则参数选择。VAE、反卷积、参考划分冻结；该结果明确为条件特征模型 CV，不写成整条 scSurv 重新训练的 CV。", "",
        "- 不同聚类分辨率：0.3/0.6/1.0 及随机种子比较已保留；同时有功能程序支持细胞集合的对应分析，检查点相关精细边界仍明显敏感。", "",
        f"- marker/归一化敏感性：已有逐基因省略与 QC 标志排除；另比较 log1p 与 sqrt 文库归一化注释打分，主要 {len(normal['comparisons'])} 个程序组合中 {sum(r['sqrt_passes_rules'] for r in normal['comparisons'])} 个仍通过原样本筛查规则。此项冻结分组，不冒称重新训练模型。", "",
        f"- 比例风险假设：临床调整模型和 {len(ph)} 个单状态丰度 Cox 均有 rank-time Schoenfeld 检验。状态级 BH q<0.05 的项目有 {sum(r['PH_q_BH']<.05 for r in ph)} 个；未显著不等于假设被证明。", "", "条件 CV 汇总：", "", "| 特征模型 | 5 折 C-index 均值 | 折间标准差 |", "|---|---:|---:|"])
    for name,frame in cv.groupby("model"):
        lines.append(f"| {name} | {frame.c_index.mean():.3f} | {frame.c_index.std():.3f} |")
    if refit:
        lines.extend(["", "### 原 scSurv 生存头的直接重训补充", "",
            f"已另完成原 scSurv 生存头的五折重训：测试 C-index 均值 {refit['CV_mean_C']:.3f}，折间标准差 {refit['CV_fold_SD']:.3f}，共 {refit['OOF_n']} 人各进入一次外层测试。每折内部分出验证集早停；测试结局不参与该折拟合或早停。此结果与原单次划分不能直接当作改进比较。", "",
            f"已对训练患者进行 {refit['bootstrap_repeats']} 次有放回抽样并分别重训生存头，直接给出神经网络状态系数对比的 bootstrap SE、近似 Wald CI/p、BH q 和百分位区间。估计量为状态内平均细胞系数减全参考细胞平均系数，不是补充丰度 Cox 的系数。患者重采样与随机训练造成的波动均包含在这些重复中。", "",
            "上述 VAE、反卷积、状态定义和原验证集固定，属于条件生存头验证，未覆盖全流程重新拟合的不确定性。主模型权重、主风险分数与原图不覆盖。详见 [生存头交叉验证与系数不确定性](survival_refit/生存头交叉验证与系数不确定性.md)。"])
    lines.extend(["", "## 7 文档五类结果图", "", "完整文件索引见 document_figure_index.json。图中 D01–D20 与 state_annotation_table.json 一一对应。", ""])
    for category,files in figures.items():
        lines.append("- "+category+"："+"，".join("fig/"+f for f in files))
    lines.extend(["", "## 8 完成与限制", "", "用户重申的各类分析均已生成对应文件：数据、baseline 四项评估、状态证据、风险聚合、患者图谱和分型、四类对照、临床调整、通路和四项稳健性。结果未显著如实保留，不作为成功结论。", "",
        "仍需明确的边界：线粒体 QC 因给定数据缺失不可执行；部分预期状态不能确认；常规丰度 Cox 推断、原神经网络系数分布、重训神经网络状态系数对比的条件 bootstrap 推断是分别定义的量；当前交叉验证覆盖冻结表示后的特征模型及另行直接重训的原生存头，不是整条模型重训练；没有外部队列或因果验证。不能据此宣称所有科学目标已经验证成功。", "",
        "## 9 复跑", "", "使用原 Python 3.10 环境和项目已有 .analysis_deps；生存头脚本会校验协议后恢复已有运行结果：", "", "```powershell", "python scripts/assemble_document_results.py", "python scripts/validate_document_results.py", "python scripts/refit_scsurv_survival.py", "python scripts/report_survival_refit.py", "python scripts/finish_document_report.py", "python scripts/test_survival_refit_math.py", "python scripts/test_survival_refit_results.py", "python scripts/test_document_pipeline.py", "```", ""])
    (OUT / "按文档统一结果与交付核对.md").write_text("\n".join(lines),encoding="utf-8")
    files=[ROOT / "DOCUMENT_TASK_CHECKLIST.md",next(ROOT.glob("*.docx")),OUT / "analysis_contract.json",ROOT / "scripts/assemble_document_results.py",ROOT / "scripts/validate_document_results.py",Path(__file__)]
    if refit:
        files.extend(ROOT / "scripts" / name for name in ["refit_scsurv_survival.py","report_survival_refit.py","test_survival_refit_math.py","test_survival_refit_results.py"])
        files.append(OUT / "survival_refit/refit_protocol.json")
    save_json(OUT / "delivery_manifest.json",{"requirements":"Original proposal and user's explicit requirement list; checklist is only an execution ledger",
        "n_patients":len(patients),"n_state_categories":len(annotation),"figure_classes":list(figures),
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "scientific_status":"Exploratory same-cohort results; unavailable data and estimand distinctions explicitly reported"})
    print("Document-aligned report and five figure classes indexed",flush=True)


if __name__=="__main__":
    report()
