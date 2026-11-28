"""Report conditional original scSurv head CV and coefficient uncertainty."""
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
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_research_baseline import save_json
from finish_document_report import display_state

DOC=ROOT / "outputs/document_pipeline_v1"
OUT=DOC / "survival_refit"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mitochondrial_check():
    a=sc.read_h5ad(ROOT / "outputs/research_v1/single_cell_annotation.h5ad",backed="r")
    genes=set(a.var_names.str.upper())
    canonical=["MT-ATP6","MT-ATP8","MT-CO1","MT-CO2","MT-CO3","MT-CYB","MT-ND1","MT-ND2","MT-ND3","MT-ND4","MT-ND4L","MT-ND5","MT-ND6","MT-RNR1","MT-RNR2"]
    aliases=["MTCO1","MTCO2","MTCO3","MTND1","MTND2","MTND3","MTND4","MTND4L","MTND5","MTND6","MTATP6","MTATP8","MTCYB","COX1","COX2","COX3","ATP6","ATP8","ND1","ND2","ND3","ND4","ND4L","ND5","ND6","CYTB","RNR1","RNR2"]
    result={"canonical_protein_rRNA_symbols_checked":canonical,"potential_aliases_checked":aliases,
        "canonical_present":[g for g in canonical if g in genes],"alias_candidates_present":[g for g in aliases if g in genes],
        "MT_prefix_genes_present":sorted(g for g in genes if g.startswith("MT-")),
        "fraction_status":"Unavailable, not zero and not passed; do not substitute nuclear mitochondrial-function genes",
        "original_method_access":"NCBI primary-article BioC request returned HTTP 429; no further repeated requests made",
        "scope":"Read-only coverage audit of supplied matrix, no new dataset or fabricated QC threshold"}
    save_json(DOC / "mt_gene_coverage_check.json",result);a.file.close()
    return result


def main():
    progress=read(OUT / "progress.json")
    if progress.get("phase")!="complete" or progress.get("bootstrap",0)<100:
        raise RuntimeError("Refit run is not complete")
    cv=read(OUT / "scsurv_head_cross_validation.json")
    infer=read(OUT / "neural_state_coefficient_inference.json")
    predictions=pd.DataFrame(read(OUT / "out_of_fold_predictions.json")).set_index("patient_id")
    assert len(predictions)==423 and predictions.index.is_unique
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    axes[0].bar([str(f["fold"]) for f in cv["folds"]],[f["metrics"]["c_index"] for f in cv["folds"]],color="#4c78a8")
    axes[0].axhline(.5,color="grey",ls="--");axes[0].set_ylim(0,1);axes[0].set_xlabel("Outer fold")
    axes[0].set_ylabel("Test C-index");axes[0].set_title(f"Original scSurv head refit\nmean={cv['mean_test_C']:.3f}, fold SD={cv['fold_test_C_SD']:.3f}")
    for high,name,color in [(False,"Low", "#4c78a8"),(True,"High", "#e45756")]:
        subset=predictions.loc[predictions.high_risk_train_cut==high]
        KaplanMeierFitter().fit(subset.time/365.25,subset.event,label=f"{name} n={len(subset)}").plot_survival_function(ax=axes[1],color=color,ci_show=True)
    high=predictions.high_risk_train_cut.to_numpy();time=predictions.time.to_numpy();event=predictions.event.to_numpy()
    p=float(logrank_test(time[high],time[~high],event_observed_A=event[high],event_observed_B=event[~high]).p_value)
    axes[1].set_xlabel("Years");axes[1].set_ylabel("Estimated survival");axes[1].set_title(f"OOF groups using fold-training cut\nExploratory log-rank p={p:.2g}")
    for fold in cv["folds"]:
        auc=fold["metrics"]["auc"]
        axes[2].plot([v["years"] for v in auc],[v["auc"] if v["auc"] is not None else np.nan for v in auc],marker="o",label=f"Fold {fold['fold']}")
    axes[2].set_ylim(0,1);axes[2].axhline(.5,color="grey",ls="--");axes[2].set_xlabel("Prediction horizon (years)")
    axes[2].set_ylabel("IPCW dynamic AUC");axes[2].legend(fontsize=8);axes[2].set_title("Held-out patients in each fold")
    fig.tight_layout();fig.savefig(OUT / "scsurv_head_cv.png",dpi=150);plt.close(fig)
    rows=sorted(infer["rows"],key=lambda r:r["coefficient_contrast"])
    annotation=read(DOC / "state_annotation_table.json");code={r["state_id"]:r["plot_code"] for r in annotation}
    fig,ax=plt.subplots(figsize=(13,8));y=np.arange(len(rows))
    ax.errorbar([r["coefficient_contrast"] for r in rows],y,
        xerr=[[r["coefficient_contrast"]-r["Wald_lower95"] for r in rows],[r["Wald_upper95"]-r["coefficient_contrast"] for r in rows]],fmt="o",capsize=3)
    ax.axvline(0,color="grey",ls="--")
    ax.set_yticks(y,[code[r["state_id"]]+" "+display_state(r["state_id"]) for r in rows],fontsize=8)
    ax.set_xlabel("Mean neural cell-coefficient contrast vs all-reference mean (95% conditional Wald CI)")
    ax.set_title(f"Original scSurv decoder refits: {infer['bootstrap_repeats']} training-patient bootstraps")
    fig.tight_layout();fig.savefig(OUT / "neural_state_contrast_bootstrap.png",dpi=150);plt.close(fig)
    shutil.copyfile(OUT / "scsurv_head_cv.png",DOC / "fig/01_scsurv_head_cv.png")
    shutil.copyfile(OUT / "neural_state_contrast_bootstrap.png",DOC / "fig/03_neural_state_contrast_bootstrap.png")
    mt=mitochondrial_check()
    features=read(OUT / "frozen_feature_checks.json")
    train_stats=read(OUT / "bootstrap_training.json")
    lines=["# scSurv 生存头重训交叉验证与状态系数不确定性", "", "本补充对应原方案的交叉验证、bootstrap 及状态系数图要求。沿用原 scSurv 的网络、Adam、学习率、细胞随机小批量和 Cox Efron 目标；没有新增网络结构、损失或研究任务。主分析的原权重和患者分数未覆盖。", "",
        "## 1 本次重新拟合的范围", "", "使用生存训练前保存的第二阶段权重。已逐项核对，该权重和最终权重之间只有预后头参数不同，编码器和反卷积参数完全相同。因此本次固定它们并在患者划分或重采样后重新训练原预后头。", "",
        f"为省去不参与 Cox 损失的表达重建，缓存冻结编码器的后验参数；缓存均值与原保存 latent 的最大误差为 {features['max_saved_posterior_mean_error']:.2e}。Efron 损失的值和梯度已与原实现核对，包含结事件和 bootstrap 重复患者。", "",
        "这属于冻结表示/反卷积后的 scSurv 生存头重训验证，不是 VAE→反卷积→Cox 的全流程重新训练。全队列表达参与过无监督反卷积，因此仍是既定队列 transductive 分析。", "",
        "## 2 五折结果", "", "每个外层训练部分再划分训练/验证患者，用验证集早停；外层测试患者不进入该折的生存损失或早停选择。参考单细胞划分沿用原设置。", "", "| 折 | 训练患者 | 内层验证 | 外层测试 | 测试 C-index | 训练轮数 |", "|---|---:|---:|---:|---:|---:|"]
    for f in cv["folds"]:
        lines.append(f"| {f['fold']} | {len(f['train_ids'])} | {len(f['validation_ids'])} | {len(f['test_ids'])} | {f['metrics']['c_index']:.3f} | {f['training']['epochs_run']} |")
    lines.extend(["",f"五折 C-index 均值为 {cv['mean_test_C']:.3f}，折间标准差 {cv['fold_test_C_SD']:.3f}。折间标准差不是 95% 置信区间；这也不是对原单次划分 0.602 的受控算法改进比较。", "",
        f"423 位患者均恰好一次出现在外层测试中。每折按该折训练风险中位数分高/低组，合并 OOF 分组的探索性 log-rank p={p:.3g}。不同折 Cox 原始分数存在任意偏移，没有将原始分数直接混合计算一个总 C-index。", "",
        "每折 1/3/5 年 AUC、训练阈值及患者 ID 均保存在 scsurv_head_cross_validation.json。同队列结局先前已被查看，本结果仍是探索性分析，不声称独立外部验证。各折训练集相互重叠，因此合并 OOF 分组的常规 log-rank p 没有校正交叉拟合产生的依赖，只作为描述性结果，不作确证性检验，也不等同于基于状态贡献聚类的 S1/S2 亚型验证。", "",
        "## 3 直接对应神经网络的状态系数图", "", "先在原始训练/验证划分上重新拟合原预后头，作为本次系数推断的点估计。然后对训练患者有放回抽样 100 次，每次从同一无监督权重重新训练预后头。验证集、VAE、反卷积和状态标签固定。", "",
        "估计对象是：某状态内参考细胞系数的平均值，减去全参考细胞系数平均值。该对比明确了参考原点，给所有细胞系数同时加常数不会改变结果。它是神经网络系数的状态汇总，不是另一个状态丰度 Cox 的系数。", "",
        "提供 bootstrap 标准误、基于该标准误的近似正态 Wald 95% 区间与双侧 p 值、BH q、百分位区间以及 bootstrap 偏差。重复之间同时存在患者抽样变化与随机训练变化，两者均进入该波动估计。Wald p 是近似推断，不是精确置换检验；100 次 bootstrap 的精度有限。", "",
        "不确定性条件于固定的单细胞参考、反卷积、状态定义和验证集；它没有覆盖所有数据处理与重新训练 VAE 的变化。点估计来自本次重训，未冒称原冻结模型点估计本身被改变。", "", "| 状态编号 | 系数对比 | 近似 Wald 95% CI | p（bootstrap SE） | BH q |", "|---|---:|---|---:|---:|"])
    for r in rows:
        pvalue=f"{r['p_Wald_bootstrap_SE']:.3g}" if r['p_Wald_bootstrap_SE'] is not None else "不可评估"
        lines.append(f"| {code[r['state_id']]} | {r['coefficient_contrast']:.3f} | {r['Wald_lower95']:.3f}–{r['Wald_upper95']:.3f} | {pvalue} | {r.get('q_BH',float('nan')):.3g} |")
    lines.extend(["", "完整状态名称对应主目录 state_annotation_table.json。图中正负是相对指定参考的系数方向，不直接等于死亡原因或干预因果效应。", "",
        "## 4 数据限制复核", "", "另外核查了常见线粒体编码蛋白/rRNA 的标准符号及常见旧别名，均未在提供的完整基因矩阵中找到。故线粒体比例仍不可评估，不能写成 0% 或已通过。核查明细在主目录 mt_gene_coverage_check.json。没有用核编码的线粒体功能基因替代这一 QC 分子。", "",
        "## 5 文件", "", "- scsurv_head_cross_validation.json / out_of_fold_predictions.json：五折划分、结果与逐患者 OOF。", "- neural_state_coefficient_inference.json：直接神经网络状态系数对比及推断定义。", "- coefficient_bootstrap_samples.npz：100 次样本；bootstrap_training.json：各次训练轮数。", "- refit_protocol.json / frozen_feature_checks.json：配置与冻结参数核查。", "- 主目录 fig/01_scsurv_head_cv.png 和 fig/03_neural_state_contrast_bootstrap.png：对应结果图。", ""])
    (OUT / "生存头交叉验证与系数不确定性.md").write_text("\n".join(lines),encoding="utf-8")
    save_json(OUT / "refit_report_summary.json",{"CV_mean_C":cv["mean_test_C"],"CV_fold_SD":cv["fold_test_C_SD"],
        "OOF_n":len(predictions),"OOF_group_logrank_p":p,"bootstrap_repeats":infer["bootstrap_repeats"],
        "bootstrap_max_epochs_hit":sum(r["reached_max_epochs"] for r in train_stats),
        "scope":"Conditional original scSurv head refits, with explicitly reference-centered neural state coefficients; main model untouched"})
    print("Conditional scSurv refit report written",flush=True)


if __name__=="__main__":
    main()
