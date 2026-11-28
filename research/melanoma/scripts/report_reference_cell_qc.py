"""Readable report and review queue for source-labelled Endo./CAF cells."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/reference_cell_qc_audit_20261112'
d=pd.read_csv(OUT/'cell_qc_marker_review.csv')
s=json.loads((OUT/'qc_investigation_summary.json').read_text(encoding='utf8'))
assert len(d)==d.cell_id.nunique()==210
assert s['input_hashes_unchanged'] and s['all_six_original_metadata_columns_verified']
assert s['neighbour_scores_reproduced'] and s['cells_removed']==s['labels_changed']==0
low=d.cross_sample_same_label_share<.5
assert int(low.sum())==59
queue=d.loc[low].copy()
queue['review_reason']='cross_sample_neighbours_inconsistent_with_source_label'
queue['original_label_retained']=True
queue['deletion_recommended_by_this_audit']=False
queue['review_priority_existing_QC_flag']=queue.outlier_review_flag
keep=['cell_id','samples','cell.types','review_reason','original_label_retained',
      'deletion_recommended_by_this_audit','review_priority_existing_QC_flag',
      'matrix_total_counts','matrix_detected_genes','matrix_lt1700_review_only',
      'cross_sample_same_label_share','nearest_neighbour_majority_source_label',
      'Endo_VWF_CDH5_both_detected','CAF_DCN_LUM_both_detected',
      'Endo_genes_detected','CAF_ECM_genes_detected','Melanocytic_genes_detected',
      'Endo_normalized_sum','CAF_ECM_normalized_sum','Melanocytic_normalized_sum']
queue[keep].to_csv(OUT/'review_queue.csv',index=False,encoding='utf-8-sig')
within=[]
for (typ,sample),frame in d.groupby(['cell.types','samples']):
    lm=frame.cross_sample_same_label_share<.5
    if lm.sum()>=2 and (~lm).sum()>=2:
        pair='Endo_VWF_CDH5_both_detected' if typ=='Endo.' else 'CAF_DCN_LUM_both_detected'
        within.append({'source_label':typ,'source_sample':sample,
            'less_similar_cells':int(lm.sum()),'other_cells':int((~lm).sum()),
            'less_similar_pair_detected':int(frame.loc[lm,pair].sum()),
            'other_pair_detected':int(frame.loc[~lm,pair].sum()),
            'less_similar_median_genes':float(frame.loc[lm,'matrix_detected_genes'].median()),
            'other_median_genes':float(frame.loc[~lm,'matrix_detected_genes'].median())})
pd.DataFrame(within).to_csv(OUT/'within_sample_descriptive_comparison.csv',index=False,encoding='utf-8-sig')
font_path=Path('C:/Windows/Fonts/msyh.ttc')
fp=FontProperties(fname=str(font_path)) if font_path.exists() else None
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for i,(typ,cn,panel) in enumerate([('Endo.','内皮细胞','Endo'),('CAF','成纤维细胞','CAF_ECM')]):
    f=d[d['cell.types']==typ]
    lm=f.cross_sample_same_label_share<.5
    for j,field in enumerate(['matrix_detected_genes',panel+'_normalized_sum']):
        values=[f.loc[~lm,field].to_numpy(),f.loc[lm,field].to_numpy()]
        if j: values=[np.log1p(v) for v in values]
        axes[i,j].boxplot(values,tick_labels=['同类近邻≥8/15','同类近邻≤7/15'],showfliers=False)
        for k,v in enumerate(values):
            offset=np.random.default_rng(0).uniform(-.12,.12,len(v))
            axes[i,j].scatter(k+1+offset,v,s=12,alpha=.5,color=['#397B92','#CE8750'][k])
        axes[i,j].set_title(cn+('：检测到的基因数' if not j else '：本类参考基因表达合计（log1p）'),fontproperties=fp)
        for label in axes[i,j].get_xticklabels(): label.set_fontproperties(fp)
        axes[i,j].spines[['top','right']].set_visible(False)
        axes[i,j].grid(axis='y',alpha=.15)
fig.savefig(OUT/'cell_qc_marker_comparison.png',dpi=170)
plt.close(fig)

report='''# 内皮和成纤维细胞逐细胞核查（2026-11-12）

## 查到的主要问题

部分原标成内皮/成纤维细胞的细胞，在不同样本的表达近邻中不容易靠近同类，并且本类参考基因证据较弱。已有质量异常标志只能覆盖其中一小部分，不能把这些细胞统一归为低质量，也不能仅凭当前检查改成其他身份。

本次保留全部 7186 个参考细胞；针对其中 104 个 Endo. 和 106 个 CAF 作逐细胞检查。没有删细胞、改标签、替换模型输入、训练 scSurv 或聚类。

## 先排除了什么操作错误

- 准备对象的 7186 个细胞编号及顺序，与原发布注释文件一致。
- 原注释的 samples、cell.types、treatment.group、Cohort、no.of.genes、no.of.reads 六列，均与准备对象逐项一致；没有发现整理时标签错位。
- 上轮逐细胞近邻 CSV 没有细胞编号，本次先完整核对其标签和样本顺序，再重新计算 210 个目标细胞的近邻；逐细胞比例精确复现后才关联 QC 和表达。
- 检查前后 6 个来源文件哈希一致。具体邻居编号、来源样本和距离另存，可复查。

## 这里怎么分组

沿用上一轮 PCA 表达检查：每个细胞找其他来源样本的 15 个近邻。8 个以上属于同一来源粗类型的，放在“比较靠近同类”组；7 个以下的，放在“需要复核”组。此分组只用于调查，不是合格/不合格判定。

PCA 使用全参考表达，不是严格留一来源训练验证；原分类也不是独立真值。即便近邻不同类，也不能单凭这一点判定原分类错误。

## 1. 内皮细胞：18 个值得复核，但不是都测得很少

| 检查 | 比较靠近同类的 86 个 | 需要复核的 18 个 |
|---|---:|---:|
| 检测基因数中位数 | 4993.5 | 4227.5 |
| 原始总计数中位数 | 367986 | 178877 |
| 已有质量异常标志 | 2 | 2 |
| 发布矩阵重算基因数低于 1700 | 0 | 0 |
| 同时检测到 VWF 和 CDH5 | 77 | 3 |
| 黑色素细胞分化面板 5 个基因中至少检测到 3 个 | 1 | 12 |

18 个细胞中有 16 个没有已有质量异常标志，且没有一个发布矩阵检测基因数低于 1700。已有 QC 标志不足以解释整个组。

5 个黑色素细胞分化参考基因为 MLANA、PMEL、MITF、TYR、DCT。部分细胞存在多个相关基因的表达，不只是一项近邻结果。例如原标 Endo. 的 CY89CORE11_F03_S159_comb，来自 Mel89：检测到 5142 个基因，没有已有质量异常标志；VWF/CDH5 均未检测到，上述 5 个黑色素细胞分化基因均检测到。按当前宽基因总量归一化到 10000 后，PMEL 约 156、TYR 约 58、MLANA 约 17。

这提供了原标签与当前表达需要对照复核的证据，但不证明该细胞恶性，也不足以认定误标、污染、双细胞或任何具体原因。未作自动重新注释。

## 2. 成纤维细胞：41 个值得复核，情况更混杂

| 检查 | 比较靠近同类的 65 个 | 需要复核的 41 个 |
|---|---:|---:|
| 检测基因数中位数 | 6787 | 3500 |
| 原始总计数中位数 | 340331 | 437175 |
| 已有质量异常标志 | 4 | 5 |
| 发布矩阵重算基因数低于 1700 | 0 | 4 |
| 同时检测到 DCN 和 LUM | 56 | 7 |
| 6 个成纤维/ECM 参考基因的检测数量中位数 | 6 | 2 |

6 个参考基因为 COL1A1、COL1A2、COL3A1、DCN、LUM、PDGFRA。需要复核组的检测基因数较少，但总计数中位数更高，所以不能简单解释成测序总量少。高总计数也不能证明质量好；本组前 10 个基因占总计数的比例中位数约 22.2%，另一组约 17.0%，这只是表达集中程度描述，不是新的剔除阈值。

41 个细胞中有 36 个没有已有质量异常标志。它们中部分仍有多项成纤维相关表达，部分相应证据弱，不能一刀切删除或统一改标签。

## 3. 不是仅有一个来源样本、也不是简单换基因就消失

- 18 个内皮细胞分布于 8 个来源样本；41 个成纤维细胞分布于 11 个来源样本。
- 同一样本内也存在差别。例如 Mel79 的 9 个内皮细胞中，7 个落在复核组、2 个在另一组；两组检测基因数中位数分别 4283 和 4280，接近，但前者没有细胞同时检测到 VWF/CDH5，后者 2 个均检测到。数量小，只作个案描述。
- Mel75 的 27 个成纤维细胞中，复核组 3 个没有同时检测到 DCN/LUM，另一组 24 个全部同时检测到。这种差异仍可能受其他因素影响，不作因果解释。
- 四种基因选择下，同样的 18 个内皮细胞全部仍在复核侧；成纤维细胞四种选择下分别为 41、38、39、37 个，其中 37 个在四种选择下都在复核侧。

因此，单纯通过更换高变基因选法，不能解释或消除这里看到的全部差异。但本检查使用 PCA，不排除 scSurv 表示或聚类自身还会带来其他问题。

## 当前处理决定

1. 原标签保留，原模型输入不变，全部细胞保留。
2. 输出 59 个细胞的临时复核名单，记录编号、来源、QC、近邻和参考表达；它不是 59 个坏细胞名单。
3. 不把“没有异常标志”当作质量合格证明，也不把“近邻不同类”当作原标签错误证明。
4. 数据准备尚不能全部通过。下一步需要核对原研究给这些细胞标注身份的依据，再决定当前证据能支持怎样的使用和说明；不能凭这一轮检查直接删细胞或改标签。

线粒体基因缺失、housekeeping 未独立复算、来源与发布矩阵基因数口径、组织采样与 OS 起点等此前限制均未由本轮解决。

## 结果文件

- cell_qc_marker_review.csv：210 个细胞全部记录及各项参考基因表达。
- review_queue.csv：59 个临时复核对象，保留原标签，不建议据此自动删除。
- group_qc_comparison.csv：分组统计。
- source_sample_qc_comparison.csv：逐来源样本统计。
- within_sample_descriptive_comparison.csv：同一样本内两组的描述比较。
- cross_sample_neighbour_details.csv：3150 条近邻及距离，可追溯编号。
- qc_investigation_summary.json：核查范围、输入哈希、复现检查和限制。
- cell_qc_marker_comparison.png：分组的基因数和参考表达分布。

复跑：scripts/investigate_reference_cell_qc.py；报告：scripts/report_reference_cell_qc.py。
'''
(OUT/'细胞质控与身份参考核查.md').write_text(report,encoding='utf8')
(OUT/'report_verification.json').write_text(json.dumps({'passed':True,
    'target_cells':210,'review_cells':59,'neighbour_records':3150,
    'original_metadata_columns_verified':6,'neighbour_scores_reproduced':True,
    'cells_removed':0,'labels_changed':0,'scSurv_models_trained':0},indent=2),encoding='utf8')
assert len(pd.read_csv(OUT/'cross_sample_neighbour_details.csv'))==3150
print('Report, review queue and figure generated; all 210 source labels retained.')
