"""Report the completed preparation diagnostics; does not edit model inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/feature_selection_comparison_20261112'
s = json.loads((OUT/'comparison_summary.json').read_text(encoding='utf8'))
assert s['preparation_inputs_unchanged'] and s['models_trained'] == 0
assert s['new_clusters'] == 0 and s['current_selection_reproduced']
rows = []
for c in s['choices']:
    per = {x['source_label']: x for x in c['per_label']}
    genes = pd.read_csv(OUT/(c['choice']+'_genes.csv')).gene
    assert len(genes) == genes.nunique() == 5000
    cells = pd.read_csv(OUT/(c['choice']+'_per_cell_diagnostic.csv'))
    assert len(cells) == 6879 and cells.same_label_neighbour_share.between(0,1).all()
    rows.append({'choice':c['choice'], 'pool_genes':c['pool_genes'],
                 'markers_selected':c['reference_marker_genes_selected'],
                 'CAF_neighbour_share':per['CAF']['sample_balanced_neighbour_share'],
                 'Endo_neighbour_share':per['Endo.']['sample_balanced_neighbour_share'],
                 'all_type_macro_neighbour_share':c['macro_sample_balanced_neighbour_share']})
t = pd.DataFrame(rows)
t.to_csv(OUT/'comparison_metrics.csv', index=False, encoding='utf-8-sig')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
names = ['A: Current', 'B: Pooled HVG', 'C: Min3 + sample', 'D: Min3 + pooled']
xx = np.arange(4)
axes[0].bar(xx, t.markers_selected, color=['#3D6482','#4C9F9A','#E0AD55','#9983B5'])
for i,n in enumerate(t.markers_selected):
    axes[0].text(i,n+1,str(n),ha='center')
axes[0].set(ylim=(0,80), ylabel='Reference marker genes selected (out of 75)',
            title='More markers retained does not establish better input')
axes[0].set_xticks(xx, names, rotation=18, ha='right')
axes[1].plot(xx,t.CAF_neighbour_share*100,'o-',label='CAF source label')
axes[1].plot(xx,t.Endo_neighbour_share*100,'s-',label='Endothelial source label')
axes[1].plot(xx,t.all_type_macro_neighbour_share*100,'^-',label='Mean across 7 source labels')
axes[1].set(ylim=(0,100),ylabel='Same-label neighbours from other samples (%)',
            title='Exploratory PCA expression-space diagnostic')
axes[1].set_xticks(xx, names, rotation=18, ha='right')
axes[1].legend(fontsize=8,loc='lower right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
fig.savefig(OUT/'gene_choice_comparison.png',dpi=170)
plt.close(fig)

descriptions = ['现有：约 1% 覆盖＋按样本选高变基因',
                '只改高变基因选择：合在一起选，不按样本优先排序',
                '只放宽覆盖：两边至少 3 个观测，仍按样本选高变基因',
                '同时放宽覆盖，并合在一起选高变基因']
table = '\n'.join(f"| {chr(65+i)} | {descriptions[i]} | {int(r.pool_genes)} | {int(r.markers_selected)}/75 | {r.CAF_neighbour_share*100:.1f}% | {r.Endo_neighbour_share*100:.1f}% | {r.all_type_macro_neighbour_share*100:.1f}% |" for i,r in t.iterrows())
report = f'''# 数据准备：四种基因选择的比较（2026-11-12）

## 结论

换一种高变基因选法，可以保留更多预设 marker，但本次直接表达检查没有显示内皮细胞的跨样本相近程度随之明显提高。不能把 marker 落选直接判作细胞分组不清楚的主要原因，也不能只凭 marker 数量选新输入。

本轮不替换当前输入。A 的 5000 个基因已精确复现；B/C/D 只保存诊断基因名单与统计，不生成替代模型输入，不训练或聚类。原数据准备仍未全项通过。

## 为什么比较这四种

原方案 7.1 要求 QC、高变基因及批次处理或样本协变量控制，没有规定约 1% 门槛、5000 这个数量或按样本优先的高变基因排序。为了拆开上次发现的两个问题，固定 5000 个基因，比较覆盖规则和高变基因选择方式的四种组合。

没有强行把 marker 塞进输入，没有使用患者生存结局，没有搜索更多阈值或新网络。B/D 仅在本诊断的基因选择环节不按样本排序；这不代表计划取消 scSurv 的样本协变量，也不能声称已解决批次效应。

## 怎么检查“留下的基因是否保留了细胞差别”

只数 marker 不够，因此另做直接表达检查：

1. 每套都取 5000 个基因；统一用单细胞宽基因对象的总计数归一化到 10000，再 log1p。
2. 用 PCA 将表达压缩为 30 个坐标。这里只用于快速查看输入信息，不是 scSurv 的 VAE。
3. 对每个细胞，找来自其他来源样本的 15 个最近细胞，计算其中多少仍属于原来同一粗类型。
4. 先在每个来源样本内平均，再对同一类型的样本平均，避免大样本直接压过小样本。最后可对 7 个粗类型取等权平均。
5. 来源未知的 307 个细胞不参与该检查；保留数据中并未删除。原 T.CD4/T.CD8/T.cell 只在这个粗类型诊断中合并为 T，没有改原注释。

PCA 使用全部参考细胞表达；同来源细胞只在近邻查找时排除。因此这不是严格留一来源样本训练验证，也不是独立生物学验证。原注释仅作已有参考，不是独立真值。相近比例也不是模型准确率。

## 实际结果

表中的相近比例，表示上述 15 个其他样本近邻中与当前来源粗类型相同的平均比例。

| 方案 | 改动 | 候选池基因 | 入选 marker | 成纤维/CAF 相近比例 | 内皮相近比例 | 七类等权平均 |
|---|---|---:|---:|---:|---:|---:|
{table}

所有方案均选 5000 个基因。上述小差异是描述性结果，没有据此报告显著性或优越性。

## 这些数字具体说明什么

- B 相比 A 多纳入 15 个参考基因，同时失去 PCNA，净增加 14 个，从 53 变 67。并不是所有目标面板都改善：增殖面板由 6/6 变为 5/6，T 身份面板仍是 0/3。
- B 的内皮身份面板由 0/5 变 4/5；成纤维/ECM 面板由 2/6 变 6/6。但内皮相近比例约 59.3% 基本未变，CAF 由约 61.4% 变为 62.6%。不能仅凭面板更全认定细胞差异保留得明显更好。
- 放宽覆盖后候选池由 15137 增至 19243，但没有自动解决上述问题。没有理由仅为了留下更多基因就降低门槛。
- D 的七类平均约 75.6%，A 约 75.3%；不足以根据本项探索性检查选定 D，更不能推断生存模型会提高。
- 内皮按来源样本表现差异很大。例如 A 中 Mel53/Mel75/Mel80 的同类近邻比例为 100%，Mel103 为约 3.3%、Mel121.1 为 0%；后两者仅分别 2 个和 1 个内皮细胞。样本内细胞数、原注释、表达背景、PCA 的表达方式及其他因素都可能影响结果，不能直接断言是批次、错误注释或低质量。

## 接下来的处理顺序

先保留 A 及全部调查结果，暂不更换输入，也不做 VAE、反卷积、Cox 或 latent 聚类。基因筛选的来源和可能影响已查到；尚未证明改变筛选更好。

下一项回到数据 QC：针对原标注 Endo./CAF 中在不同样本间表现不一致的细胞，检查原始总计数、检测基因数、已有 QC 标志和参考基因的共同表达。这样才能区分“只是输入选基因的问题”与“细胞本身或来源之间还有需要核查的地方”。不预设要删除、改标签或换聚类。

MT 基因缺失、housekeeping 未独立复算、来源与发布矩阵检测基因数不一致、组织采样与 OS 计时关系等原有限制保持不变。

## 文件

- `comparison_summary.json`：比较协议、完整指标、输入哈希及限制。
- `comparison_metrics.csv`：上表对应数值。
- `panel_coverage_comparison.csv`：18 组面板在四套选择中的覆盖。
- `cross_sample_neighbours_by_source_sample.csv`：逐来源样本诊断。
- `A_current_genes.csv` 至 `D_min3_pooled_HVG_genes.csv`：四套诊断基因名单。
- `gene_choice_comparison.png`：比较图。
- 复跑：`scripts/compare_preparation_gene_choices.py`；本报告生成：`scripts/report_gene_choice_comparison.py`。
'''
(OUT/'四种基因选择比较与下一步.md').write_text(report,encoding='utf8')
(OUT/'report_verification.json').write_text(json.dumps({'passed':True,
    'choices_checked':4,'each_choice_genes':5000,'diagnostic_cells_per_choice':6879,
    'current_selection_reproduced':True,'original_inputs_unchanged':True,
    'models_trained':0,'new_clusters':0},indent=2),encoding='utf8')
print('Report and figure generated; four candidate lists and diagnostic ranges checked.')
