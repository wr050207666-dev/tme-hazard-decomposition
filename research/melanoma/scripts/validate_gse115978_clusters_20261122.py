from pathlib import Path
import json
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT=Path(__file__).resolve().parents[1]
FORMAL=ROOT/'outputs'/'formal_455_document_validation_20261120'
RAW=ROOT/'outputs'/'data_preparation_v2'/'single_cell'/'single_cell_annotation.h5ad'
STATE=FORMAL/'cell_state_annotation'/'cell_states_and_latent.h5ad'
OUT=ROOT/'outputs'/'end'/'GSE115978聚类核对_20261122'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Arial Unicode MS']
plt.rcParams['axes.unicode_minus']=False

raw=sc.read_h5ad(RAW,backed='r')
state=sc.read_h5ad(STATE,backed='r')
if not raw.obs_names.equals(state.obs_names):
    raise ValueError('GSE115978 prepared matrix and saved cluster labels have different cell order/IDs')
obs=pd.DataFrame(index=raw.obs_names.copy())
obs.index.name='cell_id'
obs['source_cell_type']=raw.obs['cell.types'].astype(str).to_numpy()
obs['source_sample']=raw.obs['samples'].astype(str).to_numpy()
obs['global_leiden_r0.5']=state.obs['global_leiden_r05'].astype(str).to_numpy()
obs['within_lineage_cluster']=state.obs['within_state'].astype(str).to_numpy()
obs['within_lineage_resolution_0.3']=state.obs['within_r03'].astype(str).to_numpy()
obs['within_lineage_resolution_1.0']=state.obs['within_r10'].astype(str).to_numpy()
obs['state_code']=state.obs['state_plot_code'].astype(str).to_numpy()

panel_map={
 'T.CD4':'T_lineage','T.CD8':'T_lineage','T.cell':'T_lineage',
 'Macrophage':'macrophage_lineage','CAF':'fibroblast_ECM','Mal':'melanoma_melanocytic',
 'Endo.':'endothelial_lineage','B.cell':'B_lineage'
}
score_cols=['T_lineage','macrophage_lineage','fibroblast_ECM','melanoma_melanocytic','endothelial_lineage','B_lineage']
for c in score_cols:
    obs[c]=pd.to_numeric(state.obs[c].to_numpy(),errors='coerce')
obs['top_marker_panel']=obs[score_cols].idxmax(axis=1)
obs['expected_marker_panel']=obs['source_cell_type'].map(panel_map)
obs['marker_panel_match']=np.where(obs.expected_marker_panel.notna(),obs.top_marker_panel.eq(obs.expected_marker_panel),np.nan)

# Original GSE115978 cell labels versus global Leiden clusters in the saved scSurv latent space.
cell_order=['B.cell','CAF','Endo.','Macrophage','Mal','NK','T.CD4','T.CD8','T.cell','?']
cluster_order=sorted(obs['global_leiden_r0.5'].unique(),key=lambda x:int(x))
ct=pd.crosstab(obs['global_leiden_r0.5'],obs['source_cell_type']).reindex(index=cluster_order)
for c in cell_order:
    if c not in ct.columns: ct[c]=0
ct=ct[cell_order]
rowpct=ct.div(ct.sum(axis=1),axis=0)
rowpct.to_csv(OUT/'全局聚类与GSE原始细胞大类_行百分比.csv',encoding='utf-8-sig')
ct.to_csv(OUT/'全局聚类与GSE原始细胞大类_细胞数.csv',encoding='utf-8-sig')
cluster_to_type=ct.idxmax(axis=1)
cell_n=ct.sum(axis=1)
cluster_summary=pd.DataFrame({
 'global_cluster':cluster_order,
 'cells':[int(cell_n[x]) for x in cluster_order],
 'source_samples':[int(obs.loc[obs['global_leiden_r0.5'].eq(x),'source_sample'].nunique()) for x in cluster_order],
 'largest_original_cell_type':[cluster_to_type[x] for x in cluster_order],
 'largest_type_cells':[int(ct.loc[x].max()) for x in cluster_order],
 'largest_type_fraction':[float(rowpct.loc[x].max()) for x in cluster_order],
 'second_original_cell_type':[ct.loc[x].drop(cluster_to_type[x]).idxmax() for x in cluster_order],
 'second_type_fraction':[float(rowpct.loc[x].drop(cluster_to_type[x]).max()) for x in cluster_order]
})
markers=pd.read_csv(FORMAL/'cell_state_annotation'/'global_cluster_top50_markers.csv')
markers['group']=markers['group'].astype(str)
top_markers=(markers.sort_values(['group','scores'],ascending=[True,False]).groupby('group').head(5)
             .groupby('group')['names'].apply(lambda x:', '.join(map(str,x))).to_dict())
cluster_summary['top_5_expression_markers']=[top_markers.get(x,'') for x in cluster_order]
cluster_summary.to_csv(OUT/'全局聚类组成与代表marker.csv',index=False,encoding='utf-8-sig')

# Each cell receives the broad label most common in its global Leiden cluster,
# then is compared with its source label. This is descriptive, not an independent classifier.
obs['cluster_majority_source_label']=obs['global_leiden_r0.5'].map(cluster_to_type)
obs['same_as_cluster_majority']=obs['source_cell_type'].eq(obs['cluster_majority_source_label'])
obs.to_csv(OUT/'逐细胞聚类与marker核对.csv',encoding='utf-8-sig')

# T-cell per-cell gene-level inspection from GSE115978's prepared log1p expression matrix.
t_gene_panel=['CD3D','CD3E','TRAC','CD8A','CD8B','NKG7','GNLY','PRF1','GZMB','GZMH','CTSW',
              'PDCD1','LAG3','HAVCR2','TOX','TIGIT','CTLA4','CXCL13','TCF7','CCR7','IL7R','LEF1']
available_t_genes=[g for g in t_gene_panel if g in raw.var_names]
t_mask=raw.obs['cell.types'].astype(str).isin(['T.CD4','T.CD8','T.cell']).to_numpy()
t_view=raw[t_mask,available_t_genes]
t_expr=t_view.X.to_memory() if hasattr(t_view.X,'to_memory') else t_view.X
if hasattr(t_expr,'toarray'): t_expr=t_expr.toarray()
t_expr=np.asarray(t_expr)
t_obs=obs.loc[obs['source_cell_type'].isin(['T.CD4','T.CD8','T.cell'])].copy()
t_obs['top_T_marker_gene_in_panel']=[available_t_genes[i] for i in np.argmax(t_expr,axis=1)]
t_obs['top_T_marker_log1p_expression']=np.max(t_expr,axis=1)
for j,g in enumerate(available_t_genes): t_obs[f'log1p_{g}']=t_expr[:,j]
t_obs.to_csv(OUT/'T细胞逐细胞marker基因表达.csv',encoding='utf-8-sig')
t_summary=[]
for label,idx in t_obs.groupby('source_cell_type').groups.items():
    sub=t_obs.loc[idx]
    rec={'source_T_label':label,'cells':len(sub)}
    for g in available_t_genes:
        vals=sub[f'log1p_{g}'].to_numpy()
        rec[f'{g}_mean_log1p']=float(np.mean(vals))
        rec[f'{g}_detected_fraction']=float(np.mean(vals>0))
    t_summary.append(rec)
pd.DataFrame(t_summary).to_csv(OUT/'T细胞marker表达按原始大类汇总.csv',index=False,encoding='utf-8-sig')

# Same-GSE marker-panel score check. NK and unknown labels are not scored because this set of
# exclusive lineage panels does not include an NK-specific panel or a label for unknown cells.
scored=obs[obs['expected_marker_panel'].notna()].copy()
marker_summary=(scored.groupby('source_cell_type',observed=True)
 .agg(cells=('marker_panel_match','size'),cells_top_expected_panel=('marker_panel_match','sum'),
      proportion_top_expected_panel=('marker_panel_match','mean'),
      mean_expected_panel_score=('expected_marker_panel',lambda x: np.nan))
 .reset_index())
# Compute mean of the appropriate expected panel for each source lineage.
mean_expected=[]
for _,r in marker_summary.iterrows():
    panel=panel_map[r.source_cell_type]
    mean_expected.append(float(scored.loc[scored.source_cell_type.eq(r.source_cell_type),panel].mean()))
marker_summary['mean_expected_marker_score']=mean_expected
marker_summary=marker_summary.drop(columns='mean_expected_panel_score')
marker_summary.to_csv(OUT/'原始大类与marker表达分数核对.csv',index=False,encoding='utf-8-sig')

# Summary metrics. Purity is the proportion agreeing with each global cluster's majority label.
labels=obs['source_cell_type'].astype(str)
clusters=obs['global_leiden_r0.5'].astype(str)
purity=float(cluster_summary['largest_type_cells'].sum()/len(obs))
summary={
 'dataset':'GSE115978', 'input_cells':int(len(obs)), 'source_label_categories_including_unknown':int(obs.source_cell_type.nunique()),
 'annotated_broad_cell_classes_excluding_unknown':int(obs.loc[obs.source_cell_type.ne('?'),'source_cell_type'].nunique()),
 'global_leiden_clusters':int(len(cluster_order)), 'global_leiden_resolution':0.5,
 'cluster_majority_agreement_fraction':purity,
 'adjusted_rand_index_source_type_vs_global_cluster':float(adjusted_rand_score(labels,clusters)),
 'normalized_mutual_information_source_type_vs_global_cluster':float(normalized_mutual_info_score(labels,clusters)),
 'marker_panel_scored_cells':int(scored.shape[0]),
 'marker_panel_top_expected_fraction':float(scored.marker_panel_match.mean()),
 'marker_panel_excluded_labels':['NK','?'],
 'within_lineage_clusters':int(obs.within_lineage_cluster.nunique()),
 'interpretation':'Same-dataset consistency check. Broad type agreement and marker support do not independently prove cell identity or functional state.'
}
(OUT/'核对结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

# Chart 1: each global Leiden cluster's original source-label composition.
fig,ax=plt.subplots(figsize=(13,7.5),layout='constrained')
rowpct_display=rowpct[cell_order].rename(columns={'?':'未注明(?)'})
sns.heatmap(rowpct_display,cmap='Blues',vmin=0,vmax=1,annot=True,fmt='.0%',
            linewidths=.4,linecolor='white',cbar_kws={'label':'该聚类中细胞占比'},ax=ax)
ax.set_title('GSE115978：scSurv潜在空间全局聚类与原始细胞大类对照')
ax.set_xlabel('GSE115978原始细胞大类标注（“未注明”不是一种细胞）')
ax.set_ylabel('Leiden聚类（分辨率0.5）')
fig.savefig(OUT/'01_聚类与原始细胞大类对照.png',dpi=180)
plt.close(fig)

# Chart 2: same-GSE per-cell marker-panel concordance by source type.
fig,ax=plt.subplots(figsize=(10,5.5),layout='constrained')
plot=marker_summary.sort_values('proportion_top_expected_panel',ascending=False)
ax.bar(plot.source_cell_type,plot.proportion_top_expected_panel,color='#3b82a0')
ax.set_ylim(0,1.14)
ax.set_ylabel('该细胞大类中，预设大类marker分数最高的细胞比例')
ax.set_xlabel('GSE115978原始细胞大类')
ax.set_title('逐细胞marker分数与原始大类标注的一致情况')
for i,r in enumerate(plot.itertuples()):
    ax.text(i,r.proportion_top_expected_panel+0.025,f'{r.proportion_top_expected_panel:.0%}\n{int(r.cells_top_expected_panel)}/{int(r.cells)}',ha='center',va='bottom',fontsize=9)
ax.tick_params(axis='x',rotation=30)
fig.savefig(OUT/'02_逐细胞marker大类一致性.png',dpi=180)
plt.close(fig)

# Report human-readable limits and methods.
readme=f'''# GSE115978 聚类核对\n\n## 核对了什么\n\n使用 GSE115978 的 7,186 个单细胞（9 个有名大类，另有 1 个“?”未注明类别）。把原数据已有的细胞大类标签，与 scSurv 潜在空间上的全局 Leiden 聚类（分辨率 0.5）逐簇对照；再对每个有对应 marker 面板的细胞，检查该细胞的最高大类 marker 分数是否对应原始标签。\n\n## 结果\n\n- 全局 Leiden 得到 {len(cluster_order)} 个簇。\n- 按每个簇里占最多的原始细胞大类给该簇命名，{purity:.1%} 的细胞落在与自己原始标签相同的“多数大类”簇中。\n- 原始标签与全局聚类的 ARI={summary['adjusted_rand_index_source_type_vs_global_cluster']:.3f}，NMI={summary['normalized_mutual_information_source_type_vs_global_cluster']:.3f}。它们描述两种分组的一致程度，不是正确率。\n- 在 {summary['marker_panel_scored_cells']} 个有对应大类 marker 面板的细胞中，{summary['marker_panel_top_expected_fraction']:.1%} 的细胞，其预设大类 marker 分数在所比较的大类面板中最高。NK 和“?”未纳入这一比例：本次大类面板没有独立的 NK 专属面板，“?”也没有明确原始身份。\n\n## 结果怎么理解\n\n大类层面有一定对应，但不是每个聚类都只含一种细胞；请看 01 图和 `全局聚类组成与代表marker.csv` 中每簇比例。02 图是同一 GSE 数据中的表达核对，说明 marker 与原始标注有多一致，不等于外部验证。\n\n细分功能状态（例如 T 细胞的记忆样、功能障碍、细胞毒表达组）仍属于表达线索支持的命名。本核对没有证明每个细胞的功能身份，也没有证明这些状态会导致患者生存变化。聚类和 marker 检查使用同一份 GSE 数据；要做独立确认，需要另一份带细胞标签的单细胞数据或实验标注。\n\n分辨率 0.5 的全局 Leiden 结果用于大类对照。后续的类型内细分是按原始大类分别聚类，因此不能再拿同一原始大类标签来证明那些类型内细分正确。\n\n线粒体比例仍无法计算，本次核对没有补上这项 QC。\n\n## 文件\n\n- `01_聚类与原始细胞大类对照.png`：13 个全局聚类对原始细胞大类标签的比例热图；“?”表示未注明，不是细胞类型。\n- `02_逐细胞marker大类一致性.png`：逐细胞 marker 分数与原始标签的一致比例。\n- `逐细胞聚类与marker核对.csv`：每个细胞一行，含原始大类、全局簇、类型内簇、marker最高分面板及是否匹配。\n- `全局聚类组成与代表marker.csv`：每簇细胞数、样本数、主要原始大类比例和前5个差异表达 marker。\n- `原始大类与marker表达分数核对.csv`：各原始大类对应的逐细胞 marker 面板一致情况。\n- `T细胞逐细胞marker基因表达.csv`：3,321 个原始标注 T 细胞的 marker 基因表达；TRAC 在当前输入中缺失。\n- `T细胞marker表达按原始大类汇总.csv`：按原始 CD4、CD8 和其他 T 标签统计 marker 平均表达和检出比例。\n- `全局聚类与GSE原始细胞大类_细胞数.csv` / `_行百分比.csv`：交叉表。\n- `核对结果摘要.json`：指标和口径。\n'''
(OUT/'说明.md').write_text(readme,encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('OUTPUT',OUT)
