from pathlib import Path
import json
import numpy as np
import pandas as pd
import scanpy as sc
root=Path(r'D:\qisieducation\yan\scSurv-main')
expr_path=root/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad'
marker_path=root/'data/marker_sets_v1.json'
out=root/'outputs/end/GSE115978_marker核对_20261123'
out.mkdir(parents=True,exist_ok=True)
a=sc.read_h5ad(expr_path)
meta=json.loads(marker_path.read_text(encoding='utf-8'))
obs=a.obs.copy()
labels=obs['cell.types'].astype(str)
samples=obs['samples'].astype(str)
known=~labels.isin(['?','Undefined','nan','None'])
label_names=sorted(labels[known].unique())
# Broad annotated labels used as the target reference, only for lineage-level checks.
targets={
'T_lineage':['T.CD4','T.CD8','T.cell'], 'CD8_lineage':['T.CD8'],
'T_dysfunction_candidate':['T.CD4','T.CD8','T.cell'], 'cytotoxic_program':['T.CD4','T.CD8','T.cell','NK'],
'T_memory_stemlike_candidate':['T.CD4','T.CD8','T.cell'],
'macrophage_lineage':['Macrophage'], 'macrophage_SPP1_candidate':['Macrophage'],
'macrophage_C1Q_candidate':['Macrophage'], 'macrophage_M2like_candidate':['Macrophage'],
'macrophage_IFN_candidate':['Macrophage'], 'fibroblast_ECM':['CAF'], 'CAF_activation_candidate':['CAF'],
'melanoma_melanocytic':['Mal'], 'melanoma_AXL_candidate':['Mal'], 'proliferation':['Mal'],
'endothelial_lineage':['Endo.'], 'angiogenic_endothelial_candidate':['Endo.'], 'B_lineage':['B.cell']}
# Load all genes that occur in the curated marker panels once.
records=[]
for panel in meta['sets']:
    panel_id=panel['id']; expected=targets.get(panel_id,[])
    for gene in panel['genes']:
        records.append({'panel_id':panel_id,'role':panel['role'],'parent':panel.get('parent',''),'gene':gene,'target_labels':expected,'note':panel.get('note',''),'sources':';'.join(panel.get('sources',[]))})
unique_genes=list(dict.fromkeys(r['gene'] for r in records))
available=[g for g in unique_genes if g in a.var_names]
mat=a[:,available].X
if hasattr(mat,'toarray'): mat=mat.toarray()
mat=np.asarray(mat,dtype=np.float32)
gene_col={g:i for i,g in enumerate(available)}
rows=[]
for rec in records:
    gene=rec['gene']; target=rec['target_labels']
    row={k:v for k,v in rec.items() if k not in ['target_labels']}
    row['target_labels']=';'.join(target)
    row['表达矩阵中存在']=gene in gene_col
    row['原始标签可比较的样本数']=0
    row['样本内目标组均值更高的比例']=np.nan
    if gene not in gene_col or not target:
        row.update({'目标细胞数':0,'其他已标注细胞数':0,'目标细胞检出率':np.nan,'最高非目标类别':None,'最高非目标检出率':np.nan,'检出率差_百分点':np.nan,'目标组平均log1p表达':np.nan,'非目标组平均log1p表达':np.nan})
        rows.append(row); continue
    idx=gene_col[gene]; vals=mat[:,idx]
    tmask=known & labels.isin(target).to_numpy()
    omask=known & ~labels.isin(target).to_numpy()
    td=float((vals[tmask]>0).mean()) if tmask.sum() else np.nan
    od_by={lab:float((vals[known & (labels.to_numpy()==lab)]>0).mean()) for lab in label_names if lab not in target and np.any(known & (labels.to_numpy()==lab))}
    highest=max(od_by,key=od_by.get) if od_by else None
    oh=od_by[highest] if highest is not None else np.nan
    row.update({'目标细胞数':int(tmask.sum()),'其他已标注细胞数':int(omask.sum()),'目标细胞检出率':td,'最高非目标类别':highest,'最高非目标检出率':oh,'检出率差_百分点':(td-oh)*100 if np.isfinite(td) and np.isfinite(oh) else np.nan,'目标组平均log1p表达':float(vals[tmask].mean()) if tmask.sum() else np.nan,'非目标组平均log1p表达':float(vals[omask].mean()) if omask.sum() else np.nan})
    eligible=[]
    for sample in sorted(samples.unique()):
        sm=samples.to_numpy()==sample
        ts=sm & tmask; os=sm & omask
        if ts.sum()>=3 and os.sum()>=3:
            eligible.append(float(vals[ts].mean()>vals[os].mean()))
    row['原始标签可比较的样本数']=len(eligible)
    row['样本内目标组均值更高的比例']=float(np.mean(eligible)) if eligible else np.nan
    rows.append(row)
gene_df=pd.DataFrame(rows)
gene_df.to_csv(out/'marker逐基因表达核对.csv',index=False,encoding='utf-8-sig')
summary=[]
for panel_id,g in gene_df.groupby('panel_id',sort=False):
    first=g.iloc[0]
    present=g[g['表达矩阵中存在']]
    dif=present['检出率差_百分点'].dropna()
    summary.append({'marker面板':panel_id,'用途':first['role'],'对应原始大类':','.join(first['target_labels'].split(';')),'面板基因数':len(g),'表达矩阵中找到的基因数':int(g['表达矩阵中存在'].sum()),'基因逐项检出率差为正的数量':int((dif>0).sum()),'基因逐项检出率差为负或相等的数量':int((dif<=0).sum()),'目标组平均样本方向一致比例_面板中位数':float(present['样本内目标组均值更高的比例'].median()) if present['样本内目标组均值更高的比例'].notna().any() else np.nan,'面板说明':first['note'],'来源类别':first['sources']})
panel_df=pd.DataFrame(summary)
panel_df.to_csv(out/'marker面板核对汇总.csv',index=False,encoding='utf-8-sig')
# Record label cell counts and expression matrix input provenance.
counts=labels[known].value_counts().rename_axis('GSE原始细胞大类').reset_index(name='细胞数')
counts.to_csv(out/'GSE原始标签细胞数.csv',index=False,encoding='utf-8-sig')
info={'dataset':'GSE115978','cells':int(a.n_obs),'genes':int(a.n_vars),'known_broad_labels':label_names,'unknown_label_cells':int((~known).sum()),'matrix_layer':'prepared expression matrix; script treats positive values as detected genes; verify data-preparation provenance before interpreting as raw counts','marker_source_file':str(marker_path),'status':meta.get('status'),'gene_panels':len(meta['sets']),'unique_marker_genes':len(unique_genes),'available_unique_marker_genes':len(available),'missing_unique_marker_genes':sorted(set(unique_genes)-set(available)),'scope':'descriptive expression concordance against original broad labels; candidate-state panels are not validated as true state labels'}
(out/'核对口径.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
print(panel_df[['marker面板','用途','对应原始大类','面板基因数','表达矩阵中找到的基因数','基因逐项检出率差为正的数量','基因逐项检出率差为负或相等的数量','目标组平均样本方向一致比例_面板中位数']].to_string(index=False))


