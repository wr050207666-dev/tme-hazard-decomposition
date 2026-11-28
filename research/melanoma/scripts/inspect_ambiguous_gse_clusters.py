from pathlib import Path
import scanpy as sc, pandas as pd, numpy as np
root=Path(r'D:\qisieducation\yan\scSurv-main')
a=sc.read_h5ad(root/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad')
cl=pd.read_csv(root/'outputs/end/GSE115978聚类核对_20261122/GSE对照调整版_逐细胞聚类标签.csv',encoding='utf-8-sig').set_index('cell_id')
obs=a.obs.reindex(cl.index); sel=cl['GSE对照调整版聚类'].astype(str)
panels={'Melanoma_identity':['MLANA','PMEL','MITF','TYR','DCT'],'Melanoma_AXL':['AXL','NGFR'],'Fibroblast_ECM':['COL1A1','COL1A2','COL3A1','DCN','LUM','PDGFRA'],'CAF':['FAP','ACTA2','TAGLN','CXCL12'],'T':['CD3D','CD3E','TRAC'],'CD8':['CD8A','CD8B'],'B':['MS4A1','CD79A','CD79B','CD19','CD22']}
genes=[g for v in panels.values() for g in v if g in a.var_names]
mat=a[:,genes].X
if hasattr(mat,'toarray'): mat=mat.toarray()
mat=np.asarray(mat)
idx={g:i for i,g in enumerate(genes)}
rows=[]
for clust in ['4','8']:
  cm=sel.to_numpy()==clust
  for lab in sorted(obs['cell.types'].astype(str).unique()):
    mask=cm & (obs['cell.types'].astype(str).to_numpy()==lab)
    if mask.sum()<1: continue
    for panel,gs in panels.items():
      av=[g for g in gs if g in idx]
      rows.append({'簇':clust,'原始标签':lab,'细胞数':int(mask.sum()),'marker面板':panel,'基因数':len(av),'各基因检出率':';'.join(f'{g}:{(mat[mask,idx[g]]>0).mean():.1%}' for g in av),'面板平均检出率':float((mat[mask][:,[idx[g] for g in av]]>0).mean()) if av else None})
out=root/'outputs/end/GSE115978聚类核对_20261122/混合簇marker逐标签核查.csv'
pd.DataFrame(rows).to_csv(out,index=False,encoding='utf-8-sig')
print(pd.DataFrame(rows).to_string(index=False))
