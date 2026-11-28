from pathlib import Path
import scanpy as sc, pandas as pd, numpy as np
root=Path(r'D:\qisieducation\yan\scSurv-main'); a=sc.read_h5ad(root/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad')
cl=pd.read_csv(root/'outputs/end/GSE115978聚类核对_20261122/GSE对照调整版_逐细胞聚类标签.csv',encoding='utf-8-sig').set_index('cell_id')
obs=a.obs.reindex(cl.index); mask=(cl['GSE对照调整版聚类'].astype(str).to_numpy()=='8')&(obs['cell.types'].astype(str).to_numpy()=='T.cell')
sel=a[mask].copy(); print('cells',sel.n_obs,'samples',sel.obs.samples.nunique()); print(sel.obs.samples.value_counts().to_string())
groups={'T lineage':['CD3D','CD3E'],'CD8':['CD8A','CD8B'],'B lineage':['MS4A1','CD79A','CD79B','CD19','CD22'],'plasma':['MZB1','SDC1','PRDM1','CD38']}
rows=[]
for name,gs in groups.items():
 avail=[g for g in gs if g in sel.var_names]
 X=sel[:,avail].X
 if hasattr(X,'toarray'): X=X.toarray()
 X=np.asarray(X)>0
 rows.append((name,', '.join(avail),round(float(X.mean()),3),int((X.sum(axis=1)>0).sum()),len(avail)))
print(pd.DataFrame(rows,columns=['panel','genes','positive_cells_fraction_of_gene_cell','cells_with_at_least_one_gene','n_genes']).to_string(index=False))
# cells with >=2 B genes and no T genes
X=sel[:,[g for g in ['CD3D','CD3E','CD8A','CD8B','MS4A1','CD79A','CD79B','CD19','CD22'] if g in sel.var_names]].X
if hasattr(X,'toarray'):X=X.toarray()
X=np.asarray(X)>0
cols=[g for g in ['CD3D','CD3E','CD8A','CD8B','MS4A1','CD79A','CD79B','CD19','CD22'] if g in sel.var_names]
tidx=[cols.index(g) for g in ['CD3D','CD3E'] if g in cols]; bidx=[cols.index(g) for g in ['MS4A1','CD79A','CD79B','CD19','CD22'] if g in cols]
print('T markers both absent:',int((X[:,tidx].sum(axis=1)==0).sum()),'B markers >=2 and no T:',int(((X[:,bidx].sum(axis=1)>=2)&(X[:,tidx].sum(axis=1)==0)).sum()))
