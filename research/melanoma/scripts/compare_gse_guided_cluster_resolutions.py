from pathlib import Path
import sys
sys.path.insert(0, str(Path(r'D:\qisieducation\yan\scSurv-main') / '.analysis_deps'))
import scanpy as sc
import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
root=Path(r'D:\qisieducation\yan\scSurv-main')
source=root/'outputs/formal_455_document_validation_20261120/cell_state_annotation/cell_states_and_latent.h5ad'
out=root/'outputs/end/GSE115978聚类核对_20261122'
a=sc.read_h5ad(source)
# Rebuild the original neighborhood graph with exactly the settings in the original project script.
sc.pp.neighbors(a,n_neighbors=20,use_rep='X_scsurv',random_state=42)
labels=a.obs['lineage'].astype(str).to_numpy()
resolutions=[0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,1.5,2.0]
rows=[]
for res in resolutions:
    key=f'leiden_r{str(res).replace(".","p")}'
    sc.tl.leiden(a,resolution=res,key_added=key,random_state=42,flavor='leidenalg',n_iterations=-1)
    cl=a.obs[key].astype(str).to_numpy()
    tab=pd.crosstab(pd.Series(cl,name='cluster'),pd.Series(labels,name='lineage'))
    major=tab.max(axis=1)
    frac=float(major.sum()/tab.to_numpy().sum())
    sizes=pd.Series(cl).value_counts()
    rows.append({'分辨率':res,'聚类数':int(pd.Series(cl).nunique()),'小于10细胞的簇数':int((sizes<10).sum()),'多数标签对应比例_描述值':frac,'ARI':float(adjusted_rand_score(labels,cl)),'NMI':float(normalized_mutual_info_score(labels,cl))})
    if res==0.5:
        original=cl
results=pd.DataFrame(rows)
results.to_csv(out/'不同分辨率与GSE大类标签对应比较.csv',index=False,encoding='utf-8-sig')
# Select the resolution with the highest ARI against the existing GSE broad labels; this is explicitly GSE-guided tuning, not independent validation.
best=results.sort_values(['ARI','NMI','分辨率'],ascending=[False,False,True]).iloc[0]
best_res=float(best['分辨率'])
best_key=f'leiden_r{str(best_res).replace(".","p")}'
selected=pd.DataFrame({'cell_id':a.obs_names.astype(str),'GSE原始大类':a.obs['cell.types'].astype(str).to_numpy(),'lineage':labels,'原全局聚类_分辨率0.5':a.obs['global_leiden_r05'].astype(str).to_numpy(),'GSE对照调整版聚类':a.obs[best_key].astype(str).to_numpy()})
selected.to_csv(out/'GSE对照调整版_逐细胞聚类标签.csv',index=False,encoding='utf-8-sig')
ct=pd.crosstab(selected['GSE对照调整版聚类'],selected['GSE原始大类'])
ct.to_csv(out/'GSE对照调整版_聚类与原始标签细胞数.csv',encoding='utf-8-sig')
print(results.to_string(index=False))
print('BEST',best_res,'clusters',int(best['聚类数']))


