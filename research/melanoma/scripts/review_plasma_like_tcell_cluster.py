from pathlib import Path
import scanpy as sc, pandas as pd, numpy as np, json
root=Path(r'D:\qisieducation\yan\scSurv-main')
out=root/'outputs/end/GSE115978聚类核对_20261122'
source=root/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad'
a=sc.read_h5ad(source)
cl=pd.read_csv(out/'GSE对照调整版_逐细胞聚类标签.csv',encoding='utf-8-sig').set_index('cell_id')
state=pd.read_csv(out/'逐细胞聚类与marker核对.csv',encoding='utf-8-sig').set_index('cell_id')
ann=root/'outputs/formal_455_document_validation_20261120/cell_state_annotation/cell_state_labels_and_scores.csv'
ann=pd.read_csv(ann,index_col=0).reindex(cl.index)
obs=a.obs.reindex(cl.index)
# Explicit context check already exists in marker_context_review_v2: plasma-like signals in T-labelled cells need coordinated MZB1/SDC1 with weak T markers.
sub=(cl['GSE对照调整版聚类'].astype(str).eq('8')) & ann['cell.types'].astype(str).eq('T.cell')
cell_ids=cl.index[sub]
genes=['CD3D','CD3E','MZB1','SDC1','CD79A','CD79B','CD19','MS4A1','CD22']
mat=a[cell_ids,genes].X
if hasattr(mat,'toarray'): mat=mat.toarray()
mat=np.asarray(mat)>0
ix={g:i for i,g in enumerate(genes)}
pl=(mat[:,ix['MZB1']] & mat[:,ix['SDC1']])
tweak=(mat[:,ix['CD3D']]+mat[:,ix['CD3E']])==0
bcoord=mat[:,[ix[g] for g in ['CD79A','CD79B','CD19','MS4A1','CD22']]].sum(axis=1)>=2
rev=pl & tweak
# Prepare cell-level record; original source labels stay intact.
records=[]
for j,cid in enumerate(cell_ids):
    old_state=str(state.loc[cid,'state_code'])
    proposed='B细胞大类（浆细胞样 marker 候选）' if rev[j] else 'T.cell原标签保留，未达到本次候选条件'
    records.append({'cell_id':cid,'来源样本':str(obs.loc[cid,'samples']),'原始GSE标签':str(ann.loc[cid,'cell.types']),'原62小簇图代码':old_state,'原21组风险图分组':'S20（未细分 T 细胞）','全局调整版簇':str(cl.loc[cid,'GSE对照调整版聚类']),'CD3D检出':bool(mat[j,ix['CD3D']]),'CD3E检出':bool(mat[j,ix['CD3E']]),'MZB1检出':bool(mat[j,ix['MZB1']]),'SDC1检出':bool(mat[j,ix['SDC1']]),'至少2个B细胞marker检出':bool(bcoord[j]),'marker复核建议':proposed,'解释':'MZB1+SDC1 同时检出且 CD3D/CD3E 均未检出；这是 marker 支持的浆细胞样候选，不是外部确认'})
review=pd.DataFrame(records)
review.to_csv(out/'Tcell标签冲突_浆细胞样marker逐细胞复核.csv',index=False,encoding='utf-8-sig')
# Describe impact on the existing 21 profile bins, without rewriting survival outputs.
num=int(rev.sum()); old_codes=state.loc[cell_ids,'state_code'].value_counts()
old_groups=pd.read_csv(root/'outputs/formal_455_document_validation_20261120/fig/individual_patient_pages/state_codes_readable.csv',encoding='utf-8-sig')
counts=old_groups[['plot_code','state_id','通俗显示名','单细胞数']].copy()
counts['marker复核后候选细胞数变化']=0
counts.loc[counts.plot_code.eq('S20'),'marker复核后候选细胞数变化']=-num
counts.loc[counts.plot_code.eq('S01'),'marker复核后候选细胞数变化']=num
counts['候选复核后的细胞数']=counts['单细胞数']+counts['marker复核后候选细胞数变化']
counts.to_csv(out/'21组状态标签_marker候选调整影响.csv',index=False,encoding='utf-8-sig')
summary={'source_label_conflict_group_n':int(len(cell_ids)),'candidate_reassigned_n':num,'candidate_fraction':float(num/len(cell_ids)),'samples':int(obs.loc[cell_ids,'samples'].nunique()),'samples_with_candidate':int(obs.loc[cell_ids[rev],'samples'].nunique()),'cells_with_2plus_B_markers_among_candidate':int(bcoord[rev].sum()),'old_62_subcluster_codes':old_codes.to_dict(),'old_21_risk_group':'S20（未细分 T 细胞）','criterion':'MZB1 and SDC1 detected, with both CD3D and CD3E not detected; follows the existing marker_context_review_v2 instruction to check coordinated plasma markers and weak T-lineage markers','status':'proposed marker-refined annotation; original labels retained; no survival model or patient risk figure recalculated'}
(out/'Tcell标签冲突_浆细胞样marker复核摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))

