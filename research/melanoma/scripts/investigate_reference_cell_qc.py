"""Inspect existing Endo./CAF annotations, QC and expression, without relabelling.

The <0.5 cross-sample same-label-neighbour split is an investigative grouping,
not a cell exclusion, quality or identity criterion. Original labels are not
independent truth. Marker positive counts do not establish cell identity.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/data_preparation_v2'
PREV = ROOT/'outputs/feature_selection_comparison_20261112'
OUT = ROOT/'outputs/reference_cell_qc_audit_20261112'
IDENTITY = {
    'Endo': ['PECAM1','VWF','CDH5','EMCN','KDR'],
    'CAF_ECM': ['COL1A1','COL1A2','COL3A1','DCN','LUM','PDGFRA'],
    'T': ['CD3D','CD3E'],
    'B': ['MS4A1','CD79A','CD79B','CD19','CD22'],
    'Macrophage': ['LST1','TYROBP','AIF1','CD68','CSF1R'],
    'Melanocytic': ['MLANA','PMEL','MITF','TYR','DCT']}
EXTRA = ['PLVAP','ANGPT2','ESM1','FAP','ACTA2','TAGLN','CXCL12']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''): h.update(part)
    return h.hexdigest()


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[BASE/'single_cell/single_cell_counts.h5ad',
           BASE/'single_cell/cell_qc_decisions.csv',
           PREV/'A_current_per_cell_diagnostic.csv',PREV/'A_current_genes.csv',
           ROOT/'data/marker_sets_v1.json',
           ROOT/'data/GSE115978/GSE115978_cell.annotations.csv.gz']
    before={str(p.relative_to(ROOT)):sha(p) for p in paths}
    a=ad.read_h5ad(paths[0])
    labels=a.obs['cell.types'].astype(str).to_numpy()
    broad=labels.copy()
    broad[np.isin(broad,['T.CD4','T.CD8','T.cell'])]='T'
    valid=broad!='?'
    saved=pd.read_csv(paths[2])
    # Previous CSVs lack cell IDs: independently verify the complete order before
    # assigning IDs; the recomputed per-cell scores below provide a second check.
    assert len(saved)==int(valid.sum())
    assert np.array_equal(saved.source_label.to_numpy(),broad[valid])
    assert np.array_equal(saved.source_sample.to_numpy(),a.obs.samples.astype(str).to_numpy()[valid])
    qc=pd.read_csv(paths[1],index_col='cell_id')
    assert a.obs_names.is_unique and qc.index.is_unique
    assert a.obs_names.equals(qc.index)
    original=pd.read_csv(paths[5],index_col=0)
    assert original.index.equals(a.obs_names)
    for col in original.columns:
        assert np.array_equal(original[col].fillna('missing').to_numpy(),
                              a.obs[col].astype(object).fillna('missing').to_numpy()), col
    genes=pd.read_csv(paths[3]).gene.to_numpy()
    assert len(set(genes))==5000
    target=np.flatnonzero(np.isin(labels,['Endo.','CAF']))
    refs=np.flatnonzero(valid)
    samples=a.obs.samples.astype(str).to_numpy()
    totals=np.asarray(a.X.sum(axis=1)).ravel()
    x=np.array(dense(a[:,genes].X),dtype=np.float32,copy=True)
    x*=(10000/totals)[:,None]
    np.log1p(x,out=x)
    print('Recomputing expression-space neighbours for 210 source-labelled cells.',flush=True)
    with threadpool_limits(limits=2):
        z=PCA(n_components=30,svd_solver='randomized',random_state=0).fit_transform(x)
        dist=pairwise_distances(z[target],z[refs],metric='euclidean',n_jobs=1)
    del x
    dist[samples[target,None]==samples[refs][None,:]]=np.inf
    near=np.argpartition(dist,14,axis=1)[:,:15]
    near=near[np.arange(len(target))[:,None],np.argsort(np.take_along_axis(dist,near,axis=1),axis=1)]
    ni=refs[near]
    assert not (samples[target,None]==samples[ni]).any()
    assert np.isfinite(np.take_along_axis(dist,near,axis=1)).all()
    neighbour_share=(broad[ni]==broad[target,None]).mean(axis=1)
    saved.index=a.obs_names[valid]
    assert np.allclose(neighbour_share,saved.loc[a.obs_names[target],'same_label_neighbour_share'],rtol=0,atol=1e-12)
    audit=qc.iloc[target].copy()
    audit['cross_sample_same_label_share']=neighbour_share
    audit['inspection_group']=np.where(neighbour_share<.5,'less_than_half_same_label','at_least_half_same_label')
    ref_labels=sorted(set(broad[valid]))
    for typ in ref_labels:
        audit['neighbours_'+typ]=np.sum(broad[ni]==typ,axis=1)
    majority=np.argmax(np.column_stack([audit['neighbours_'+t].to_numpy() for t in ref_labels]),axis=1)
    audit['nearest_neighbour_majority_source_label']=np.array(ref_labels)[majority]
    neighbour_rows=[]
    for i,j in enumerate(target):
        for rank,k in enumerate(ni[i]):
            neighbour_rows.append({'cell_id':a.obs_names[j],'source_label':labels[j],
                'source_sample':samples[j],'neighbour_rank':rank+1,
                'neighbour_cell_id':a.obs_names[k],'neighbour_source_label':broad[k],
                'neighbour_source_sample':samples[k],
                'PCA_distance':float(dist[i,near[i,rank]])})
    pd.DataFrame(neighbour_rows).to_csv(OUT/'cross_sample_neighbour_details.csv',index=False,encoding='utf-8-sig')
    all_marker_genes=sorted(set(g for v in IDENTITY.values() for g in v)|set(EXTRA))
    present=[g for g in all_marker_genes if g in a.var_names]
    assert present==all_marker_genes
    marker=dense(a[target,present].X)
    norm=marker/totals[target,None]*10000
    for j,g in enumerate(present):
        audit['detected_'+g]=marker[:,j]>0
        audit['normalized_'+g]=norm[:,j]
    for name,gs in IDENTITY.items():
        ix=[present.index(g) for g in gs]
        audit[name+'_genes_detected']=(marker[:,ix]>0).sum(axis=1)
        audit[name+'_normalized_sum']=norm[:,ix].sum(axis=1)
    audit['Endo_VWF_CDH5_both_detected']=audit.detected_VWF&audit.detected_CDH5
    audit['CAF_DCN_LUM_both_detected']=audit.detected_DCN&audit.detected_LUM
    target_counts=dense(a[target,:].X)
    audit['filtered_count_total']=totals[target]
    audit['top10_gene_count_fraction']=np.partition(target_counts,-10,axis=1)[:,-10:].sum(axis=1)/totals[target]
    audit['top_count_gene']=a.var_names[np.argmax(target_counts,axis=1)].to_numpy()
    audit['top_gene_count_fraction']=target_counts.max(axis=1)/totals[target]
    del target_counts
    audit=audit.copy()
    # Sensitivity to prior four diagnostic choices; no additional parameter search.
    for name in ['B_pooled_HVG','C_min3_sample_HVG','D_min3_pooled_HVG']:
        v=pd.read_csv(PREV/(name+'_per_cell_diagnostic.csv'))
        assert np.array_equal(v.source_label,broad[valid])
        assert np.array_equal(v.source_sample,samples[valid])
        v.index=a.obs_names[valid]
        audit[name+'_same_label_share']=v.loc[audit.index,'same_label_neighbour_share']
    audit.to_csv(OUT/'cell_qc_marker_review.csv',index_label='cell_id',encoding='utf-8-sig')
    result=[]
    for (typ,group),frame in audit.groupby(['cell.types','inspection_group'],observed=True):
        row={'source_label':typ,'inspection_group':group,'cells':len(frame),
             'source_samples':frame.samples.nunique(),
             'median_total_counts':float(frame.matrix_total_counts.median()),
             'median_detected_genes':float(frame.matrix_detected_genes.median()),
             'existing_QC_flags':int(frame.outlier_review_flag.sum()),
             'matrix_genes_below1700':int(frame.matrix_lt1700_review_only.sum()),
             'median_top10_gene_count_fraction':float(frame.top10_gene_count_fraction.median()),
             'T_CD3D_CD3E_both_detected':int((frame.T_genes_detected==2).sum()),
             'melanocytic_at_least3_genes_detected':int((frame.Melanocytic_genes_detected>=3).sum()),
             'Endo_VWF_CDH5_both_detected':int(frame.Endo_VWF_CDH5_both_detected.sum()),
             'CAF_DCN_LUM_both_detected':int(frame.CAF_DCN_LUM_both_detected.sum())}
        for name in IDENTITY:
            row[name+'_median_genes_detected']=float(frame[name+'_genes_detected'].median())
            row[name+'_median_normalized_sum']=float(frame[name+'_normalized_sum'].median())
        result.append(row)
    pd.DataFrame(result).to_csv(OUT/'group_qc_comparison.csv',index=False,encoding='utf-8-sig')
    by_sample=[]
    for (typ,sample),frame in audit.groupby(['cell.types','samples'],observed=True):
        low=frame.inspection_group=='less_than_half_same_label'
        by_sample.append({'source_label':typ,'source_sample':sample,'cells':len(frame),
            'less_than_half_same_label_cells':int(low.sum()),
            'mean_same_label_share':float(frame.cross_sample_same_label_share.mean()),
            'median_total_counts':float(frame.matrix_total_counts.median()),
            'median_detected_genes':float(frame.matrix_detected_genes.median()),
            'existing_QC_flags':int(frame.outlier_review_flag.sum()),
            'cohorts':';'.join(sorted(set(frame.Cohort.astype(str)))),
            'treatment_groups':';'.join(sorted(set(frame['treatment.group'].astype(str)))),
            'Endo_VWF_CDH5_both_detected':int(frame.Endo_VWF_CDH5_both_detected.sum()),
            'CAF_DCN_LUM_both_detected':int(frame.CAF_DCN_LUM_both_detected.sum()),
            'T_CD3D_CD3E_both_detected':int((frame.T_genes_detected==2).sum())})
    pd.DataFrame(by_sample).to_csv(OUT/'source_sample_qc_comparison.csv',index=False,encoding='utf-8-sig')
    after={str(p.relative_to(ROOT)):sha(p) for p in paths}
    assert before==after
    summary={'date_Asia_Shanghai':'2026-11-12','input_hashes_unchanged':True,
        'source_sha256':before,'script_sha256':sha(Path(__file__)),
        'target_cells':len(target),'original_cell_order_verified':True,
        'all_six_original_metadata_columns_verified':True,
        'neighbour_scores_reproduced':True,'cells_removed':0,'labels_changed':0,
        'scSurv_models_trained':0,'new_clusters':0,'group_results':result,
        'limits':['Source labels are not independent biological truth.',
            'Neighbour PCA was fitted to all reference expression; not leave-one-sample-out training.',
            '<0.5 is an investigation split, not a QC rejection rule.',
            'Positive counts and gene co-detection do not by themselves prove identity, contamination or doublets.',
            'Across-source and small-number confounding remains; no causal or significance claim.',
            'Mitochondrial features unavailable; other original preparation limitations remain.']}
    (OUT/'qc_investigation_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(pd.DataFrame(result).iloc[:,:12].to_string(index=False),flush=True)
    print('COMPLETE: input hashes unchanged; no cell removed or relabelled.',flush=True)


if __name__=='__main__':
    main()
