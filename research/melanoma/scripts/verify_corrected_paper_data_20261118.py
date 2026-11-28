"""Reopen saved preparation outputs and verify source correspondence; no model fit."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='4'
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_deps'))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

OUT=ROOT/'outputs/data_preparation_paper_20261118_corrected'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def dense(v):return v.toarray() if sparse.issparse(v) else np.asarray(v)
def exact_counts(model,full):
    assert model.obs_names.equals(full.obs_names)
    index=full.var_names.get_indexer(model.var_names);assert (index>=0).all()
    for start in range(0,model.n_obs,128):
        a=dense(model.X[start:start+128,:]);b=dense(full.X[start:start+128,:])[:,index]
        assert np.array_equal(a,b)
        assert np.isfinite(a).all() and (a>=0).all() and (a==np.floor(a)).all()
    return True

def main():
    m=read(OUT/'preparation_manifest.json');checks={}
    x=sc.read_h5ad(OUT/'single_cell_model_counts.h5ad',backed='r')
    b=sc.read_h5ad(OUT/'bulk_model_counts.h5ad',backed='r')
    xf=sc.read_h5ad(ROOT/'outputs/data_preparation_v2/single_cell/single_cell_counts.h5ad',backed='r')
    bf=sc.read_h5ad(OUT/'bulk_full_counts.h5ad',backed='r')
    checks['saved_single_cell_counts_exactly_match_source_subset']=exact_counts(x,xf)
    checks['saved_bulk_counts_exactly_match_full_selected_counts']=exact_counts(b,bf)
    checks['saved_gene_order_matches_csv_and_both_matrices']=x.var_names.tolist()==b.var_names.tolist()==pd.read_csv(OUT/'model_gene_order.csv').gene.tolist()
    p=pd.read_csv(OUT/'patient_clinical.csv',index_col=0)
    checks['patient_rows_exactly_match_bulk_rows']=p.index.equals(b.obs_names)
    checks['all_survival_times_and_events_match_csv']=np.array_equal(p.survival_times,b.obs.survival_times) and np.array_equal(p.event,b.obs.event)
    checks['event_encoding_agrees_with_Alive_Dead']=np.array_equal(p.event,(p.vital_status=='Dead').astype(int))
    levels=sorted(x.obs.samples.unique())
    expected=np.column_stack([x.obs.samples.eq(k).to_numpy() for k in levels]).astype(float)
    checks['batch_onehot_exactly_matches_32_source_samples']=len(levels)==32 and np.array_equal(expected,x.obsm['batch_onehot'])
    checks['no_empty_model_rows']=bool(np.asarray(x.X[:,:].sum(axis=1)).min()>0 and np.asarray(b.X[:,:].sum(axis=1)).min()>0)
    for ad in [x,b,xf,bf]:ad.file.close()
    annotation=sc.read_h5ad(OUT/'bulk_annotation.h5ad')
    checks['annotation_is_finite_log_normalized_expression']=bool(np.isfinite(annotation.X.data).all() and (annotation.X.data>=0).all())
    recovered=annotation.X.copy();recovered.data=np.expm1(recovered.data)
    checks['annotation_inverse_log_sums_to_10000']=bool(np.allclose(np.asarray(recovered.sum(axis=1)).ravel(),10000,rtol=1e-5))
    panels=read(OUT/'marker_sets.json')['sets'];coverage=read(OUT/'marker_coverage.json')
    checks['all_18_marker_panels_preserved']=len(panels)==len(coverage)==18 and sha(OUT/'marker_sets.json')==sha(ROOT/'data/marker_sets_v1.json')
    checks['all_input_and_key_output_hashes_match_manifest']=all(sha(ROOT/k)==v for k,v in m['source_sha256'].items()) and all(sha(OUT/k)==v for k,v in m['output_sha256'].items())
    assert all(checks.values()),checks
    result={'checks':checks,'all_saved_data_checks_passed':True,'training_started':False,
        'QC_note':'These checks verify preparation and saved values; MT remains unavailable; source housekeeping audit is separate and is not an added filtering requirement.'}
    (OUT/'saved_data_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
