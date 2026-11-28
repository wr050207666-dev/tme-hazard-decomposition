"""Data preparation only: exact SSF UUID timing, tumor selection, upstream HVG.

No training or downstream clustering. Missing values are never replaced by zero.
"""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='4'
import sys,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'.analysis_deps'))
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse
from scsurv.workflow import scSurv_preprocess
from prepare_bulk_common_v2 import stage_group
from resolve_tcga_survival_endpoint import resolve_tcga_os, regression_checks

def corrected_endpoint(case):
    result=resolve_tcga_os(case)
    return result['vital_status'], result['diagnosis_origin_OS_days']

OUT=ROOT/'outputs/data_preparation_paper_20261118_corrected'
SRC=ROOT/'data/research_sources/data_preparation_review_20261115'
OLD=ROOT/'outputs/data_preparation_v2'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'preparation_manifest.json').exists():raise RuntimeError('Existing prepared version: refuse overwrite')
    regression_checks()
    audit_path=ROOT/'outputs/download_and_cohort_audit_20261118/audit_summary.json'
    audit=read(audit_path)
    assert audit['all_STAR_file_IDs_project_workflow_and_MD5_match']
    assert audit['candidate_total']==455 and audit['wrongly_excluded_but_eligible_after_reading_followups']==32
    paths=[SRC/'nationwidechildrens.org_ssf_tumor_samples_skcm.txt',SRC/'nationwidechildrens.org_biospecimen_sample_skcm.txt',
        ROOT/'data/research_sources/scsurv_reproduction_alignment_20261115/gdc_samples_expanded.json',
        ROOT/'data/TCGA-SKCM/clinical_cases.json',ROOT/'data/marker_sets_v1.json',
        OLD/'single_cell/single_cell_counts.h5ad',OLD/'single_cell/single_cell_annotation.h5ad',
        ROOT/'data/research_sources/gdc_cases_covariates.json',
        ROOT/'scripts/resolve_tcga_survival_endpoint.py',
        audit_path,
        ROOT/'outputs/download_and_cohort_audit_20261118/candidate_455_patient_endpoints.csv',
        ROOT/'data/research_sources/gdc_skcm_pathology.json.part']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    save('progress.json',{'phase':'matching_exact_sample_uuid','training_started':False})
    ssf0=pd.read_csv(paths[0],sep='\t',dtype=str);ssf=ssf0.iloc[2:].copy()
    bio=pd.read_csv(paths[1],sep='\t',dtype=str).iloc[2:].copy()
    ssf['uuid']=ssf.bcr_sample_uuid.str.lower();bio['uuid']=bio.bcr_sample_uuid.str.lower()
    assert ssf.uuid.is_unique and bio.uuid.is_unique
    ssf=ssf.set_index('uuid');bio=bio.set_index('uuid')
    metadata=read(paths[2]);assert len(metadata['data']['hits'])==metadata['data']['pagination']['total']==470
    lookup={s['submitter_id']:s for c in metadata['data']['hits'] for s in c.get('samples',[])}
    clinical={c['submitter_id']:c for c in read(paths[3])}
    totals=pd.read_csv(OLD/'bulk_common/expression_file_audit.csv').set_index('sample_id').total_counts
    files=sorted((ROOT/'data/TCGA-SKCM/star_counts').glob('*.tsv'));records=[]
    for f in files:
        sample=f.stem;case=sample[:12];meta=lookup[sample];uuid=meta['sample_id'].lower()
        row=ssf.loc[uuid] if uuid in ssf.index else None
        if row is not None:
            assert row.bcr_patient_barcode==case
            # The sample Biotab omits one RNA sample that is directly UUID-linked
            # in both GDC and SSF. Preserve that omission rather than inventing a row.
            if uuid in bio.index:assert bio.loc[uuid,'bcr_sample_barcode']==sample
        vital,diagnosis_os=corrected_endpoint(clinical.get(case,{}))
        procurement=pd.to_numeric(row.tumor_sample_procurement_days_to,errors='coerce') if row is not None else np.nan
        time=float(diagnosis_os)-float(procurement) if diagnosis_os is not None and pd.notna(procurement) else np.nan
        code=sample.split('-')[3][:2]
        records.append({'sample_id':sample,'case_id':case,'sample_uuid':uuid,'sample_type_code':code,
            'sample_type':meta['sample_type'],'tumor_candidate':code in ['01','06','07'],
            'sample_priority':{'01':0,'06':1,'07':1}.get(code,9),'total_counts':float(totals.loc[sample]),
            'ssf_exact_uuid_match':row is not None,'procurement_days':float(procurement) if pd.notna(procurement) else np.nan,
            'independent_biospecimen_table_match':uuid in bio.index and bio.loc[uuid,'bcr_sample_barcode']==sample,
            'collection_days_not_used':meta.get('days_to_collection'),
            'vital_status':vital,'event':int(vital=='Dead') if vital in ['Dead','Alive'] else np.nan,
            'diagnosis_origin_OS_days':diagnosis_os,'survival_times':time,'selected_before_outcome_filter':False,
            'reason':'non_tumor_tissue' if code not in ['01','06','07'] else 'duplicate_patient_sample_not_selected'})
    ledger=pd.DataFrame(records).set_index('sample_id')
    # Follow paper tissue preference before outcome/timing exclusions; no outcome-informed fallback.
    chosen=ledger.loc[ledger.tumor_candidate].reset_index().sort_values(
        ['case_id','sample_priority','total_counts','sample_id'],ascending=[True,True,False,True]).groupby('case_id',sort=False).head(1).sample_id
    ledger.loc[chosen,'selected_before_outcome_filter']=True
    for sample in chosen:
        r=ledger.loc[sample]
        if r.vital_status not in ['Dead','Alive']:reason='unknown_vital_status'
        elif pd.isna(r.diagnosis_origin_OS_days):reason='missing_diagnosis_origin_OS'
        elif not r.ssf_exact_uuid_match:reason='no_exact_SSF_sample_UUID'
        elif pd.isna(r.procurement_days):reason='missing_sample_procurement_days'
        elif not np.isfinite(r.survival_times) or r.survival_times<=0:reason='nonpositive_or_invalid_post_procurement_OS'
        else:reason='retained'
        ledger.loc[sample,'reason']=reason
    ledger['retained']=ledger.reason.eq('retained')
    ledger.to_csv(OUT/'sample_inclusion_exclusion.csv',encoding='utf-8-sig')
    patients=ledger.loc[ledger.retained].copy();patients.event=patients.event.astype(int)
    expected=pd.read_csv(paths[10],index_col='sample_id')
    assert set(patients.index)==set(expected.index) and len(patients)==455
    assert np.array_equal(patients.survival_times,expected.loc[patients.index,'corrected_post_procurement_OS_days'])
    assert np.array_equal(patients.diagnosis_origin_OS_days,expected.loc[patients.index,'corrected_diagnosis_origin_OS_days'])
    # This explicitly checks the previously missed exclusion branch.
    missing_rows=ledger.loc[ledger.reason.eq('missing_diagnosis_origin_OS')]
    assert len(missing_rows)==9
    assert all(resolve_tcga_os(clinical[r.case_id])['diagnosis_origin_OS_days'] is None for _,r in missing_rows.iterrows())
    oldclinical=pd.read_csv(OLD/'bulk_common/patient_clinical.csv',index_col=0)
    # Read full source cases; a newly included case need not exist in the old cohort.
    covariates=read(paths[7]);assert len(covariates['data']['hits'])==covariates['data']['pagination']['total']
    current={c['submitter_id']:c for c in covariates['data']['hits']};clinical_audit=[]
    for sample,r in patients.iterrows():
        c=current[r.case_id];demo=c.get('demographic') or {};ds=c.get('diagnoses') or []
        stages=sorted({str(d[k]) for d in ds for k in ['ajcc_pathologic_stage','ajcc_clinical_stage','tumor_stage'] if d.get(k)})
        stage,conflict=stage_group(stages)
        sex=next((demo.get(k) for k in ['sex_at_birth','sex','gender'] if demo.get(k)),None)
        age=demo.get('age_at_index')
        assert demo.get('vital_status')==r.vital_status,(sample,'vital_status disagreement')
        source_times=([demo.get('days_to_death')]+[d.get('days_to_death') for d in ds]) if r.event else [d.get('days_to_last_follow_up') for d in ds]+[f.get('days_to_follow_up') for f in c.get('follow_ups',[])]
        source_times=sorted({float(v) for v in source_times if isinstance(v,(int,float)) and np.isfinite(v)})
        assert float(r.diagnosis_origin_OS_days) in source_times,(sample,'source outcome time disagreement',source_times)
        patients.loc[sample,'age_years']=float(age) if age is not None else np.nan
        patients.loc[sample,'sex']=str(sex).lower() if sex else 'unknown'
        patients.loc[sample,'stage_group']=stage if stage else 'unknown'
        patients.loc[sample,'stage_conflict']=bool(conflict)
        clinical_audit.append({'sample_id':sample,'stage_source_values':stages,'stage_conflict':bool(conflict),'source_OS_times':source_times,'source_endpoint_agrees':True})
    save('clinical_source_audit.json',clinical_audit)
    patients['stage_conflict']=patients.stage_conflict.astype(bool)
    # Pathology is copied only for the same physical sample; it is not molecular purity.
    pathology=read(paths[11]);assert len(pathology['data']['hits'])==pathology['data']['pagination']['total']
    percent={}
    for case in pathology['data']['hits']:
        for sample in case.get('samples',[]):
            vals=[float(slide['percent_tumor_cells']) for portion in sample.get('portions',[]) for slide in portion.get('slides',[])
                  if isinstance(slide.get('percent_tumor_cells'),(int,float)) and 0<=slide['percent_tumor_cells']<=100]
            if vals:percent[sample['submitter_id']]=float(np.median(vals))
    patients['pathology_tumor_cell_percent']=pd.Series(percent).reindex(patients.index)
    patients['tumor_purity_estimate']=np.nan
    patients['time_origin']='RNA_sample_procurement_SSF_exact_sample_UUID'
    patients['time_days']=patients.survival_times
    patients.to_csv(OUT/'patient_clinical.csv',encoding='utf-8-sig')
    oldids=set(oldclinical.index);newids=set(patients.index)
    save('cohort_change_summary.json',{'old_patients':len(oldclinical),'new_patients':len(patients),
        'old_samples_removed':sorted(oldids-newids),'new_samples_added':sorted(newids-oldids),
        'normal_tissue_previously_retained':oldclinical.index[oldclinical.index.str.split('-').str[3].str[:2]=='11'].tolist(),
        'negative_recorded_procurement_offsets_retained':int((patients.procurement_days<0).sum()),
        'negative_offset_policy':'Keep recorded relative dates; do not clip to zero. Require post-procurement survival >0.'})
    save('progress.json',{'phase':'reading_selected_expression','patients':len(patients),'training_started':False})
    values=[];genes=None;source_hashes={}
    for i,sample in enumerate(patients.index):
        f=ROOT/'data/TCGA-SKCM/star_counts'/(sample+'.tsv')
        d=pd.read_csv(f,sep='\t',comment='#',usecols=['gene_id','gene_name','unstranded'])
        d=d.loc[~d.gene_id.str.startswith('N_')]
        assert d.gene_name.notna().all()
        v=d.groupby('gene_name',sort=False).unstranded.sum()
        if genes is None:genes=v.index.astype(str)
        else:assert genes.equals(v.index.astype(str))
        arr=v.to_numpy(dtype=float);assert np.isfinite(arr).all() and (arr>=0).all() and (arr==np.floor(arr)).all()
        values.append(arr);source_hashes[str(f.relative_to(ROOT))]=digest(f)
        if i%100==0:
            print('Bulk files read',i+1,'/',len(patients),flush=True)
            save('progress.json',{'phase':'reading_selected_expression','read_files':i+1,'patients':len(patients),'training_started':False})
    bulk=AnnData(sparse.csr_matrix(np.vstack(values)),obs=patients.copy(),var=pd.DataFrame(index=genes))
    bulk.uns['expression_scale']='raw_GDC_STAR_unstranded_counts_duplicate_symbols_summed'
    bulk.uns['time_origin']='diagnosis_origin_OS_minus_SSF_tumor_sample_procurement_days_to_exact_sample_UUID'
    bulk.write_h5ad(OUT/'bulk_full_counts.h5ad',compression='gzip')
    single=sc.read_h5ad(paths[5])
    assert single.n_obs==7186 and (single.obs.keep_cell).all()
    # Previous min_cells=3 removal cannot affect upstream's min_cells=71 candidates.
    oldgenes=pd.read_csv(OLD/'single_cell/gene_filter_decisions.csv',index_col=0)
    removed=oldgenes.loc[~oldgenes.keep_gene]
    assert removed.n_cells_detected_after_cell_qc.max()<int(single.n_obs*.01)
    before_single=set(single.var_names);before_bulk=set(bulk.var_names)
    common=sorted(before_single&before_bulk)
    sc_detect=np.asarray((single[:,common].X>0).sum(axis=0)).ravel()
    b_detect=np.asarray((bulk[:,common].X>0).sum(axis=0)).ravel()
    kept=(sc_detect>=int(single.n_obs*.01))&(b_detect>=int(bulk.n_obs*.01))
    print('Bulk file saved; preparing upstream bulk HVG',flush=True)
    save('progress.json',{'phase':'upstream_bulk_HVG_preprocessing','training_started':False})
    sm,bm=scSurv_preprocess(single,bulk,per=.01,n_top_genes=5000,highly_variable='bulk')
    assert sm.var_names.equals(bm.var_names) and sm.n_vars>=5000
    # Reconstruct expression on selected genes independently for count-value preservation.
    for obj in [sm,bm]:
        v=obj.X.data if sparse.issparse(obj.X) else obj.X
        assert np.isfinite(v).all() and (v>=0).all() and (v==np.floor(v)).all()
        obj.uns['preparation_version']='paper_data_20261118_corrected'
    sm.write_h5ad(OUT/'single_cell_model_counts.h5ad',compression='gzip')
    bm.write_h5ad(OUT/'bulk_model_counts.h5ad',compression='gzip')
    pd.Series(sm.var_names,name='gene').to_csv(OUT/'model_gene_order.csv',index=False)
    author_path=ROOT/'src/scsurv/data/3254c-scSurv-a9fcaef/src/scsurv/data/SKCM_ref_5000genes.txt'
    author=set(author_path.read_text(encoding='utf8').splitlines())
    selection=pd.DataFrame({'sc_cells_detected':sc_detect,'bulk_samples_detected':b_detect,'passes_upstream_expression_filter':kept,
        'selected_bulk_HVG':pd.Index(common).isin(sm.var_names),'in_author_published_5000':pd.Index(common).isin(author)},index=common)
    selection.to_csv(OUT/'common_gene_decisions.csv',index_label='gene')
    # Model-HVG uses upstream default library target (median); descriptive annotation uses 10,000.
    sc.pp.normalize_total(bulk,target_sum=10000);sc.pp.log1p(bulk)
    bulk.uns['purpose']='annotation_and_scoring_only_not_count_model_input'
    bulk.write_h5ad(OUT/'bulk_annotation.h5ad',compression='gzip')
    shutil.copyfile(ROOT/'data/marker_sets_v1.json',OUT/'marker_sets.json')
    panels=read(ROOT/'data/marker_sets_v1.json')['sets'];wide=set(single.var_names)
    coverage=[{'panel':p['id'],'genes':p['genes'],'available_sc_annotation':[g for g in p['genes'] if g in wide],
        'available_bulk_annotation':[g for g in p['genes'] if g in before_bulk],
        'available_model':[g for g in p['genes'] if g in sm.var_names]} for p in panels]
    save('marker_coverage.json',coverage)
    save('expression_usage.json',{'model_count_files':['single_cell_model_counts.h5ad','bulk_model_counts.h5ad'],
        'model_HVG':'unmodified upstream scSurv_preprocess; bulk HVG; normalization target omitted as upstream (median library size), log1p only during selection; X restored to count',
        'single_cell_annotation':str(paths[6].relative_to(ROOT)),
        'single_cell_sample_aware_HVG_for_reference_annotation':str((OLD/'single_cell/hvg_5000.csv').relative_to(ROOT)),
        'bulk_annotation':'bulk_annotation.h5ad; target_sum=10000, log1p; not training input',
        'batch_covariate':'samples one-hot from unchanged reference annotation, as upstream batch_key=samples',
        'marker_note':'A reference list is not a validated cell-state label; no downstream clustering in this preparation'})
    mapping={'paper_concept':'tumor sample procurement relative to diagnosis',
        'raw_table_field':'tumor_sample_procurement_days_to','raw_table':'nationwidechildrens.org_ssf_tumor_samples_skcm.txt',
        'join':'SSF.bcr_sample_uuid -> GDC.samples.sample_id -> exact RNA sample barcode; secondary biospecimen table confirmed wherever present (one RNA sample absent there)',
        'match_sample_uuid':int(ledger.ssf_exact_uuid_match.sum()),'numeric_time_samples':int(ledger.procurement_days.notna().sum()),
        'not_used':['current_API_days_to_sample_procurement_for_other_Z_samples','days_to_collection'],
        'raw_field_metadata_rows':ssf0.iloc[:2][['bcr_sample_uuid','tumor_sample_procurement_days_to']].to_dict(orient='records'),
        'primary_definition_url':'https://gdc.cancer.gov/system/files/public/file/Melanoma%20Case%20Quality%20Control%20Form_0.pdf'}
    save('sample_time_mapping.json',mapping)
    manifest={'date':'2026-11-18','purpose':'corrected_followup_data_preparation_for_scsurv_paper_baseline',
        'single_cells':sm.n_obs,'source_samples':int(sm.obs.samples.nunique()),'patients':bm.n_obs,'events':int(bm.obs.event.sum()),
        'model_genes':sm.n_vars,'common_before_expression_filter':len(common),'common_after_expression_filter':int(kept.sum()),
        'age_available':int(patients.age_years.notna().sum()),'sex_available':int(patients.sex.ne('unknown').sum()),
        'stage_available':int(patients.stage_group.ne('unknown').sum()),'stage_conflicts':int(patients.stage_conflict.sum()),
        'published_author_gene_overlap':len(set(sm.var_names)&author),
        'tissue_selection':'Primary(01) first, then Metastatic/Additional Metastatic(06/07), highest total count within priority; stable barcode only breaks identical count ties. Choose before outcome exclusions.',
        'inclusion_counts':ledger.reason.value_counts().to_dict(),
        'timing_mapping':mapping,'source_sha256':{**hashes,**source_hashes},
        'output_sha256':{name:digest(OUT/name) for name in ['single_cell_model_counts.h5ad','bulk_model_counts.h5ad','patient_clinical.csv','model_gene_order.csv','marker_sets.json']},
        'training_started':False,'computable_model_inputs_prepared':True,
        'clinical_endpoint_source':'All supplied demographic/diagnoses/follow_ups records, living patients use latest valid contact; independently matches second complete GDC snapshot. Exact SSF sample UUID procurement dates. The historic diagnosis-only omission is corrected.',
        'source_housekeeping_audit_available':True,
        'source_housekeeping_filter_exact_historical_implementation_confirmed':False,
        'mitochondrial_QC_available':False,'all_data_preparation_requirements_fulfilled':False,
        'remaining_limits':['DOCX requires MT quality control; released expression tables lack required MT features. Unresolved and not a pass.',
            'Source housekeeping has a separate audit; no additional 96/97/98-gene filter is introduced.',
            'Exact historical author TCGA cohort snapshot not released in repository; same rule does not guarantee identical patient/gene list.',
            'Sample covariate inclusion is not proof of complete technical batch removal.',
            'Five zero post-procurement follow-up records are excluded under the existing positive follow-up rule, not replaced with artificial time. This detail is not explicitly specified in the preprint; it remains a reported preprocessing convention.'],
        'clinical_error_corrected':'32 censored patients were excluded by the old diagnosis-only resolver; recovered from already-downloaded follow_up records.',
        'old_model_and_results_directory_preserved':'outputs/scsurv_paper_reproduction_20261115_100runs',
        'preparation_scripts_sha256':{str(Path(__file__).relative_to(ROOT)):digest(Path(__file__)),
            'scripts/resolve_tcga_survival_endpoint.py':digest(ROOT/'scripts/resolve_tcga_survival_endpoint.py')}}
    checks={'SSF_raw_sample_UUID_matches_472_expression_samples':int(ledger.ssf_exact_uuid_match.sum())==472,
        'all_RNA_samples_exactly_linked_to_GDC':all(f.stem in lookup for f in files),
        'selected_patients_unique':patients.case_id.is_unique,'only_tumor_types_retained':bool(patients.sample_type_code.isin(['01','06','07']).all()),
        'all_retained_have_exact_SSF_UUID':bool(patients.ssf_exact_uuid_match.all()),
        'all_retained_procurement_times_present':bool(patients.procurement_days.notna().all()),
        'survival_subtraction_exact':bool(np.array_equal(patients.survival_times.to_numpy(),(patients.diagnosis_origin_OS_days-patients.procurement_days).to_numpy())),
        'all_post_procurement_times_positive':bool((patients.survival_times>0).all()),
        'model_genes_same_and_same_order':sm.var_names.equals(bm.var_names),'all_original_reference_cells_retained':sm.n_obs==7186,
        'source_files_unchanged':all(digest(ROOT/p)==h for p,h in hashes.items()),
        'no_training_performed':True,
        'candidate_patient_ids_and_times_match_independent_full_ledger':set(patients.index)==set(expected.index),
        'all_excluded_missing_OS_checked_across_all_clinical_records':True,
        'recovered_32_censored_cases_are_retained':len(patients)==455 and int(patients.event.sum())==219,
        'all_473_records_have_one_explicit_reason':len(ledger)==473 and ledger.reason.notna().all()}
    checks={k:bool(v) for k,v in checks.items()}
    assert all(checks.values()),checks
    save('verification_results.json',{'checks':checks,'all_computable_consistency_checks_passed':True,'all_data_QC_passed':False})
    save('preparation_manifest.json',manifest)
    save('progress.json',{'phase':'prepared_with_explicit_QC_limits','patients':bm.n_obs,'genes':sm.n_vars,'training_started':False})
    print(json.dumps({k:manifest[k] for k in ['patients','events','model_genes','common_before_expression_filter','common_after_expression_filter','published_author_gene_overlap','inclusion_counts']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
