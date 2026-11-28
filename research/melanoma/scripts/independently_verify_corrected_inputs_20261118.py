"""Independently check saved corrected inputs against raw expression and all OS records.

Does not call the preparation endpoint resolver or reconstruct inputs from its
intermediate matrices. Also verifies every file of the protected old 100 runs.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,gzip,json,hashlib,sys
import numpy as np
import pandas as pd
import scanpy as sc

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/data_preparation_paper_20261118_corrected'
NEW=ROOT/'outputs/scsurv_paper_reproduction_20261118_corrected_100runs'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def independent_os(case):
    # Separate implementation deliberately traverses the original JSON records.
    vital=case['demographic'].get('vital_status')
    if vital=='Dead':
        dates=[case['demographic'].get('days_to_death')]
        dates.extend(d.get('days_to_death') for d in case.get('diagnoses',[]))
        dates={float(x) for x in dates if type(x) in (float,int) and np.isfinite(x)}
        assert len(dates)<=1
        return next(iter(dates)) if dates else None
    if vital=='Alive':
        dates=[case['demographic'].get('days_to_last_follow_up')]
        for field in case.get('diagnoses',[]):dates.append(field.get('days_to_last_follow_up'))
        for field in case.get('follow_ups',[]):dates.append(field.get('days_to_follow_up'))
        usable=[float(x) for x in dates if type(x) in (float,int) and np.isfinite(x)]
        return max(usable) if usable else None
    return None


def main():
    saved=json.loads((OUT/'saved_data_verification.json').read_text())
    assert saved['all_saved_data_checks_passed']
    x=sc.read_h5ad(OUT/'single_cell_model_counts.h5ad')
    b=sc.read_h5ad(OUT/'bulk_model_counts.h5ad')
    assert x.shape==(7186,5000) and b.shape==(455,5000) and x.var_names.equals(b.var_names)
    genes=x.var_names.tolist();lookup={g:i for i,g in enumerate(genes)}
    dense=x.X.toarray()
    raw=ROOT/'data/GSE115978/GSE115978_counts.csv.gz';found=set();raw_gene_count=0
    with gzip.open(raw,'rt',newline='') as f:
        cells=next(csv.reader([f.readline()]))[1:]
        assert cells==x.obs_names.tolist()
        for line in f:
            raw_gene_count+=1
            gene,values=line.rstrip('\r\n').split(',',1);gene=gene.strip('"')
            if gene in lookup:
                arr=np.fromstring(values,sep=',')
                assert len(arr)==7186 and np.array_equal(arr,dense[:,lookup[gene]])
                assert gene not in found;found.add(gene)
    assert raw_gene_count==23686 and len(found)==5000
    del dense
    bulk_dense=b.X.toarray();bidx={name:i for i,name in enumerate(b.obs_names)}
    ledger=pd.read_csv(OUT/'sample_inclusion_exclusion.csv',index_col=0)
    raw_totals={}
    for i,p in enumerate(sorted((ROOT/'data/TCGA-SKCM/star_counts').glob('*.tsv'))):
        raw=pd.read_csv(p,sep='\t',comment='#',usecols=['gene_id','gene_name','unstranded'])
        raw=raw[~raw.gene_id.str.startswith('N_')]
        values=raw.groupby('gene_name',sort=False).unstranded.sum()
        raw_totals[p.stem]=float(values.sum())
        assert raw_totals[p.stem]==ledger.loc[p.stem,'total_counts']
        if p.stem in bidx:
            assert set(genes)<=set(values.index)
            assert np.array_equal(values.loc[genes].to_numpy(),bulk_dense[bidx[p.stem]])
        if i%100==0:print('Independently checked raw bulk',i+1,flush=True)
    assert len(raw_totals)==473
    cases={c['submitter_id']:c for c in json.loads((ROOT/'data/TCGA-SKCM/clinical_cases.json').read_text())}
    reasons={};selected=[]
    for case_id,rows in ledger.groupby('case_id',sort=False):
        tumor=rows[rows.sample_type_code.astype(str).str.zfill(2).isin(['01','06','07'])]
        if tumor.empty:continue
        chosen=sorted(tumor.index,key=lambda s:(0 if s.split('-')[3].startswith('01') else 1,-raw_totals[s],s))[0]
        selected.append(chosen)
    assert set(selected)==set(ledger.index[ledger.selected_before_outcome_filter])
    keep=[]
    for sample,r in ledger.iterrows():
        end=independent_os(cases[r.case_id])
        if sample not in selected:
            continue
        if cases[r.case_id]['demographic'].get('vital_status') not in ['Dead','Alive']:
            reason='unknown_vital_status'
        elif end is None:reason='missing_diagnosis_origin_OS'
        elif not r.ssf_exact_uuid_match:reason='no_exact_SSF_sample_UUID'
        elif pd.isna(r.procurement_days):reason='missing_sample_procurement_days'
        elif end-r.procurement_days<=0:reason='nonpositive_or_invalid_post_procurement_OS'
        else:
            reason='retained';keep.append(sample)
            assert end==r.diagnosis_origin_OS_days and end-r.procurement_days==r.survival_times
            assert r.event==int(cases[r.case_id]['demographic']['vital_status']=='Dead')
        assert reason==r.reason,(sample,reason,r.reason)
        reasons[reason]=reasons.get(reason,0)+1
    assert set(keep)==set(b.obs_names) and len(keep)==455
    clinical=pd.read_csv(OUT/'patient_clinical.csv',index_col=0,float_precision='round_trip')
    assert clinical.index.tolist()==b.obs_names.tolist()
    assert np.array_equal(clinical.survival_times,b.obs.survival_times)
    assert np.array_equal(clinical.event,b.obs.event)
    preservation=json.loads((NEW/'old_run_preservation_manifest.json').read_text())
    def check(record):
        p=ROOT/record['path'];return p.exists() and p.stat().st_size==record['bytes'] and sha(p)==record['sha256']
    with ThreadPoolExecutor(max_workers=4) as pool:unchanged=all(pool.map(check,preservation['files']))
    assert unchanged
    result={'passed':True,'raw_GEO_selected_values_exact':True,'raw_GEO_genes_read_to_EOF':raw_gene_count,
        'raw_STAR_files_independently_read':len(raw_totals),'raw_STAR_selected_values_exact_all_455':True,
        'all_473_library_totals_exact':True,'tissue_priority_independently_recomputed':True,
        'retained_and_excluded_endpoint_rules_independently_recomputed':True,'selected_reason_counts':reasons,
        'patient_order_time_and_events_match_saved_model':True,'old_run_files_verified_unchanged':preservation['file_count'],
        'old_run_total_bytes_preserved':preservation['total_bytes'],'MT_QC_completed':False,'new_training_started':False}
    (OUT/'independent_raw_source_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
