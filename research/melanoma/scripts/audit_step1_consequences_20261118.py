"""Verify preparation against its sources and quantify old-to-corrected input changes."""
import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '4'
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
import scanpy as sc
from scsurv.workflow import scSurv_preprocess

BASE = ROOT / 'outputs'
OLD = BASE / 'data_preparation_paper_20261115'
NEW = BASE / 'data_preparation_paper_20261118_corrected'
OUT = BASE / 'download_and_cohort_audit_20261118'
SOURCE = ROOT / 'data/research_sources'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    raw_check = read(NEW / 'independent_raw_source_verification.json')
    assert raw_check['passed']
    ledger = pd.read_csv(NEW / 'sample_inclusion_exclusion.csv', dtype={'sample_type_code':str}).set_index('sample_id')
    raw_ssf = pd.read_csv(SOURCE / 'data_preparation_review_20261115/nationwidechildrens.org_ssf_tumor_samples_skcm.txt',
                          sep='\t', dtype=str).iloc[2:]
    ssf = raw_ssf.assign(uuid=raw_ssf.bcr_sample_uuid.str.lower()).set_index('uuid', verify_integrity=True)
    cases = read(SOURCE / 'scsurv_reproduction_alignment_20261115/gdc_samples_expanded.json')['data']['hits']
    sample_ids = {s['submitter_id']:(c['submitter_id'],s['sample_id'].lower()) for c in cases for s in c['samples']}
    for barcode, row in ledger.iterrows():
        case, uuid = sample_ids[barcode]
        assert case == row.case_id and uuid == row.sample_uuid
        hit = uuid in ssf.index
        assert hit == row.ssf_exact_uuid_match
        if hit:
            assert ssf.loc[uuid, 'bcr_patient_barcode'] == case
            date = pd.to_numeric(ssf.loc[uuid, 'tumor_sample_procurement_days_to'], errors='coerce')
            assert (pd.isna(date) and pd.isna(row.procurement_days)) or date == row.procurement_days
        else:
            assert pd.isna(row.procurement_days)
    original = pd.read_csv(OLD/'patient_clinical.csv').set_index('sample_id')
    corrected = pd.read_csv(NEW/'patient_clinical.csv').set_index('sample_id')
    added = corrected.loc[corrected.index.difference(original.index)]
    assert set(original.index) <= set(corrected.index) and len(added)==32
    for column in ['diagnosis_origin_OS_days','procurement_days','survival_times','event']:
        assert np.array_equal(original[column], corrected.loc[original.index,column])
    old_gene = pd.read_csv(OLD / 'model_gene_order.csv').gene.tolist()
    new_gene = pd.read_csv(NEW / 'model_gene_order.csv').gene.tolist()
    author = set((ROOT/'src/scsurv/data/3254c-scSurv-a9fcaef/src/scsurv/data/SKCM_ref_5000genes.txt').read_text().splitlines())
    new_sc = sc.read_h5ad(NEW / 'single_cell_model_counts.h5ad', backed='r')
    new_bulk = sc.read_h5ad(NEW / 'bulk_model_counts.h5ad', backed='r')
    wide = BASE / 'data_preparation_v2/single_cell/single_cell_counts.h5ad'
    one, two = scSurv_preprocess(sc.read_h5ad(wide), sc.read_h5ad(NEW/'bulk_full_counts.h5ad'),
                                 per=.01,n_top_genes=5000,highly_variable='bulk')
    assert one.var_names.tolist() == two.var_names.tolist() == new_sc.var_names.tolist() == new_bulk.var_names.tolist() == new_gene
    assert new_sc.obs_names.equals(one.obs_names) and new_bulk.obs_names.equals(two.obs_names)
    new_sc.file.close()
    new_bulk.file.close()
    zero = ledger.loc[ledger.reason.eq('nonpositive_or_invalid_post_procurement_OS')]
    assert len(zero)==5 and zero.survival_times.eq(0).all()
    zero.to_csv(OUT/'zero_day_endpoints_awaiting_original_rule.csv',encoding='utf-8-sig')
    pd.DataFrame({'gene':sorted(set(old_gene)|set(new_gene)|author)}).assign(
        old_423=lambda f:f.gene.isin(old_gene), corrected_455=lambda f:f.gene.isin(new_gene),
        published_author=lambda f:f.gene.isin(author)).to_csv(OUT/'gene_selection_old_vs_corrected_vs_author.csv',index=False)
    qc = read(BASE/'qc_reaudit_20261117/source_QC_audit.json')
    marker_sets = read(ROOT/'data/marker_sets_v1.json')['sets']
    coverage = read(NEW/'marker_coverage.json')
    assert len(marker_sets)==len(coverage)==18
    verified = read(NEW/'saved_data_verification.json')
    assert verified['all_saved_data_checks_passed']
    metrics = {
        'samples_procurement_independently_verified_against_raw_ssf':len(ledger),
        'selected_hvg_order_recomputed_with_published_function':True,
        'old':{'patients':len(original),'events':int(original.event.sum()),'censored':int((original.event==0).sum()),
               'event_fraction':float(original.event.mean()),'median_observed_time_days':float(original.survival_times.median()),
               'author_gene_overlap':len(set(old_gene)&author)},
        'corrected_candidate':{'patients':len(corrected),'events':int(corrected.event.sum()),'censored':int((corrected.event==0).sum()),
               'event_fraction':float(corrected.event.mean()),'median_observed_time_days':float(corrected.survival_times.median()),
               'author_gene_overlap':len(set(new_gene)&author),'stage_known':int(corrected.stage_group.isin(['0','I','II','III','IV']).sum()),
               'pathology_tumor_percent_available':int(corrected.pathology_tumor_cell_percent.notna().sum()),
               'molecular_purity_available':int(corrected.tumor_purity_estimate.notna().sum())},
        'all_old_endpoints_unchanged':True, 'additional_censored_patients':int((added.event==0).sum()),
        'genes_in_both_local_models':len(set(old_gene)&set(new_gene)),
        'hvg_replacements_per_5000':len(set(new_gene)-set(old_gene)),
        'marker_panels':len(marker_sets),'distinct_marker_genes':len(set(g for p in marker_sets for g in p['genes'])),
        'zero_day_records_pending_paper_policy':len(zero),'zero_day_death_events':int(zero.event.sum()),
        'missing_OS_after_complete_read':int(ledger.reason.eq('missing_diagnosis_origin_OS').sum()),
        'MT_fraction_calculable':qc['mitochondrial_fraction']['calculable'],
        'old_run_files_reverified':raw_check['old_run_files_verified_unchanged'],
        'corrected_training_started':False,
    }
    (OUT/'step1_verified_impact.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
