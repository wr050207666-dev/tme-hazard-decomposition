import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SC_DIR = DATA / 'single_cell' / 'GSE115978'
PLAN_PATH = DATA / 'SKCM_seed0_pilot_split.json'
PREP = DATA / 'prepared' / 'SKCM_seed0'
COUNTS = SC_DIR / 'GSE115978_counts.csv.gz'
ANNOTATION = SC_DIR / 'GSE115978_cell.annotations.csv.gz'
sys.path.insert(0, str(ROOT / 'src'))

def write_json(path, data):
    part = path.with_suffix('.json.part')
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    part.replace(path)

def load_plan():
    plan = json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    rows = [r for group in plan['list_by_split'].values() for r in group]
    by_patient = {row['patient']: row for row in rows}
    order = plan['patients_in_matrix_order']
    if len(rows) != len(by_patient) or len(order) != len(rows) or set(order) != set(by_patient):
        raise ValueError('The checked patient manifest contains overlapping split memberships.')
    return plan, [by_patient[k] for k in order]

def bulk_file(row):
    file = (ROOT / row['bulk_file']).resolve()
    if not file.is_relative_to(DATA) or not file.is_file():
        raise ValueError(f"Missing bulk file for {row['patient']}")
    digest = hashlib.md5()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != row['md5']:
        raise ValueError(f"Bulk file hash changed for {row['patient']}")
    ds = pd.read_csv(file, sep='\t', comment='#', usecols=['gene_id','gene_name','unstranded'],
                     dtype={'gene_id':str,'gene_name':str,'unstranded':np.int32})
    return ds.loc[ds['gene_id'].str.startswith('ENSG', na=False)].copy()

def scan_sc(genes, cells, write_to=None, minimum_detected=None):
    key_index = {gene: index for index, gene in enumerate(genes)}
    seen = set()
    with gzip.open(COUNTS, 'rt', encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader([stream.readline()]))[1:]
        if header != cells:
            raise ValueError('Single-cell file header changed unexpectedly.')
        for line in stream:
            key, comma, raw = line.partition(',')
            gene = key.strip('"')
            index = key_index.get(gene)
            if index is None:
                continue
            values = np.fromstring(raw, sep=',', dtype=np.int32)
            if not comma or values.size != len(cells) or (values < 0).any():
                raise ValueError(f'Invalid raw single-cell count row for {gene}')
            if write_to is not None:
                write_to[:, index] = values
                seen.add(gene)
            elif np.count_nonzero(values) >= minimum_detected:
                seen.add(gene)
    return seen

def prepare():
    import anndata as ad
    import scanpy as sc

    PREP.mkdir(parents=True, exist_ok=True)
    plan, patients = load_plan()
    print(f"PREP bulk matrix: {len(patients)} patients, MD5 validation per file", flush=True)
    with gzip.open(COUNTS, 'rt', encoding='utf-8-sig', newline='') as stream:
        cells = next(csv.reader([stream.readline()]))[1:]
        raw_genes = [line.partition(',')[0].strip('"') for line in stream]
    obs = pd.read_csv(ANNOTATION, index_col='cells')
    if len(set(cells)) != len(cells) or not obs.index.is_unique or set(cells) != set(obs.index):
        raise ValueError('Single-cell matrix and annotation identifiers disagree.')
    sc_labels = pd.Index(raw_genes)
    shared_sc = set(sc_labels[~sc_labels.duplicated(keep=False)])

    first = bulk_file(patients[0]).reset_index(drop=True)
    names = pd.Index(first['gene_name'])
    use = (~names.duplicated(keep=False)) & names.isin(shared_sc)
    taken = first.loc[use].sort_values('gene_name')
    genes = taken['gene_name'].tolist()
    reference_gene_ids = first['gene_id'].to_numpy()
    chosen_rows = taken.index.to_numpy()
    raw_bulk = np.empty((len(patients), len(genes)), dtype=np.int32)
    raw_bulk[0] = first['unstranded'].to_numpy()[chosen_rows]
    for i, row in enumerate(patients[1:], 1):
        ds = bulk_file(row)
        if not np.array_equal(ds['gene_id'].to_numpy(), reference_gene_ids):
            raise ValueError(f"Bulk gene annotation order differs for {row['patient']}")
        raw_bulk[i] = ds['unstranded'].to_numpy()[chosen_rows]
        if (i+1)%100 == 0:
            print(f"PREP validated {i+1}/{len(patients)} bulk files", flush=True)
    if (raw_bulk < 0).any():
        raise ValueError('Negative STAR counts.')

    # Stream the same 1% presence filters and bulk HVG procedure used by scSurv_preprocess.
    # The author uses normalized/log counts only to select genes, then restores raw counts.
    per = 0.01
    supported_bulk = np.count_nonzero(raw_bulk, axis=0) >= int(len(patients)*per)
    supported_sc = scan_sc([g for g,ok in zip(genes,supported_bulk) if ok], cells,
                           minimum_detected=int(len(cells)*per))
    keep = np.array([g in supported_sc for g in genes])
    bulk_for_hvg = ad.AnnData(raw_bulk[:,keep].astype(np.float32))
    bulk_for_hvg.var_names = [g for g,ok in zip(genes,keep) if ok]
    sc.pp.normalize_total(bulk_for_hvg)
    sc.pp.log1p(bulk_for_hvg)
    sc.pp.highly_variable_genes(bulk_for_hvg, n_top_genes=5000)
    hvg = set(bulk_for_hvg.var_names[bulk_for_hvg.var['highly_variable']])
    feature_indices = [i for i,g in enumerate(genes) if g in hvg]
    final_genes = [genes[i] for i in feature_indices]
    if not final_genes:
        raise ValueError('No shared genes passed the official feature selection settings.')
    np.save(PREP/'bulk_counts.npy',raw_bulk[:,feature_indices],allow_pickle=False)
    target = PREP/'sc_counts.npy'
    temp = target.with_suffix('.npy.part')
    mmap = np.lib.format.open_memmap(temp, mode='w+', dtype=np.int32,
                                    shape=(len(cells),len(final_genes)), fortran_order=True)
    if scan_sc(final_genes, cells, write_to=mmap)!=set(final_genes):
        raise ValueError('Could not populate every selected single-cell feature.')
    mmap.flush()
    del mmap
    temp.replace(target)
    info=dict(gse='GSE115978',tcga='TCGA-SKCM',scope='One-run local pilot on current GDC inputs',
              cell_order=cells,patient_order=[r['patient'] for r in patients],genes=final_genes,
              sc_rows=len(cells),bulk_rows=len(patients),common_unique_gene_symbols=len(genes),
              common_after_presence=int(keep.sum()),selected_raw_count_genes=len(final_genes),
              bulk_counts_column='unstranded',sample_batch_column='samples',
              preprocessing='Same 1% expression presence and bulk HVG calculation as workflow.scSurv_preprocess; stream input and omit nonunique gene symbols before matching.',
              source_split=str(PLAN_PATH.relative_to(ROOT)))
    write_json(PREP/'inputs.json',info)
    print(f"PREP finished: {len(cells)} SC cells; {len(patients)} TCGA patients; {len(final_genes)} shared raw-count features",flush=True)

def train(out, epoch, threads):
    import anndata as ad
    import torch
    from scsurv import workflow

    out.mkdir(parents=True, exist_ok=True)
    report=out/'result.json'
    if report.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    plan, patients = load_plan()
    meta=json.loads((PREP/'inputs.json').read_text(encoding='utf-8'))
    if [r['patient'] for r in patients]!=meta['patient_order']:
        raise ValueError('Prepared bulk row order no longer matches the split manifest.')
    obs_sc = pd.read_csv(ANNOTATION,index_col='cells').loc[meta['cell_order']].copy()
    obs_bulk = pd.DataFrame(patients).set_index('patient')
    sc_adata=ad.AnnData(X=np.asarray(np.load(PREP/'sc_counts.npy',mmap_mode='r')),obs=obs_sc)
    bulk_adata=ad.AnnData(X=np.asarray(np.load(PREP/'bulk_counts.npy',mmap_mode='r')),obs=obs_bulk)
    sc_adata.var_names=meta['genes']
    bulk_adata.var_names=meta['genes']
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    seed=plan['bulk_seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    settings=dict(scope='One-run SKCM pilot, not the paper’s 100-run aggregate',seed=seed,epoch_limit=epoch,
                  sc_shape=list(sc_adata.shape),bulk_shape=list(bulk_adata.shape),batch_key='samples',
                  official_workflow=workflow.__file__,splits_file=str(PLAN_PATH),prepared_inputs=str(PREP))
    write_json(report,dict(settings,status='training'))
    try:
        _, b, params, _, exp=workflow.run_scSurv(
            sc_adata,bulk_adata,str(out/'scsurv_checkpoint.pt'),epoch,batch_key='samples',bulk_seed=seed)
        scored={}
        for group in ('train','validation','test'):
            ids=getattr(exp.bulk_data_manager,group+'_idx').detach().cpu().tolist()
            actual=b.obs_names[ids].tolist()
            expected=[r['patient'] for r in plan['list_by_split'][group]]
            if actual!=expected:
                raise ValueError(f'The actual {group} partition differs from the manifest.')
            scored[group]={'patients':len(ids),'patient_ids':actual}
        scored['train']['c_index']=float(abs(exp.evaluate_train()))
        scored['validation']['c_index']=float(abs(exp.evaluate(mode='val')))
        scored['test']['c_index']=float(abs(exp.evaluate(mode='test')))
        for values in scored.values():
            if not np.isfinite(values['c_index']) or not 0<=values['c_index']<=1:
                raise ValueError('The official estimator did not return a valid C-index.')
        write_json(report,dict(settings,status='completed',official_parameters=params,groups=scored))
        print('TEST_C_INDEX',scored['test']['c_index'],flush=True)
    except Exception as exc:
        write_json(report,dict(settings,status='failed',error=str(exc),traceback=traceback.format_exc()))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['prepare','train'])
    parser.add_argument('--output',type=Path,default=ROOT/'outputs'/'SKCM_seed0_pilot')
    parser.add_argument('--epoch',type=int,default=10000)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    prepare() if args.step=='prepare' else train(args.output,args.epoch,args.threads)

