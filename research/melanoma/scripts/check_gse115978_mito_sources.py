"""Inspect official GEO processed data/metadata for mitochondrial QC evidence.

Downloads the same study's log-transformed TPM file for a gene-list audit.
Never substitutes TPM for count input, deletes cells, or runs a model.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import gzip
import csv
import hashlib
import re
import json
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/research_sources/mitochondrial_source_review_20261113'
OUT=ROOT/'outputs/mitochondrial_source_audit_20261113'
CURL=r'C:\Windows\System32\curl.exe'
URL='https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE115978&format=file&file=GSE115978%5Ftpm%2Ecsv%2Egz'
EXPECTED_SIZE=238431804  # Total bytes reported by official FTP download response.
CANONICAL=['MT-ATP6','MT-ATP8','MT-CO1','MT-CO2','MT-CO3','MT-CYB','MT-ND1','MT-ND2','MT-ND3','MT-ND4','MT-ND4L','MT-ND5','MT-ND6','MT-RNR1','MT-RNR2']
ALIASES=['MTCO1','MTCO2','MTCO3','MTND1','MTND2','MTND3','MTND4','MTND4L','MTND5','MTND6','MTATP6','MTATP8','MTCYB','COX1','COX2','COX3','ATP6','ATP8','ND1','ND2','ND3','ND4','ND4L','ND5','ND6','CYTB','RNR1','RNR2']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def fetch_tpm():
    dest=SOURCE/'GSE115978_tpm.csv.gz'
    if dest.exists() and dest.stat().st_size==EXPECTED_SIZE:return dest
    parts=SOURCE/'tpm_parts';parts.mkdir(exist_ok=True)
    # Reuse a verified prefix from the first official FTP transfer.
    prefix=0
    probe=SOURCE/'tpm_download_endpoint_probe.bin'
    if dest.exists() and 0<dest.stat().st_size<EXPECTED_SIZE:
        if probe.exists():
            with dest.open('rb') as f:
                assert f.read(probe.stat().st_size)==probe.read_bytes()
        partial=SOURCE/'GSE115978_tpm.csv.gz.partial'
        dest.replace(partial)
    partial=SOURCE/'GSE115978_tpm.csv.gz.partial'
    prefix=partial.stat().st_size if partial.exists() else 0
    spans=[]
    chunk=4*2**20
    for i,start in enumerate(range(prefix,EXPECTED_SIZE,chunk)):
        end=min(start+chunk,EXPECTED_SIZE)-1
        spans.append((i,start,end,parts/f'part_{i:03d}.bin'))

    def fetch(span):
        i,start,end,p=span;expected=end-start+1
        if p.exists() and p.stat().st_size==expected:return expected
        headers=p.with_suffix('.headers.txt')
        failures=0
        while (p.stat().st_size if p.exists() else 0)<expected:
            offset=p.stat().st_size if p.exists() else 0
            lo=start+offset;hi=min(lo+2**20-1,end)
            piece=p.with_suffix('.piece')
            proc=subprocess.run([CURL,'-4','-L','--fail','--silent','--show-error',
                '--connect-timeout','15','--max-time','45','--range',f'{lo}-{hi}',
                '-D',str(headers),URL,'-o',str(piece)],capture_output=True,text=True)
            text=headers.read_text(encoding='utf8',errors='replace') if headers.exists() else ''
            if proc.returncode==0 and piece.exists() and piece.stat().st_size==hi-lo+1 and re.search(rf'content-range:\s*bytes\s+{lo}-{hi}/{EXPECTED_SIZE}',text,re.I):
                with p.open('ab') as f:f.write(piece.read_bytes())
                failures=0
            else:
                failures+=1
                if failures>=4:raise RuntimeError(f'Chunk {i}: {proc.stderr[-200:]} or wrong HTTP range')
        return expected
    completed=prefix
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job in as_completed([pool.submit(fetch,s) for s in spans]):
            completed+=job.result()
            state={'phase':'downloading_TPM','bytes_received':completed,'bytes_total':EXPECTED_SIZE}
            (OUT/'progress.json').write_text(json.dumps(state),encoding='utf8')
            print(f'TPM {completed/EXPECTED_SIZE:.1%} downloaded',flush=True)
    tmp=dest.with_suffix('.gz.assembling')
    with tmp.open('wb') as f:
        if prefix:
            with partial.open('rb') as src:
                for b in iter(lambda:src.read(2**20),b''):f.write(b)
        for _,_,_,p in spans:
            with p.open('rb') as src:
                for b in iter(lambda:src.read(2**20),b''):f.write(b)
    assert tmp.stat().st_size==EXPECTED_SIZE
    tmp.replace(dest)
    return dest


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    started=time.perf_counter()
    # No scientific input is overwritten: official source files and audit only.
    meta=pd.read_csv(ROOT/'data/GSE115978/GSE115978_cell.annotations.csv.gz',index_col=0)
    count_genes=pd.read_csv(ROOT/'outputs/data_preparation_v2/single_cell/gene_filter_decisions.csv').gene.astype(str).tolist()
    mito_metadata=re.compile(r'mitochond|percent[._ ]?mt|pct[._ ]?counts[._ ]?mt|mito[._ ]?(percent|fraction)',re.I)
    soft=gzip.open(SOURCE/'GSE115978_family.soft.gz','rt',encoding='utf8').read()
    soft_lines=soft.splitlines()
    hits=[line for line in soft_lines if mito_metadata.search(line)]
    processing=sorted(set(line for line in soft_lines if line.startswith('!Sample_data_processing')))
    (OUT/'official_processing_statements.txt').write_text('\n'.join(processing),encoding='utf8')
    article=(SOURCE/'original_article.html').read_text(encoding='utf8')
    k=article.find('id="SD14"')
    excerpt=article[k:k+2500]
    (OUT/'table_S2_link_context.html').write_text(excerpt,encoding='utf8')
    links=re.findall(r'href="([^"]+\.xlsx)"',excerpt)
    (OUT/'table_S2_link_candidates.json').write_text(json.dumps(links,indent=2),encoding='utf8')
    print('SOFT checked:',soft.count('^SAMPLE ='),'sample records; mito lines:',len(hits),flush=True)
    path=fetch_tpm()
    genes=[];positive=None;totals=None
    with gzip.open(path,'rt',encoding='utf8') as f:
        header=next(csv.reader([f.readline()]))[1:]
        assert len(header)==len(meta)==7186
        assert header==meta.index.tolist()
        positive=np.zeros(len(header),dtype=np.int32)
        totals=np.zeros(len(header),dtype=np.float64)
        for i,line in enumerate(f):
            gene,values=line.rstrip('\r\n').split(',',1)
            gene=gene.strip('"');genes.append(gene)
            v=np.fromstring(values,sep=',')
            assert len(v)==7186 and np.isfinite(v).all() and (v>=0).all()
            positive+=v>0
            totals+=v
            if i%4000==0:print('TPM genes read',i+1,flush=True)
        # Reading to EOF also verifies gzip CRC/length.
    assert len(set(genes))==len(genes)
    symbols=set(genes)
    cells=pd.DataFrame({'cell_id':header,'source_no_of_genes':meta['no.of.genes'].to_numpy(),
                        'released_log_TPM_positive_genes':positive})
    cells['source_minus_TPM_positive']=cells.source_no_of_genes-cells.released_log_TPM_positive_genes
    cells.to_csv(OUT/'TPM_detected_genes_vs_source.csv',index=False,encoding='utf-8-sig')
    count_gene_set=set(count_genes)
    pd.DataFrame({'gene':genes,'present_in_count_release':[g in count_gene_set for g in genes]}).to_csv(OUT/'TPM_gene_inventory.csv',index=False,encoding='utf-8-sig')
    table_s2=json.loads((OUT/'original_Table_S2_extracted.json').read_text(encoding='utf8'))
    result={'date_Asia_Shanghai':'2026-11-13','official_GEO_supplementary_files':[
        'GSE115978_cell.annotations.csv.gz','GSE115978_counts.csv.gz','GSE115978_tpm.csv.gz'],
        'metadata_sample_records':soft.count('^SAMPLE ='),'metadata_mito_fields_or_mentions':hits,
        'annotation_columns':meta.columns.tolist(),
        'TPM_file_complete_bytes':path.stat().st_size,'TPM_file_sha256':sha(path),
        'TPM_gene_count':len(genes),'TPM_cell_count':len(header),'TPM_cell_order_matches_current':True,
        'TPM_and_counts_gene_order_equal':genes==count_genes,
        'TPM_only_genes':sorted(symbols-set(count_genes)),
        'TPM_standard_mito_genes_found':sorted(symbols&set(CANONICAL)),
        'TPM_mito_alias_candidates_found':sorted(symbols&set(ALIASES)),
        'TPM_MT_prefix_genes_found':sorted(g for g in genes if g.upper().startswith('MT-')),
        'TPM_ensembl_named_features':sum(g.startswith('ENSG') for g in genes),
        'source_gene_counts_equal_TPM_positive_cells':int((cells.source_minus_TPM_positive==0).sum()),
        'source_minus_TPM_positive_range':[int(cells.source_minus_TPM_positive.min()),int(cells.source_minus_TPM_positive.max())],
        'original_Table_S2':{'source':'https://ars.els-cdn.com/content/image/1-s2.0-S0092867418311784-mmc2.xlsx',
            'sheets':table_s2['sheets'],'mitochondrial_terms_found':table_s2['mitochondrial_terms_found'],
            'content':'Cell-type/condition aggregate counts, median detected genes and aligned reads; no per-cell mitochondrial fraction.'},
        'TPM_scale_from_GEO':'already log2[(TPM/10)+1], not raw TPM',
        'read_count_mito_fraction_computable_from_these_files':False,
        'model_inputs_modified':False,'models_trained':0,
        'elapsed_seconds':time.perf_counter()-started,
        'limits':['Cannot exclude differently named features without complete genome-location annotation.',
            'No raw-sequencing reprocessing; no controlled-access application.',
            'Original Table S2 inspected as aggregate QC summary, not per-cell mitochondrial evidence.',
            'Missing feature is not zero expression or QC pass.']}
    (OUT/'source_audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (OUT/'progress.json').write_text(json.dumps({'phase':'processed_files_audited'}),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
