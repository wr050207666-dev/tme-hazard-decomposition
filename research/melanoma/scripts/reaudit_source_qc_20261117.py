"""Re-read complete GEO releases and independently recompute source-study QC.

Read-only for all prepared/training inputs. The recovered housekeeping list is
an attributed research-author copy, not a verified original Table S16 download.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'data/research_sources/qc_reaudit_20261117'
OUT = ROOT / 'outputs/qc_reaudit_20261117'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def norm(s):
    return re.sub('[^A-Z0-9]', '', s.upper().split('.')[0] if s.upper().startswith('ENSG') else s.upper())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [ROOT / 'outputs/data_preparation_paper_20261115' / n for n in
                 ['single_cell_model_counts.h5ad', 'bulk_model_counts.h5ad', 'patient_clinical.csv', 'model_gene_order.csv']]
    protected += [ROOT / 'scripts' / n for n in ['run_paper_scsurv_100.py', 'report_paper_scsurv_100.py']]
    before = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    hk = (SRC / 'tnbc_housekeepers.txt').read_text().split()
    second = (SRC / 'rheinbay_tirosh_housekeeping.txt').read_text().splitlines()[2:]
    assert len(hk) == len(set(hk)) == 98
    assert set(second) == set(hk) - {'PRPS1L3'}
    hprt = json.loads((SRC / 'hgnc_HPRT1.json').read_text())['response']['docs'][0]
    assert hprt['symbol'] == 'HPRT1' and 'HPRT' in hprt['prev_symbol']
    aliases = {'HPRT': 'HPRT1'}
    mt = json.loads((SRC / 'grch37_mt_overlap.json').read_text())
    assert len(mt) == 37 and all(x['seq_region_name'] == 'MT' and x['assembly_name'] == 'GRCh37' for x in mt)
    mt_names = set()
    for x in mt:
        mt_names.update([x['external_name'], x['id'], x['canonical_transcript'].split('.')[0]])
    # Common pre-HGNC names, explicitly distinguished from nuclear mitochondrial genes.
    mt_names.update(['COX1','COX2','COX3','ATP6','ATP8','CYTB','RNR1','RNR2'] +
                    ['ND1','ND2','ND3','ND4','ND4L','ND5','ND6'])
    mt_norm = {norm(s) for s in mt_names}
    mttp = json.loads((SRC / 'hgnc_MTTP.json').read_text())['response']['docs'][0]
    assert mttp['symbol'] == 'MTTP' and mttp['location'] == '4q23'
    pd.DataFrame([{k:x.get(k) for k in ['id','external_name','seq_region_name','assembly_name','biotype','start','end']}
                  for x in mt]).to_csv(OUT / 'mitochondrial_GRCh37_gene_reference.csv', index=False)
    annotation_path = ROOT / 'data/GSE115978/GSE115978_cell.annotations.csv.gz'
    # gzip read through EOF checks annotation CRC too.
    with gzip.open(annotation_path, 'rt') as f:
        meta = pd.read_csv(f, index_col=0)
        assert f.read() == ''
    result = {'housekeeping_list_provenance': {
        'primary_copy_url': 'https://github.com/Michorlab/tnbc_scrnaseq/blob/master/data/housekeepers.txt',
        'author_README_attributes_98_genes_to_Tirosh_2016': True,
        'independent_modified_copy_url': 'https://github.com/rheinbaylab/LOY_in_primary_tumors/blob/master/Files/tirosh_house_keeping.txt',
        'second_copy_matches_except_explicitly_removed_PRPS1L3': True,
        'original_2016_Table_S16_file_verified': False,
        'old_symbol_mapping': aliases}, 'matrices': {}, 'protected_input_hashes_before': before}
    allgenes = []
    allcells = []
    hk_values = {}
    detected = {}
    for label, path in [
        ('counts', ROOT / 'data/GSE115978/GSE115978_counts.csv.gz'),
        ('published_E', ROOT / 'data/research_sources/mitochondrial_source_review_20261113/GSE115978_tpm.csv.gz')]:
        genes = []
        with gzip.open(path, 'rt', encoding='utf8', newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            cells = header[1:]
            assert len(cells) == len(set(cells)) == 7186
            assert cells == meta.index.tolist()
            positive = np.zeros(len(cells), dtype=np.int32)
            minimum = float('inf')
            maximum = 0.
            for row in reader:
                assert len(row) == len(header), (label, len(genes), len(row))
                gene = row[0]
                values = np.asarray(row[1:], dtype=np.float64)
                assert np.isfinite(values).all() and (values >= 0).all()
                if label == 'counts':
                    assert (values == np.floor(values)).all()
                positive += values > 0
                minimum = min(minimum, float(values.min()))
                maximum = max(maximum, float(values.max()))
                genes.append(gene)
                if label == 'published_E' and gene in {aliases.get(g,g) for g in hk}:
                    hk_values[gene] = values
                if len(genes) % 6000 == 0:
                    print(label, 'genes checked', len(genes), flush=True)
            # Reader exhausts gzip stream, so CRC and uncompressed length verified.
        assert len(genes) == len(set(genes)) == 23686
        exact_mt = [g for g in genes if g.upper().split('.')[0] in mt_names]
        normalized_candidates = [g for g in genes if norm(g) in mt_norm and g not in exact_mt]
        # Removing '-' creates a collision: nuclear MTTP vs mitochondrial MT-TP.
        # Authoritative location resolves this; punctuation removal alone does not.
        assert all(g == 'MTTP' for g in normalized_candidates), normalized_candidates
        matches = exact_mt
        result['matrices'][label] = {'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
            'sha256': sha(path), 'gzip_EOF_CRC_verified': True, 'csv_all_row_widths_verified': True,
            'genes': len(genes), 'cells': len(cells), 'unique_genes_and_cells': True,
            'annotation_cell_order_exact': True, 'mitochondrial_reference_matches': matches,
            'punctuation_normalization_candidates': normalized_candidates,
            'normalized_candidate_resolution': {'MTTP':'HGNC:7467; chromosome 4q23, nuclear gene, not MT-TP'},
            'MT_prefix_features': [g for g in genes if g.upper().startswith('MT-')],
            'minimum_value': minimum, 'maximum_value': maximum}
        detected[label] = positive
        allgenes.append(genes)
        allcells.append(cells)
    assert allgenes[0] == allgenes[1] and allcells[0] == allcells[1]
    assert np.array_equal(detected['published_E'], meta['no.of.genes'].to_numpy())
    inventory = set(allgenes[1])
    matches = []
    for g in hk:
        target = aliases.get(g,g)
        matches.append({'listed_gene':g, 'expression_gene':target if target in inventory else '',
            'match': 'exact' if g in inventory else 'HGNC_previous_symbol' if target in inventory else 'absent',
            'source_2016_original_file_verified':False})
    pd.DataFrame(matches).to_csv(OUT / 'housekeeping_gene_matching.csv',index=False)
    exact = [g for g in hk if g in hk_values]
    mapped = list(dict.fromkeys(aliases.get(g,g) for g in hk if aliases.get(g,g) in hk_values))
    total97 = np.sum([hk_values[g] for g in mapped], axis=0)
    means = {'mean_E_96_exact_matches': np.mean([hk_values[g] for g in exact], axis=0),
             'mean_E_97_HGNC_mapped_present':total97 / len(mapped),
             # Sensitivity bound, NOT an assertion that an absent gene was measured as zero.
             'mean_E_98_denominator_missing_as_zero_sensitivity_only':total97 / 98}
    cells = meta.copy()
    cells.index.name = 'cell_id'
    cells['detected_genes_from_published_E'] = detected['published_E']
    cells['detected_genes_from_counts'] = detected['counts']
    cells['pass_detected_1700_published_E'] = detected['published_E'] >= 1700
    for name, v in means.items():
        cells[name] = v
        cells['pass_' + name] = v >= 3
    cells.to_csv(OUT / 'per_cell_source_QC_recomputation.csv')
    result['housekeeping_recomputed'] = {'threshold_mean_E':3, 'expression_scale':'already-published E=log2(TPM/10+1); no additional normalization',
        'listed': len(hk), 'exact_matches':len(exact), 'HGNC_mapped_present':len(mapped),
        'absent_after_mapping':[g for g in hk if aliases.get(g,g) not in inventory],
        'metrics':{name: {'min':float(v.min()),'median':float(np.median(v)),'max':float(v.max()),
                         'below_3':int((v<3).sum()),'at_least_3':int((v>=3).sum())} for name,v in means.items()}}
    result['detected_genes'] = {'published_E_exactly_reproduces_source_all_cells':True,
        'published_E_min':int(detected['published_E'].min()), 'published_E_below_1700':int((detected['published_E']<1700).sum()),
        'counts_below_1700':int((detected['counts']<1700).sum())}
    result['same_gene_cell_order_between_releases'] = True
    result['mitochondrial_fraction'] = {'calculable':False,
        'reason':'No GRCh37 MT reference symbols/Ensembl gene or transcript IDs/common aliases in either published matrix; absent features are not measured zeros.'}
    result['annotation_file'] = {'path':str(annotation_path.relative_to(ROOT)), 'bytes':annotation_path.stat().st_size,
        'sha256':sha(annotation_path), 'gzip_EOF_CRC_verified':True, 'columns':meta.columns.tolist()}
    official_headers = json.loads((SRC / 'geo_official_HTTP_headers.json').read_text())
    sizes = {x['url'].rsplit('/',1)[-1]: int(x['headers']['Content-Length']) for x in official_headers}
    allfiles = [annotation_path] + [ROOT / x['path'] for x in result['matrices'].values()]
    assert all(p.stat().st_size == sizes[p.name] for p in allfiles)
    result['all_three_local_sizes_match_fresh_official_HTTP_content_length'] = True
    result['protected_input_hashes_after'] = {str(p.relative_to(ROOT)):sha(p) for p in protected}
    assert before == result['protected_input_hashes_after']
    result['training_inputs_and_protocol_unchanged'] = True
    (OUT / 'source_QC_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k in ['housekeeping_recomputed','detected_genes','mitochondrial_fraction']},ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
