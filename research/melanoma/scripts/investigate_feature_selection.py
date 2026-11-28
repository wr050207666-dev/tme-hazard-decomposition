"""Read-only investigation of preparation v2 gene selection; no model fitting.

Writes diagnostic outputs in a separate directory. All cell identities are the
source annotations, not new or validated labels. Descriptive candidate rules
below are audit probes, not a new marker discovery/selection protocol.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_preparation_v2'
OUT = ROOT / 'outputs/feature_selection_audit_20261112'


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding='utf8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [BASE / 'single_cell/single_cell_counts.h5ad',
               BASE / 'bulk_common/bulk_full_counts.h5ad',
               BASE / 'single_cell/gene_filter_decisions.csv',
               BASE / 'bulk_common/common_gene_decisions.csv',
               BASE / 'bulk_common/common_pool_HVG_statistics.csv',
               ROOT / 'data/marker_sets_v1.json']
    before = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    a = ad.read_h5ad(sources[0])
    b = ad.read_h5ad(sources[1], backed='r')
    raw = pd.read_csv(sources[2], index_col=0)
    ledger = pd.read_csv(sources[3], index_col=0)
    hvg = pd.read_csv(sources[4], index_col=0)
    panels = json.loads(sources[5].read_text(encoding='utf8'))['sets']
    selected = set(ledger.index[ledger.selected_model_gene])
    dispersion_rank = hvg.dispersions_norm.rank(ascending=False, method='min')
    genes = a.var_names.to_numpy(dtype=str)
    X = a.X
    detected = X > 0
    total = np.asarray(X.sum(axis=1)).ravel()
    types = a.obs['cell.types'].astype(str).to_numpy()
    samples = a.obs['samples'].astype(str).to_numpy()
    n = a.n_obs
    assert n == 7186 and len(selected) == 5000
    assert len(hvg) == 15137 and len(ledger) == 19711
    assert set(hvg.index[hvg.highly_variable]) == selected
    print('Loaded data; computing source-label expression statistics.', flush=True)

    # Do not densify the complete matrix or create a second float matrix.
    group_stats = {}
    groups = sorted(set(types))
    for typ in groups + ['ALL_T']:
        mask = np.isin(types, ['T.CD4', 'T.CD8', 'T.cell']) if typ == 'ALL_T' else types == typ
        size = int(mask.sum())
        k = np.asarray(detected.T @ mask.astype(np.int32)).ravel()
        means = np.asarray(X.T @ (mask.astype(float) / total)).ravel() * (10000 / size)
        group_stats[typ] = (mask, size, k, means)
    all_k = np.asarray(detected.sum(axis=0)).ravel()
    all_sum = np.asarray(X.T @ (1.0 / total)).ravel() * 10000
    assert np.array_equal(all_k, raw.loc[genes, 'n_cells_detected_after_cell_qc'].to_numpy())

    # Describe depletion at each stage for each reference panel.
    panel_rows = []
    parent_map = {'T': 'ALL_T', 'CAF': 'CAF', 'Macrophage': 'Macrophage',
                  'Mal': 'Mal', 'Endo.': 'Endo.', 'B.cell': 'B.cell',
                  'any_then_gate_Mal': 'Mal'}
    for p in panels:
        target = parent_map.get(p['parent'])
        if p['parent'] == 'T_or_NK':
            mask = np.isin(types, ['T.CD4', 'T.CD8', 'T.cell', 'NK'])
        elif target:
            mask = group_stats[target][0]
        else:
            raise ValueError(p['parent'])
        for gene in p['genes']:
            if gene not in raw.index:
                stage = 'absent_released_sc'
            elif not bool(raw.at[gene, 'keep_gene']):
                stage = 'removed_sc_min3'
            elif gene not in b.var_names:
                stage = 'absent_bulk'
            elif not bool(ledger.at[gene, 'keep_common_pool']):
                sc_fail = int(ledger.at[gene, 'sc_cells_detected']) < 71
                bulk_fail = int(ledger.at[gene, 'bulk_samples_detected']) < 4
                stage = 'removed_coverage_' + ('both' if sc_fail and bulk_fail else 'sc' if sc_fail else 'bulk')
            elif gene not in selected:
                stage = 'not_selected_HVG'
            else:
                stage = 'selected_model'
            row = {'panel': p['id'], 'gene': gene, 'stage': stage,
                   'reference_parent': p['parent'], 'parent_cell_count': int(mask.sum())}
            if gene in ledger.index:
                row.update({'sc_detected': int(ledger.at[gene, 'sc_cells_detected']),
                            'bulk_detected': int(ledger.at[gene, 'bulk_samples_detected'])})
            if gene in hvg.index:
                row.update({'HVG_sample_count': int(hvg.at[gene, 'highly_variable_nbatches']),
                            'HVG_normalized_dispersion': float(hvg.at[gene, 'dispersions_norm']),
                            'rank_by_mean_dispersion_only': int(dispersion_rank.at[gene])})
            if gene in a.var_names:
                j = a.var_names.get_loc(gene)
                vals = X[:, j].toarray().ravel() if sparse.issparse(X) else X[:, j]
                positive = vals > 0
                counts_by_type = pd.Series(types[positive]).value_counts()
                counts_by_sample = pd.Series(samples[positive]).value_counts()
                row.update({'parent_detected': int((positive & mask).sum()),
                            'parent_detection_fraction': float(positive[mask].mean()),
                            'other_detection_fraction': float(positive[~mask].mean()),
                            'detected_source_samples': len(counts_by_sample),
                            'parent_detected_source_samples': len(set(samples[positive & mask])),
                            'top_detection_type': str(counts_by_type.index[0]) if len(counts_by_type) else '',
                            'top_detection_sample': str(counts_by_sample.index[0]) if len(counts_by_sample) else '',
                            'top_sample_fraction_of_detections': float(counts_by_sample.iloc[0] / positive.sum()) if positive.sum() else 0})
                row['parent_mean_normalized_count'] = float((vals[mask] / total[mask] * 10000).mean())
                row['other_mean_normalized_count'] = float((vals[~mask] / total[~mask] * 10000).mean())
            panel_rows.append(row)
    pd.DataFrame(panel_rows).to_csv(OUT / 'marker_gene_trace.csv', index=False, encoding='utf-8-sig')

    # All genes passing the initial min3 rule; existing source coarse labels only.
    # Candidate: >=20% detected in that label, <=10% in others, >=2-fold
    # mean library-normalized expression. These cutoffs are descriptive only.
    candidate_rows, type_rows = [], []
    common = set(ledger.index)
    pool = set(hvg.index)
    for typ in groups:
        mask, size, k, mean = group_stats[typ]
        other_k = all_k - k
        other_mean = (all_sum - mean * size) / (n - size)
        fold = (mean + 1e-8) / (np.maximum(other_mean, 0) + 1e-8)
        cand = (k / size >= .2) & (other_k / (n-size) <= .1) & (fold >= 2)
        for j in np.flatnonzero(cand):
            gene = genes[j]
            candidate_rows.append({'source_cell_type': typ, 'gene': gene,
                'type_cells': size, 'type_detected': int(k[j]),
                'type_detection_fraction': float(k[j]/size),
                'other_detection_fraction': float(other_k[j]/(n-size)),
                'mean_expression_ratio': float(fold[j]),
                'in_common': gene in common, 'in_coverage_pool': gene in pool,
                'in_model': gene in selected,
                'global_sc_detected': int(all_k[j]),
                'sc_coverage_fail': gene in common and int(all_k[j]) < 71,
                'bulk_coverage_fail': gene in common and int(ledger.at[gene, 'bulk_samples_detected']) < 4})
        subset = [r for r in candidate_rows if r['source_cell_type'] == typ]
        type_rows.append({'source_cell_type': typ, 'cells': size,
            'source_samples': len(set(samples[mask])), 'descriptive_candidates': len(subset),
            'in_common': sum(r['in_common'] for r in subset),
            'in_coverage_pool': sum(r['in_coverage_pool'] for r in subset),
            'in_model': sum(r['in_model'] for r in subset),
            'sc_coverage_fail': sum(r['sc_coverage_fail'] for r in subset),
            'bulk_coverage_fail': sum(r['bulk_coverage_fail'] for r in subset)})
    pd.DataFrame(candidate_rows).to_csv(OUT / 'source_label_gene_diagnostics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(type_rows).to_csv(OUT / 'source_label_retention_summary.csv', index=False, encoding='utf-8-sig')
    unselected = hvg.loc[~hvg.highly_variable]
    selected_stats = hvg.loc[hvg.highly_variable]
    statuses = pd.DataFrame(panel_rows).drop_duplicates('gene').stage.value_counts().to_dict()
    missing_sc = ledger.sc_cells_detected < 71
    missing_bulk = ledger.bulk_samples_detected < 4
    assert int((~(missing_sc | missing_bulk)).sum()) == 15137
    b.file.close()
    after = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    assert before == after, 'Input files changed during audit'
    summary = {'date_Asia_Shanghai': '2026-11-12', 'models_trained': 0,
        'input_hashes_unchanged': before == after, 'source_sha256': before,
        'script_sha256': sha(Path(__file__)), 'panels': len(panels),
        'unique_panel_genes': len(statuses) and len(set(r['gene'] for r in panel_rows)),
        'marker_gene_stage_counts_unique': statuses,
        'coverage_rejected_total': int((missing_sc | missing_bulk).sum()),
        'coverage_rejected_sc_only': int((missing_sc & ~missing_bulk).sum()),
        'coverage_rejected_bulk_only': int((~missing_sc & missing_bulk).sum()),
        'coverage_rejected_both': int((missing_sc & missing_bulk).sum()),
        'HVG_selected_min_sample_count': int(selected_stats.highly_variable_nbatches.min()),
        'HVG_selected_max_sample_count': int(selected_stats.highly_variable_nbatches.max()),
        'HVG_unselected_max_sample_count': int(unselected.highly_variable_nbatches.max()),
        'n_selected_with_sample_count_15': int((selected_stats.highly_variable_nbatches == 15).sum()),
        'n_unselected_with_dispersion_rank_le5000': int((dispersion_rank.loc[unselected.index] <= 5000).sum()),
        'source_label_diagnostics': type_rows,
        'limits': ['No parameter change, alternative model, clustering or retraining.',
                  'Existing coarse annotations are unvalidated source labels, including unknown group.',
                  '20%/10%/2-fold diagnostic rule is arbitrary and descriptive, not validated markers.',
                  'Retention rates across source labels are not directly comparable measures of model quality.',
                  'Presence in a model gene list is not functional-state separability or biological validation.',
                  'No survival outcomes used in this investigation.']}
    write_json('investigation_summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_sha256','source_label_diagnostics']}, ensure_ascii=False), flush=True)
    print(pd.DataFrame(type_rows).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
