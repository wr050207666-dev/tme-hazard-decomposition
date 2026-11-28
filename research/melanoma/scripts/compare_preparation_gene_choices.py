"""Four prespecified input diagnostics. No survival, clustering or scSurv fit.

Compare coverage (historical ~1% versus >=3 observations in both datasets)
and single-cell HVG ranking (sample-aware versus pooled). Exactly 5000 genes.
Source annotations evaluate expression-space neighbours only, not true labels.
All candidates are separate diagnostics, not replacements of preparation v2.
"""
from pathlib import Path
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '2')
import gc
import hashlib
import json
import inspect
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_preparation_v2'
OUT = ROOT / 'outputs/feature_selection_comparison_20261112'
CONFIGS = [('A_current', 71, 4, 'samples'),
           ('B_pooled_HVG', 71, 4, None),
           ('C_min3_sample_HVG', 3, 3, 'samples'),
           ('D_min3_pooled_HVG', 3, 3, None)]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda: f.read(2**20), b''):
            h.update(x)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    inputs = [BASE/'single_cell/single_cell_counts.h5ad',
              BASE/'bulk_common/common_gene_decisions.csv',
              BASE/'bulk_common/model_gene_order.csv',
              ROOT/'data/marker_sets_v1.json',
              ROOT/'outputs/feature_selection_audit_20261112/source_label_gene_diagnostics.csv']
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    a = ad.read_h5ad(inputs[0])
    ledger = pd.read_csv(inputs[1], index_col=0)
    old = set(pd.read_csv(inputs[2]).gene)
    panels = json.loads(inputs[3].read_text(encoding='utf8'))['sets']
    markers = set(g for p in panels for g in p['genes'])
    diag = pd.read_csv(inputs[4])
    samples = a.obs.samples.astype(str).to_numpy()
    labels = a.obs['cell.types'].astype(str).to_numpy()
    labels[np.isin(labels, ['T.CD4', 'T.CD8', 'T.cell'])] = 'T'
    valid = labels != '?'
    class_names = sorted(set(labels[valid]))
    codes = np.array([class_names.index(t) if t in class_names else -1 for t in labels])
    assert valid.sum() == 6879
    results, panel_rows, type_rows, sample_rows = [], [], [], []
    gene_sets = {}
    for name, sc_min, bulk_min, batch in CONFIGS:
        print('START ' + name, flush=True)
        pool = ledger.index[(ledger.sc_cells_detected >= sc_min) & (ledger.bulk_samples_detected >= bulk_min)]
        h = a[:, pool].copy()
        sc.pp.normalize_total(h, target_sum=10000)
        sc.pp.log1p(h)
        sc.pp.highly_variable_genes(h, n_top_genes=5000, batch_key=batch, flavor='seurat')
        chosen = np.sort(h.var_names[h.var.highly_variable].to_numpy(dtype=str))
        chosen_set = set(chosen)
        assert len(chosen_set) == 5000
        if name == 'A_current':
            assert chosen_set == old, 'Current selection did not reproduce exactly'
        gene_sets[name] = chosen_set
        pd.DataFrame({'gene': chosen}).to_csv(OUT/(name+'_genes.csv'), index=False)
        h.var.to_csv(OUT/(name+'_HVG_statistics.csv'), index_label='gene')
        for p in panels:
            panel_rows.append({'choice': name, 'panel': p['id'], 'panel_size': len(p['genes']),
                               'in_model': sum(g in chosen_set for g in p['genes'])})
        for typ, frame in diag.groupby('source_cell_type'):
            type_rows.append({'choice': name, 'source_cell_type': typ,
                              'descriptive_candidates': len(frame),
                              'in_pool': int(frame.gene.isin(pool).sum()),
                              'in_model': int(frame.gene.isin(chosen_set).sum())})

        # Use identical broad-gene normalization for all PCA diagnostics, so
        # their neighbourhood comparison changes only which genes are included.
        # This broad normalization differs from the per-pool HVG normalization.
        x = a[:, chosen].X.copy()
        totals = np.asarray(a.X.sum(axis=1)).ravel()
        from scipy import sparse
        if sparse.issparse(x):
            x = x.toarray()
        x = np.asarray(x, dtype=np.float32)
        x *= (10000 / totals)[:, None]
        np.log1p(x, out=x)
        with threadpool_limits(limits=2):
            pca = PCA(n_components=30, svd_solver='randomized', random_state=0)
            z = pca.fit_transform(x)
        del x, h
        gc.collect()
        queries = np.flatnonzero(valid)
        refs = np.flatnonzero(valid)
        predicted = np.full(len(labels), -1)
        same_label_share = np.full(len(labels), np.nan)
        for start in range(0, len(queries), 256):
            qi = queries[start:start+256]
            with threadpool_limits(limits=2):
                dist = pairwise_distances(z[qi], z[refs], metric='euclidean', n_jobs=1)
            dist[samples[qi, None] == samples[refs][None, :]] = np.inf
            nearest = np.argpartition(dist, 14, axis=1)[:, :15]
            assert np.isfinite(np.take_along_axis(dist, nearest, axis=1)).all()
            neighbours = refs[nearest]
            assert not (samples[qi, None] == samples[neighbours]).any()
            neigh_codes = codes[neighbours]
            same_label_share[qi] = (neigh_codes == codes[qi, None]).mean(axis=1)
            votes = (neigh_codes[:, :, None] == np.arange(len(class_names))[None, None, :]).sum(axis=1)
            # Ties resolved by sorted class names; k=15, no hyperparameter search.
            predicted[qi] = votes.argmax(axis=1)
        frame = pd.DataFrame({'source_sample': samples[valid], 'source_label': labels[valid],
                              'same_label_neighbour_share': same_label_share[valid],
                              'majority_label_matches_source': predicted[valid] == codes[valid]})
        grouped = frame.groupby(['source_label', 'source_sample'], observed=True).agg(
            cells=('same_label_neighbour_share','size'),
            mean_same_label_neighbour_share=('same_label_neighbour_share','mean'),
            majority_label_match_fraction=('majority_label_matches_source','mean')).reset_index()
        grouped.insert(0, 'choice', name)
        sample_rows.extend(grouped.to_dict('records'))
        per_label = grouped.groupby('source_label').agg(
            source_samples=('source_sample','size'),
            sample_balanced_neighbour_share=('mean_same_label_neighbour_share','mean'),
            sample_balanced_majority_match=('majority_label_match_fraction','mean')).reset_index()
        per_label.insert(0, 'choice', name)
        per_label.to_csv(OUT/(name+'_cross_sample_neighbours.csv'), index=False)
        frame.to_csv(OUT/(name+'_per_cell_diagnostic.csv'), index=False)
        results.append({'choice': name, 'sc_min': sc_min, 'bulk_min': bulk_min,
            'sample_aware_HVG': batch is not None, 'pool_genes': len(pool),
            'selected_genes': len(chosen), 'overlap_with_current': len(chosen_set & old),
            'reference_marker_genes_selected': len(chosen_set & markers),
            'PCA_variance_fraction_30': float(pca.explained_variance_ratio_.sum()),
            'macro_sample_balanced_neighbour_share': float(per_label.sample_balanced_neighbour_share.mean()),
            'macro_sample_balanced_majority_match': float(per_label.sample_balanced_majority_match.mean()),
            'per_label': per_label.drop(columns='choice').to_dict('records')})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    pd.DataFrame(panel_rows).to_csv(OUT/'panel_coverage_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(type_rows).to_csv(OUT/'source_label_gene_retention_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(sample_rows).to_csv(OUT/'cross_sample_neighbours_by_source_sample.csv', index=False, encoding='utf-8-sig')
    after = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    assert before == after
    summary = {'date_Asia_Shanghai': '2026-11-12', 'current_selection_reproduced': True,
        'preparation_inputs_unchanged': True, 'models_trained': 0, 'new_clusters': 0,
        'source_sha256': before, 'script_sha256': sha(Path(__file__)),
        'versions': {'scanpy': sc.__version__, 'numpy': np.__version__},
        'diagnostic_protocol': {'PCA_components':30, 'PCA_seed':0, 'neighbours':15,
            'normalization': 'same broad 22454-gene library sums for all PCA input diagnostics',
            'reference_exclusion': 'exclude same source sample and source unknown labels',
            'source_labels': 'coarse original labels; original three T labels merged only for diagnostics',
            'aggregation': 'average per source sample within label, then average across labels'},
        'choices': results,
        'limits': ['Transductive PCA and source annotations, not held-out model validation.',
            'Sources share cohort/treatment and other confounding; labels are not independent ground truth.',
            'PCA neighbours are not scSurv latent, deconvolution, functional states or survival performance.',
            'All choices use expression of full cohort for coverage; no prospective claim.',
            'Marker retention alone does not determine best input.',
            'No candidate automatically replaces current input; no change in other QC limitations.']}
    (OUT/'comparison_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print('COMPLETE all four comparisons; original inputs unchanged.', flush=True)


if __name__ == '__main__':
    main()
