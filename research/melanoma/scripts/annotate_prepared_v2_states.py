"""Proposal 7.3 on the freshly trained November 12 model; no model fitting.

Reuse the project's frozen exploratory review rules and curated gene sets.
Never read patient outcomes or choose annotation settings by survival results.
"""
from pathlib import Path
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
    os.environ[name] = '4'
import sys
import json
import hashlib
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.analysis_deps'))
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import review_cell_states as review

OUT = ROOT / 'outputs/cell_state_annotation_20261113_v2'
TRAINED = ROOT / 'outputs/scsurv_reproduction_20261112_v2/single_cell_after_scsurv.h5ad'
ANNOTATION = ROOT / 'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad'
START = time.time()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def progress(phase, **kw):
    value = dict(phase=phase, elapsed_seconds=round(time.time()-START, 1), **kw)
    save('run_status.json', value)
    print(json.dumps(value, ensure_ascii=True), flush=True)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def rank_markers(a, key, prefix):
    counts = a.obs[key].value_counts()
    eligible = counts[counts >= 2].index
    sub = a[a.obs[key].isin(eligible)].copy()
    sub.obs[key] = sub.obs[key].astype('category').cat.remove_unused_categories()
    if sub.obs[key].nunique() < 2:
        return pd.DataFrame()
    expressed = np.asarray((sub.X > 0).sum(axis=0)).ravel() > 0
    sc.tl.rank_genes_groups(sub, groupby=key, method='wilcoxon', n_genes=50,
        tie_correct=True, corr_method='benjamini-hochberg', use_raw=False,
        mask_var=expressed, pts=True)
    frame = sc.get.rank_genes_groups_df(sub, group=None)
    frame['comparison'] = prefix
    return frame


def main(*, trained=None, out=None, model_sources=None, scope=None):
    global TRAINED, OUT
    if trained is not None:
        TRAINED = trained
    if out is not None:
        OUT = out
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'fig').mkdir(exist_ok=True)
    if (OUT / 'run_protocol.json').exists():
        raise RuntimeError('Existing annotation run: refuse to overwrite.')
    review.OUT = OUT
    if model_sources is None:
        model_sources = [ROOT/'outputs/scsurv_reproduction_20261112_v2/scsurv.pt',
            ROOT/'outputs/data_preparation_v2/bulk_common/single_cell_model_counts.h5ad',
            ROOT/'outputs/data_preparation_v2/bulk_common/bulk_model_counts.h5ad']
    sources = [TRAINED, ANNOTATION, *model_sources,
        ROOT/'data/marker_sets_v1.json', ROOT/'data/state_review_protocol_v2.json',
        ROOT/'data/research_sources/hallmark_2020.gmt', ROOT/'data/research_sources/reactome_2022_complete.gmt.part']
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    protocol = review.get_json(ROOT/'data/state_review_protocol_v2.json')
    save('run_protocol.json', {
        'document_section': '7.3; clustering resolution checks also contribute to 8.5',
        'inputs_sha256': hashes,
        'representation': 'Exact saved posterior mean obsm[zl], 20 dimensions',
        'expression_for_markers': 'Prepared wide-gene log1p normalized observed counts; not VAE reconstruction',
        'global_clustering': {'neighbors': 20, 'resolution': 0.5, 'seed': 42},
        'within_lineage_protocol': protocol,
        'parameters_not_selected_by_current_results': True,
        'patient_outcomes_loaded': False, 'model_retrained': False,
        'mitochondrial_qc': 'Deferred by user on 2026-11-13; unavailable, not passed',
        'scope': scope or 'Exploratory same-reference state evidence; neither independent quality certification nor composition validation',
        'scanpy_version': sc.__version__})
    save('frozen_review_protocol.json', protocol)
    progress('reading_fixed_inputs')
    a = sc.read_h5ad(ANNOTATION)
    model = sc.read_h5ad(TRAINED, backed='r')
    assert a.obs_names.equals(model.obs_names) and a.shape == (7186, 22454)
    z = np.asarray(model.obsm['zl']).copy()
    assert z.shape == (7186, 20) and np.isfinite(z).all()
    a.obsm['X_scsurv'] = z
    a.obs['source_identity_review_flag'] = model.obs.source_identity_review_flag.to_numpy()
    model.file.close()
    assert int(a.obs.source_identity_review_flag.sum()) == 59
    a.obs['lineage'] = a.obs['cell.types'].astype(str).replace('?', 'Undefined')
    # Retain original QC columns as well as aliases expected by historical review helpers.
    a.obs['total_counts_5mad_flag'] = a.obs.matrix_total_counts_5mad_flag.to_numpy()
    a.obs['n_genes_by_counts_5mad_flag'] = a.obs.matrix_detected_genes_5mad_flag.to_numpy()
    panels = review.get_json(ROOT/'data/marker_sets_v1.json')['sets']
    progress('scoring_marker_and_separate_pathway_panels')
    coverage = []
    for panel in panels:
        genes = [g for g in panel['genes'] if g in a.var_names]
        assert len(genes) >= 2
        sc.tl.score_genes(a, genes, score_name=panel['id'], random_state=42, use_raw=False, ctrl_size=50)
        coverage.append(dict(panel=panel['id'], requested=panel['genes'], available=genes,
            missing=[g for g in panel['genes'] if g not in a.var_names]))
    save('marker_panel_coverage.json', coverage)
    panel_genes = review.prepare_external_panels(a, panels)
    anchors = review.add_identity_scores(a)
    progress('global_latent_clustering')
    sc.pp.neighbors(a, n_neighbors=20, use_rep='X_scsurv', random_state=42)
    sc.tl.leiden(a, resolution=0.5, key_added='global_leiden_r05', random_state=42,
        flavor='leidenalg', n_iterations=-1)
    sc.tl.umap(a, random_state=42)
    pd.crosstab(a.obs.global_leiden_r05, a.obs.lineage).to_csv(OUT/'global_cluster_celltype_counts.csv')
    progress('within_original_type_latent_clustering')
    review.lineage_partitions(a, protocol)
    metadata = review.state_metadata(a, 'within_state', anchors)
    for m in metadata:
        part = a.obs.loc[a.obs.within_state == m['state_id']]
        m['source_identity_review_cells'] = int(part.source_identity_review_flag.sum())
    save('state_metadata.json', metadata)
    progress('sample_paired_marker_and_pathway_review')
    rows = review.evidence(a, 'within_state', panel_genes, metadata, protocol)
    save('sample_paired_state_program_evidence.json', rows)
    progress('ranking_global_markers')
    gm = rank_markers(a, 'global_leiden_r05', 'global_cluster_vs_remaining_cells')
    gm.to_csv(OUT/'global_cluster_top50_markers.csv', index=False)
    marker_frames = []
    for lineage in sorted(a.obs.lineage.unique()):
        if lineage == 'Undefined':
            continue
        progress('ranking_within_type_markers', lineage=lineage)
        sub = a[a.obs.lineage == lineage].copy()
        f = rank_markers(sub, 'within_state', 'cluster_vs_remaining_same_original_type')
        if len(f):
            f['lineage'] = lineage
            marker_frames.append(f)
    markers = pd.concat(marker_frames, ignore_index=True)
    markers.to_csv(OUT/'within_type_top50_markers.csv', index=False)
    # Descriptive overlap only: absence from the top 50 is not absence of expression.
    overlaps = []
    for m in metadata:
        selected = markers.loc[(markers.group.astype(str) == m['state_id']) &
            (markers.pvals_adj <= .05) & (markers.logfoldchanges > 0), 'names'].tolist()
        for panel in panels:
            genes = sorted(set(selected) & set(panel['genes']))
            overlaps.append(dict(state_id=m['state_id'], lineage=m['lineage'], panel=panel['id'],
                positive_top50_BH_markers=len(selected), overlap_count=len(genes),
                overlap_genes=';'.join(genes), interpretation='Descriptive post-clustering overlap, not independent validation'))
    pd.DataFrame(overlaps).to_csv(OUT/'cluster_marker_panel_overlap.csv', index=False)
    summaries = []
    by_key = {(r['state_id'], r['program']): r for r in rows}
    for m in metadata:
        candidates = [r['program'] for r in rows if r['state_id'] == m['state_id']
            and not r['program'].startswith('heldout_') and r['passes_exploratory_review']]
        pathways = [r['program'] for r in rows if r['state_id'] == m['state_id']
            and r['program'].startswith('heldout_') and r['passes_exploratory_review']]
        # The pre-existing rule requires both pathway panels for a proliferating-tumor candidate.
        if m['lineage'] == 'Mal' and 'proliferation' in candidates and not {'heldout_E2F','heldout_G2M'}.issubset(pathways):
            candidates.remove('proliferation')
        summaries.append(dict(state_id=m['state_id'], lineage=m['lineage'], n_cells=m['n_cells'],
            n_samples=m['n_samples'], largest_sample_fraction=m['largest_sample_fraction'],
            identity_review_flag=m['identity_review_flag'], source_identity_review_cells=m['source_identity_review_cells'],
            supported_candidate_programs=';'.join(candidates), supported_pathway_panels=';'.join(pathways),
            annotation_status='candidate_program_support' if candidates else 'functional_state_unresolved',
            interpretation='Exploratory same-data evidence; source cell identities retained'))
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT/'state_annotation_summary.csv', index=False)
    # Description of latent neighborhoods; sample is not automatically an independent patient.
    nn = NearestNeighbors(n_neighbors=16).fit(z).kneighbors(z, return_distance=False)
    nn = np.stack([r[r != i][:15] for i,r in enumerate(nn)])
    lineage = a.obs.lineage.to_numpy(); samples = a.obs.samples.to_numpy()
    diag = []
    for lin in sorted(set(lineage)):
        ix = lineage == lin
        diag.append(dict(lineage=lin, n_cells=int(ix.sum()),
            same_type_neighbor_fraction=float((lineage[nn[ix]] == lin).mean()),
            same_sample_neighbor_fraction=float((samples[nn[ix]] == samples[ix,None]).mean()),
            note='All-type latent neighbors; biological/sample confounding remains possible'))
    pd.DataFrame(diag).to_csv(OUT/'latent_neighborhood_diagnostics.csv', index=False)
    qc_correlations = []
    for lin in sorted(set(lineage)):
        ix = lineage == lin
        for metric in ['matrix_total_counts', 'matrix_detected_genes']:
            for j in range(20):
                rho = spearmanr(z[ix,j], a.obs.loc[ix,metric]).statistic
                qc_correlations.append(dict(lineage=lin, metric=metric, latent_dimension=j+1,
                    spearman_rho=float(rho) if np.isfinite(rho) else None))
    pd.DataFrame(qc_correlations).to_csv(OUT/'within_type_latent_QC_correlations.csv', index=False)
    progress('plotting_and_saving')
    codes = {s:f'S{i+1:02}' for i,s in enumerate(sorted(a.obs.within_state.unique()))}
    a.obs['state_plot_code'] = a.obs.within_state.map(codes).astype('category')
    save('state_plot_codes.json', codes)
    fig, axes = plt.subplots(1,3,figsize=(21,6))
    for ax,col,title in zip(axes,['lineage','global_leiden_r05','state_plot_code'],
        ['Original cell types', 'Global Leiden clusters (r=0.5)', 'Within-type candidate clusters']):
        sc.pl.umap(a,color=col,ax=ax,show=False,frameon=False,legend_fontsize=6,title=title)
    fig.tight_layout();fig.savefig(OUT/'fig/latent_celltypes_and_clusters.png',dpi=160,bbox_inches='tight');plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(19,5))
    for ax,col,title in zip(axes,['samples','matrix_detected_genes','source_identity_review_flag'],
        ['Source samples', 'Detected genes in released counts', 'Previously flagged identity review']):
        sc.pl.umap(a,color=col,ax=ax,show=False,frameon=False,legend_fontsize=5,title=title)
    fig.tight_layout();fig.savefig(OUT/'fig/latent_samples_and_QC.png',dpi=160,bbox_inches='tight');plt.close(fig)
    score_cols = [p['id'] for p in panels] + [p for p in panel_genes if p.startswith('heldout_')]
    means = a.obs.groupby('within_state',observed=True)[score_cols].mean()
    means.to_csv(OUT/'cluster_mean_panel_scores.csv')
    standardized = (means-means.mean())/means.std().replace(0,1)
    fig,ax=plt.subplots(figsize=(13,max(6,len(means)*.19)))
    im=ax.imshow(standardized,aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
    ax.set_yticks(range(len(means)),[codes[str(x)]+' '+str(x) for x in means.index],fontsize=5)
    ax.set_xticks(range(len(score_cols)),score_cols,rotation=90,fontsize=6)
    ax.set_title('Panel scores by within-type cluster (column z-score; descriptive)')
    fig.colorbar(im,ax=ax,shrink=.5);fig.tight_layout()
    fig.savefig(OUT/'fig/state_marker_pathway_scores.png',dpi=160,bbox_inches='tight');plt.close(fig)
    a.obs.to_csv(OUT/'cell_state_labels_and_scores.csv')
    # No expression/map2bulk duplication in this derived artifact. Source expression remains immutable.
    from anndata import AnnData
    derived = AnnData(X=sparse.csr_matrix((a.n_obs,0)), obs=a.obs.copy())
    for key in ['X_scsurv','X_umap']:
        derived.obsm[key] = a.obsm[key].copy()
    derived.uns['annotation_expression_source'] = str(ANNOTATION.relative_to(ROOT))
    derived.uns['limitations'] = 'MT unavailable; post-clustering exploratory evidence; no causal or independent validation'
    derived.write_h5ad(OUT/'cell_states_and_latent.h5ad',compression='gzip')
    unchanged = {name:sha(ROOT/name)==value for name,value in hashes.items()}
    checks = dict(all_cells_retained=a.n_obs==7186 and a.obs_names.is_unique,
        original_lineage_labels_preserved=bool((a.obs['cell.types'].astype(str).replace('?', 'Undefined')==a.obs.lineage).all()),
        original_review_cells_retained=int(a.obs.source_identity_review_flag.sum())==59,
        each_cell_has_one_cluster=bool(a.obs.within_state.notna().all() and a.obs.within_state.str.len().gt(0).all()),
        cell_count_sum_matches=sum(m['n_cells'] for m in metadata)==7186,
        latent_is_finite=bool(np.isfinite(z).all()),
        mitochondrial_percent_stays_missing=bool(a.obs.pct_counts_mt.isna().all()),
        source_files_unchanged=all(unchanged.values()))
    assert all(checks.values()), checks
    save('verification_results.json',dict(checks=checks,source_unchanged=unchanged,
        all_consistency_checks_passed=True, mitochondrial_qc_passed=False,
        deconvolution_composition_validated=False, scientific_hypotheses_confirmed=False))
    result = dict(cells=a.n_obs, expression_genes=a.n_vars, latent_dimensions=20,
        global_clusters=int(a.obs.global_leiden_r05.nunique()), within_type_clusters=len(metadata),
        within_type_leiden_clusters=sum(m['lineage']!='Undefined' for m in metadata),
        unresolved_original_identity_groups=sum(m['lineage']=='Undefined' for m in metadata),
        supported_candidate_clusters=int(summary.supported_candidate_programs.str.len().gt(0).sum()),
        supported_program_pairs=sum(r['passes_exploratory_review'] and not r['program'].startswith('heldout_') for r in rows),
        supported_pathway_pairs=sum(r['passes_exploratory_review'] and r['program'].startswith('heldout_') for r in rows),
        identity_review_clusters=sum(m['identity_review_flag'] for m in metadata),
        by_lineage=summary.groupby('lineage',observed=True).agg(cells=('n_cells','sum'),clusters=('state_id','size'),
            candidate_clusters=('supported_candidate_programs',lambda s:int(s.str.len().gt(0).sum()))).reset_index().to_dict(orient='records'))
    save('annotation_results.json',result)
    progress('complete',**result)


if __name__ == '__main__':
    main()
