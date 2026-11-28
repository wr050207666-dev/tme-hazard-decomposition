"""Audit the frozen historical cohort and fill DOCX pathway coverage gaps."""
import hashlib
import json
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "2"

import review_cell_states as review
import numpy as np
import pandas as pd
import scanpy as sc
from lifelines.statistics import multivariate_logrank_test
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from evaluate_research_baseline import save_json

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "outputs/exploratory_old_423_20261118"
ANNOTATION = OLD / "cell_state_annotation"
OUT = OLD / "document_validation_reaudit_20261119"
BASE = ROOT / "outputs/data_preparation_paper_20261115"
RUN = ROOT / "outputs/scsurv_paper_reproduction_20261115_100runs/seed_000/attempt_01"
REACTOME = ROOT / "data/research_sources/reactome_2022_complete.gmt.part"
VASCULATURE = OLD / "vascular_development_msigdb_source.gmt"
SOURCE_PAGE = "https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/GOBP_VASCULATURE_DEVELOPMENT.html"
SOURCES = {
    "heldout_collagen_formation": "R-HSA-1474290",
    "heldout_DNA_replication": "R-HSA-69306",
    "heldout_VEGF": "R-HSA-194138",
    "heldout_PD1_signaling": "R-HSA-389948",
    "heldout_IL10_signaling": "R-HSA-6783783",
}
ADDITIONAL_BY_LINEAGE = {
    "CAF": ["heldout_collagen_formation"],
    "Mal": ["heldout_DNA_replication"],
    "Endo.": ["heldout_VEGF", "heldout_vasculature_development"],
    "Macrophage": ["heldout_IL10_signaling"],
    "T.CD8": ["heldout_PD1_signaling"],
    "T.CD4": ["heldout_PD1_signaling"],
    "T.cell": ["heldout_PD1_signaling"],
}
SPLITS = ("train", "validation", "test")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def panels():
    markers = {row["id"]: row["genes"] for row in read(ROOT / "data/marker_sets_v1.json")["sets"]}
    exclusion = set().union(*map(set, markers.values()))
    reference = review.read_gmt(REACTOME)
    combined = read(ANNOTATION / "heldout_pathway_panels.json")["panels"]
    extra_sources = {}
    for key, accession in SOURCES.items():
        name, genes = next((name, genes) for name, genes in reference.items() if name.endswith(accession))
        combined[key] = sorted(set(genes) - exclusion)
        extra_sources[key] = {"name": name, "source": "https://reactome.org/content/detail/" + accession}
    genes = review.read_gmt(VASCULATURE)["GOBP_VASCULATURE_DEVELOPMENT"]
    combined["heldout_vasculature_development"] = sorted(set(genes) - exclusion)
    extra_sources["heldout_vasculature_development"] = {"name": "GO:0001944 vasculature development", "source": SOURCE_PAGE}
    return markers, combined, extra_sources


def score(adata, gene_sets):
    counts = {}
    for key, genes in gene_sets.items():
        available = [g for g in genes if g in adata.var_names]
        assert len(available) >= 2, (key, available)
        sc.tl.score_genes(adata, available, score_name=key, random_state=42, ctrl_size=50, use_raw=False)
        assert np.isfinite(adata.obs[key]).all(), key
        counts[key] = len(available)
    return counts


def audit_cell_pathways(markers, gene_sets):
    labels = sc.read_h5ad(ANNOTATION / "cell_states_and_latent.h5ad")
    a = sc.read_h5ad(ROOT / labels.uns["annotation_expression_source"])
    assert a.obs_names.equals(labels.obs_names) and a.n_obs == 7186
    for col in [*markers, "lineage", "within_state"]:
        a.obs[col] = labels.obs[col].loc[a.obs_names]
    assert a.obs["within_state"].nunique() == 63
    coverage = score(a, gene_sets)
    program_map = {lineage: programs + ADDITIONAL_BY_LINEAGE.get(lineage, [])
                   for lineage, programs in review.PROGRAMS.items()}
    results = review.evidence(
        a, "within_state", {**markers, **gene_sets}, read(ANNOTATION / "state_metadata.json"),
        read(ANNOTATION / "frozen_review_protocol.json"), program_map=program_map,
    )
    before = {(r["state_id"], r["program"]): r for r in read(ANNOTATION / "sample_paired_state_program_evidence.json")}
    for row in results:
        key = (row["state_id"], row["program"])
        if key in before:
            previous = before[key]
            assert row["n_pairs"] == previous["n_pairs"]
            assert row["p"] == previous["p"], key
    save_json(OUT / "cell_state_pathway_evidence.json", results)
    rows = []
    for pathway in gene_sets:
        chosen = [r for r in results if r["program"] == pathway]
        rows.append({
            "pathway": pathway,
            "lineages": ", ".join(sorted({r["lineage"] for r in chosen})),
            "genes_in_matrix": coverage[pathway],
            "candidate_groups": len(chosen),
            "testable_groups_min_paired_samples": sum(r["p"] is not None for r in chosen),
            "groups_passing_all_criteria": sum(r["passes_exploratory_review"] for r in chosen),
        })
    pd.DataFrame(rows).to_csv(OUT / "cell_state_pathway_coverage.csv", index=False, encoding="utf-8-sig")
    return rows


def audit_subtype(folder, archived):
    predictions = pd.read_json(folder / "patient_predictions.json", orient="table")
    assert predictions.index.equals(archived.index)
    for field in ("split", "event", "survival_times"):
        np.testing.assert_array_equal(predictions[field], archived[field])
    train = archived.split.eq("train").to_numpy()
    with np.load(folder / "patient_risk_profiles.npz", allow_pickle=False) as saved:
        assert saved["patient_ids"].tolist() == archived.index.tolist()
        h = saved["contribution"]
    h = h[:, h[train].std(axis=0) > 1e-10]
    design = StandardScaler().fit(h[train]).transform(h)
    models = {k: KMeans(n_clusters=k, random_state=42, n_init=30).fit(design[train]) for k in range(2, 6)}
    k = max(models, key=lambda n: silhouette_score(design[train], models[n].labels_))
    labels = np.array([f"S{i + 1}" for i in models[k].predict(design)])
    assert np.array_equal(labels, predictions.document_subtype)
    test = archived.split.eq("test").to_numpy()
    p = float(multivariate_logrank_test(archived.survival_times[test], labels[test], archived.event[test]).p_value)
    stored = read(folder / "patient_subtype_summary.json")
    assert k == stored["k"] and np.isclose(p, stored["test"]["logrank_p"], rtol=0, atol=1e-13)
    return labels, {"k": k, "test_group_sizes": pd.Series(labels[test]).value_counts().to_dict(), "test_logrank_p": p}


def bulk_pathway_check(markers, gene_sets):
    a = sc.read_h5ad(BASE / "bulk_annotation.h5ad")
    archival = pd.read_csv(RUN / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    assert archival.index.equals(a.obs_names) and len(archival) == 423
    exact_ids = read(RUN / "patient_split.json")["sample_ids"]
    for name in SPLITS:
        assert set(exact_ids[name]) == set(archival.index[archival.split.eq(name)])
    all_panels = {**gene_sets, "T_checkpoint_dysfunction_markers": markers["T_dysfunction_candidate"]}
    coverage = score(a, all_panels)
    rows, checks = [], {}
    for name, folder in [("scsurv_cell_sum", OLD), ("fixed_state_coefficients", OLD / "fixed_beta_document_check")]:
        labels, checks[name] = audit_subtype(folder, archival)
        for group in SPLITS:
            mask = archival.split.eq(group).to_numpy()
            groups = np.unique(labels[mask])
            results = []
            for program in all_panels:
                values = {label: a.obs.loc[mask & (labels == label), program].to_numpy() for label in groups}
                p = None if len(groups) < 2 or min(map(len, values.values())) < 2 else float(kruskal(*values.values()).pvalue)
                results.append({"model": name, "patient_split": group, "program": program,
                                "group_sizes": {k: len(v) for k, v in values.items()},
                                "score_means": {k: float(v.mean()) for k, v in values.items()}, "p": p, "q_BH": None})
            valid = [row for row in results if row["p"] is not None]
            for row, q in zip(valid, multipletests([r["p"] for r in valid], method="fdr_bh")[1]):
                row["q_BH"] = float(q)
            rows.extend(results)
    save_json(OUT / "patient_subtype_pathway_results.json", rows)
    return coverage, checks, rows


def main():
    OUT.mkdir(exist_ok=True)
    markers, pathways, added = panels()
    save_json(OUT / "pathway_sources.json", {
        "newly_scored_pathways": added, "gene_sets_after_annotation_gene_exclusion": pathways,
        "reactome_sha256": digest(REACTOME), "vasculature_GMT_sha256": digest(VASCULATURE),
        "marker_set_scope": "The original T checkpoint/dysfunction marker set is also scored in bulk and retained as marker-based evidence.",
        "method": "Reuse frozen cell-state labels and patient subtypes for all validation. Cells use existing source-sample paired testing; patients use per-split omnibus rank tests.",
    })
    cell = audit_cell_pathways(markers, pathways)
    bulk, subtypes, results = bulk_pathway_check(markers, pathways)
    summary = {
        "cell_pathway_coverage": cell, "bulk_gene_counts": bulk, "subtype_recomputation": subtypes,
        "test_pathways_passing_BH": {
            model: [r["program"] for r in results if r["model"] == model and r["patient_split"] == "test"
                    and r["q_BH"] is not None and r["q_BH"] < 0.05] for model in subtypes
        },
        "old_control_verification": read(OLD / "validation_recheck_20261118.json")["recomputed_validation_artifacts_match"],
        "completed_scope": "The old 423-patient program audit and supplemental DOCX pathway comparisons. Historical cohorts and output labels remain exploratory.",
    }
    save_json(OUT / "audit_summary.json", summary)
    print(OUT / "audit_summary.json", flush=True)


if __name__ == "__main__":
    main()
