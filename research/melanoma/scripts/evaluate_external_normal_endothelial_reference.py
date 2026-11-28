"""Evaluate tumour endothelial cells against a published normal dermal EC reference.

This is an annotation-only addendum to the project proposal's normal-endothelial
control. It never changes the frozen scSurv input, state partition, risk model,
or patient risk profiles.
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import kruskal


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "external_normal_endothelial_reference_20261121"
SOURCE = ROOT / "data" / "research_sources" / "normal_dermal_endothelial_20261121"
NORMAL_MARKERS = SOURCE / "v11p6461s2.xlsx"
REFERENCE = ROOT / "outputs" / "data_preparation_v2" / "single_cell" / "single_cell_annotation.h5ad"
ASSIGNMENTS = ROOT / "outputs" / "formal_455_document_validation_20261120" / "cell_state_assignments.csv"

NORMAL_BLOOD_VASCULAR_CLUSTERS = ("A", "C1", "C2", "P", "V")
MIN_LOG_FOLD_CHANGE = 0.5
MIN_DETECTION_FRACTION = 0.4
MAX_MARKERS_PER_PANEL = 30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dense_vector(matrix) -> np.ndarray:
    return matrix.toarray().ravel() if sparse.issparse(matrix) else np.asarray(matrix).ravel()


def reference_panels() -> tuple[dict[str, list[str]], pd.DataFrame]:
    marker_rows: list[pd.DataFrame] = []
    panels: dict[str, list[str]] = {}
    for cluster in NORMAL_BLOOD_VASCULAR_CLUSTERS:
        frame = pd.read_excel(NORMAL_MARKERS, sheet_name=f"cluster {cluster}")
        frame = frame.loc[
            (frame["avg_logFC"] >= MIN_LOG_FOLD_CHANGE)
            & (frame["pct.1"] >= MIN_DETECTION_FRACTION)
            & (frame["p_val_adj"] <= 0.05)
        ].copy()
        frame = frame.sort_values(["avg_logFC", "pct.1"], ascending=False).head(MAX_MARKERS_PER_PANEL)
        frame["normal_reference_cluster"] = cluster
        marker_rows.append(frame)
        panels[cluster] = frame["gene"].astype(str).tolist()
    return panels, pd.concat(marker_rows, ignore_index=True)


def score_panel(adata, genes: list[str]) -> np.ndarray:
    positions = [adata.var_names.get_loc(gene) for gene in genes if gene in adata.var_names]
    if not positions:
        return np.full(adata.n_obs, np.nan)
    values = adata.X[:, positions]
    return dense_vector(values.mean(axis=1))


def sample_pair_count(endothelial: pd.DataFrame) -> int:
    per_cluster_sample = endothelial.groupby(["within_state", "samples"], observed=False).size().unstack(fill_value=0)
    return int(sum((per_cluster_sample.loc[cluster] > 0).sum() >= 4 for cluster in per_cluster_sample.index))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panels, marker_table = reference_panels()
    adata = sc.read_h5ad(REFERENCE)
    assignments = pd.read_csv(ASSIGNMENTS, index_col="cell_id")
    assert adata.obs_names.equals(assignments.index)
    assert set(NORMAL_BLOOD_VASCULAR_CLUSTERS) == set(panels)

    all_normal_markers = sorted({gene for genes in panels.values() for gene in genes})
    available_by_panel = {name: [gene for gene in genes if gene in adata.var_names] for name, genes in panels.items()}
    missing_by_panel = {name: [gene for gene in genes if gene not in adata.var_names] for name, genes in panels.items()}
    marker_table["present_in_GSE115978"] = marker_table["gene"].isin(adata.var_names)
    marker_table.to_csv(OUT / "normal_dermal_EC_marker_panels.csv", index=False, encoding="utf-8-sig")

    endothelial_mask = assignments["lineage"].eq("Endo.").to_numpy()
    endothelial = adata[endothelial_mask].copy()
    annotation_columns = ["lineage", "within_state", "state_r06"]
    endothelial.obs = endothelial.obs.join(assignments.loc[endothelial.obs_names, annotation_columns])
    assert endothelial.n_obs == 104

    for name, genes in available_by_panel.items():
        endothelial.obs[f"normal_dermal_{name}_score"] = score_panel(endothelial, genes)
    endothelial.obs["normal_dermal_blood_EC_score"] = score_panel(endothelial, [
        gene for gene in all_normal_markers if gene in endothelial.var_names
    ])

    score_columns = ["normal_dermal_blood_EC_score"] + [f"normal_dermal_{name}_score" for name in NORMAL_BLOOD_VASCULAR_CLUSTERS]
    rows = endothelial.obs[["samples", "within_state", "state_r06", *score_columns]].copy()
    rows.index.name = "cell_id"
    rows.reset_index().to_csv(OUT / "tumour_endothelial_normal_reference_scores.csv", index=False, encoding="utf-8-sig")

    cluster_summary = rows.groupby("within_state").agg(
        cells=("samples", "size"),
        source_samples=("samples", "nunique"),
        score_median=("normal_dermal_blood_EC_score", "median"),
        score_mean=("normal_dermal_blood_EC_score", "mean"),
    )
    for column in score_columns[1:]:
        cluster_summary[f"{column}_median"] = rows.groupby("within_state")[column].median()
    cluster_summary = cluster_summary.sort_values("score_median", ascending=False)
    cluster_summary.to_csv(OUT / "tumour_endothelial_cluster_normal_reference_summary.csv", encoding="utf-8-sig")

    groups = [frame["normal_dermal_blood_EC_score"].to_numpy() for _, frame in rows.groupby("within_state")]
    statistic, p_value = kruskal(*groups) if len(groups) >= 2 else (np.nan, np.nan)
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    order = cluster_summary.index.tolist()
    values = [rows.loc[rows.within_state.eq(cluster), "normal_dermal_blood_EC_score"].to_numpy() for cluster in order]
    axis.boxplot(values, tick_labels=order, showfliers=False)
    for index, value in enumerate(values, 1):
        axis.scatter(np.repeat(index, len(value)), value, s=15, alpha=0.55, color="#477da8")
    axis.set(title="Tumour endothelial cells: external normal dermal EC reference", ylabel="Mean log-normalized reference-marker expression", xlabel="Tumour endothelial cluster")
    axis.tick_params(axis="x", rotation=25)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(OUT / "tumour_endothelial_normal_reference_scores.png", dpi=180)
    plt.close(figure)

    summary = {
        "date_Asia_Shanghai": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "scope": "External normal-dermal endothelial reference for annotation only. Existing scSurv models, risk aggregation and patient subtypes are unchanged.",
        "external_source": {
            "study": "Li et al., Single-cell transcriptome profiling reveals vascular endothelial cell heterogeneity in human skin, Theranostics 2021, DOI 10.7150/thno.54917",
            "accession": "PRJCA002692 / CRA002699",
            "source_files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(SOURCE.glob("*.xlsx"))},
            "reference_table_used": "v11p6461s2.xlsx",
            "reference_clusters": list(NORMAL_BLOOD_VASCULAR_CLUSTERS),
            "excluded_reference_clusters": ["L1", "L2"],
            "reason_for_exclusion": "L1 and L2 are lymphatic endothelial clusters in the source study; the project request concerns normal endothelial control for tumour vascular endothelial cells.",
        },
        "panel_rule_fixed_before_tumour_scoring": {
            "adjusted_p_at_most": 0.05,
            "avg_logFC_at_least": MIN_LOG_FOLD_CHANGE,
            "detection_fraction_at_least": MIN_DETECTION_FRACTION,
            "maximum_markers_per_reference_cluster": MAX_MARKERS_PER_PANEL,
        },
        "marker_coverage": {
            "unique_external_markers": len(all_normal_markers),
            "present_in_GSE115978_annotation_matrix": int(sum(gene in adata.var_names for gene in all_normal_markers)),
            "present_by_reference_cluster": {name: len(genes) for name, genes in available_by_panel.items()},
            "missing_by_reference_cluster": missing_by_panel,
        },
        "tumour_endothelial_cells": int(endothelial.n_obs),
        "tumour_endothelial_source_samples": int(rows["samples"].nunique()),
        "tumour_endothelial_r06_clusters": int(rows["within_state"].nunique()),
        "cluster_summary": cluster_summary.reset_index().to_dict(orient="records"),
        "cell_level_cluster_comparison": {"test": "Kruskal-Wallis across cells", "statistic": float(statistic), "p_value": float(p_value)},
        "sample_support": {
            "r06_clusters_with_at_least_four_source_samples": sample_pair_count(rows),
            "interpretation": "Cell-level scores are descriptive because the 104 tumour endothelial cells are sparse across source samples.",
        },
        "conclusion": "The normal reference is a measured external comparison. It does not license re-labelling any tumour-derived endothelial cell as normal tissue. It is reported as a normal-dermal EC similarity score and does not alter the risk model.",
    }
    (OUT / "external_normal_endothelial_reference_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
