"""Marker-guided, versioned re-clustering of the GSE115978 reference.

Original labels and prior analyses are read only. A new lineage label is formed
from a previously documented plasma-like marker review, then Leiden is rerun on
the saved scSurv posterior-mean latent representation. Survival outcomes are not
loaded or used. All output is written to a new dated directory.
"""
from pathlib import Path
import sys
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".analysis_deps"))

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

from review_cell_states import add_identity_scores, state_metadata, evidence, get_json

OUT = ROOT / "outputs/end/GSE115978_marker聚类重跑_20261123_v2"
EXPR = ROOT / "outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad"
LATENT = ROOT / "outputs/formal_455_document_validation_20261120/seed_000_saved_latent.h5ad"
MARKERS = ROOT / "data/marker_sets_v1.json"
CONTEXT = ROOT / "data/marker_context_review_v2.json"
PROTOCOL = ROOT / "data/state_review_protocol_v2.json"
CANDIDATES = ROOT / "outputs/end/GSE115978聚类核对_20261122/Tcell标签冲突_浆细胞样marker逐细胞复核.csv"


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "fig").mkdir()
    protocol = get_json(PROTOCOL)
    panels = get_json(MARKERS)["sets"]
    context = get_json(CONTEXT)
    adata = sc.read_h5ad(EXPR)
    latent = sc.read_h5ad(LATENT, backed="r")
    if not adata.obs_names.equals(latent.obs_names):
        raise ValueError("GSE expression and saved latent cell order/IDs differ")
    adata.obsm["X_scsurv"] = np.asarray(latent.obsm["zl"], dtype=np.float32)
    latent.file.close()
    adata.obs["original_lineage"] = adata.obs["cell.types"].astype(str).replace("?", "Undefined")
    adata.obs["lineage_marker_adjusted"] = adata.obs["original_lineage"].astype(str)

    # Verify the recorded identity candidate rule directly in this expression matrix.
    candidates = pd.read_csv(CANDIDATES, encoding="utf-8-sig")
    if not candidates.cell_id.is_unique or not candidates.cell_id.isin(adata.obs_names).all():
        raise ValueError("Candidate IDs are not unique/aligned to the expression matrix")
    check_genes = ["MZB1", "SDC1", "CD3D", "CD3E", "CD79A", "CD79B", "CD19", "MS4A1", "CD22"]
    available = [g for g in check_genes if g in adata.var_names]
    expr = adata[candidates.cell_id.tolist(), available].X
    expr = expr.toarray() if hasattr(expr, "toarray") else np.asarray(expr)
    expr_df = pd.DataFrame(expr, index=candidates.cell_id, columns=available)
    detected = expr_df.gt(0)
    core = detected.get("MZB1", False) & detected.get("SDC1", False) & ~detected.get("CD3D", False) & ~detected.get("CD3E", False)
    b_markers = [g for g in ["CD79A", "CD79B", "CD19", "MS4A1", "CD22"] if g in detected]
    extra_b_count = detected[b_markers].sum(axis=1) if b_markers else pd.Series(0, index=detected.index)
    strong = core & (extra_b_count >= 2)
    candidate_report = candidates.set_index("cell_id").copy()
    candidate_report["复算_MZB1_SDC1阳性且CD3D_CD3E阴性"] = core
    candidate_report["复算额外B谱系marker阳性数"] = extra_b_count
    candidate_report["本次marker证据层级"] = np.where(
        strong, "浆细胞样候选：核心marker成立，另有至少2个B谱系marker",
        np.where(core, "浆细胞样候选：核心marker成立，额外B谱系marker较少", "保留原T.cell标签：核心marker条件不成立"))
    candidate_report["本次重分组"] = np.where(core, "B.cell_plasma_like_candidate", "保留原T.cell标签")
    # Use the documented context rule without adding a new cutoff for the extra B genes.
    reassign = candidate_report.index[core].astype(str).tolist()
    uncertain = candidate_report.index[core & ~strong].astype(str).tolist()
    adata.obs.loc[reassign, "lineage_marker_adjusted"] = "B.cell"
    candidate_report.to_csv(OUT / "45个T标签候选细胞_marker复算.csv", encoding="utf-8-sig")

    # Marker gene coverage and panel scoring. Scoring is descriptive; state calls below
    # use the project's frozen sample-paired review protocol.
    panel_genes = {p["id"]: [g for g in p["genes"] if g in adata.var_names] for p in panels}
    panel_genes.update({k: [g for g in v["genes"] if g in adata.var_names] for k, v in context["panels"].items()})
    for name, genes in panel_genes.items():
        if len(genes) >= 2:
            sc.tl.score_genes(adata, genes, score_name=name, random_state=42, use_raw=False)
    coverage = []
    for p in panels:
        coverage.append({"panel": p["id"], "n_input_genes": len(p["genes"]), "n_genes_in_expression": len(panel_genes[p["id"]]),
                         "missing_genes": ";".join(sorted(set(p["genes"]) - set(panel_genes[p["id"]])))})
    for key, v in context["panels"].items():
        coverage.append({"panel": key, "n_input_genes": len(v["genes"]), "n_genes_in_expression": len(panel_genes[key]),
                         "missing_genes": ";".join(sorted(set(v["genes"]) - set(panel_genes[key])))})
    pd.DataFrame(coverage).to_csv(OUT / "marker面板覆盖.csv", index=False, encoding="utf-8-sig")

    # Global Leiden run, for an unconstrained check across original lineages.
    sc.pp.neighbors(adata, n_neighbors=20, use_rep="X_scsurv", random_state=42)
    for resolution in (0.3, 0.5, 1.0):
        key = f"global_leiden_{resolution:g}"
        sc.tl.leiden(adata, resolution=resolution, key_added=key, random_state=42,
                     flavor="leidenalg", n_iterations=-1)
    sc.tl.umap(adata, random_state=42)

    # Fine-grained Leiden rerun within adjusted broad groups using the frozen v2 settings.
    for col in ["within_marker_primary", "within_marker_r03", "within_marker_r10", "within_marker_seed43"]:
        adata.obs[col] = "Undefined__unassigned"
    sensitivity, within_markers = [], []
    for lineage in sorted(adata.obs.lineage_marker_adjusted.astype(str).unique()):
        if lineage == "Undefined":
            continue
        mask = adata.obs.lineage_marker_adjusted.astype(str).eq(lineage).to_numpy()
        sub = adata[mask].copy()
        if sub.n_obs < 3:
            adata.obs.loc[mask, "within_marker_primary"] = f"{lineage}__too_small"
            continue
        n_neighbors = min(int(protocol["primary_clustering"]["neighbors"]), sub.n_obs - 1)
        sc.pp.neighbors(sub, n_neighbors=n_neighbors, use_rep="X_scsurv", random_state=42)
        for res, key, seed in [(0.6, "primary", 42), (0.3, "r03", 42), (1.0, "r10", 42), (0.6, "seed43", 43)]:
            sc.tl.leiden(sub, resolution=res, key_added=key, random_state=seed,
                         flavor="leidenalg", n_iterations=-1)
            target = {"primary": "within_marker_primary", "r03": "within_marker_r03",
                      "r10": "within_marker_r10", "seed43": "within_marker_seed43"}[key]
            adata.obs.loc[mask, target] = [f"{lineage}__W{x}" for x in sub.obs[key].astype(str)]
        primary = sub.obs["primary"].astype(str)
        for alt in ["r03", "r10", "seed43"]:
            sensitivity.append({"lineage": lineage, "comparison": alt, "cells": int(sub.n_obs),
                                "primary_clusters": int(primary.nunique()), "comparison_clusters": int(sub.obs[alt].nunique()),
                                "ARI_vs_primary": float(adjusted_rand_score(primary, sub.obs[alt].astype(str)))})
        if primary.nunique() > 1:
            sc.tl.rank_genes_groups(sub, groupby="primary", method="wilcoxon", n_genes=50,
                                    use_raw=False, tie_correct=True)
            deg = sc.get.rank_genes_groups_df(sub, group=None)
            deg.insert(0, "lineage", lineage)
            within_markers.append(deg)
    pd.DataFrame(sensitivity).to_csv(OUT / "within_lineage_resolution_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.concat(within_markers, ignore_index=True).to_csv(OUT / "within_lineage_cluster_top50_markers.csv", index=False, encoding="utf-8-sig")

    # Re-evaluate cluster programs with the existing frozen thresholds and sample-paired evidence.
    adata.obs["lineage"] = adata.obs["lineage_marker_adjusted"].astype(str)
    adata.obs["within_state"] = adata.obs["within_marker_primary"].astype(str)
    anchors = add_identity_scores(adata)
    metadata = state_metadata(adata, "within_state", anchors)
    write_json(OUT / "cluster_metadata.json", metadata)
    program_map = {
        "T.CD4": ["T_dysfunction_candidate", "cytotoxic_program", "T_memory_stemlike_candidate"],
        "T.CD8": ["T_dysfunction_candidate", "cytotoxic_program", "T_memory_stemlike_candidate"],
        "T.cell": ["T_dysfunction_candidate", "cytotoxic_program", "T_memory_stemlike_candidate"],
        "T_B_identity_uncertain": ["T_lineage", "B_lineage", "Plasma_context"],
        "B.cell": ["B_lineage", "Plasma_context"],
        "Macrophage": ["macrophage_SPP1_candidate", "macrophage_C1Q_candidate", "macrophage_M2like_candidate", "macrophage_IFN_candidate"],
        "CAF": ["CAF_activation_candidate", "fibroblast_ECM"],
        "Mal": ["proliferation", "melanoma_melanocytic", "melanoma_AXL_candidate"],
        "Endo.": ["angiogenic_endothelial_candidate"], "NK": ["cytotoxic_program"]}
    state_evidence = evidence(adata, "within_state", panel_genes, metadata, protocol,
                              program_map=program_map, include_pathways=False)
    write_json(OUT / "cluster_marker_sample_paired_evidence.json", state_evidence)
    annotation = []
    by_state = {}
    for row in state_evidence:
        by_state.setdefault(row["state_id"], []).append(row)
    for m in metadata:
        rows = [r for r in by_state.get(m["state_id"], []) if r["passes_exploratory_review"]]
        best = sorted(rows, key=lambda x: (x.get("q_BH") if x.get("q_BH") is not None else 1, -x.get("median_effect_SD", 0)))[0] if rows else None
        annotation.append({"within_state": m["state_id"], "lineage": m["lineage"], "n_cells": m["n_cells"],
                           "n_samples": m["n_samples"], "review_status": "marker_supported_exploratory_candidate" if best else "unresolved",
                           "candidate_program": best["program"] if best else None,
                           "q_BH": best["q_BH"] if best else None,
                           "median_sample_effect_in_lineage_SD": best["median_effect_SD"] if best else None,
                           "positive_sample_fraction": best["positive_sample_fraction"] if best else None,
                           "warning": "same GSE data used for clustering and marker review; candidate label, not external truth"})
    pd.DataFrame(annotation).to_csv(OUT / "cluster_marker_based_names.csv", index=False, encoding="utf-8-sig")

    # Cluster sizes and broad lineage relabeling, old and new shown side by side.
    counts = adata.obs.groupby(["original_lineage", "lineage_marker_adjusted"], observed=True).size().rename("cells").reset_index()
    counts.to_csv(OUT / "original_vs_marker_adjusted_lineage_counts.csv", index=False, encoding="utf-8-sig")
    cluster_counts = adata.obs["within_marker_primary"].value_counts().rename_axis("cluster").reset_index(name="cells")
    cluster_counts.to_csv(OUT / "reclustered_cluster_sizes.csv", index=False, encoding="utf-8-sig")

    # Whole-dataset cluster markers and UMAP visual summary.
    global_markers = []
    if adata.obs["global_leiden_0.5"].nunique() > 1:
        sc.tl.rank_genes_groups(adata, groupby="global_leiden_0.5", method="wilcoxon", n_genes=50,
                                use_raw=False, tie_correct=True)
        global_markers = sc.get.rank_genes_groups_df(adata, group=None)
        global_markers.to_csv(OUT / "global_leiden_top50_markers.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, key, title in zip(axes, ["original_lineage", "global_leiden_0.5", "lineage_marker_adjusted"],
                              ["Original GSE labels", "Fresh global Leiden 0.5", "Marker-adjusted broad labels"]):
        sc.pl.umap(adata, color=key, ax=ax, show=False, frameon=False, legend_fontsize=6,
                   title=title, legend_loc="right margin")
    fig.tight_layout()
    fig.savefig(OUT / "fig/01_global_recluster_and_marker_relabel.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    # Marker-panel mean scores across the rerun within-lineage clusters.
    scores = [x for x in panel_genes if x in adata.obs]
    means = adata.obs.groupby("within_marker_primary", observed=True)[scores].mean()
    z = (means - means.mean(axis=0)) / means.std(axis=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(max(12, len(scores) * .48), max(6, len(means) * .18)))
    im = ax.imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax.set_yticks(range(len(means)), means.index, fontsize=6)
    ax.set_xticks(range(len(scores)), scores, rotation=90, fontsize=7)
    ax.set_title("Marker panel scores by rerun cluster (column z-score)")
    fig.colorbar(im, ax=ax, shrink=.6, label="z score")
    fig.tight_layout()
    fig.savefig(OUT / "fig/02_marker_panel_scores_by_reclustered_state.png", dpi=170)
    plt.close(fig)

    # Save per-cell labels and full reproducible object; original columns are unchanged.
    adata.obs.reset_index(names="cell_id").to_csv(OUT / "per_cell_original_and_reclustered_labels.csv", index=False, encoding="utf-8-sig")
    adata.write_h5ad(OUT / "GSE115978_marker_reclustered.h5ad", compression="gzip")
    hashes = {}
    for f in [EXPR, LATENT, MARKERS, CONTEXT, PROTOCOL, CANDIDATES]:
        hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    report = {
        "dataset": "GSE115978", "cells": int(adata.n_obs), "genes": int(adata.n_vars),
        "latent": "Saved scSurv posterior mean, 20 dimensions; model not retrained",
        "global_leiden": {"neighbors": 20, "resolutions": [0.3, 0.5, 1.0], "seed": 42},
        "within_lineage_leiden": {"neighbors": 15, "primary_resolution": 0.6, "sensitivity_resolutions": [0.3, 1.0], "primary_seed": 42, "seed_sensitivity": 43},
        "candidate_reassignment": {"reviewed": int(len(candidate_report)), "core_MZB1_SDC1_pos_CD3D_E_neg": int(core.sum()),
                                   "moved_to_B_lineage_before_reclustering": int(len(reassign)),
                                   "extra_B_markers_at_least_2_descriptive_support_only": int(strong.sum()),
                                   "core_marker_candidates_with_fewer_extra_B_markers": int(len(uncertain)),
                                   "source_T_label_retained_for_remaining": int(len(candidate_report)-len(reassign))},
        "annotation_thresholds": protocol, "survival_used": False,
        "limitations": ["Same GSE dataset was used for clustering and marker review; no independent ground truth.",
                        "Candidate names indicate expression support only, not experimentally confirmed cell identity.",
                        "Mitochondrial QC remains unavailable and is not marked as passed."],
        "input_sha256": hashes,
        "output_folder": str(OUT)
    }
    write_json(OUT / "run_manifest.json", report)
    (OUT / "README.md").write_text(
        "# GSE115978 marker 核对后重聚类\n\n"
        "本次结果另存，不覆盖旧聚类和旧图。先复算 45 个 T 标签候选细胞的 marker；按项目已有的复核口径，同时检出 MZB1、SDC1 且 CD3D、CD3E 都未检出的 39 个，作为浆细胞样候选，在本版移入 B 细胞大类后重新聚类。额外 B 谱系 marker 记录为支持强弱，不另设通过门槛；另 6 个核心条件不成立的细胞保留 T 标签。\n\n"
        "随后使用保存的 20 维 scSurv latent 重跑整体 Leiden 与各大类内 Leiden，并计算每簇 marker 和跨来源样本的 marker 程序证据。未给 Undefined 细胞强行运行 lineage 内聚类。聚类和核对都使用同一个 GSE 数据，所以这是内部核对，不是独立准确率验证。模型未重训；生存结局未用于聚类或命名。\n\n"
        "主要文件：`per_cell_original_and_reclustered_labels.csv`（每个细胞前后标签）、`cluster_marker_based_names.csv`（新簇候选名）、`cluster_marker_sample_paired_evidence.json`（逐簇证据）、`within_lineage_cluster_top50_markers.csv`、`global_leiden_top50_markers.csv`、`fig/` 两张图、`run_manifest.json`。\n", encoding="utf-8")
    print(json.dumps(report["candidate_reassignment"], ensure_ascii=False, indent=2))
    print("Clusters:", adata.obs["within_marker_primary"].nunique(), "states; global Leiden 0.5:", adata.obs["global_leiden_0.5"].nunique())
    print("Output:", OUT)


if __name__ == "__main__":
    main()
