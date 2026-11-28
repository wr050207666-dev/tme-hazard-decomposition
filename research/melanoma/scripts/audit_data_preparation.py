"""Read-only input audit. Writes teaching/audit outputs, never filters or trains.

Run from any directory with the same Python environment used for scSurv:
    python scripts/audit_data_preparation.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "data_preparation_audit"


def quantiles(x):
    return {str(q): float(np.quantile(x, q)) for q in [0, .01, .05, .25, .5, .75, .95, .99, 1]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    anno = pd.read_csv(ROOT / "data/GSE115978/GSE115978_cell.annotations.csv.gz", index_col=0)
    panels = json.loads((ROOT / "data/marker_sets_v1.json").read_text(encoding="utf-8"))
    print("Reading full-gene count matrix in chunks for QC", flush=True)
    totals = detected = mito = None
    genes = []
    gene_detection = {}
    columns = None
    finite = nonnegative = integer = True
    for chunk in pd.read_csv(ROOT / "data/GSE115978/GSE115978_counts.csv.gz", index_col=0, chunksize=256):
        if columns is None:
            columns = chunk.columns
            totals = np.zeros(len(columns), dtype=np.float64)
            detected = np.zeros(len(columns), dtype=np.int64)
            mito = np.zeros(len(columns), dtype=np.float64)
        x = chunk.to_numpy(dtype=np.float64)
        genes.extend(chunk.index.astype(str))
        finite &= bool(np.isfinite(x).all())
        nonnegative &= bool((x >= 0).all())
        integer &= bool((x == np.floor(x)).all())
        totals += x.sum(axis=0)
        detected += (x > 0).sum(axis=0)
        mt = chunk.index.astype(str).str.upper().str.startswith("MT-")
        mito += x[mt].sum(axis=0)
        gene_detection.update(zip(chunk.index.astype(str), (x > 0).sum(axis=1).astype(int).tolist()))
    n_mt = sum(g.upper().startswith("MT-") for g in genes)
    # Absence of mitochondrial features is missing information, not 0% mitochondria.
    pct_mt = np.divide(mito * 100, totals, out=np.full_like(mito, np.nan), where=totals > 0) if n_mt else np.full_like(mito, np.nan)
    qc = anno.reindex(columns).copy()
    qc["total_counts_fullgenes"] = totals
    qc["n_genes_by_counts_fullgenes"] = detected
    qc["pct_counts_mt_fullgenes"] = pct_mt
    # Screening flags, not accepted exclusion criteria for SMART-seq2 data.
    qc["screen_lt_200_genes"] = detected < 200
    qc["screen_mt_gt_20pct"] = pd.array([bool(x > 20) if np.isfinite(x) else None for x in pct_mt], dtype="boolean")
    qc.to_json(OUT / "single_cell_qc.json", orient="table", force_ascii=False, indent=2)
    prepared = sc.read_h5ad(ROOT / "outputs/SKCM/GSE115978_prepared.h5ad", backed="r")
    bulk = sc.read_h5ad(ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad", backed="r")
    full_set, model_set = set(genes), set(prepared.var_names)
    coverage = []
    for panel in panels["sets"]:
        g = panel["genes"]
        coverage.append({**panel,
            "present_fullgenes": [x for x in g if x in full_set],
            "missing_fullgenes": [x for x in g if x not in full_set],
            "present_model5000": [x for x in g if x in model_set],
            "missing_model5000": [x for x in g if x not in model_set],
            "n_cells_detected_fullgenes": {x: gene_detection.get(x, 0) for x in g}})
    (OUT / "marker_coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8")
    clinical = json.loads((ROOT / "data/TCGA-SKCM/clinical_cases.json").read_text(encoding="utf-8"))
    lookup = {x["submitter_id"]: x for x in clinical}
    records = []
    for sample, row in bulk.obs.iterrows():
        case = lookup.get(str(row["case_id"]), {})
        demo = case.get("demographic") or {}
        diag = case.get("diagnoses") or []
        records.append({"sample_id": sample, **row.to_dict(),
            "gender_source": demo.get("gender"), "age_at_index_source": demo.get("age_at_index"),
            "diagnosis_age_values_days": [d.get("age_at_diagnosis") for d in diag],
            "diagnosis_stage_values": [d.get("tumor_stage") for d in diag],
            "diagnosis_followup_values_days": [d.get("days_to_last_follow_up") for d in diag],
            "followup_values_days": [d.get("days_to_follow_up") for d in case.get("follow_ups", [])]})
    (OUT / "patient_clinical_inventory.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"raw_sc_shape_cells_genes": [len(columns), len(genes)],
        "raw_sc_finite": finite, "raw_sc_nonnegative": nonnegative, "raw_sc_integer": integer,
        "sc_cell_ids_unique": bool(columns.is_unique), "sc_gene_ids_unique": len(genes) == len(full_set),
        "raw_cells_without_annotation": len(columns.difference(anno.index)),
        "annotation_cells_without_counts": len(anno.index.difference(columns)),
        "prepared_sc_shape": list(prepared.shape), "prepared_bulk_shape": list(bulk.shape),
        "model_gene_order_matches": bool(prepared.var_names.equals(bulk.var_names)),
        "prepared_cell_order_matches_raw": bool(prepared.obs_names.equals(columns)),
        "n_samples": int(qc["samples"].nunique()),
        "celltype_counts": qc["cell.types"].value_counts().to_dict(),
        "cohort_counts": qc["Cohort"].value_counts().to_dict(),
        "treatment_counts": qc["treatment.group"].value_counts().to_dict(),
        "total_counts_quantiles": quantiles(totals), "detected_genes_quantiles": quantiles(detected),
        "pct_mt_quantiles": quantiles(pct_mt) if n_mt else None, "mitochondrial_gene_count": n_mt,
        "mt_qc_status": "Computed from MT-prefix features" if n_mt else "Unavailable: no MT-prefix genes in supplied matrix; do not interpret as zero mitochondria",
        "screen_lt200_genes_n": int((detected < 200).sum()), "screen_mt_gt20_n": int((pct_mt > 20).sum()) if n_mt else None,
        "screening_note": "Flags only; no cells removed. Select thresholds after per-sample/platform inspection.",
        "bulk_unique_cases": int(bulk.obs["case_id"].nunique()),
        "bulk_events": bulk.obs["vital_status"].value_counts().to_dict(),
        "bulk_sample_types": bulk.obs["sample_type_code"].value_counts().to_dict(),
        "survival_days_quantiles": quantiles(bulk.obs["survival_times"].to_numpy()),
        "clinical_inventory_note": "Source field lists only; not a validated covariate table or revised survival endpoint."}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Marker 候选面板和本地数据覆盖情况", "", "这是人工整理的初始面板，尚未完成数据内验证；不是原论文完整 signature，也不预设预后方向。", "", "缺失于模型 5000 基因不等于原始数据中不表达。状态注释应优先查看全基因标准化表达；QC 必须在选 HVG 前计算。", "", "| 面板 | 用途 | 原始基因覆盖 | 模型基因覆盖 | 模型中缺失的基因 |", "|---|---|---|---|---|"]
    for p in coverage:
        lines.append(f"| {p['id']} | {p['role']} | {len(p['present_fullgenes'])}/{len(p['genes'])} | {len(p['present_model5000'])}/{len(p['genes'])} | {', '.join(p['missing_model5000']) or '无'} |")
    for p in coverage:
        lines.extend(["", f"## {p['id']}", "", "基因：" + ", ".join(p["genes"]), "", "适用范围：" + p["parent"], "", p["note"], "", "来源背景：" + ", ".join(p["sources"])])
    lines.extend(["", "## 来源索引", ""] + [f"- {k}: {v}" for k, v in panels["sources"].items()])
    (OUT / "marker_panels.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    prepared.file.close()
    bulk.file.close()
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
