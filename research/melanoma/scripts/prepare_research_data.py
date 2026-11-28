"""Prepare independently versioned annotation data and clinical covariates.

Never overwrites historical scSurv inputs/results. X in annotation output is
log1p library-normalized expression; layers['counts'] preserves original counts.
"""
from pathlib import Path
import json
import hashlib
import urllib.request
import urllib.parse
import subprocess
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from scipy import sparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/research_v1"
SOURCE = ROOT / "data/research_sources"


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fetch(url, path):
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        # Use Windows curl's system certificate store; local Python CA env may be stale.
        subprocess.run([r"C:\Windows\System32\curl.exe", "-4", "-L", "--fail", "--silent", "--show-error",
                        "--max-time", "60", url, "-o", str(tmp)], check=True)
        tmp.replace(path)
    return path.read_bytes()


def clinical():
    query = {"filters": json.dumps({"op":"=","content":{"field":"project.project_id","value":"TCGA-SKCM"}}),
             "fields": ",".join(["submitter_id", "demographic.sex_at_birth", "demographic.sex", "demographic.gender",
                 "demographic.age_at_index", "demographic.vital_status", "demographic.days_to_death",
                 "diagnoses.ajcc_pathologic_stage", "diagnoses.ajcc_clinical_stage", "diagnoses.tumor_stage",
                 "diagnoses.days_to_death", "diagnoses.days_to_last_follow_up", "follow_ups.days_to_follow_up"]), "size":2000}
    url = "https://api.gdc.cancer.gov/cases?" + urllib.parse.urlencode(query)
    source_path = SOURCE / "gdc_cases_covariates.json"
    fetched = True
    try:
        payload = json.loads(fetch(url, source_path))
        cases = payload["data"]["hits"]
        if len(cases) != payload["data"]["pagination"]["total"]:
            raise ValueError("Incomplete clinical response")
    except Exception as exc:
        print("Clinical network source unavailable:", str(exc), flush=True)
        cases = json.loads((ROOT / "data/TCGA-SKCM/clinical_cases.json").read_text(encoding="utf-8"))
        fetched = False
    lookup = {c["submitter_id"]: c for c in cases}
    bulk = sc.read_h5ad(ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad")
    records = []
    for sample, row in bulk.obs.iterrows():
        c = lookup.get(row["case_id"], {})
        d = c.get("demographic") or {}
        ds = c.get("diagnoses") or []
        age = d.get("age_at_index")
        sex = next((d.get(k) for k in ["sex_at_birth", "sex", "gender"] if d.get(k)), None)
        stages = sorted({str(x.get(k)) for x in ds for k in ["ajcc_pathologic_stage", "ajcc_clinical_stage", "tumor_stage"]
                         if x.get(k) and str(x.get(k)).lower() not in ["not reported", "not available", "unknown", "stage x"]})
        # Preserve contradictions; do not guess among multiple stages.
        stage_groups = set()
        for s in stages:
            s = s.upper().replace("STAGE", "").strip()
            for roman in ["IV", "III", "II", "I", "0"]:
                if s.startswith(roman):
                    stage_groups.add(roman)
                    break
        stage = next(iter(stage_groups)) if len(stage_groups) == 1 else None
        death = [x for x in [d.get("days_to_death")] + [z.get("days_to_death") for z in ds] if isinstance(x, (int, float)) and x > 0]
        followup = [x for x in [d.get("days_to_last_follow_up")] + [z.get("days_to_last_follow_up") for z in ds]
                    + [z.get("days_to_follow_up") for z in c.get("follow_ups", [])] if isinstance(x, (int, float)) and x > 0]
        records.append({"sample_id":str(sample), "case_id":str(row["case_id"]),
            "time_days":float(row["survival_times"]), "event":int(row["vital_status"] == "Dead"),
            "sample_type":str(row["sample_type_code"]), "age_years":float(age) if age is not None else None,
            "sex_source":str(sex) if sex else None, "stage_group":stage, "stage_source_values":stages,
            "stage_conflict":len(stage_groups)>1, "current_vital_status":d.get("vital_status"),
            "death_source_values":sorted(set(death)), "max_followup_source_days":max(followup) if followup else None,
            "endpoint_policy":"Historical outcome frozen; current fields for source audit/covariates only"})
    save_json(OUT / "clinical_covariates.json", records)
    # Save a normalized copy for descriptive bulk pathway scoring, not model fitting.
    bulk.uns.pop("log1p", None)  # Historical preprocess restored count X but retained this metadata.
    sc.pp.normalize_total(bulk, target_sum=10000)
    sc.pp.log1p(bulk)
    bulk.uns["purpose"] = "Descriptive annotation/scoring only; not count-model training"
    bulk.write_h5ad(OUT / "bulk_log1p_modelgenes.h5ad", compression="gzip")
    return {"source_url":url, "current_source_downloaded":fetched, "n_cases_source":len(cases),
        "patients":len(records), "age_available":sum(x["age_years"] is not None for x in records),
        "sex_available":sum(x["sex_source"] is not None for x in records),
        "stage_available":sum(x["stage_group"] is not None for x in records),
        "stage_conflicts":sum(x["stage_conflict"] for x in records)}


def annotation():
    target = OUT / "single_cell_annotation.h5ad"
    if target.exists():
        print("Reusing separately prepared annotation matrix", flush=True)
        return json.loads((OUT / "annotation_manifest.json").read_text(encoding="utf-8"))
    anno = pd.read_csv(ROOT / "data/GSE115978/GSE115978_cell.annotations.csv.gz", index_col=0)
    chunks, genes, columns = [], [], None
    print("Loading full-gene raw matrix in sparse chunks", flush=True)
    for chunk in pd.read_csv(ROOT / "data/GSE115978/GSE115978_counts.csv.gz", index_col=0, chunksize=256):
        if columns is None:
            columns = chunk.columns
        chunks.append(sparse.csr_matrix(chunk.to_numpy(dtype=np.float32)))
        genes.extend(chunk.index.astype(str))
    x = sparse.vstack(chunks, format="csr").T.tocsr()
    del chunks
    if not np.isfinite(x.data).all() or (x.data < 0).any() or not np.equal(x.data, np.floor(x.data)).all():
        raise ValueError("Invalid counts")
    a = AnnData(x, obs=anno.reindex(columns).copy(), var=pd.DataFrame(index=genes))
    a.obs["total_counts"] = np.asarray(x.sum(axis=1)).ravel()
    a.obs["n_genes_by_counts"] = np.asarray((x > 0).sum(axis=1)).ravel()
    # Only unambiguously unusable cells are excluded here. Other outliers flagged for review.
    keep = (a.obs["total_counts"] > 0) & (a.obs["n_genes_by_counts"] >= 200)
    n_before = a.n_obs
    a = a[keep].copy()
    a.obs["qc_policy"] = "positive_library_and_at_least_200_genes; other QC pending review"
    a.obs["mt_qc_available"] = False
    sample_medians = a.obs.groupby("samples", observed=True)["n_genes_by_counts"].transform("median")
    a.obs["genes_relative_to_sample_median"] = a.obs["n_genes_by_counts"] / sample_medians
    # MAD flag only, on log10 metrics within sample; never an automatic doublet call.
    for key in ["total_counts", "n_genes_by_counts"]:
        lv = np.log10(a.obs[key])
        med = lv.groupby(a.obs["samples"], observed=True).transform("median")
        dev = (lv - med).abs()
        mad = dev.groupby(a.obs["samples"], observed=True).transform("median")
        a.obs[key + "_5mad_flag"] = dev > 5 * mad.clip(lower=1e-6)
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=10000)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=5000, batch_key="samples", flavor="seurat")
    model = sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad", backed="r")
    if not a.obs_names.equals(model.obs_names):
        raise ValueError("Cell set/order changed: need explicit weight remapping and model version")
    a.obsm["X_scsurv"] = np.asarray(model.obsm["zl"])
    a.obs["raw_beta_z"] = model.obs["raw_beta_z"].to_numpy()
    a.uns["expression_purpose"] = "Full-gene log1p annotation; not scSurv training X"
    a.uns["hvg_purpose"] = "Independent batch-aware sensitivity selection; historical model genes unchanged"
    a.write_h5ad(target, compression="gzip")
    model.file.close()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    order = a.obs.groupby("samples", observed=True)["n_genes_by_counts"].median().sort_values().index
    axes[0].boxplot([a.obs.loc[a.obs.samples == s, "n_genes_by_counts"] for s in order], showfliers=False)
    axes[0].set_xticks(range(1,len(order)+1), order, rotation=90, fontsize=7)
    axes[0].set_ylabel("Detected genes per cell")
    axes[0].set_title("QC by reference sample")
    axes[1].scatter(a.obs.total_counts, a.obs.n_genes_by_counts, s=3, alpha=.3)
    axes[1].set_xscale("log"); axes[1].set_xlabel("Total counts (log scale)"); axes[1].set_ylabel("Detected genes")
    a.obs["cell.types"].value_counts().sort_values().plot.barh(ax=axes[2], color="#4c78a8")
    axes[2].set_title("Original cell-type labels")
    fig.tight_layout(); fig.savefig(OUT / "fig/01_data_qc.png", dpi=150); plt.close(fig)
    manifest = {"n_cells_before":n_before, "n_cells_after":a.n_obs, "n_genes":a.n_vars,
        "annotation_hvg_count":int(a.var.highly_variable.sum()),
        "historical_model_gene_overlap_with_batch_hvg":len(set(a.var_names[a.var.highly_variable]) & set(model.var_names)),
        "mt_qc":"unavailable_no_MT_prefix", "counts_preserved":True,
        "sample_MAD_flags_only":{k:int(a.obs[k].sum()) for k in a.obs if k.endswith("5mad_flag")},
        "doublet_detection":"Not performed; high count flags do not establish doublets"}
    save_json(OUT / "annotation_manifest.json", manifest)
    return manifest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig").mkdir(exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    c = clinical()
    save_json(OUT / "clinical_manifest.json", c)
    print("Clinical:", c, flush=True)
    a = annotation()
    metadata = {"created_utc":datetime.now(timezone.utc).isoformat(), "clinical":c, "annotation":a,
        "source_hashes":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT / "data/marker_sets_v1.json", ROOT / "data/GSE115978/GSE115978_counts.csv.gz"]}}
    save_json(OUT / "preparation_manifest.json", metadata)
    print("Prepared:", a, flush=True)


if __name__ == "__main__":
    main()
