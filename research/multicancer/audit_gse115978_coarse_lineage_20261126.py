from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data" / "single_cell" / "GSE115978"
SOURCE = ROOT.parent / "scSurv-main" / "outputs" / "formal_455_marker_reclustered_20261123_v5"
OUT = ROOT / "outputs" / "TME_粗分和线粒体复核_20261126"
LABELS = {
    "malignant": "肿瘤细胞",
    "t_cell": "T 细胞",
    "b_cell": "B 细胞",
    "macrophage": "巨噬细胞",
    "fibroblast": "成纤维细胞",
    "endothelial": "血管内皮细胞",
    "nk": "NK 细胞",
    "unassigned": "未归类细胞",
}
LINEAGE = dict(zip(
    ["Mal", "T.CD4", "T.CD8", "T.cell", "B.cell", "Macrophage", "CAF", "Endo.", "NK", "Undefined", "?"],
    ["malignant", "t_cell", "t_cell", "t_cell", "b_cell", "macrophage", "fibroblast", "endothelial", "nk", "unassigned", "unassigned"],
))
MT = {"MT-" + x for x in ("ATP6 ATP8 CO1 CO2 CO3 CYB ND1 ND2 ND3 ND4 ND4L ND5 ND6 RNR1 RNR2 "
                         "TA TC TD TE TF TG TH TI TK TL1 TL2 TM TN TP TQ TR TS1 TS2 TT TV TW TY").split()}
MT_FIELD = re.compile(r"mitochondr|(^|[._ -])(?:pct|percent|ratio|counts?|reads?)[._ -]+mt(?:[._ -]|$)|chrM", re.I)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def audit():
    counts_path = INPUT / "GSE115978_counts.csv.gz"
    cell_path = INPUT / "GSE115978_cell.annotations.csv.gz"
    soft_path = INPUT / "GSE115978_sample_metadata.soft"
    with gzip.open(cell_path, "rt", encoding="utf-8-sig", newline="") as stream:
        annotations = csv.DictReader(stream)
        rows = list(annotations)
    with gzip.open(counts_path, "rt", encoding="utf-8-sig", newline="") as stream:
        matrix = csv.reader(stream)
        cell_ids = next(matrix)[1:]
        genes = []
        for row in matrix:
            if len(row) != len(cell_ids) + 1:
                raise ValueError(f"Invalid row width at row {matrix.line_num}")
            genes.append(row[0])
    assert len(cell_ids) == len(set(cell_ids)) == len(rows)
    assert {row["cells"] for row in rows} == set(cell_ids)
    soft_keys = set()
    sample_records = 0
    for line in soft_path.open(encoding="utf-8", errors="replace"):
        if line.startswith("^SAMPLE"):
            sample_records += 1
        if line.startswith("!Sample_characteristics_ch1 = "):
            soft_keys.add(line.split(" = ", 1)[1].split(":", 1)[0].strip().lower())
    uppercase = {x.upper() for x in genes}
    mito_ids = [g for g in genes if g.upper().startswith("MT-") or g.upper() == "ENSG00000210049"]
    findings = {
        "source_path": str(INPUT),
        "input_files": {f.name: {"bytes": f.stat().st_size,
                                  "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                        for f in (counts_path, cell_path, soft_path)},
        "gnu_gzip_integrity": "Both gzip streams read to EOF including checksum",
        "genes": len(genes), "cells": len(cell_ids),
        "annotation_same_order": cell_ids == [row["cells"] for row in rows],
        "annotation_fields": annotations.fieldnames,
        "geo_soft_sample_records": sample_records,
        "geo_soft_sample_characteristics": sorted(soft_keys),
        "standard_mt_genes_seen": sorted(MT & uppercase),
        "mt_like_rows": mito_ids,
        "mitochondrial_qc_fields": sorted(k for k in [*annotations.fieldnames, *soft_keys] if MT_FIELD.search(k)),
        "source_donors_or_samples": len({row["samples"] for row in rows}),
    }
    write_json(OUT / "GSE115978_官方仓库数据线粒体复核.json", findings)
    return findings


def coarse():
    archive = np.load(SOURCE / "patient_risk_profiles.npz", allow_pickle=True)
    state_ids = archive["state_ids"].astype(str)
    groups = list(LABELS)
    membership = np.zeros((len(state_ids), len(groups)))
    for i, state in enumerate(state_ids):
        membership[i, groups.index(LINEAGE[state.split("__", 1)[0]])] = 1
    fractions = archive["abundance"] @ membership
    contributions = archive["contribution"] @ membership
    assert np.allclose(contributions.sum(1), archive["contribution"].sum(1), atol=1e-12)
    assert np.max(np.abs(fractions.sum(1) - 1)) < 1e-5
    labels = pd.read_csv(SOURCE / "cell_state_assignments.csv")
    labels["original_broad"] = labels["cell.types"].map(LINEAGE)
    labels["current_broad"] = labels["lineage"].map(LINEAGE)
    assert labels[["original_broad", "current_broad"]].notna().all().all()
    (pd.crosstab(labels["original_broad"], labels["current_broad"])
       .to_csv(OUT / "8类谱系_对照已发表标签.csv", encoding="utf-8-sig"))
    by_group = pd.DataFrame({"group_id": groups, "display_name": [LABELS[g] for g in groups],
                             "reference_cells": [int(labels.current_broad.eq(g).sum()) for g in groups]})
    p = pd.read_csv(SOURCE / "marker_reclustered_seed0_predictions.csv").set_index("sample_id").loc[archive["patient_ids"]]
    frame = pd.DataFrame(fractions, columns=groups)
    frame["survival_times"] = p.survival_times.to_numpy()
    frame["event"] = p.event.to_numpy()
    columns = [*groups[:-1], "survival_times", "event"]
    t, v, s = [frame.loc[p.split.eq(key).to_numpy(), columns] for key in ("train", "validation", "test")]
    candidates = []
    for penalty in (.001, .01, .1, 1.0, 10.0):
        fit = CoxPHFitter(penalizer=penalty).fit(t, "survival_times", "event")
        candidates.append((fit.score(v, "concordance_index"), penalty, fit))
    validation_c, penalty, fitted = max(candidates, key=lambda candidate: candidate[0])
    beta = fitted.params_.reindex(groups, fill_value=0).to_numpy()
    score = fractions @ beta
    ck = p.split.eq("test").to_numpy()
    c_cox = float(concordance_index(s.survival_times, -score[ck], s.event))
    c_20 = float(concordance_index(s.survival_times, -p.marker_reclustered.to_numpy()[ck], s.event))
    paired = []
    for indices in np.random.default_rng(20261126).integers(0, len(s), size=(1000, len(s))):
        tt = s.survival_times.to_numpy()[indices]
        ee = s.event.to_numpy()[indices]
        paired.append(concordance_index(tt, -score[ck][indices], ee) -
                      concordance_index(tt, -p.marker_reclustered.to_numpy()[ck][indices], ee))
    by_group["coef"] = beta
    by_group["reference"] = by_group.group_id.eq(groups[-1])
    by_group.to_csv(OUT / "8类粗谱系Cox系数.csv", index=False, encoding="utf-8-sig")
    risk = pd.DataFrame({"sample_id": archive["patient_ids"], "split": p.split.to_numpy(),
                         "score_broad_cox": score, "score_original_20": contributions.sum(1)})
    for i, group in enumerate(groups):
        risk[f"abundance_{group}"] = fractions[:, i]
        risk[f"broad_cox_contribution_{group}"] = fractions[:, i] * beta[i]
        risk[f"aggregated_20_contribution_{group}"] = contributions[:, i]
    risk.to_csv(OUT / "455位患者_8类谱系比例和风险贡献.csv", index=False, encoding="utf-8-sig")
    outcome = {
        "cells": len(labels), "published_label_agreement_cells": int(labels.original_broad.eq(labels.current_broad).sum()),
        "reference_cell_counts": dict(zip(groups, by_group.reference_cells.to_list())),
        "patients": len(frame), "train": len(t), "validation": len(v), "test": len(s),
        "test_events": int(s.event.sum()), "selected_penalty": penalty, "validation_c_index": validation_c,
        "test_8_group_cox_c_index": c_cox, "test_20_state_c_index": c_20,
        "previous_coarse_cox_c_index": float(concordance_index(s.survival_times, -p.coarse_cell_type_Cox.to_numpy()[ck], s.event)),
        "paired_delta_ci": np.quantile(paired, [.025, .975]).tolist(),
        "max_aggregated_score_reconstruction_error": float(np.max(abs(contributions.sum(1) - archive["contribution"].sum(1)))),
        "method": "Original scSurv reference and deconvolution held fixed. Eight broad groups merge CD4/CD8/other T. Training-only Cox, penalizer chosen with validation, test predictions never used for fitting. Sum of original 20 fitted contributions also reported separately.",
        "limits": "Published-label agreement is an internal consistency check using the same reference; it is not independent accuracy. The paired bootstrap uses fixed predictions.",
    }
    write_json(OUT / "8类粗谱系_固定划分核对.json", outcome)
    return outcome


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    print(json.dumps(coarse(), ensure_ascii=True), flush=True)
    print(json.dumps(audit(), ensure_ascii=True), flush=True)
