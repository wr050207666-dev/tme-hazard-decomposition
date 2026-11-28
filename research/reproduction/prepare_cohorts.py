"""Prepare frozen web-model inputs and evaluate the two held-out cohorts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

HERE = Path(__file__).resolve().parent
DIST = HERE / "site" / "dist"
OUTPUT = HERE / "results"
ROOT = Path(r"D:\qisieducation\yan\3254c-scSurv-a9fcaef")
QA = ROOT.parent / "tme-atlas-preview-qa"
SOURCE = ROOT / "data" / "external" / "GSE91061"


def model():
    return json.loads((DIST / "research-model.json").read_text(encoding="utf-8"))


def external_inputs():
    counts = pd.read_csv(SOURCE / "GSE91061_BMS038109Sample.hg19KnownGene.raw.csv.gz", index_col=0)
    pre = counts.loc[:, counts.columns.str.match(r"^Pt\d+_Pre_")]
    patient_ids = pre.columns.str.extract(r"^(Pt\d+)_Pre_", expand=False)
    mapping = {}
    with (SOURCE / "CountData.BMS038.txt").open(encoding="utf-8") as symbols:
        next(symbols)
        for line in symbols:
            fields = line.rstrip("\n").split("\t")
            if fields[-1] not in {"NA", ""}:
                mapping[int(fields[0])] = fields[-1]
    unique = pd.Series(mapping)
    unique = unique[~unique.duplicated(keep=False)]
    selected = pre.loc[pre.index.intersection(unique.index)].copy()
    selected.index = unique.loc[selected.index]
    gene_order = model()["genes"]
    aligned = selected.reindex(gene_order)
    present = aligned.notna().all(axis=1)
    assert len(patient_ids) == patient_ids.nunique() == 51
    assert 4900 <= present.sum() <= len(gene_order)
    raw = aligned.loc[present].to_numpy()
    assert np.isfinite(raw).all() and np.all(raw >= 0) and np.all(raw == np.floor(raw))
    aligned.fillna(-1).to_numpy(dtype="<f4").T.copy(order="C").tofile(OUTPUT / "external_input.f32")

    clinical = pd.read_csv(SOURCE / "bms038_clinical_data.csv")
    clinical = clinical.loc[clinical.SampleType.eq("pre")].set_index("PatientID").loc[patient_ids]
    assert clinical.index.is_unique and clinical.OS_SOR.isin([0, 1]).all() and clinical.OS.gt(0).all()
    pd.DataFrame({"time_days": clinical.OS.to_numpy(), "event": 1-clinical.OS_SOR.to_numpy(),
                  "covered": int(present.sum())}).to_csv(OUTPUT / "external_endpoints.csv", index=False)
    print(f"Prepared {len(clinical)} patients, {int(present.sum())} aligned genes.", flush=True)


def tcga_group_genes():
    m = model()
    counts = np.fromfile(QA / "bulk_replay_input.f32", dtype="<f4").reshape(-1, len(m["genes"]))
    replay = sorted(json.loads((QA / "bulk_replay_results.json").read_text()), key=lambda r: r["i"])
    assert list(range(len(counts))) == [item["i"] for item in replay]
    high = np.array([item["score"] >= m["threshold"] for item in replay])
    assert len(high) == 90 and high.sum() == 46 and np.all(counts >= 0)
    aligned_totals = counts.sum(axis=1, dtype=np.float64)
    assert np.all(aligned_totals > 0)
    transformed = np.log2(1 + counts * (1e6 / aligned_totals[:, None]))
    detectable = (counts > 0).mean(axis=0)
    eligible = detectable >= 0.10
    higher, lower = transformed[high][:, eligible], transformed[~high][:, eligible]
    p = mannwhitneyu(higher, lower, axis=0, alternative="two-sided", method="asymptotic").pvalue
    table = pd.DataFrame({
        "gene": np.asarray(m["genes"])[eligible],
        "higher_mean": higher.mean(axis=0),
        "lower_mean": lower.mean(axis=0),
        "difference": higher.mean(axis=0) - lower.mean(axis=0),
        "p": p,
        "q": false_discovery_control(p),
        "detectable_fraction": detectable[eligible],
    }).sort_values(["q", "gene"])
    selected = table.loc[table.q < 0.05]
    higher_top = selected[selected.difference > 0].sort_values(["difference", "gene"], ascending=[False, True]).head(5)
    lower_top = selected[selected.difference < 0].sort_values(["difference", "gene"], ascending=[True, True]).head(5)
    table.to_csv(OUTPUT / "高低风险组_模型基因差异.csv", index=False, encoding="utf-8-sig")
    result = {
        "cohort": "TCGA-SKCM 留出测试组",
        "threshold": m["threshold"],
        "higher": int(high.sum()),
        "lower": int((~high).sum()),
        "genesTested": len(table),
        "significant": len(selected),
        "measure": "平均 log₂(1+CPM) 差（较高风险组减较低风险组）",
        "method": "CPM 按每份样本的 5,000 个共同模型基因计数之和计算。纳入至少在 10% 患者中检出的基因，双侧 Mann–Whitney U 检验，Benjamini–Hochberg 校正。分别显示 q<0.05 且平均差绝对值最大的基因。",
        "scope": "用同一批表达数据推算风险组并比较表达。这是组间描述性关联，独立预后价值需要另行验证。",
        "rows": pd.concat([higher_top, lower_top]).to_dict("records"),
    }
    (DIST / "cohort-gene-differences.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Group comparison: {len(table)} genes, {len(selected)} q<.05; {len(higher_top)} higher and {len(lower_top)} lower shown.", flush=True)


def evaluate_external():
    from lifelines.statistics import logrank_test
    from lifelines.utils import concordance_index

    m = model()
    records = sorted(json.loads((OUTPUT / "external_predictions.json").read_text()), key=lambda r: r["i"])
    clinical = pd.read_csv(OUTPUT / "external_endpoints.csv")
    assert [r["i"] for r in records] == list(range(len(clinical)))
    df = clinical.assign(score=[r["score"] for r in records])
    df["higher"] = df.score.ge(m["threshold"])
    assert (df.higher.to_numpy() == [r["group"] == "higher" for r in records]).all()
    t, event, score = df.time_days.to_numpy(), df.event.to_numpy(), df.score.to_numpy()
    cancer_c = concordance_index(t, -score, event)
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        ix = rng.integers(0, len(df), len(df))
        try:
            boot.append(concordance_index(t[ix], -score[ix], event[ix]))
        except ZeroDivisionError:
            continue
    high, low = df[df.higher], df[~df.higher]
    p = logrank_test(high.time_days, low.time_days, high.event, low.event).p_value if len(high) and len(low) else None
    result = {
        "cohort": "GSE91061 治疗前黑色素瘤",
        "patients": len(df),
        "deaths": int(df.event.sum()),
        "genes": int(df.covered.iloc[0]),
        "c_index": float(cancer_c),
        "ci": np.quantile(boot, [.025, .975]).tolist(),
        "bootstrap_valid": len(boot),
        "higher": len(high),
        "lower": len(low),
        "logrank_p": p,
        "threshold": m["threshold"],
        "method": "固定网页的参考模型、8 类 Cox 系数及 TCGA 阈值。按网页流程逐样本仅用计数估计丰度，完成后再读取随访结局。",
    }
    df.to_csv(OUTPUT / "P10_8类网页模型外部逐样本验证.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "P10_8类网页模型外部验证.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    {"prepare": external_inputs, "group": tcga_group_genes, "evaluate": evaluate_external}[sys.argv[1]]()
