"""
复现 scSurv 在黑色素瘤上的 survival prediction pipeline。

数据：
- 单细胞参考：data/GSE115978/
- 患者队列：data/TCGA-SKCM/star_counts/ + clinical_cases.json

用法（在仓库根目录）：
  python scripts/run_skcm_scsurv.py

可选参数：
  python scripts/run_skcm_scsurv.py --epoch 10000 --skip-train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from anndata import AnnData
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "SKCM"
GSE_DIR = DATA / "GSE115978"
TCGA_DIR = DATA / "TCGA-SKCM"
STAR_DIR = TCGA_DIR / "star_counts"


def parse_args():
    p = argparse.ArgumentParser(description="Run scSurv on GSE115978 + TCGA-SKCM")
    p.add_argument("--epoch", type=int, default=10000, help="每一步最大 epoch（会早停）")
    p.add_argument("--bulk-seed", type=int, default=0)
    p.add_argument("--n-top-genes", type=int, default=5000)
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="若 outputs/SKCM/SKCM_scsurv.pt 已存在则只做后处理与评估",
    )
    p.add_argument(
        "--prepared-only",
        action="store_true",
        help="只构建并保存 h5ad，不训练",
    )
    return p.parse_args()


def load_gse115978() -> AnnData:
    counts_path = GSE_DIR / "GSE115978_counts.csv.gz"
    anno_path = GSE_DIR / "GSE115978_cell.annotations.csv.gz"
    if not counts_path.exists() or not anno_path.exists():
        raise FileNotFoundError(f"缺少 GSE115978 文件，请检查 {GSE_DIR}")

    print("读取 GSE115978 计数矩阵……")
    count_df = pd.read_csv(counts_path, index_col=0).T
    annotation_df = pd.read_csv(anno_path, index_col=0)
    # 对齐细胞 ID
    common = count_df.index.intersection(annotation_df.index)
    count_df = count_df.loc[common]
    annotation_df = annotation_df.loc[common]

    adata = AnnData(X=csr_matrix(count_df.values.astype(np.float32)), obs=annotation_df.copy())
    adata.var_names = count_df.columns.astype(str)
    adata.obs_names = count_df.index.astype(str)
    if "cell.types" in adata.obs.columns:
        adata.obs["cell.types"] = adata.obs["cell.types"].replace("?", "Undefined")
    if "samples" not in adata.obs.columns:
        raise KeyError("GSE115978 注释缺少 samples 列，无法设置 batch_key")
    print(f"单细胞: {adata.n_obs} cells × {adata.n_vars} genes, samples={adata.obs['samples'].nunique()}")
    return adata


def load_tcga_skcm() -> AnnData:
    clinical_path = TCGA_DIR / "clinical_cases.json"
    if not clinical_path.exists():
        raise FileNotFoundError(f"缺少临床文件: {clinical_path}")
    if not STAR_DIR.exists():
        raise FileNotFoundError(f"缺少 STAR counts 目录: {STAR_DIR}")

    tsv_files = sorted(STAR_DIR.glob("*.tsv"))
    if not tsv_files:
        raise FileNotFoundError(f"{STAR_DIR} 下没有 .tsv")

    print(f"读取 TCGA-SKCM STAR counts，共 {len(tsv_files)} 个文件……")
    # 先取基因名；同一基因名可能有多个 Ensembl ID，后面按 gene_name 求和
    gene_order = None
    sample_ids = []
    count_cols = []

    for i, f in enumerate(tsv_files):
        sample = f.stem  # e.g. TCGA-3N-A9WB-06A
        df = pd.read_csv(f, sep="\t", comment="#")
        df = df[~df["gene_id"].astype(str).str.startswith("N_")].copy()
        # GDC STAR 用 unstranded 作为原始 count
        if "unstranded" not in df.columns:
            raise KeyError(f"{f.name} 缺少 unstranded 列")
        s = df.groupby("gene_name", sort=False)["unstranded"].sum()
        if gene_order is None:
            gene_order = s.index.astype(str)
        else:
            s = s.reindex(gene_order, fill_value=0)
        count_cols.append(s.to_numpy(dtype=np.float32))
        sample_ids.append(sample)
        if (i + 1) % 50 == 0 or i + 1 == len(tsv_files):
            print(f"  STAR 进度 {i + 1}/{len(tsv_files)}")

    X = np.vstack(count_cols)  # samples × genes
    bulk = AnnData(X=csr_matrix(X), obs=pd.DataFrame(index=sample_ids))
    bulk.var_names = pd.Index(gene_order.astype(str))
    bulk.obs["sample_barcode"] = sample_ids
    bulk.obs["case_id"] = [s[:12] for s in sample_ids]  # TCGA-XX-XXXX

    # 临床：按 case_id 合并生存信息
    clinical = json.loads(clinical_path.read_text(encoding="utf-8"))
    clin_rows = []
    for c in clinical:
        case_id = c.get("submitter_id")
        demo = c.get("demographic") or {}
        vital = demo.get("vital_status")
        days_to_death = demo.get("days_to_death")
        days_to_last_follow_up = None
        for dg in c.get("diagnoses") or []:
            if dg.get("days_to_death") is not None:
                days_to_death = dg.get("days_to_death")
            if dg.get("days_to_last_follow_up") is not None:
                days_to_last_follow_up = dg.get("days_to_last_follow_up")
        if vital == "Dead":
            surv = days_to_death
        elif vital == "Alive":
            surv = days_to_last_follow_up
        else:
            surv = None
        clin_rows.append(
            {
                "case_id": case_id,
                "vital_status": vital,
                "survival_times": surv,
            }
        )
    clin_df = pd.DataFrame(clin_rows).drop_duplicates("case_id").set_index("case_id")

    bulk.obs = bulk.obs.join(clin_df, on="case_id")
    before = bulk.n_obs
    # 同一病例多个样本时，优先保留转移灶（06），否则取第一个
    bulk.obs["sample_type_code"] = bulk.obs_names.str.split("-").str[3].str[:2]
    # 过滤无生存时间 / 无结局
    keep = (
        bulk.obs["vital_status"].isin(["Dead", "Alive"])
        & bulk.obs["survival_times"].notna()
        & (bulk.obs["survival_times"] > 0)
    )
    bulk = bulk[keep].copy()
    # 每病例只留一个样本：优先 Metastatic(06) > Primary(01) > 其他
    priority = {"06": 0, "01": 1}
    bulk.obs["_prio"] = bulk.obs["sample_type_code"].map(priority).fillna(9)
    bulk.obs["_ord"] = np.arange(bulk.n_obs)
    chosen = (
        bulk.obs.sort_values(["case_id", "_prio", "_ord"])
        .groupby("case_id", sort=False)
        .head(1)
        .index
    )
    bulk = bulk[chosen].copy()
    bulk.obs = bulk.obs.drop(columns=["_prio", "_ord"], errors="ignore")
    bulk.obs["survival_times"] = bulk.obs["survival_times"].astype(float)
    print(
        f"bulk: {before} aliquots → {bulk.n_obs} patients with survival "
        f"(Dead={(bulk.obs['vital_status']=='Dead').sum()}, "
        f"Alive={(bulk.obs['vital_status']=='Alive').sum()})"
    )
    return bulk


def evaluate_survival(bulk_adata: AnnData, out_dir: Path):
    """用 risk_score 算 C-index，并画高低风险 KM + log-rank。"""
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    from lifelines.utils import concordance_index
    import matplotlib.pyplot as plt

    df = bulk_adata.obs[["survival_times", "vital_status", "risk_score"]].dropna().copy()
    df["event"] = (df["vital_status"] == "Dead").astype(int)
    cidx = concordance_index(df["survival_times"], -df["risk_score"], df["event"])
    print(f"全体患者 C-index: {cidx:.4f}")

    med = df["risk_score"].median()
    high = df[df["risk_score"] >= med]
    low = df[df["risk_score"] < med]
    res = logrank_test(
        high["survival_times"], low["survival_times"],
        event_observed_A=high["event"], event_observed_B=low["event"],
    )
    print(f"高低风险 log-rank p = {res.p_value:.4e} (median split)")

    kmf = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    kmf.fit(low["survival_times"], low["event"], label=f"Low risk (n={len(low)})")
    kmf.plot_survival_function(ax=ax)
    kmf.fit(high["survival_times"], high["event"], label=f"High risk (n={len(high)})")
    kmf.plot_survival_function(ax=ax)
    ax.set_title(f"TCGA-SKCM scSurv  C-index={cidx:.3f}, log-rank p={res.p_value:.2e}")
    ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability")
    fig.tight_layout()
    fig_path = out_dir / "SKCM_KM_risk.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"KM 曲线已保存: {fig_path}")

    metrics = pd.DataFrame(
        [{
            "n_patients": int(len(df)),
            "c_index_all": float(cidx),
            "logrank_p": float(res.p_value),
            "risk_median": float(med),
        }]
    )
    metrics.to_csv(out_dir / "SKCM_metrics.csv", index=False)
    df.to_csv(out_dir / "SKCM_patient_risk_scores.csv")
    return cidx


def main():
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sc_h5ad = OUT / "GSE115978_prepared.h5ad"
    bulk_h5ad = OUT / "TCGA_SKCM_prepared.h5ad"
    ckpt = OUT / "SKCM_scsurv.pt"

    print("torch.cuda.is_available()", torch.cuda.is_available())
    print("输出目录:", OUT)

    if sc_h5ad.exists() and bulk_h5ad.exists():
        print("发现已准备好的 h5ad，直接读取……")
        sc_adata = sc.read_h5ad(sc_h5ad)
        bulk_adata = sc.read_h5ad(bulk_h5ad)
    else:
        sc_adata = load_gse115978()
        bulk_adata = load_tcga_skcm()
        print("预处理：共有基因 / 过滤 / 高变基因……")
        import scsurv.workflow as workflow
        sc_adata, bulk_adata = workflow.scSurv_preprocess(
            sc_adata, bulk_adata, n_top_genes=args.n_top_genes, highly_variable="bulk",
        )
        sc_adata.write_h5ad(sc_h5ad)
        bulk_adata.write_h5ad(bulk_h5ad)
        print(f"已保存: {sc_h5ad}")
        print(f"已保存: {bulk_h5ad}")

    if args.prepared_only:
        print("--prepared-only：到此结束。")
        return

    import scsurv.workflow as workflow

    do_train = True
    if args.skip_train and ckpt.exists():
        do_train = False
        print(f"--skip-train：加载已有权重 {ckpt}")

    if do_train:
        print("开始训练 scSurv（VAE → 反卷积 → Cox）……")
        sc_adata, bulk_adata, model_params_dict, _, scsurv_exp = workflow.run_scSurv(
            sc_adata,
            bulk_adata,
            param_save_path=str(ckpt),
            epoch=args.epoch,
            batch_key="samples",
            bulk_seed=args.bulk_seed,
        )
        pd.Series(model_params_dict).to_csv(OUT / "model_params.csv")
    else:
        sc_adata, bulk_adata, _, _, scsurv_exp = workflow.run_scSurv(
            sc_adata,
            bulk_adata,
            param_save_path=str(ckpt),
            epoch=args.epoch,
            batch_key="samples",
            saved_path=str(ckpt),
        )

    print("后处理：写出 beta_z / map2bulk……")
    sc_adata, bulk_adata, _ = workflow.post_process(scsurv_exp, sc_adata, bulk_adata)

    # 患者风险分 = Σ_cell 比例 × raw_beta_z
    risk = sc_adata.obsm["map2bulk"].T @ sc_adata.obs["raw_beta_z"].to_numpy()
    bulk_adata.obs["risk_score"] = risk

    sc_adata.write_h5ad(OUT / "SKCM_sc_after_scsurv.h5ad")
    bulk_adata.write_h5ad(OUT / "SKCM_bulk_after_scsurv.h5ad")
    evaluate_survival(bulk_adata, OUT)
    print("完成。")


if __name__ == "__main__":
    # Windows DataLoader 多进程有时不稳；训练前可按需设
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
