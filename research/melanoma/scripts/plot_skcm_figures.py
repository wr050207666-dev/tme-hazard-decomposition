"""
用已训练好的 SKCM 结果，复现官方教程 + 生存评估相关图。

依赖（训练已完成后）：
  outputs/SKCM/SKCM_sc_after_scsurv.h5ad
  outputs/SKCM/SKCM_bulk_after_scsurv.h5ad

用法（仓库根目录）：
  python scripts/plot_skcm_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "SKCM"
FIG = OUT / "fig"
SC_H5AD = OUT / "SKCM_sc_after_scsurv.h5ad"
BULK_H5AD = OUT / "SKCM_bulk_after_scsurv.h5ad"
UMAP_CSV = ROOT / "src" / "scsurv" / "data" / "SKCM_umap_coordinates.csv"


def _save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def load_data():
    if not SC_H5AD.exists() or not BULK_H5AD.exists():
        raise FileNotFoundError(
            "找不到训练结果 h5ad。请先跑完 scripts/run_skcm_scsurv.py"
        )
    sc_adata = sc.read_h5ad(SC_H5AD)
    bulk_adata = sc.read_h5ad(BULK_H5AD)

    # 官方教程同款 UMAP 坐标（细胞 barcode 已对齐）
    umap_df = pd.read_csv(UMAP_CSV, index_col=0)
    umap_df = umap_df.loc[sc_adata.obs_names]
    sc_adata.obsm["X_umap"] = umap_df[["UMAP1", "UMAP2"]].to_numpy()
    return sc_adata, bulk_adata


def plot_tutorial_umaps(sc_adata):
    """复现 tutorial/tutolial_SKCM.ipynb 中的三张主图。"""
    # 1) 细胞类型
    fig, ax = plt.subplots(figsize=(8, 6))
    sc.pl.umap(
        sc_adata, color="cell.types", ax=ax, show=False,
        colorbar_loc=None, frameon=False, legend_fontsize=11,
    )
    ax.set_title("SKCM cell types")
    _save(fig, "SKCM_umap_celltype.png")

    # 2) 预后系数 beta_z
    fig, ax = plt.subplots(figsize=(9, 6))
    sc.pl.umap(
        sc_adata, color="beta_z", ax=ax, show=False,
        colorbar_loc="right", frameon=False,
    )
    ax.set_title("Estimated beta_z")
    _save(fig, "SKCM_umap_beta_z.png")

    # 3) 标记基因（重建层 xld，与教程一致）
    genes = [g for g in ["SPP1", "TNFSF10"] if g in sc_adata.var_names]
    if len(genes) == 2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
        sc.pl.umap(
            sc_adata, color="SPP1", ax=ax1, show=False,
            colorbar_loc="right", layer="xld", frameon=False, color_map="magma",
        )
        sc.pl.umap(
            sc_adata, color="TNFSF10", ax=ax2, show=False,
            colorbar_loc="right", layer="xld", frameon=False, color_map="magma",
        )
        _save(fig, "SKCM_umap_SPP1_TNFSF10.png")

    # 额外：常见黑色素瘤/免疫标记
    extra = [g for g in ["MLANA", "PMEL", "CD8A", "CD68"] if g in sc_adata.var_names]
    if extra:
        n = len(extra)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
        if n == 1:
            axes = [axes]
        for ax, g in zip(axes, extra):
            sc.pl.umap(
                sc_adata, color=g, ax=ax, show=False,
                colorbar_loc="right", layer="xld", frameon=False, color_map="magma",
            )
        _save(fig, "SKCM_umap_extra_markers.png")


def plot_beta_by_celltype(sc_adata):
    """各细胞类型的 beta_z 分布（解读哪种细胞偏危险/保护）。"""
    df = sc_adata.obs[["cell.types", "beta_z", "raw_beta_z"]].copy()
    order = (
        df.groupby("cell.types")["beta_z"].median()
        .sort_values(ascending=False).index.tolist()
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=df, x="cell.types", y="beta_z", order=order,
        ax=ax, showfliers=False, color="#7aa6c2",
    )
    sns.stripplot(
        data=df.sample(min(2000, len(df)), random_state=0),
        x="cell.types", y="beta_z", order=order,
        ax=ax, size=1.5, color="0.3", alpha=0.25,
    )
    ax.axhline(0, ls="--", c="0.5", lw=1)
    ax.set_xlabel("Cell type")
    ax.set_ylabel("beta_z")
    ax.set_title("Prognostic coefficient by cell type")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, "SKCM_beta_by_celltype.png")

    summary = (
        df.groupby("cell.types")
        .agg(n=("beta_z", "size"), beta_median=("beta_z", "median"),
             beta_mean=("beta_z", "mean"), raw_beta_median=("raw_beta_z", "median"))
        .sort_values("beta_median", ascending=False)
    )
    summary.to_csv(FIG / "SKCM_beta_by_celltype.csv")
    print(summary)


def plot_survival(bulk_adata):
    """KM + 风险分布（完整生存评估图）。"""
    df = bulk_adata.obs[["survival_times", "vital_status", "risk_score"]].dropna().copy()
    df["event"] = (df["vital_status"] == "Dead").astype(int)
    cidx = concordance_index(df["survival_times"], -df["risk_score"], df["event"])
    med = df["risk_score"].median()
    high = df[df["risk_score"] >= med]
    low = df[df["risk_score"] < med]
    res = logrank_test(
        high["survival_times"], low["survival_times"],
        event_observed_A=high["event"], event_observed_B=low["event"],
    )

    # KM
    kmf = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    kmf.fit(low["survival_times"], low["event"], label=f"Low risk (n={len(low)})")
    kmf.plot_survival_function(ax=ax)
    kmf.fit(high["survival_times"], high["event"], label=f"High risk (n={len(high)})")
    kmf.plot_survival_function(ax=ax)
    ax.set_title(f"TCGA-SKCM  C-index={cidx:.3f}, log-rank p={res.p_value:.2e}")
    ax.set_xlabel("Days")
    ax.set_ylabel("Survival probability")
    _save(fig, "SKCM_KM_risk.png")

    # 风险分分布
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(low["risk_score"], bins=30, alpha=0.7, label="Low", color="#4c78a8")
    ax.hist(high["risk_score"], bins=30, alpha=0.7, label="High", color="#e45756")
    ax.axvline(med, ls="--", c="0.2", label=f"median={med:.3f}")
    ax.set_xlabel("risk_score")
    ax.set_ylabel("Patients")
    ax.set_title("Patient risk score distribution")
    ax.legend()
    _save(fig, "SKCM_risk_hist.png")

    return cidx, float(res.p_value)


def plot_celltype_fraction_high_low(sc_adata, bulk_adata):
    """
    高低风险患者的平均细胞类型组成差异。
    map2bulk: (n_cells, n_patients)；按 cell.types 求和得到患者×类型 比例。
    """
    if "map2bulk" not in sc_adata.obsm:
        print("无 map2bulk，跳过组成图")
        return

    p = np.asarray(sc_adata.obsm["map2bulk"])  # cells × patients
    # 每列（患者）归一化，防止数值尺度问题
    col_sum = p.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1.0
    p = p / col_sum

    types = sc_adata.obs["cell.types"].astype(str).values
    uniq = pd.Index(sorted(sc_adata.obs["cell.types"].unique()))
    type_mat = np.zeros((len(uniq), p.shape[1]), dtype=np.float64)  # types × patients
    for i, t in enumerate(uniq):
        type_mat[i] = p[types == t].sum(axis=0)

    risk = bulk_adata.obs["risk_score"].to_numpy()
    med = np.median(risk)
    high_mask = risk >= med
    low_mask = ~high_mask

    mean_high = type_mat[:, high_mask].mean(axis=1)
    mean_low = type_mat[:, low_mask].mean(axis=1)
    plot_df = pd.DataFrame({
        "cell.types": uniq,
        "High risk": mean_high,
        "Low risk": mean_low,
    }).melt(id_vars="cell.types", var_name="group", value_name="mean_fraction")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot_df, x="cell.types", y="mean_fraction", hue="group", ax=ax)
    ax.set_ylabel("Mean cell-type fraction")
    ax.set_title("Deconvolved cell-type composition: high vs low risk")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, "SKCM_celltype_fraction_high_low.png")

    out = pd.DataFrame({
        "cell.types": uniq,
        "mean_frac_high": mean_high,
        "mean_frac_low": mean_low,
        "delta_high_minus_low": mean_high - mean_low,
    }).sort_values("delta_high_minus_low", ascending=False)
    out.to_csv(FIG / "SKCM_celltype_fraction_high_low.csv", index=False)


def plot_bulk_reconstruction_scatter(bulk_adata):
    """患者级：真实 bulk 总 count vs 重建 bulk_hat 总强度，粗看反卷积质量。"""
    if "bulk_hat" not in bulk_adata.layers:
        print("无 bulk_hat，跳过重建散点图")
        return
    from scipy import sparse

    x = bulk_adata.X
    if sparse.issparse(x):
        true_sum = np.asarray(x.sum(axis=1)).ravel()
    else:
        true_sum = np.asarray(x).sum(axis=1).ravel()
    hat = np.asarray(bulk_adata.layers["bulk_hat"])
    hat_sum = hat.sum(axis=1).ravel()

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(true_sum, hat_sum, s=12, alpha=0.6, c="#4c78a8")
    ax.set_xlabel("Observed bulk total count")
    ax.set_ylabel("Reconstructed bulk_hat total")
    ax.set_title("Bulk reconstruction (patient totals)")
    _save(fig, "SKCM_bulk_reconstruction_scatter.png")


def main():
    sc.settings.set_figure_params(dpi=120, facecolor="white")
    print("读取训练结果……")
    sc_adata, bulk_adata = load_data()
    print(f"sc={sc_adata.n_obs} cells, bulk={bulk_adata.n_obs} patients")
    print("画教程 UMAP……")
    plot_tutorial_umaps(sc_adata)
    print("画 beta 按细胞类型……")
    plot_beta_by_celltype(sc_adata)
    print("画生存评估……")
    cidx, pval = plot_survival(bulk_adata)
    print(f"C-index={cidx:.4f}, log-rank p={pval:.4e}")
    print("画高低风险细胞组成……")
    plot_celltype_fraction_high_low(sc_adata, bulk_adata)
    print("画 bulk 重建散点……")
    plot_bulk_reconstruction_scatter(bulk_adata)
    print(f"全部图片已写入: {FIG}")


if __name__ == "__main__":
    main()
