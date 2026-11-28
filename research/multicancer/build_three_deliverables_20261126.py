"""Build the two 8-lineage figures and their de-identified source tables."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_gse115978_coarse_lineage_20261126 import LINEAGE, OUT as COARSE
from redraw_skcm_risk_20261126 import FORMAL, ROOT, gene_associations, get_state_fit, get_weights


OUT = ROOT / "outputs" / "TME_三项交付_20261126"
GENE = OUT / "01_患者基因风险关联"
HEAT = OUT / "02_细胞状态风险热图"
POSITIVE = "#BA5948"
NEGATIVE = "#326B9D"
INK = "#172D3C"
MUTED = "#4A6370"
TEST_QUANTILES = (0.10, 0.35, 0.65, 0.90)


def frame_title(fig, title, subtitle):
    fig.text(.078, .967, title, va="top", fontsize=22, fontweight="bold", color=INK)
    fig.text(.079, .916, subtitle, va="top", fontsize=10.5, color=MUTED)


def add_gene_figure(genes, aliases, scores, examples):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.1), sharex=True)
    fig.subplots_adjust(left=.144, right=.943, top=.843, bottom=.147, wspace=.38, hspace=.48)
    for ax, index, q in zip(axes.flat, examples, TEST_QUANTILES):
        selected = genes[genes.patient == aliases[index]]
        pos = selected[selected.direction == "positive"].nsmallest(4, "rank")
        neg = selected[selected.direction == "negative"].nsmallest(4, "rank")
        plotted = pd.concat([pos, neg])
        r = plotted.weighted_r.to_numpy()
        y = np.arange(len(r))
        ax.barh(y, r, height=.64, color=np.where(r > 0, POSITIVE, NEGATIVE), zorder=3)
        for j, value in enumerate(r):
            offset = .035 if value > 0 else -.035
            ax.text(value + offset, j, f"{value:+.2f}", va="center",
                    ha="left" if value > 0 else "right", fontsize=8.7, color=INK)
        ax.set(yticks=y, yticklabels=plotted.gene, xlim=(-1.04, 1.04),
               xticks=[-1, -.5, 0, .5, 1])
        ax.tick_params(axis="y", length=0, pad=6, labelsize=9)
        ax.tick_params(axis="x", labelbottom=True, labelsize=8.5)
        ax.invert_yaxis()
        ax.axvline(0, color="#7C929B", lw=.8, zorder=2)
        ax.grid(axis="x", color="#E4EBEF", lw=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD8DF")
        ax.set_title(f"{aliases[index]}  ·  测试组第 {q*100:.0f} 百分位附近  ·  评分 {scores[index]:+.3f}",
                     loc="left", fontsize=10.5, pad=9, color=INK, fontweight="bold")
    frame_title(fig, "患者的基因表达与模型风险关联",
                "8 类细胞谱系 Cox 模型。按测试组风险分位选 4 位患者，展示每人正、负方向各 4 个关联靠前的基因。")
    fig.supxlabel("患者加权相关系数 r", y=.085, fontsize=10.5)
    fig.text(.079, .039, "红、蓝分别表示正、负相关。计算使用参考细胞中的基因表达和该患者的反卷积权重。图中基因均在相应 bulk 样本检出。",
             fontsize=9.5, color=MUTED)
    fig.text(.079, .018, "相关系数用于筛选模型关联线索。基因的独立预后作用与因果作用需另行验证。",
             fontsize=9.5, color=MUTED)
    fig.savefig(GENE / "患者基因与模型风险关联.png", dpi=185, facecolor="white")
    plt.close(fig)


def add_heatmap(labels, contributions, order, examples, aliases):
    fig, ax = plt.subplots(figsize=(14.1, 5.8))
    fig.subplots_adjust(left=.132, right=.876, top=.785, bottom=.194)
    ordered = contributions[order].T
    cap = float(np.quantile(np.abs(ordered), .99))
    heat = ax.imshow(ordered, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-cap, vmax=cap)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.tick_params(axis="y", labelsize=10.5, length=0, pad=8)
    ticks = [0, 99, 199, 299, 399, len(order) - 1]
    ax.set_xticks(ticks, [str(i + 1) for i in ticks])
    ax.set_xlabel("患者排序（Cox 风险评分由低到高）", labelpad=7)
    for index in examples:
        column = np.flatnonzero(order == index).item()
        ax.plot(column, 1.022, marker="v", ms=4, ls="none", color=INK, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text(column, 1.057, aliases[index], transform=ax.get_xaxis_transform(), ha="center", fontsize=8.8, color=INK)
    for spine in ax.spines.values():
        spine.set_color("#D0DFE6")
    bar = fig.colorbar(heat, ax=ax, fraction=.032, pad=.026, extend="both")
    bar.set_label("对 Cox 风险评分的贡献", labelpad=9, fontsize=10)
    frame_title(fig, "455 位患者的细胞状态风险贡献",
                "每列为一位患者，每行为一类细胞谱系。每格等于估计比例乘以对应 Cox 系数。")
    fig.text(.079, .06, f"红色为正贡献，蓝色为负贡献。色标显示 ±{cap:.3f}，超出范围的格子用端点颜色表示。CSV 保留原始贡献值。",
             fontsize=9.5, color=MUTED)
    fig.text(.079, .032, "图上标记对应基因关联图的 4 位患者。未归类细胞为 Cox 参照组，系数固定为 0。",
             fontsize=9.5, color=MUTED)
    fig.savefig(HEAT / "细胞状态风险贡献热图.png", dpi=185, facecolor="white")
    plt.close(fig)
    return cap


def main():
    GENE.mkdir(parents=True, exist_ok=True)
    HEAT.mkdir(parents=True, exist_ok=True)
    font_file = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font_file))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_file)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    pids, states20, _, beta20, abundance20, *_ = get_state_fit()
    single, bulk, weights, _, weight_error = get_weights(pids, states20, beta20, abundance20)
    cox = pd.read_csv(COARSE / "8类粗谱系Cox系数.csv")
    cohort = pd.read_csv(COARSE / "455位患者_8类谱系比例和风险贡献.csv").set_index("sample_id").loc[pids]
    groups = cox.group_id.tolist()
    label_table = pd.read_csv(FORMAL / "cell_state_assignments.csv", usecols=["cell_id", "lineage"]).set_index("cell_id")
    cell_label = label_table.loc[single.obs_names, "lineage"].map(LINEAGE)
    group_codes = pd.Categorical(cell_label, categories=groups).codes
    assert (group_codes >= 0).all() and len(groups) == 8 and len(cohort) == 455
    beta = cox.coef.to_numpy()
    with threadpool_limits(limits=2):
        broad_from_weights = weights @ np.eye(len(groups))[group_codes]
    abundance = cohort[[f"abundance_{group}" for group in groups]].to_numpy()
    np.testing.assert_allclose(abundance, broad_from_weights, rtol=0, atol=3e-6)
    contributions = cohort[[f"broad_cox_contribution_{group}" for group in groups]].to_numpy()
    scores = cohort.score_broad_cox.to_numpy()
    np.testing.assert_allclose(contributions, abundance * beta, rtol=0, atol=1e-10)
    np.testing.assert_allclose(contributions.sum(1), scores, rtol=0, atol=1e-10)
    assert np.isfinite(contributions).all()

    order = np.argsort(scores, kind="stable")
    aliases = np.empty(len(cohort), dtype=object)
    aliases[order] = [f"P{i+1:03d}" for i in range(len(cohort))]
    test_order = order[cohort.split.to_numpy()[order] == "test"]
    assert len(test_order) == 90
    examples = test_order[np.rint(np.array(TEST_QUANTILES) * (len(test_order)-1)).astype(int)]
    with threadpool_limits(limits=2):
        genes = gene_associations(single, bulk, weights, beta[group_codes], aliases)
    genes = genes.rename(columns={"patient_id": "patient"}).drop(columns="patient_bulk_raw_count")
    genes = genes.merge(pd.DataFrame({"patient": aliases, "score": scores, "split": cohort.split.to_numpy()}),
                        on="patient", validate="many_to_one")
    assert len(genes.patient.unique()) == 455
    genes = genes.sort_values(["patient", "direction", "rank"])
    genes.to_csv(GENE / "455位患者_正负关联基因前5.csv", index=False, encoding="utf-8-sig")
    genes[genes.patient.isin(aliases[examples])].to_csv(GENE / "图中4位患者_关联基因.csv", index=False, encoding="utf-8-sig")
    add_gene_figure(genes, aliases, scores, examples)
    caps_at = add_heatmap(cox.display_name, contributions, order, examples, aliases)

    heat_table = pd.DataFrame(contributions[order], columns=cox.display_name)
    heat_table.insert(0, "Cox风险评分", scores[order])
    heat_table.insert(0, "数据划分", cohort.split.to_numpy()[order])
    heat_table.insert(0, "患者代号", aliases[order])
    heat_table.to_csv(HEAT / "455位患者_8类风险贡献.csv", index=False, encoding="utf-8-sig")
    cox.to_csv(HEAT / "8类细胞谱系Cox系数.csv", index=False, encoding="utf-8-sig")

    # Keep identifiers with the experimental data, outside of the deliverable archive.
    pd.DataFrame({"患者代号": aliases[order], "TCGA样本编号": np.array(pids)[order]}).to_csv(
        COARSE / "汇报图患者代号对照_本地.csv", index=False, encoding="utf-8-sig")
    verification = {
        "患者数": len(cohort), "测试组人数": len(test_order), "参考细胞数": single.n_obs,
        "模型基因数": len(single.var_names), "谱系数": len(groups), "关联表行数": len(genes),
        "贡献复算最大误差": float(np.max(np.abs(contributions - abundance * beta))),
        "总分复算最大误差": float(np.max(np.abs(contributions.sum(1)-scores))),
        "参考权重复算最大误差_20状态源归档": weight_error,
        "热图颜色上限绝对值": caps_at,
        "图中患者": [{"代号": aliases[i], "测试组风险分位": q, "评分": float(scores[i])}
                   for i, q in zip(examples, TEST_QUANTILES)],
        "基因纳入规则": "患者 bulk 样本计数大于 0。参考细胞中表达该基因的加权比例至少 5%。",
        "相关性定义": "对每位患者，用其反卷积权重对参考细胞加权，计算基因表达（每万计数 log1p）与 8 类谱系固定 Cox 系数的 Pearson 相关。",
        "适用范围": "表示模型中的表达关联。8 类贡献为既有队列计算，网页对新样本固定参考层并由提交的表达估计权重。",
    }
    (OUT / "图表核对.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
