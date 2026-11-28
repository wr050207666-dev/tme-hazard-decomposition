"""Reproduce the final paper and supplement figures from archived results."""
import argparse
import json
from pathlib import Path
import re

import anndata
from lifelines import KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from group_risk_figure import COLORS, FIGURE_CAPTION, STATE_LABELS, plot, summarize

BLUE, GRAY, RED = COLORS
INK = "#212121"
LINEAGE = {"B.cell": "B cells", "CAF": "Fibroblasts", "Endo.": "Endothelial cells",
           "Macrophage": "Macrophages", "Mal": "Tumor cells", "NK": "NK cells",
           "T.CD4": "CD4 T cells", "T.CD8": "CD8 T cells", "T.cell": "T cells",
           "Undefined": "Unassigned", "?": "Unassigned", "Plasma": "Plasma cells"}
PROGRAM = {"B_lineage": "B-lineage markers", "unresolved": "unresolved",
           "T_dysfunction_candidate": "dysfunction candidate",
           "T_memory_stemlike_candidate": "stem-like memory candidate",
           "cytotoxic_program": "cytotoxic program", "unassigned": "reference"}
NAMES = {
    "F01": "F01_Risk_group_cell_state_contributions",
    "F02": "F02_Patient_cell_state_risk_heatmap",
    "F03": "F03_Representative_patient_and_reference_survival",
}
CAPTIONS = {}


def state_label(text):
    lineage, _, program = text.partition("__")
    return LINEAGE.get(lineage, lineage) + (f" | {PROGRAM.get(program, program)}" if program else "")


def style():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9,
                         "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})


def save(fig, name, caption, *, raster=True):
    files = ["pdf", "png"] if raster else ["pdf"]
    for extension in files:
        fig.savefig(DEST / f"{name}.{extension}", dpi=400)
    CAPTIONS[name] = caption
    plt.close(fig)


def panel(ax, tag):
    ax.text(0, 1.045, tag, transform=ax.transAxes, fontweight="bold", fontsize=10)


def sidebars(ax, labels, values, color=None):
    positions = np.arange(len(labels))
    ax.barh(positions, values, height=.64, color=color or [RED if x >= 0 else BLUE for x in values])
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def risk_heatmap():
    data = pd.read_csv(HEAT)
    assert len(data) == 455 and data["Cox风险评分"].is_monotonic_increasing
    vals = data[list(STATE_LABELS)].to_numpy()
    np.testing.assert_allclose(vals.sum(axis=1), data["Cox风险评分"], rtol=0, atol=1e-10)
    fig, ax = plt.subplots(figsize=(8.3, 3.35))
    fig.subplots_adjust(left=.23, right=.88, bottom=.23, top=.82)
    cap = np.quantile(np.abs(vals), .99)
    hm = ax.imshow(vals.T, aspect="auto", cmap="RdBu_r", interpolation="nearest",
                   vmin=-cap, vmax=cap, rasterized=True)
    ax.set_yticks(np.arange(len(STATE_LABELS)), list(STATE_LABELS.values()))
    ax.set_xticks([0, 99, 199, 299, 399, 454], [1, 100, 200, 300, 400, 455])
    ax.set_xlabel("Patients ranked by Cox risk score")
    ax.tick_params(axis="y", length=0, pad=6)
    for code in ["P051", "P176", "P311", "P418"]:
        pos, = np.flatnonzero(data["患者代号"].eq(code))
        ax.plot(pos, 1.03, "v", ms=4, color=INK, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text(pos, 1.075, code, ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=8)
    colorbar = fig.colorbar(hm, ax=ax, fraction=.026, pad=.025, extend="both")
    colorbar.set_label("Contribution to risk score", fontsize=8)
    save(fig, NAMES["F02"], f"Signed contributions for 455 patients, ordered by the fitted Cox score. The color scale is clipped at ±{cap:.3f}. Arrows identify the four patients in Figure S12.")


def present_km(ax, frame, time, event, levels, note=None):
    for label, mask, color in levels:
        subset = frame.loc[mask]
        fit = KaplanMeierFitter().fit(subset[time] / 365.25, subset[event], label=f"{label} (n = {len(subset)})")
        fit.plot_survival_function(ax=ax, color=color, ci_show=True, show_censors=True, linewidth=1.2)
    ax.set(xlabel="Time (years)", ylabel="Survival probability", ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8)
    if note:
        ax.text(.98, .03, note, ha="right", transform=ax.transAxes, fontsize=8)


def representative():
    case = json.loads((SITE / "project-case.json").read_text(encoding="utf-8"))
    model = json.loads((SITE / "research-model.json").read_text(encoding="utf-8"))
    fig, (ax, km) = plt.subplots(1, 2, figsize=(8.5, 3.1), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=.21, right=.977, top=.86, bottom=.22, wspace=.35)
    c = [row["contribution"] for row in case["rows"]]
    assert np.isclose(sum(c), case["score"])
    sidebars(ax, [STATE_LABELS[row["name"]] for row in case["rows"]], c)
    ax.set_xlabel("Contribution to risk score")
    for group in model["km"]["groups"]:
        high = group["group"] == "higher"
        label = "Higher risk" if high else "Lower risk"
        t, v = np.array(group["curve"]).T
        km.step(t, v, where="post", color=RED if high else BLUE, lw=1.8 if high else 1,
                label=f'{label} (n = {group["n"]})')
    km.set(xlabel="Time (years)", ylabel="Survival probability", ylim=(0, 1.02))
    km.legend(frameon=False, fontsize=8)
    panel(ax, "a")
    panel(km, "b")
    save(fig, NAMES["F03"], "The de-identified web demonstration case had a risk score of 0.670. (a) Signed cell-category contributions. (b) Kaplan–Meier curves for the TCGA-SKCM web reference cohort. The heavier line identifies the case’s risk group. The curves summarize group follow-up.")


def baseline():
    test = pd.read_csv(RUN / "all_repetition_metrics.csv").query("split == 'test'")
    assert test.seed.nunique() == 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 3.2), gridspec_kw={"width_ratios": [1, 2]})
    for ax, columns, labels, ylabel in ((a, ["c_index"], ["100 splits"], "Test C-index"),
                                        (b, ["AUC_1y", "AUC_3y", "AUC_5y"], ["1", "3", "5"], "Time-dependent AUC")):
        ax.boxplot([test[n].dropna() for n in columns], widths=.44, patch_artist=True,
                   boxprops={"facecolor": "#deebf4", "color": BLUE},
                   medianprops={"color": INK}, flierprops={"markersize": 2.4})
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
        ax.set_ylabel(ylabel)
    b.set_xlabel("Time horizon (years)")
    panel(a, "a")
    panel(b, "b")
    fig.tight_layout()
    save(fig, "S01_Baseline_performance", "Distributions of test performance across 100 original scSurv runs. (a) Concordance index. (b) Time-dependent AUC.")

    d = pd.read_csv(SEED / "KM_curve_points.csv").query("split == 'test'")
    metrics = pd.read_csv(SEED / "baseline_metrics.csv").query("split == 'test'").iloc[0]
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    for label, col, key in [("Low risk", BLUE, "low_risk_n"), ("High risk", RED, "high_risk_n")]:
        g = d.loc[d.group.eq(label)]
        ax.step(g.years, g.survival, where="post", color=col, label=f"{label} (n = {int(metrics[key])})")
        ax.fill_between(g.years, g.lower_95, g.upper_95, step="post", color=col, alpha=.17)
    ax.set(xlabel="Time (years)", ylabel="Survival probability", ylim=(0, 1.02))
    ax.legend(frameon=False)
    ax.text(.99, .025, f"Log-rank P = {metrics.logrank_p:.3g}", ha="right", transform=ax.transAxes, fontsize=8)
    save(fig, "S02_Baseline_KM", "Kaplan–Meier curves with 95% confidence bands for the seed-0 original scSurv test split.")

    history = pd.read_csv(SEED / "training_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.95))
    for tag, ax, stage, ylabel in zip("abc", axes, ["sc", "bulk", "beta_z"],
                                      ["VAE objective", "Deconvolution objective", "Cox objective"]):
        d = history.loc[history.stage.eq(stage)]
        train, = ax.plot(d.epoch + 1, d.train_loss, color=BLUE, lw=.85, label="Training")
        if stage == "beta_z":
            other = ax.twinx()
            other.spines["right"].set_visible(True)
            val, = other.plot(d.epoch + 1, -d.validation_metric, color=RED, lw=.85, label="Validation")
            other.set_ylabel("Validation C-index", color=RED)
            other.tick_params(axis="y", labelcolor=RED)
        else:
            val, = ax.plot(d.epoch + 1, d.validation_metric, color=RED, lw=.85, label="Validation")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend(handles=[train, val], frameon=False, fontsize=7)
        panel(ax, tag)
    fig.tight_layout()
    save(fig, "S03_Training_traces", "Recorded seed-0 training and validation traces. The validation line in the Cox panel is the C-index on its own axis.")


def cells():
    a = anndata.read_h5ad(CLUSTER / "GSE115978_marker_reclustered.h5ad")
    x = a.obsm["X_umap"]
    fig, axes = plt.subplots(1, 3, figsize=(10.9, 3.45))
    palettes = plt.get_cmap("tab20").colors
    lineages = sorted(set(a.obs["original_lineage"].astype(str)) | set(a.obs["lineage_marker_adjusted"].astype(str)))
    colors = dict(zip(lineages, palettes))
    for panel_id, ax, column in zip("abc", axes, ["original_lineage", "global_leiden_0.5", "lineage_marker_adjusted"]):
        label = a.obs[column].astype(str)
        for i, group in enumerate(sorted(label.unique())):
            use = label.eq(group).to_numpy()
            color = palettes[i % 20] if column == "global_leiden_0.5" else colors[group]
            ax.scatter(*x[use, :2].T, s=1.5, linewidths=0, alpha=.85, color=color,
                       label=LINEAGE.get(group, group), rasterized=True)
            if column == "global_leiden_0.5":
                u, v = np.median(x[use, :2], axis=0)
                ax.text(u, v, group, weight="bold", fontsize=6.5, color=INK)
        ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
        ax.set_xticks([])
        ax.set_yticks([])
        panel(ax, panel_id)
        if column != "global_leiden_0.5":
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, fontsize=6.6, frameon=False,
                      markerscale=2)
    fig.subplots_adjust(bottom=.30, top=.9, wspace=.25)
    save(fig, "S04_Cell_state_UMAP", "GSE115978 baseline latent coordinates visualized by UMAP. (a) Published lineage, (b) global Leiden clusters, and (c) marker-reviewed lineage.")

    data = pd.read_csv(CLUSTER / "per_cell_original_and_reclustered_labels.csv")
    start = data.columns.get_loc("T_lineage")
    end = data.columns.get_loc("Plasma_context")
    raw = data.groupby("within_marker_primary")[list(data.columns[start:end + 1])].mean()
    codes = (raw - raw.mean()) / raw.std(ddof=0).replace(0, 1)
    labels = [re.sub("_(candidate|context)$", "", s).replace("_", " ") for s in raw.columns]
    fig, ax = plt.subplots(figsize=(9, 5.3))
    fig.subplots_adjust(left=.095, bottom=.32, right=.92, top=.975)
    hm = ax.imshow(codes.to_numpy(), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(raw.columns)), labels, rotation=55, ha="right", fontsize=7.5)
    ax.set_ylabel("Leiden subclusters")
    ax.set_yticks([])
    fig.colorbar(hm, ax=ax, pad=.018, label="Marker-panel score (z)", extend="both")
    save(fig, "S05_Marker_panel_scores", "Column-standardized marker-panel scores for the archived within-lineage clusters. The color limits are ±2.5.")


def subtype_and_validation():
    forest = pd.read_csv(COURSE / "实验/P7_状态系数与区间.csv").query("fitted == True").dropna(subset=["beta_lower_95", "beta_upper_95"])
    ys = np.arange(len(forest))
    est = forest.fixed_beta.to_numpy() * .10
    ci = forest[["beta_lower_95", "beta_upper_95"]].to_numpy().T * .10
    fig, ax = plt.subplots(figsize=(7.7, 6.3), layout="constrained")
    ax.errorbar(est, ys, xerr=[est - ci[0], ci[1] - est], fmt="o", color=BLUE, capsize=2, ms=3, elinewidth=.7)
    ax.axvline(0, color=INK, lw=.7)
    ax.set_yticks(ys, [state_label(x) for x in forest.state_id], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Log hazard ratio per 10-percentage-point increase")
    save(fig, "S06_Cox_coefficients", "Fitted cell-state coefficients on the log-hazard scale with 95% model-based intervals. The reference state has no estimated coefficient.")

    data = pd.read_csv(FORMAL / "marker_reclustered_seed0_predictions.csv").query("split == 'test'")
    summ = json.loads((FORMAL / "patient_subtype_summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    values = sorted(data.marker_reclustered_subtype.unique())
    present_km(ax, data, "survival_times", "event",
               [(f"Subtype {i}", data.marker_reclustered_subtype.eq(v), color)
                for i, (v, color) in enumerate(zip(values, (BLUE, RED)), 1)],
               f'Log-rank P = {summ["test"]["logrank_p"]:.3g}')
    save(fig, "S07_Patient_subtype_KM", "Held-out Kaplan–Meier comparison of the two exploratory cell-contribution subtypes. Shading denotes 95% confidence intervals.")

    pathways = pd.read_csv(COURSE / "实验/P8_测试亚型通路比较.csv")
    names = [s.removeprefix("heldout_").replace("_", " ").replace("TGFbeta", "TGF-beta")
             for s in pathways.pathway]
    fig, ax = plt.subplots(figsize=(6.25, 4.05), layout="constrained")
    sidebars(ax, names, pathways.rank_biserial, color=[BLUE if q < .05 else "#a5a5a5" for q in pathways.BH_q])
    ax.set_xlabel("Rank-biserial correlation (subtype 1 vs. subtype 2)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=BLUE, label="BH q < 0.05"), Patch(facecolor="#a5a5a5", label="BH q ≥ 0.05")],
              frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.01), ncol=2)
    save(fig, "S08_Subtype_pathway_comparison", "Between-subtype differences in ssGSEA pathway scores. Color reports the Benjamini–Hochberg adjusted threshold.")

    folds = pd.read_csv(COURSE / "沿用/new_state_fold_metrics.csv")
    res = pd.read_csv(COURSE / "沿用/within_lineage_resolution_sensitivity.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.35), gridspec_kw={"width_ratios": [1, 1.35]})
    for col, title, c, marker in [("test_C_index","State Cox",RED,"o"), ("original_scSurv_C_index","Original scSurv",BLUE,"s"),
                                 ("coarse_cell_type_C_index","Coarse cell type",GRAY,"^"), ("random_C_median","Random grouping","#7a5d88","D")]:
        a.plot(folds.fold, folds[col], marker=marker, ms=3, lw=.9, color=c, label=title)
    a.set(xlabel="Fold", ylabel="Test C-index")
    a.set_xticks(folds.fold)
    a.legend(frameon=False, fontsize=7)
    seq = list(dict.fromkeys(res.lineage))
    for code, name, marker, c in [("r03","Resolution 0.3","o",BLUE),("r10","Resolution 1.0","s",RED),("seed43","Seed 43","^",GRAY)]:
        d = res.loc[res.comparison.eq(code)].set_index("lineage").loc[seq]
        b.plot(range(len(seq)), d.ARI_vs_primary, lw=.9, marker=marker, color=c, ms=3, label=name)
    b.set_xticks(range(len(seq)), [LINEAGE.get(x,x) for x in seq], rotation=45, ha="right", fontsize=7)
    b.set_ylabel("Adjusted Rand index")
    b.legend(frameon=False, fontsize=7)
    panel(a, "a")
    panel(b, "b")
    fig.tight_layout()
    save(fig, "S09_Robustness", "Sensitivity checks. (a) Held-out discrimination across five folds. (b) Agreement with the primary within-lineage clustering across resolution and seed settings.")

    d = pd.read_csv(LATEST / "05_补充验证/P10_8类网页模型外部逐样本验证.csv")
    is_high = d.higher.astype(str).str.lower().eq("true")
    assert is_high.sum() == 17 and len(d) == 51
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    present_km(ax, d, "time_days", "event", [("Lower risk", ~is_high, BLUE), ("Higher risk", is_high, RED)],
               "Log-rank P = 0.146")
    save(fig, "S10_External_KM", "Frozen web model applied to 51 independent pretreatment GSE91061 patients. Group assignments use the saved TCGA training cutoff.")

    ext = COURSE / "实验/P10_GSE91061"
    d = pd.read_csv(ext / "external_patient_predictions.csv")
    assert len(d) == 51 and d.subtype.value_counts().to_dict() == {2: 39, 1: 12}
    is_high = d.high_risk.astype(str).str.lower().eq("true")
    assert is_high.sum() == 40
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.35), layout="constrained")
    present_km(a, d, "time_days", "event", [("Subtype 1", d.subtype.eq(1), BLUE), ("Subtype 2", d.subtype.eq(2), RED)],
               "Log-rank P = 0.0403")
    present_km(b, d, "time_days", "event", [("Lower risk", ~is_high, BLUE), ("Higher risk", is_high, RED)],
               "Log-rank P = 0.723")
    panel(a, "a")
    panel(b, "b")
    save(fig, "S11_External_KM", "Archived 20-state external evaluation on 51 pretreatment GSE91061 samples. (a) Fixed TCGA subtype assignment. (b) Fixed TCGA score cutoff.")


def gene_figures():
    data = pd.read_csv(LATEST / "01_患者基因风险关联/图中4位患者_关联基因.csv")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.25), sharex=True)
    for tag, ax, (code, group) in zip("abcd", axes.flat, data.groupby("patient")):
        g = pd.concat([group[group.direction.eq(d)].nsmallest(4, "rank") for d in ("positive", "negative")])
        sidebars(ax, g.gene, g.weighted_r.to_numpy())
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Weighted Pearson correlation")
        panel(ax, f"{tag}  {code}")
    fig.tight_layout(h_pad=1)
    save(fig, "S12_Patient_gene_associations", "Four TCGA test patients selected by the archived risk quantiles. Each panel shows the highest-ranked positive and negative gene associations. Patient codes match Figure 2.")

    cohort = json.loads((LATEST / "01_患者基因风险关联/cohort-gene-differences.json").read_text(encoding="utf-8"))
    table = pd.DataFrame(cohort["rows"])
    fig, ax = plt.subplots(figsize=(5.8, 3.75), layout="constrained")
    sidebars(ax, table.gene, table.difference.to_numpy())
    ax.set_xlabel(r"Mean $\log_2(1+\mathrm{CPM})$ difference (higher − lower)")
    save(fig, "S13_Two_group_gene_expression", "Supplementary two-group expression comparison. The higher risk group contains 46 patients and the lower risk group 44 patients. The figure uses the archived genes with adjusted q < 0.05.")


def finer_profiles():
    with np.load(FORMAL / "patient_risk_profiles.npz", allow_pickle=False) as arrays:
        contribution = arrays["contribution"]
        labels = arrays["state_ids"]
    assert contribution.shape == (455, 20)
    scores = contribution.sum(1)
    order = np.argsort(scores, kind="stable")
    fig, ax = plt.subplots(figsize=(8.2, 4.9), layout="constrained")
    cap = np.quantile(np.abs(contribution), .99)
    hm = ax.imshow(contribution[order].T, aspect="auto", interpolation="nearest",
                   cmap="RdBu_r", vmin=-cap, vmax=cap, rasterized=True)
    ax.set_yticks(range(len(labels)), [state_label(x) for x in labels], fontsize=7)
    ax.set_xticks([0, 99, 199, 299, 399, 454], [1, 100, 200, 300, 400, 455])
    ax.set_xlabel("Patients ranked by 20-state Cox score")
    fig.colorbar(hm, ax=ax, pad=.02, label="Contribution to risk score", extend="both")
    save(fig, "S14_Finer_state_risk_heatmap", "Sensitivity display for the archived 20-state Cox fit. Patients are sorted by the sum of the fitted state contributions.")

    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
    qs = [.1, .3, .5, .7, .9]
    sample = order[np.rint(np.array(qs) * (len(order) - 1)).astype(int)]
    scale = plt.get_cmap("tab20").colors
    pos = np.zeros(len(qs))
    neg = np.zeros(len(qs))
    for i, name in enumerate(labels):
        values = contribution[sample, i]
        ax.bar(range(len(qs)), values, bottom=np.where(values >= 0, pos, neg), width=.62, color=scale[i],
               label=state_label(name))
        pos += np.maximum(values, 0)
        neg += np.minimum(values, 0)
    ax.axhline(0, color=INK, lw=.7)
    ax.set_xticks(range(len(qs)), [f"{q:.0%}" for q in qs])
    ax.set(xlabel="Risk-score percentile of example patient", ylabel="Cell-state contribution")
    ax.legend(bbox_to_anchor=(1.015, .5), loc="center left", fontsize=5.9, frameon=False, ncol=2)
    save(fig, "S15_Example_patient_contributions", "Signed contributions for five descriptive patient examples from across the archived 20-state risk distribution.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("delivery", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    DEST = args.output
    DEST.mkdir(parents=True, exist_ok=True)
    CONTENT = args.delivery / "代码和结果"
    LATEST = CONTENT / "04_最新图表及验证"
    HEAT = LATEST / "02_细胞状态风险热图/455位患者_8类风险贡献.csv"
    COURSE = CONTENT / "07_课程和展示材料"
    SITE = CONTENT / "03_网页源码/dist"
    ARCHIVE = CONTENT / "05_黑色素瘤实验记录"
    RUN = ARCHIVE / "scsurv_paper_reproduction_20261118_corrected_100runs"
    SEED = RUN / "seed_000/attempt_01"
    CLUSTER = ARCHIVE / "聚类注释与门槛复核/GSE115978_marker聚类重跑_20261123_v2"
    FORMAL = ARCHIVE / "formal_455_marker_reclustered_20261123_v5"
    stats, result = summarize(HEAT, DEST)
    plot(stats, result, DEST)
    for ext in (".png", ".pdf"):
        (DEST / f"Risk_group_cell_state_contributions{ext}").replace(DEST / f'{NAMES["F01"]}{ext}')
    CAPTIONS[NAMES["F01"]] = FIGURE_CAPTION
    style()
    for function in (risk_heatmap, representative, baseline, cells, subtype_and_validation, gene_figures, finer_profiles):
        function()
    (DEST / "Figure_captions.md").write_text("# Figure captions\n\n" + "\n\n".join(
        f"**{name.split('_')[0]}.** {caption}" for name, caption in sorted(CAPTIONS.items())
    ) + "\n", encoding="utf-8")
    (DEST / "figure_manifest.json").write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rendered {len(CAPTIONS)} figures in PDF and PNG.", flush=True)
