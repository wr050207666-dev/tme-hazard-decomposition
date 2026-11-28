"""Check whether coarse risk profiles separate held-out survival consistently."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare_cohorts import ROOT, DIST, OUTPUT


def survival_summary(frame, labels):
    groups = [frame.loc[labels == group] for group in (0, 1)]
    p = None
    if all(len(group) for group in groups):
        left, right = groups
        p = float(logrank_test(left.time_days, right.time_days, left.event, right.event).p_value)
    return {"n": [len(group) for group in groups], "events": [int(group.event.sum()) for group in groups], "p": p}


def fit_profiles(x):
    scale = StandardScaler().fit(x)
    km = KMeans(n_clusters=2, n_init=30, random_state=42).fit(scale.transform(x))
    return lambda values: km.predict(scale.transform(values))


def evaluate_subtypes():
    old = ROOT.with_name("scSurv-main") / "outputs"
    course = ROOT / "outputs" / "TME_课程交付_20261126"
    coarse = ROOT / "outputs" / "TME_粗分和线粒体复核_20261126"
    profile = pd.read_csv(coarse / "455位患者_8类谱系比例和风险贡献.csv")
    formal = old / "formal_455_marker_reclustered_20261123_v5"
    duration = pd.read_csv(formal / "marker_reclustered_seed0_predictions.csv",
                           usecols=["sample_id", "split", "survival_times", "event"])
    duration = duration.rename(columns={"survival_times": "time_days"})
    full = profile.merge(duration, on=["sample_id", "split"], validate="one_to_one")
    assert len(full) == 455 and full.event.sum() == 219
    columns = [col for col in profile if col.startswith("broad_cox_contribution_")]
    assert len(columns) == 8
    subsets = [full[full.split == name].copy() for name in ("train", "validation", "test")]
    train, validation, test = (subset[columns].to_numpy() for subset in subsets)
    assert (len(train), len(validation), len(test)) == (275, 90, 90)

    with threadpool_limits(limits=1):
        classify = fit_profiles(train)
        validation_label, test_label = classify(validation), classify(test)
        val_summary = survival_summary(subsets[1], validation_label)
        test_summary = survival_summary(subsets[2], test_label)
        rng = np.random.default_rng(42)
        agreement = []
        for _ in range(200):
            sample = train[rng.integers(0, len(train), len(train))]
            labels = fit_profiles(sample)(test)
            agreement.append(adjusted_rand_score(test_label, labels))
    main = json.loads((course / "沿用" / "patient_subtype_summary.json").read_text())
    original = json.loads((course / "沿用" / "patient_subtype_bootstrap.json").read_text())
    cv = pd.read_csv(course / "沿用" / "new_state_fold_metrics.csv")
    rec = {"20_state": {"validation": main["validation"], "test": main["test"],
                        "fold_logrank_p": cv.subtype_logrank_p.tolist(), "bootstrap_ari": original["ARI_median"]},
           "8_group_sensitivity": {"validation": val_summary, "test": test_summary,
                                   "bootstrap_ari": np.quantile(agreement, [.025, .5, .975]).tolist(),
                                   "resamples": len(agreement),
                                   "scope": "固定八类风险贡献。仅用训练患者拟合标准化和两类 K-means，应用于两组留出患者。Bootstrap 只重抽训练组并对比测试分组。" }}
    (OUTPUT / "P8_风险亚型稳定性复核.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=True), flush=True)


def write_figures():
    font = "C:/Windows/Fonts/msyh.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "axes.unicode_minus": False})
    genes = json.loads((DIST / "cohort-gene-differences.json").read_text(encoding="utf-8"))
    data = pd.DataFrame(genes["rows"])
    fig, ax = plt.subplots(figsize=(9.1, 4.8))
    x = data.difference.to_numpy()
    ax.barh(data.gene, x, color=np.where(x > 0, "#ba5948", "#207c77"), height=.66, zorder=3)
    cap = max(np.abs(x)) + .52
    ax.set_xlim(-cap, cap)
    for g, value in zip(data.gene, x):
        ax.text(value + (.1 if value > 0 else -.1), g, f"{value:+.2f}",
                va="center", ha="left" if value > 0 else "right", fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="#80949e", lw=1)
    ax.grid(axis="x", color="#e0eaed")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"平均 $\log_2(1+\mathrm{CPM})$ 差（较高风险组减较低风险组）")
    fig.suptitle("高低风险组的基因表达差异", x=.14, ha="left", fontsize=17, fontweight="bold")
    fig.text(.14, .899, f"TCGA-SKCM 留出测试组，较高风险 {genes['higher']} 人，较低风险 {genes['lower']} 人。", size=10)
    fig.subplots_adjust(left=.16, right=.96, top=.82, bottom=.16)
    fig.savefig(OUTPUT / "高低风险组基因表达差异.png", dpi=200, facecolor="white")
    plt.close(fig)

    external = pd.read_csv(OUTPUT / "P10_8类网页模型外部逐样本验证.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for flag, color, name in ((False, "#207c77", "较低风险"), (True, "#ba5948", "较高风险")):
        frame = external[external.higher == flag]
        KaplanMeierFitter().fit(frame.time_days / 365.25, frame.event, label=f"{name}（{len(frame)} 人）").plot_survival_function(ax=ax, color=color, show_censors=True)
    ax.set(xlabel="治疗前样本对应的总生存时间（年）", ylabel="生存比例", ylim=(0, 1.04), title="GSE91061 外部队列 · 固定网页模型和 TCGA 阈值")
    ax.text(.99, .03, "log-rank P=0.1463", transform=ax.transAxes, ha="right", size=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "P10_8类网页模型外部KM.png", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    evaluate_subtypes()
    write_figures()
