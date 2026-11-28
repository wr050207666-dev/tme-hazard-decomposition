"""Plot held-out patients' cell-state contributions by training-defined risk group."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


STATE_LABELS = {
    "肿瘤细胞": "Tumor cells",
    "T 细胞": "T cells",
    "B 细胞": "B cells",
    "巨噬细胞": "Macrophages",
    "成纤维细胞": "Fibroblasts",
    "血管内皮细胞": "Endothelial cells",
    "NK 细胞": "NK cells",
    "未归类细胞": "Unassigned (reference)",
}
GROUPS = ["Low", "Intermediate", "High"]
COLORS = ["#286B9B", "#757575", "#B35034"]
STATE_COLORS = ["#A84228", "#21679A", "#764694", "#39765E", "#996609", "#2B8798", "#A9437A", "#696969"]
STATE_MARKERS = ["o", "s", "^", "v", "D", "P", "X", "h"]
NAME = "Risk_group_cell_state_contributions"
RESAMPLES = 2000
FIGURE_CAPTION = (
    "Mean cell-category contributions across the held-out low-, intermediate-, and high-risk groups. "
    "Points show the mean signed contribution for each cell category. "
    "Whiskers show 95% patient-bootstrap intervals. "
    "A patient's Cox score is the sum of their cell-category contributions. "
    "Risk cutoffs were set at the two tertiles of the training-cohort Cox scores and are rounded to four decimal places. "
    "The unassigned category is the zero-coefficient reference."
)


def summarize(source, output):
    table = pd.read_csv(source)
    assert table["患者代号"].is_unique
    assert table["数据划分"].value_counts().to_dict() == {"train": 275, "test": 90, "validation": 90}
    assert np.allclose(table[list(STATE_LABELS)].sum(axis=1), table["Cox风险评分"], atol=1e-10, rtol=0)
    low, high = table.loc[table["数据划分"].eq("train"), "Cox风险评分"].quantile([1/3, 2/3])
    assert low < high
    test = table.loc[table["数据划分"].eq("test")].copy()
    test["group"] = pd.cut(test["Cox风险评分"], [-np.inf, low, high, np.inf],
                           labels=GROUPS, right=False)
    rng = np.random.default_rng(20261127)
    rows = []
    groups = {}
    for group, block in test.groupby("group", observed=True, sort=False):
        contributions = block[list(STATE_LABELS)].to_numpy()
        mean = contributions.mean(axis=0)
        average_score = block["Cox风险评分"].mean()
        np.testing.assert_allclose(mean.sum(), average_score, atol=1e-10, rtol=0)
        sample = rng.integers(0, len(block), (RESAMPLES, len(block)))
        ci = np.quantile(contributions[sample].mean(axis=1), [.025, .975], axis=0)
        groups[group] = {"n": len(block), "mean_risk_score": float(average_score)}
        for i, label in enumerate(STATE_LABELS.values()):
            rows.append({"group": group, "n": len(block), "cell_category": label,
                         "mean_contribution": mean[i], "ci95_lower": ci[0, i], "ci95_upper": ci[1, i]})
    assert set(groups) == set(GROUPS) and sum(item["n"] for item in groups.values()) == 90
    stats = pd.DataFrame(rows)
    stats.to_csv(output / f"{NAME}.csv", index=False, encoding="utf-8-sig")
    test = test.rename(columns={"患者代号": "patient", "Cox风险评分": "risk_score", **STATE_LABELS})
    test[["patient", "group", "risk_score", *STATE_LABELS.values()]].to_csv(
        output / "Risk_group_patient_contributions.csv", index=False, encoding="utf-8-sig")
    result = {"training_n": 275, "test_n": 90, "cutoffs": [float(low), float(high)],
              "group_summary": groups, "bootstrap_resamples": RESAMPLES,
              "method": "Training score tertiles define cutoffs. The held-out scores use the archived eight-category Cox fit. Points show mean signed contributions within each group. Whiskers are percentile intervals from resampling patients within each group with fixed scores and group assignments."}
    (output / f"{NAME}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return stats, result


def plot(stats, result, output):
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.linewidth": .7,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(7.45, 4.1))
    fig.subplots_adjust(left=.142, right=.71, bottom=.205, top=.96)
    x = np.arange(len(GROUPS))
    ax.axhline(0, color="#545454", linewidth=.75, zorder=1)
    for boundary in (.5, 1.5):
        ax.axvline(boundary, color="#e7e7e7", linewidth=.7, zorder=0)
    center = (len(STATE_LABELS) - 1) / 2
    for i, (category, color, marker) in enumerate(zip(STATE_LABELS.values(), STATE_COLORS, STATE_MARKERS)):
        rows = stats[stats.cell_category.eq(category)].set_index("group").loc[GROUPS]
        values = rows.mean_contribution.to_numpy()
        error = np.maximum(0, np.vstack([values - rows.ci95_lower.to_numpy(),
                                         rows.ci95_upper.to_numpy() - values]))
        ax.errorbar(x + (i - center) * .086, values, yerr=error, fmt=marker, ms=4.3,
                    color=color, elinewidth=.75, capsize=2, capthick=.68, mew=.35, mec="white",
                    linestyle="none", zorder=3)
    low, high = result["cutoffs"]
    labels = [f"Low\nScore < {low:.4f}", f"Intermediate\n{low:.4f} ≤ score < {high:.4f}",
              f"High\nScore ≥ {high:.4f}"]
    ax.set_xticks(x, labels, fontsize=8.1)
    ax.set(xlim=(-.52, 2.52), xlabel="Patient risk group",
           ylabel="Mean contribution to the Cox risk score")
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", length=3)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5, label=label)
               for label, color, marker in zip(STATE_LABELS.values(), STATE_COLORS, STATE_MARKERS)]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.045, .5), frameon=False, fontsize=8.1, handletextpad=.5)
    fig.savefig(output / f"{NAME}.pdf")
    fig.savefig(output / f"{NAME}.png", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("contribution_csv", type=Path)
    cli.add_argument("output_dir", type=Path)
    options = cli.parse_args()
    options.output_dir.mkdir(exist_ok=True, parents=True)
    summaries, metadata = summarize(options.contribution_csv, options.output_dir)
    plot(summaries, metadata, options.output_dir)
    print(json.dumps(metadata, ensure_ascii=False))
