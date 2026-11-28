from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import mannwhitneyu, rankdata
from statsmodels.stats.multitest import multipletests
from anndata import read_h5ad
from redraw_skcm_risk_20261126 import FORMAL, PREP, ARCHIVE, display_name

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "TME_课程交付_20261126" / "实验"
PANELS = ARCHIVE / "formal_455_document_validation_20261120" / "patient_pathway_panels.json"


def forest():
    coefficients = pd.read_csv(FORMAL / "state_abundance_cox_coefficients.csv")
    used = coefficients.loc[coefficients.fitted].sort_values("fixed_beta").copy()
    y = np.arange(len(used))
    effect = 0.1 * used.fixed_beta.to_numpy()
    low = 0.1 * used.beta_lower_95.to_numpy()
    high = 0.1 * used.beta_upper_95.to_numpy()
    assert np.isfinite([effect, low, high]).all() and (low <= effect).all() and (effect <= high).all()
    fig, ax = plt.subplots(figsize=(11.8, 9.4))
    fig.subplots_adjust(left=.30, right=.96, bottom=.16, top=.88)
    ax.errorbar(effect, y, xerr=[effect-low, high-effect], fmt="o", markersize=5,
                color="#245685", ecolor="#7097B7", capsize=3)
    ax.axvline(0, color="#667789", lw=.9, ls="--")
    ax.set_yticks(y, used.state_id.map(display_name))
    ax.set_xlabel("状态丰度增加 10 个百分点，对应的 Cox 线性分数系数")
    ax.grid(axis="x", color="#E8EDF1")
    fig.text(.07,.95,"黑色素瘤细胞状态 Cox 系数",ha="left",fontsize=19,fontweight="bold")
    fig.text(.07,.91,"455 人分析，Cox 系数由训练组拟合。点为估计值，线为模型给出的 95% 区间。", fontsize=10)
    fig.text(.07,.045,"未分配状态是参照项。图沿用已保存的惩罚 Cox 拟合区间，推断范围限于当前模型与状态分组。",fontsize=9)
    fig.savefig(OUT/"P7_20状态Cox系数森林图.png",dpi=180,facecolor="white")
    plt.close(fig)
    coefficients.assign(state_label=coefficients.state_id.map(display_name)).to_csv(
        OUT/"P7_状态系数与区间.csv",index=False,encoding="utf-8-sig")


def single_sample_enrichment(x, panels):
    # Sum the hit-minus-miss running statistic over the ranked genes.
    # Divide by gene count so the scale is comparable between samples.
    scores = np.empty((len(x), len(panels)))
    for i, row in enumerate(x):
        order = np.argsort(-row, kind="stable")
        weights = rankdata(row, method="average")[order] ** .25
        for j, mask in enumerate(panels):
            hit = mask[order]
            hit_weights = np.where(hit, weights, 0)
            running = hit_weights/hit_weights.sum() - (~hit)/(len(hit)-hit.sum())
            scores[i,j] = np.cumsum(running).mean()
    return scores


def pathways():
    bulk = read_h5ad(PREP/"bulk_annotation.h5ad")
    patients = pd.read_csv(FORMAL/"marker_reclustered_seed0_predictions.csv").set_index("sample_id")
    assert bulk.obs_names.equals(patients.index) and bulk.var_names.is_unique
    genes = bulk.var_names.to_numpy()
    order = np.argsort(genes,kind="stable")
    genes = genes[order]
    x = bulk.X[:,order].toarray()
    assert np.all(np.isfinite(x))
    panels = json.loads(PANELS.read_text(encoding="utf-8"))["panels"]
    masks = [np.isin(genes,gene_list) for gene_list in panels.values()]
    assert all(2<=mask.sum()<len(genes) for mask in masks), dict(zip(panels,[int(m.sum()) for m in masks]))
    scores = pd.DataFrame(single_sample_enrichment(x,masks),index=patients.index,columns=panels)
    assert np.isfinite(scores.values).all()
    result = []
    test = patients.split.eq("test")
    group = patients.marker_reclustered_subtype.astype(str)
    assert int(test.sum())==90 and set(group[test])=={"1","2"}
    for j, name in enumerate(panels):
        first=scores.loc[test & group.eq("1"),name]
        second=scores.loc[test & group.eq("2"),name]
        stat,p = mannwhitneyu(first,second,alternative="two-sided")
        result.append(dict(pathway=name,genes_available=int(masks[j].sum()),genes_in_panel=len(panels[name]),
                           S1_n=len(first),S2_n=len(second),S1_median=first.median(),S2_median=second.median(),
                           rank_biserial=2*stat/(len(first)*len(second))-1,p=p))
    stats = pd.DataFrame(result)
    stats["BH_q"] = multipletests(stats.p,method="fdr_bh")[1]
    scores.join(patients[["split","marker_reclustered_subtype"]]).to_csv(
        OUT/"P8_455人ssGSEA分数.csv",encoding="utf-8-sig")
    stats.to_csv(OUT/"P8_测试亚型通路比较.csv",index=False,encoding="utf-8-sig")
    ordered=stats.sort_values("rank_biserial")
    fig,ax=plt.subplots(figsize=(11, max(5.5,1.8+.42*len(ordered))))
    fig.subplots_adjust(left=.26,right=.94,top=.85,bottom=.19)
    y=np.arange(len(ordered))
    ax.axvline(0,color="#75899A",lw=1)
    ax.scatter(ordered.rank_biserial,y,c=np.where(ordered.BH_q<.05,"#A73857","#6B849A"),s=46,zorder=3)
    ax.set_yticks(y,[n.removeprefix("heldout_") for n in ordered.pathway])
    ax.set_xlim(-1,1)
    ax.grid(axis="x",color="#E8EDF1")
    ax.set_xlabel("秩二列相关效应量（正值表示 S1 的通路评分更高）")
    fig.text(.065,.95,"两种患者风险亚型的通路比较",fontsize=19,fontweight="bold")
    fig.text(.065,.90,"固定原先分型，使用 90 位测试组患者的 ssGSEA 分数。",fontsize=11)
    fig.text(.065,.05,"酒红点为 BH 校正 q < 0.05。图示为队列内统计关联。",fontsize=10)
    fig.savefig(OUT/"P8_亚型ssGSEA通路比较.png",dpi=180,facecolor="white")
    plt.close(fig)
    print(stats[["pathway","genes_available","S1_n","S2_n","rank_biserial","BH_q"]].to_string(index=False))
    (OUT/"P8_通路方法与核验.json").write_text(json.dumps({
        "method":"ssGSEA weighted empirical CDF; exponent 0.25; per-sample ranks; sum of running statistic divided by total genes; no cohort scaling",
        "inputs":{"expression":str(PREP/"bulk_annotation.h5ad"),"labels":str(FORMAL/"marker_reclustered_seed0_predictions.csv"),"pathways":str(PANELS)},
        "ties":"Average ranks; stable tie order by gene name, fixed across samples.",
        "inference":"Two-sided Mann–Whitney across predefined subtypes in test patients; BH across all tested panels.",
        "test_patients":int(test.sum()), "panels":len(stats), "q_lt_0_05":int((stats.BH_q<.05).sum())
    },indent=2),encoding="utf-8")


if __name__=="__main__":
    font = r"C:\Windows\Fonts\msyh.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/"P7_状态系数与区间.csv").exists():
        forest()
    pathways()

