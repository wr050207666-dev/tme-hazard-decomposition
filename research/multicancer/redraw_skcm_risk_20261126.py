from pathlib import Path
import hashlib
import json
import os
import shutil
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from anndata import read_h5ad
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OLD = ROOT.with_name("scSurv-main")
ARCHIVE = OLD / "outputs"
FORMAL = ARCHIVE / "formal_455_marker_reclustered_20261123_v5"
PREP = ARCHIVE / "data_preparation_paper_20261118_corrected"
RUN = ARCHIVE / "scsurv_paper_reproduction_20261118_corrected_100runs" / "seed_000" / "attempt_01"
OUT = ROOT / "outputs" / "SKCM_风险图谱修订_20261126"
GENE_FIG = "05_患者基因与模型风险关联.png"
HEAT_FIG = "06_患者与细胞状态风险贡献热图.png"
LINEAGE = {
    "B.cell": "B 细胞", "CAF": "癌相关成纤维细胞", "Endo.": "内皮细胞",
    "Macrophage": "巨噬细胞", "Mal": "黑色素瘤细胞", "NK": "NK 细胞",
    "T.CD4": "CD4 T 细胞", "T.CD8": "CD8 T 细胞", "T.cell": "T 细胞",
    "Undefined": "未分配",
}
PROGRAM = {
    "B_lineage": "B 系标志候选", "unresolved": "未细分",
    "T_dysfunction_candidate": "功能障碍候选", "T_memory_stemlike_candidate": "记忆样候选",
    "cytotoxic_program": "细胞毒程序候选",
}
MIN_DETECTION = 0.05
TOP_EACH_DIRECTION = 5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest_stream(stream)


def digest_stream(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def display_name(state):
    lineage, program = state.split("__")
    if lineage == "Undefined":
        return "未分配（模型参照）"
    return f"{LINEAGE[lineage]} · {PROGRAM[program]}"


def figure_text(fig, title, subtitle, caption, bottom=.035):
    fig.suptitle(title, x=.07, y=.98, ha="left", fontsize=23, fontweight="bold", color="#162A42")
    fig.text(.071, .926, subtitle, fontsize=11, color="#405165")
    fig.text(.071, bottom, caption, fontsize=10, color="#405165")


def get_state_fit():
    with np.load(FORMAL / "patient_risk_profiles.npz", allow_pickle=False) as source:
        pids, states, abundance, contribution = (source[s] for s in (
            "patient_ids", "state_ids", "abundance", "contribution"))
    labels = [display_name(state) for state in states]
    coeff = pd.read_csv(FORMAL / "state_abundance_cox_coefficients.csv").set_index("state_id").loc[states]
    beta = coeff.fixed_beta.to_numpy()
    assert len(pids) == len(set(pids)) == 455 and len(states) == len(set(labels)) == 20
    assert coeff.reference_state.sum() == 1 and np.all(beta[coeff.reference_state] == 0)
    # Archived softmax weights were calculated in float32.
    np.testing.assert_allclose(abundance.sum(axis=1), 1, rtol=0, atol=5e-6)
    np.testing.assert_allclose(contribution, abundance * beta, rtol=0, atol=1e-10)
    risk = contribution.sum(axis=1)
    saved = pd.read_json(FORMAL / "patient_predictions.json", orient="table").loc[pids]
    np.testing.assert_allclose(saved.risk_full_reference, risk, rtol=0, atol=1e-10)
    test_order = np.flatnonzero(saved.split.to_numpy() == "test")
    test_order = test_order[np.argsort(risk[test_order], kind="stable")]
    quantiles = [.1, .35, .65, .9]
    examples = test_order[np.rint(np.array(quantiles) * (len(test_order) - 1)).astype(int)]
    return pids, states, labels, beta, abundance, contribution, risk, saved, examples, quantiles


def get_weights(pids, states, beta, abundance):
    # Use the exact archived inference helper because the model files come from that run.
    sys.path.insert(0, str(OLD / "scripts"))
    from explore_historical_423_20261118 import full_reference_weights
    torch.set_num_threads(2)
    single = read_h5ad(PREP / "single_cell_model_counts.h5ad")
    bulk = read_h5ad(PREP / "bulk_model_counts.h5ad")
    patients = pd.read_csv(RUN / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    assert np.array_equal(patients.index, pids)
    assert np.array_equal(bulk.obs_names, pids) and single.var_names.equals(bulk.var_names)
    cell_states = pd.read_csv(FORMAL / "cell_state_assignments.csv", usecols=["cell_id","state_r06"]).set_index("cell_id")
    assert single.obs_names.is_unique and cell_states.index.is_unique
    assert set(single.obs_names) == set(cell_states.index)
    cell_state = pd.Categorical(cell_states.loc[single.obs_names].state_r06, categories=states).codes
    assert (cell_state >= 0).all()
    weights, neural_beta = full_reference_weights(RUN, single, patients)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=5e-6)
    recomputed = weights @ np.eye(len(states), dtype=np.float64)[cell_state]
    np.testing.assert_allclose(recomputed, abundance, atol=1e-6, rtol=0)
    neural_saved = pd.read_csv(FORMAL / "marker_reclustered_seed0_predictions.csv", index_col="sample_id").loc[pids]
    np.testing.assert_allclose(weights @ neural_beta, neural_saved.original_scSurv_full_reference, atol=1e-6, rtol=0)
    normalized = weights / weights.sum(axis=1, keepdims=True)
    return single, bulk, normalized, beta[cell_state], float(np.max(np.abs(recomputed-abundance)))


def gene_associations(single, bulk, weights, beta, pids):
    # Weighted Pearson per patient over the 7,186 reference cells.
    libraries = np.asarray(single.X.sum(axis=1)).ravel()
    assert (libraries > 0).all()
    scaled = (10000.0 / libraries).astype("float32")
    weighted_mean_beta = weights @ beta
    centered_beta = (beta[None, :] - weighted_mean_beta[:, None]) * weights
    variance_beta = weights @ (beta**2) - weighted_mean_beta**2
    assert (variance_beta > 0).all()
    W = weights.astype("float32")
    WB = centered_beta.astype("float32")
    genes = single.var_names.to_numpy()
    correlations = np.full((len(pids), len(genes)), np.nan)
    detection = np.zeros_like(correlations, dtype="float32")
    for start in range(0, len(genes), 192):
        block = slice(start, start + 192)
        raw = single.X[:, block].toarray().astype("float32")
        expressed = raw > 0
        measured = bulk.X[:, block].toarray() > 0
        x = np.log1p(raw * scaled[:, None])
        expected = W @ x
        var = np.maximum(W @ (x*x) - expected**2, 0)
        cov = WB @ x
        denominator = np.sqrt(variance_beta[:, None] * var)
        weight_detected = W @ expressed.astype("float32")
        detection[:, block] = weight_detected
        eligible = measured & (weight_detected >= MIN_DETECTION) & (denominator > 1e-5)
        correlations[:, block] = np.divide(cov, denominator, out=np.full_like(denominator, np.nan), where=eligible)
    assert np.nanmax(np.abs(correlations)) <= 1.00001
    rows = []
    for i, patient in enumerate(pids):
        r = correlations[i]
        for sign in (1, -1):
            eligible = np.flatnonzero(np.isfinite(r) & (sign*r > 0))
            top = sorted(eligible, key=lambda g: (-sign*r[g], genes[g]))[:TOP_EACH_DIRECTION]
            for rank, g in enumerate(top, 1):
                expression = float(bulk.X[i,g])
                assert expression > 0
                rows.append({"patient_id":patient,"gene":genes[g],"weighted_r":r[g],
                             "direction":"positive" if sign>0 else "negative","rank":rank,
                             "weighted_detection":float(detection[i,g]),"patient_bulk_raw_count":expression})
    result = pd.DataFrame(rows)
    assert result.patient_id.nunique() == len(pids)
    for i in (0, len(pids)//2, len(pids)-1):
        item = result.loc[result.patient_id == pids[i]].iloc[0]
        g = single.var_names.get_loc(item.gene)
        x = np.log1p(single.X[:,g].toarray().ravel().astype(float)*scaled)
        x -= np.dot(weights[i], x)
        beta_centered = beta - weighted_mean_beta[i]
        expected = np.dot(weights[i], x*beta_centered) / np.sqrt(np.dot(weights[i], x*x)*variance_beta[i])
        np.testing.assert_allclose(expected, item.weighted_r, atol=2e-5)
    return result


def plot_gene(table, pids, examples, quantiles, risk):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    fig.subplots_adjust(left=.17, right=.965, top=.855, bottom=.145, hspace=.45, wspace=.46)
    for example, (ax, index, quantile) in enumerate(zip(axes.flat, examples, quantiles), start=1):
        sample = table.loc[table.patient_id == pids[index]]
        sample = pd.concat([sample.loc[sample.direction=="positive"].head(4),
                            sample.loc[sample.direction=="negative"].head(4)])
        r = sample.weighted_r.to_numpy()
        y = np.arange(len(sample))
        ax.barh(y, r, height=.67, color=np.where(r>0,"#BE4451","#336C9B"), zorder=3)
        for row, value in zip(y, r):
            pad = .035 if value > 0 else -.035
            ax.text(value+pad, row, f"{value:+.2f}", va="center",
                    ha="left" if value>0 else "right", fontsize=9, color="#405165")
        ax.set_yticks(y, sample.gene)
        ax.invert_yaxis()
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_title(f"{example}  {pids[index]}  ·  测试组风险第 {quantile*100:.0f} 百分位\n状态 Cox 分数 {risk[index]:.3f}",
                     loc="left", fontsize=11, pad=9, linespacing=1.4)
        ax.axvline(0, color="#526175", linewidth=.8)
        ax.grid(axis="x", color="#E2E8F0", linewidth=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
    fig.supxlabel("患者权重下的基因表达与细胞状态风险系数的相关系数 r", fontsize=11, y=.08)
    figure_text(fig,"黑色素瘤患者的基因与模型风险关联",
                "4 位测试组患者按风险分位选取。每位显示 4 个正向和 4 个负向关联靠前的基因。",
                "红色与较高的状态风险系数相关，蓝色与较低的系数相关。候选基因在对应患者的 bulk 样本中均检出。\n相关系数描述模型推断下的表达关联，单个基因的因果作用和风险贡献量需另行验证。", bottom=.022)
    fig.savefig(OUT / GENE_FIG, dpi=190, facecolor="white")
    plt.close(fig)


def plot_heat(pids, labels, contribution, risk, examples):
    order = np.argsort(risk, kind="stable")
    cap = float(np.quantile(np.abs(contribution), .99))
    visible = contribution[order].T
    fig, ax = plt.subplots(figsize=(15.7, 9.6))
    fig.subplots_adjust(left=.242, right=.87, bottom=.158, top=.873)
    image = ax.imshow(visible, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-cap, vmax=cap)
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=10)
    ax.tick_params(axis="y", length=0, pad=8)
    positions = [0,99,199,299,399,len(pids)-1]
    ax.set_xticks(positions, [str(i+1) for i in positions])
    ax.set_xlabel("455 位患者，按细胞状态贡献加总后的模型风险从低到高排序", labelpad=11)
    for j, index in enumerate(examples, 1):
        column = np.flatnonzero(order==index)[0]
        ax.plot(column, 1.008, transform=ax.get_xaxis_transform(), marker="v", color="#263E58", clip_on=False, ms=4)
        ax.text(column,1.025,str(j),transform=ax.get_xaxis_transform(),ha="center",va="bottom",fontsize=9,color="#263E58")
    bar = fig.colorbar(image, ax=ax, fraction=.037, pad=.025, extend="both")
    bar.set_label("对 Cox 线性风险分数的贡献", labelpad=12)
    figure_text(fig,"黑色素瘤患者的细胞状态风险贡献",
                "每格为该患者的状态丰度 × 状态 Cox 系数。红色推高分数，蓝色拉低分数。",
                f"标记 1–4 对应基因图中的 4 位示例患者。发散色标以 0 为中心，显示范围为 ±{cap:.3f}（绝对贡献第 99 百分位）。\n所有贡献均保存为原始值。‘未分配’是模型参照项，按此模型设定贡献为 0。", bottom=.042)
    fig.savefig(OUT / HEAT_FIG, dpi=190, facecolor="white")
    plt.close(fig)
    return order, cap


def main():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    assert read_json(FORMAL/"run_status.json")["status"] == "complete"
    source_hashes = read_json(FORMAL / "run_manifest.json")["created_from"]
    for relative, checksum in source_hashes.items():
        assert sha(OLD / relative)==checksum, relative
    pids, states, labels, beta, abundance, contribution, risk, saved, examples, q = get_state_fit()
    single, bulk, weights, beta_by_cell, weight_error = get_weights(pids, states, beta, abundance)
    print("Verified patient and gene order, source hashes, frozen weights and state additivity.",flush=True)
    with threadpool_limits(limits=2):
        genes = gene_associations(single, bulk, weights, beta_by_cell, pids)
    OUT.mkdir(parents=True, exist_ok=True)
    genes.to_csv(OUT/"患者基因风险关联_各方向前5.csv",index=False,encoding="utf-8-sig")
    plot_gene(genes,pids,examples,q,risk)
    order, cap = plot_heat(pids,labels,contribution,risk,examples)
    plotted = pd.DataFrame(contribution[order], columns=labels, index=pids[order])
    plotted.insert(0,"Cox线性风险分数",risk[order])
    plotted.insert(0,"数据划分",saved.split.to_numpy()[order])
    plotted.to_csv(OUT/"455位患者20状态风险贡献.csv",index_label="TCGA样本编号",encoding="utf-8-sig")
    support = OUT/"沿用结果"
    support.mkdir(exist_ok=True)
    files = [
        FORMAL/"state_abundance_cox_coefficients.csv",
        FORMAL/"reaggregation_validation.json",
        FORMAL/"patient_subtype_summary.json",
        FORMAL/"five_fold_new_state_analysis"/"new_state_fold_metrics.csv",
        FORMAL/"fig"/"05_subtype_survival.png",
        ARCHIVE/"end"/"当前最终结果_20261123"/"12张PNG原图"/"01_scSurv_100次复现_Cindex_AUC.png",
    ]
    for file in files:
        copied=shutil.copy2(file,support/file.name)
        assert sha(Path(copied)) == sha(file)
    audit = {
        "scope":"455-patient formal SKCM, 7,186 GSE115978 reference cells, seed 0, 20 revised states",
        "state_heatmap":"Saved signed H(p,k)=A(p,k)*beta(k), no row normalization.",
        "heatmap_color_cap":cap,
        "heatmap_cells_beyond_cap":int((np.abs(contribution)>cap).sum()),
        "gene_criterion":"Patient-weighted Pearson across the reference cells, expression vs fitted fixed state coefficient. Gene expression is log1p per 10,000 counts across the model genes. Bulk raw count > 0, and at least 5% of the patient's reference weight detects the gene.",
        "examples":[{"patient_id":str(pids[i]),"test_score_quantile":quantile,"risk":float(risk[i])} for i,quantile in zip(examples,q)],
        "max_contribution_formula_error":float(np.max(np.abs(contribution-abundance*beta))),
        "max_saved_risk_error":float(np.max(np.abs(risk-saved.risk_full_reference))),
        "max_abundance_sum_error":float(np.max(np.abs(abundance.sum(axis=1)-1))),
        "max_recreated_state_abundance_error":weight_error,
        "gene_table_rows":len(genes),
        "source_checksums_verified":source_hashes,
        "carried_forward":[str(f.relative_to(OLD)) for f in files],
    }
    (OUT/"核对记录.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Finished both plots, {len(genes)} gene associations, {len(files)} verified archived artifacts.",flush=True)
    for i in examples:
        print(str(pids[i]), genes.loc[genes.patient_id==pids[i],["gene","weighted_r"]].groupby(genes.direction).head(1).to_dict("records"),flush=True)


if __name__=="__main__":
    main()

