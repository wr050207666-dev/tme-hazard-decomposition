from pathlib import Path
import csv
import hashlib
import json
import shutil
from html import escape

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO = Path(__file__).resolve().parent
OLD = REPO.parent / "scSurv-main" / "outputs"
NEW = REPO / "outputs"
OUT = NEW / "TME_课程交付_20261126"
V5 = OLD / "formal_455_marker_reclustered_20261123_v5"
BASELINE = OLD / "scsurv_paper_reproduction_20261118_corrected_100runs"
FORMAL = OLD / "formal_455_document_validation_20261120"
PREP = OLD / "data_preparation_paper_20261118_corrected"
CLUSTERS = OLD / "end" / "GSE115978_marker聚类重跑_20261123_v2"
REDRAW = NEW / "SKCM_风险图谱修订_20261126"
EXTERNAL = OUT / "实验" / "P10_GSE91061"
LESSONS = Path.home() / "Documents" / "ChatGPT" / "scSurv-main" / "output"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_text(path, content):
    path.write_text(content.strip() + "\n", encoding="utf-8")


def copy_results():
    entries = [
        (PREP, ["preparation_manifest.json", "saved_data_verification.json", "marker_sets.json",
                "marker_coverage.json", "independent_raw_source_verification.json", "model_gene_order.csv"]),
        (BASELINE, ["repetition_summary.json", "all_repetition_metrics.csv", "repetition_Cindex_AUC.png"]),
        (BASELINE / "seed_000" / "attempt_01",
         ["cell_split.json", "patient_split.json", "three_stage_training_curves.png", "training_history.csv",
          "baseline_KM.png", "survival_metrics.json", "stage_training_summary.json"]),
        (FORMAL, ["formal_document_acceptance_20261120.json"]),
        (CLUSTERS, ["cluster_marker_based_names.csv", "within_lineage_cluster_top50_markers.csv",
                    "within_lineage_resolution_sensitivity.csv", "cluster_marker_sample_paired_evidence.json"]),
        (CLUSTERS / "fig", ["01_global_recluster_and_marker_relabel.png",
                            "02_marker_panel_scores_by_reclustered_state.png"]),
        (V5, ["cell_state_assignments.csv", "state_counts.json", "state_abundance_cox_coefficients.csv",
               "risk_aggregation_checks.json", "reaggregation_validation.json",
               "patient_subtype_summary.json", "patient_subtype_bootstrap.json",
               "clinical_adjustment_summary.json", "state_abundance_cox_ph_test.csv",
               "TCGA_Tmarker基因表达排序.csv", "TCGA_Tmarker与推断T细胞权重相关.csv",
               "tcga_t_marker_check_scope.json"]),
        (V5 / "fig", ["04_individual_risk_contributions.png", "05_subtype_survival.png"]),
        (V5 / "five_fold_new_state_analysis", ["new_state_fold_metrics.csv", "summary.json"]),
        (REDRAW, ["05_患者基因与模型风险关联.png", "06_患者与细胞状态风险贡献热图.png",
                  "455位患者20状态风险贡献.csv", "患者基因风险关联_各方向前5.csv", "核对记录.json"]),
        (OLD / "mitochondrial_data_search_20261118", ["线粒体数据来源与实验排期.md"]),
    ]
    dest = OUT / "沿用"
    dest.mkdir(exist_ok=True)
    records = []
    for directory, names in entries:
        for name in names:
            source = directory / name
            target = dest / name
            shutil.copy2(source, target)
            source_bytes = source.read_bytes()
            checksum = hashlib.sha256(source_bytes).hexdigest()
            if target.read_bytes() != source_bytes:
                raise RuntimeError(f"Copy did not verify: {source}")
            records.append({"source": str(source), "copy": str(target.relative_to(OUT)), "sha256": checksum})
    write_text(OUT / "沿用文件来源及校验.json", json.dumps(records, indent=2, ensure_ascii=False))
    return len(records)


def prototype():
    archive = np.load(V5 / "patient_risk_profiles.npz", allow_pickle=True)
    ids = archive["state_ids"].astype(str).tolist()
    abundance = archive["abundance"]
    cof = pd.read_csv(V5 / "state_abundance_cox_coefficients.csv").set_index("state_id")
    beta = cof.loc[ids, "fixed_beta"].to_numpy()
    error = np.max(np.abs(abundance * beta - archive["contribution"]))
    assert len(ids) == 20 and np.max(np.abs(abundance.sum(axis=1) - 1)) < 1e-5 and error < 1e-10
    scores = archive["contribution"].sum(axis=1)
    indices = np.argsort(scores)[[len(scores)//10, len(scores)//2, 9*len(scores)//10]]
    examples = abundance[indices].tolist()
    with (OUT / "原型_20状态比例示例.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["state_id", "abundance"])
        writer.writerows(zip(ids, examples[0]))
    payload = json.dumps({"ids": ids, "beta": beta.tolist(), "examples": examples})
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黑色素瘤细胞状态风险图谱</title>
<style>
body{background:#f5f8fa;color:#182c3e;font:16px/1.55 'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:30px 20px}
h1{font-size:32px;margin-bottom:8px} p{max-width:820px}
section{background:white;border:1px solid #d7e1e7;border-radius:12px;padding:20px;margin-top:20px}
label,button,select{font:inherit} button,select{padding:6px 12px;margin:4px 8px 6px 0}
textarea{width:100%;box-sizing:border-box;height:110px;font:13px monospace} 
.row{display:grid;grid-template-columns:minmax(110px,2fr) minmax(140px,3fr) 105px;gap:8px;align-items:center;margin:6px 0}
.track{background:#eef3f6;height:15px;position:relative;border-radius:2px}
.track:after{content:'';position:absolute;left:50%;height:100%;border-left:1px solid #657685}
.bar{position:absolute;height:100%;border-radius:2px}
#score{font-size:22px;font-weight:bold} #error{color:#9b2428} small{display:block;margin-top:14px}
</style>
<main><h1>黑色素瘤细胞状态风险图谱</h1>
<p>选一个匿名研究示例，或粘贴同一模型输出的 20 个状态比例。每个状态的贡献等于比例乘以该状态的 Cox 系数。研究演示仅用于解释模型分数。</p>
<section><label for="case">匿名患者示例</label>
<select id="case"><option value="0">较低模型分数</option><option value="1">中间模型分数</option><option value="2">较高模型分数</option></select>
<details><summary>填写自己的状态比例</summary>
<p>输入两列 CSV，第一列是状态名，第二列是比例。可用 <a href="原型_20状态比例示例.csv" download>CSV 示例</a>替换数值。</p>
<textarea id="input" aria-label="状态比例 CSV"></textarea>
<button id="calculate">计算风险图谱</button><p id="error" role="alert"></p>
</details></section>
<section><div id="score"></div><p>左侧为负向贡献，右侧为正向贡献。每个状态右侧的数值与图条对应。</p>
<div id="bars"></div><small>同一参考状态和系数下可以比较示例。分数是 Cox 模型的线性预测量。</small></section>
</main><script>
const model = PAYLOAD;
const byId = id => document.getElementById(id);
function draw(weights) {
 const contributions = weights.map((value, i) => value * model.beta[i]);
 const total = contributions.reduce((sum, value) => sum + value, 0);
 const scale = Math.max(...contributions.map(Math.abs), 1e-10);
 byId('score').textContent = '模型风险分数  ' + total.toFixed(4);
 byId('bars').replaceChildren();
 contributions.forEach((value, i) => {
   const row = document.createElement('div');
   row.className = 'row';
   const name = document.createElement('span');
   name.textContent = model.ids[i].replace('__', ' · ').replaceAll('_', ' ');
   const track = document.createElement('div');
   track.className = 'track';
   const bar = document.createElement('div');
   bar.className = 'bar';
   const width = Math.abs(value) / scale * 50;
   bar.style.width = width + '%';
   bar.style.left = (value < 0 ? 50 - width : 50) + '%';
   bar.style.background = value < 0 ? '#157e90' : '#c24930';
   track.append(bar);
   const number = document.createElement('span');
   number.textContent = (value > 0 ? '+' : '') + value.toFixed(4);
   row.append(name, track, number);
   byId('bars').append(row);
 });
}
function populate() {
 const selected = model.examples[Number(byId('case').value)];
 byId('input').value = ['state_id,abundance', ...model.ids.map((id, i) => id + ',' + selected[i])].join('\u005cn');
 byId('error').textContent = '';
 draw(selected);
}
byId('case').addEventListener('change', populate);
byId('calculate').addEventListener('click', () => {
 try {
   const rows = byId('input').value.trim().split(/\u005cr?\u005cn/).map(row => row.split(',').map(cell => cell.trim()));
   if (rows[0]?.[0] === 'state_id') rows.shift();
   const values = new Map(rows);
   const weights = model.ids.map(id => Number(values.get(id)));
   if (rows.length !== 20 || values.size !== 20 ||
       rows.some(row => row.length !== 2 || !row[1]) ||
       weights.some(value => !Number.isFinite(value) || value < 0 || value > 1)) {
     throw new Error('请为 20 个状态各填一行，名称与示例一致，比例须在 0 到 1 之间。');
   }
   if (Math.abs(weights.reduce((sum, value) => sum + value, 0) - 1) > 0.00001) {
     throw new Error('20 个状态的比例加起来应接近 1。');
   }
   byId('error').textContent = '';
   draw(weights);
 } catch (error) {
   byId('error').textContent = error.message;
 }
});
populate();
</script></html>"""
    write_text(OUT / "患者风险图谱原型.html", page.replace("PAYLOAD", payload).replace(
        "join('\n')", r"join('\n')").replace("/\r?\n/", r"/\r?\n/"))
    return float(error)


def notebook():
    sections = [
        ("P1–P2 数据和质控",
         "打开数据清单和实际输入核验。计数矩阵的行是细胞或样本，列是同序基因。单细胞的线粒体比例缺失仍待补。",
         """print(json.load(open(root/'沿用'/'saved_data_verification.json', encoding='utf-8-sig')))
print(pd.read_csv(root/'沿用'/'model_gene_order.csv').head())"""),
        ("P3–P4 三步训练和生存评估",
         "先核对细胞和患者的分组清单，然后查看训练曲线、测试指标和训练组阈值下的生存图。",
         """for name in ('cell_split.json','patient_split.json','stage_training_summary.json'):
    data=json.load(open(root/'沿用'/name, encoding='utf-8-sig'))
    print(name, {k: len(v) if isinstance(v,list) else str(v)[:100] for k,v in data.items()} if isinstance(data,dict) else len(data))
print(pd.read_csv(root/'沿用'/'training_history.csv').head())
print(json.load(open(root/'沿用'/'repetition_summary.json', encoding='utf-8-sig')))"""),
        ("P5–P6 聚类和注释",
         "先看 UMAP，再从 marker 表找一个表达支持明确的簇和一个证据不足的簇，分别解释。TCGA 的 bulk 只能提供样本级支持。",
         """for filename in ('cluster_marker_based_names.csv','within_lineage_cluster_top50_markers.csv',
                 'within_lineage_resolution_sensitivity.csv','TCGA_Tmarker与推断T细胞权重相关.csv'):
    print(filename,pd.read_csv(root/'沿用'/filename).head(),sep='\\n')"""),
        ("P7 风险分解",
         "载入已经保存的比例和 Cox 系数，核对每格乘积和每位患者的总分。",
         f"""archive=np.load(Path({str(V5 / 'patient_risk_profiles.npz')!r}),allow_pickle=True)
beta=pd.read_csv(root/'沿用'/'state_abundance_cox_coefficients.csv').set_index('state_id').loc[archive['state_ids'],'fixed_beta'].to_numpy()
computed=archive['abundance']*beta
assert computed.shape==(455,20)
assert np.allclose(computed,archive['contribution'])
print(computed.sum(axis=1)[:5])"""),
        ("P8–P9 分型、通路和稳健性",
         "在固定测试组讨论亚型差异，再查看五折结果是否一致。挑一条校正后显著和一条不显著的通路解释。讨论为什么固定测试组里一个 p 值不足以判定稳定。",
         """print(pd.read_csv(root/'实验'/'P8_测试亚型通路比较.csv').to_string(index=False))
print(pd.read_csv(root/'沿用'/'new_state_fold_metrics.csv').to_string(index=False))
print(json.load(open(root/'沿用'/'clinical_adjustment_summary.json', encoding='utf-8-sig'))['test_C_index'])"""),
        ("P10–P11 外部验证与展示",
         "阅读独立队列统计，比较两个阈值方法。打开患者风险原型演示一个患者，并说明模型可解释的范围。",
         f"""d=json.load(open(root/'实验'/'P10_GSE91061'/'external_validation.json',encoding='utf-8-sig'))
for key,value in d.items():
    print(key,str(value)[:400])
cancers=pd.read_csv(Path({str(NEW / 'paper_baseline_seed0' / 'c_index_summary.csv')!r}))
print(cancers[cancers.astype(str).apply(lambda col: col.str.contains('LUAD')).any(axis=1)].to_string(index=False))"""),
    ]
    cells = []
    def append(kind, source):
        cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    append("markdown", "# scSurv 教学核对 Notebook\n沿用已保存的运行结果。参考和练习面向教学，学生应亲自完成讨论和解读。")
    append("code", f"from pathlib import Path\nimport json\nimport pandas as pd\nimport numpy as np\nroot=Path({str(OUT)!r})")
    for title, paragraph, code in sections:
        append("markdown", f"## {title}\n{paragraph}")
        append("code", code)
    d = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
    write_text(OUT / "P1-P11_结果复核教学.ipynb", json.dumps(d, ensure_ascii=False, indent=1))


def report():
    def fig(path, caption):
        return f'<figure><img src="{path}" alt="{escape(caption)}"><figcaption>{caption}</figcaption></figure>'
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>黑色素瘤细胞状态风险分解研究报告</title>
<style>
body{font:16px/1.65 'Microsoft YaHei',sans-serif;background:#f4f7f9;color:#1c2d3a;margin:0}
main{margin:auto;padding:28px 30px;max-width:960px;background:#fff}
h1{font-size:32px;line-height:1.2} h2{font-size:23px;color:#086d69;padding-top:15px}
table{border-collapse:collapse;width:100%;margin:16px 0} th,td{padding:8px 12px;border:1px solid #d7e0e5;text-align:left} th{background:#e7f1f1}
figure{margin:24px 0;break-inside:avoid} img{width:100%;height:auto} figcaption{color:#3e5364;font-size:14px}
@media print{body{background:#fff}main{padding:0}figure{margin:12px 0}h2{break-after:avoid}}
</style>
<main><h1>黑色素瘤细胞状态风险分解研究报告</h1>
<p>课程交付 · 2026 年 11 月 26 日</p>
<p>黑色素瘤患者的整体肿瘤表达可以用于生存预测。本研究在 scSurv 的输出上构建患者风险图谱，用细胞状态和方向解释模型分数。内部分析得到可核算的 20 状态图谱，独立队列的预测表现仍接近随机排序。</p>
<h2>数据与方法</h2>
<p>GSE115978 提供 7,186 个参考细胞。TCGA-SKCM 提供 455 位患者的 bulk 表达和总生存数据。两套表达矩阵用同序的 5,000 个模型基因对齐。VAE 学习参考表达，反卷积为每位患者估计参考细胞的权重，Cox 用训练患者的结局拟合风险。新版 20 状态分析沿用已训练的参考模型和反卷积结果，在固定训练、验证、测试划分上计算。训练组估计风险系数与亚型中心，验证组用于选择风险模型参数。测试组 90 位患者用于评估。</p>
<p>聚类在参考单细胞的潜空间进行。用原研究标签、差异表达、预设 marker 与样本内表达程序核对簇。新版 60 个小簇中有 14 个获候选 marker 支持，证据不足的簇仍可保留粗分类或未归属标签。TCGA 的 T 细胞 marker 表达核对能提供患者样本层面的支持。每个状态贡献为 H(p,k)=β(k)×A(p,k)，20 项加总还原状态 Cox 分数。</p>
<h2>基线和对照</h2>
<p>原始 scSurv 100 次划分的测试 C-index 平均为 0.6345，1、3、5 年平均 AUC 分别为 0.6669、0.6839、0.7122。以下对照用共同的固定测试组。五折用于观察波动。</p>
<table><tr><th>模型</th><th>固定测试 C-index</th></tr><tr><td>20 状态 Cox</td><td>0.6375</td></tr>
<tr><td>原始 scSurv</td><td>0.6485</td></tr><tr><td>bulk-only Cox</td><td>0.6297</td></tr><tr><td>粗粒度细胞类型</td><td>0.6534</td></tr><tr><td>随机聚合中位数</td><td>0.6473</td></tr></table>
<p>20 状态模型测试 C-index 的 95% bootstrap 区间为 0.5429–0.7253。临床资料完整的 407 位患者中，81 位属于测试组。该组中状态模型 C-index 为 0.6253，加入年龄、性别和分期后为 0.5815。调整后状态风险分数每增加一个训练组标准差，HR 为 1.50，95% CI 0.93–2.40，p=0.094。</p>
"""
    html += fig("实验/P9_交叉验证与聚类分辨率.png", "左侧为各折测试 C-index，右侧为各聚类分辨率得到的簇数。")
    html += "<h2>患者风险图谱</h2>"
    html += fig("沿用/06_患者与细胞状态风险贡献热图.png", "455 位患者的 20 状态贡献。色标表示该状态对模型分数的正负贡献。")
    html += fig("沿用/05_患者基因与模型风险关联.png", "患者权重下的参考基因表达与模型风险的探索性关联。此图用来生成候选线索。")
    html += fig("实验/P7_20状态Cox系数森林图.png", "模型中可估计状态的系数和区间，按状态比例增加 10 个百分点换算。")
    html += """<h2>亚型与功能通路</h2>
<p>固定测试组分成 19 人和 71 人两组，log-rank p=0.0124。五折中两折达到 p&lt;0.05。采用预设基因集 ssGSEA，对测试亚型作比较。ECM、E2F、G2M 的多重校正 q 值分别约为 0.083、0.121、0.327。</p>"""
    html += fig("实验/P8_亚型ssGSEA通路比较.png", "测试亚型的 ssGSEA 通路比较。分数反映每个样本中的基因集表达排序。")
    html += """<h2>独立队列与第二癌种</h2>
<p>GSE91061 的 51 位治疗前患者中有 34 个死亡事件，与原模型重叠 4,977 个基因。保持 TCGA 的参考网络、风险系数和亚型中心，仅用外部表达估计患者权重。外部 C-index 为 0.5285，95% bootstrap 区间 0.4282–0.6285。固定亚型分组的 log-rank p 约为 0.040，按 TCGA 风险中位数分组的 p 约为 0.723。第二癌种沿用 LUAD 的 scSurv 三步演示，98 位测试患者的 C-index 为 0.6385。</p>"""
    html += fig("实验/P10_GSE91061/P10_独立队列生存曲线.png", "独立队列按 TCGA 确定的规则划分后的实际生存曲线。")
    html += """<h2>结论与限制</h2>
<p>风险分解提供了可复核的患者级模型解释。20 状态方案在当前实验中的排序能力未超过原始 scSurv 或粗粒度对照，亚型的预后稳定性和外部泛化仍须验证。GSE115978 当前可用矩阵缺少与同批细胞配对的线粒体计数，线粒体比例质控仍待补。基因关联和状态命名代表模型与表达证据，研究结果用于科研解释。</p>
<h2>数据与代码来源</h2><ul>
<li><a href="https://doi.org/10.1093/bioinformatics/btaf671">scSurv 正式论文</a> · <a href="https://github.com/3254c/scSurv">作者代码</a> · <a href="https://zenodo.org/records/17793054">Zenodo 归档</a></li>
<li><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978">GSE115978</a> · <a href="https://portal.gdc.cancer.gov/projects/TCGA-SKCM">TCGA-SKCM</a></li>
<li><a href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91061">GSE91061</a> · <a href="https://doi.org/10.1016/j.cell.2017.09.028">外部队列论文</a> · <a href="https://github.com/riazn/bms038_analysis">作者队列脚本</a></li>
</ul></main></html>"""
    write_text(OUT / "黑色素瘤研究报告.html", html)


def robustness_figure():
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    folds = pd.read_csv(V5 / "five_fold_new_state_analysis" / "new_state_fold_metrics.csv")
    by_res = read_json(FORMAL / "annotation_summary.json")
    resolution = [0.3, 0.6, 1.0]
    cluster_count = [by_res[key]["source_clusters"] for key in ("r03", "r06", "r10")]
    supported_count = [by_res[key]["evidence_supported_clusters"] for key in ("r03", "r06", "r10")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    ax1.plot(folds.fold, folds.test_C_index, "o-", c="#08796e", label="20 状态 Cox")
    ax1.plot(folds.fold, folds.original_scSurv_C_index, "s--", c="#314b82", label="原始 scSurv")
    ax1.plot(folds.fold, folds.coarse_cell_type_C_index, "^:", c="#a45031", label="粗粒度模型")
    ax1.set(title="五折的测试表现", xlabel="交叉验证折", ylabel="C-index", xticks=list(folds.fold), ylim=(.5,.74))
    ax1.legend(frameon=False, fontsize=9)
    ax2.bar([0, 1, 2], cluster_count, color="#c0d2dc", width=.58, label="小簇总数")
    ax2.bar([0, 1, 2], supported_count, color="#08796e", width=.58, label="原分辨率比较中的证据支持")
    ax2.set(title="相同检查下的聚类分辨率", xlabel="Leiden 分辨率", ylabel="小簇数量")
    ax2.set_xticks([0, 1, 2], [str(r) for r in resolution])
    ax2.legend(frameon=False, fontsize=9)
    for axis in (ax1, ax2):
        axis.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "实验" / "P9_交叉验证与聚类分辨率.png", dpi=180)
    plt.close(fig)


def main():
    files = copy_results()
    error = prototype()
    notebook()
    robustness_figure()
    report()
    print(f"Verified reused files: {files}. Maximum abundance × beta error: {error:.4e}")


if __name__ == "__main__":
    main()
