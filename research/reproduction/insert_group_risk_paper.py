"""Insert the English three-group cell-contribution figure in the paper."""
import json
from pathlib import Path

from docx import Document
from docx.shared import Cm
import pandas as pd
from group_risk_figure import FIGURE_CAPTION


HERE = Path(__file__).resolve().parent
STAGE = HERE / "group_risk_review"
FIGURES = STAGE / "figures"
ROOT = Path(r"D:\qisieducation\yan\3254c-scSurv-a9fcaef\outputs\TME_最终交付_20261127")
PAPER = "黑色素瘤生存风险分解_实验论文_20261127.docx"
FIGURE = "Risk_group_cell_state_contributions"
FIGURE_DIR = "代码和结果/04_最新图表及验证/04_按风险分组的细胞贡献"


def edit(document, prefix, content):
    paragraphs = [p for p in document.paragraphs if p.text.startswith(prefix)]
    assert len(paragraphs) == 1, prefix
    p = paragraphs[0]
    p.runs[0].text = content
    for run in p.runs[1:]:
        run.clear()
    return p


def main():
    d = Document(ROOT / PAPER)
    meta = json.loads((FIGURES / f"{FIGURE}.json").read_text(encoding="utf-8"))
    n = {k: v["n"] for k, v in meta["group_summary"].items()}
    a, b = meta["cutoffs"]
    stats = pd.read_csv(FIGURES / f"{FIGURE}.csv").set_index(["group", "cell_category"])["mean_contribution"]
    t_low, t_high = (stats.loc[g, "T cells"] for g in ("Low", "High"))
    m_low, m_high = (stats.loc[g, "Tumor cells"] for g in ("Low", "High"))
    edit(d, "原始 scSurv 在 100 次", "原始 scSurv 在 100 次随机划分中的平均测试 C-index 为 0.6345。"
         "固定测试组中，8 类和 20 状态模型分别为 0.6440 和 0.6375，差值的 95% 区间跨过 0。"
         "高风险组的肿瘤细胞正向贡献较大，低风险组的 T 细胞负向贡献较大。"
         "网页流程在 90 位 TCGA 留出患者和 51 位 GSE91061 治疗前患者上的 C-index 分别为 0.6506 和 0.5974。")
    edit(d, "2.4 风险组基因差异", "2.4 风险分组、基因比较与网页推理")
    edit(d, "网页沿用固定的单细胞参考", f"比较 8 类 Cox 风险构成时，在 275 位训练患者的总分中取三分位切点"
         f"（{a:.4f} 和 {b:.4f}），据此将 90 位留出测试患者划为低、中、高三组。计算各组各类细胞有符号贡献的均值。"
         "在组内按患者进行 2,000 次 bootstrap 重抽样，取第 2.5 和 97.5 百分位作为 95% 区间。"
         "网页使用固定参考与 8 类系数，以训练组风险中位数呈现两档分组。")
    before = next(p for p in d.paragraphs if p.text.startswith("2.5 亚型"))
    p = before.insert_paragraph_before("网页的队列基因比较在两档风险组进行。用样本在 5,000 个模型基因上的总计数计算 CPM，"
                                       "比较两组的 log₂(1+CPM)。纳入在至少 10% 患者中检出的基因，使用双侧 Mann–Whitney U 检验与 Benjamini–Hochberg 校正。")
    p.paragraph_format.first_line_indent = Cm(.74)
    edit(d, "3.2 高低风险组", "3.2 各风险组的细胞风险构成")
    edit(d, "90 位 TCGA 留出患者中", f"图 1 比较了低风险组 {n['Low']} 人、中风险组 {n['Intermediate']} 人和高风险组 {n['High']} 人的细胞贡献。"
         f"肿瘤细胞的平均贡献从低风险组的 {m_low:+.3f} 增至高风险组的 {m_high:+.3f}，"
         f"T 细胞的平均贡献分别为 {t_low:+.3f} 和 {t_high:+.3f}。")
    caption = edit(d, "图 1  TCGA-SKCM", "Figure 1. " + FIGURE_CAPTION)
    picture = next(p for p in d.paragraphs if p._p == caption._p.getprevious())
    picture.clear()
    picture.add_run().add_picture(str(FIGURES / f"{FIGURE}.png"), width=Cm(16))
    edit(d, "风险分组和组间比较都使用表达信息", "组别由贡献相加得到的风险总分定义。因此组间比较用于描述模型分数的构成。"
         "患者个人的基因关联另见随包图表，可按患者代号与图 2 对照。")
    edit(d, "网页读入 bulk", "网页读入 bulk RNA-seq 原始计数，在浏览器内估计细胞比例。"
         "报告显示风险评分、细胞贡献、参考 KM、两档风险组的队列基因差异及上传样本的个人基因排名。"
         "90 位留出患者的网页 C-index 为 0.6506。按固定阈值 0.478 分为较低风险 44 人和较高风险 46 人，log-rank P=0.0185。")
    edit(d, "本研究复现了", "本研究复现了黑色素瘤的 scSurv 基线，形成了 455 位患者的细胞状态风险图谱。"
         "8 类模型的分数可以逐项核对，三档风险组各有可比较的细胞贡献构成。"
         "网页可生成个人风险关联基因和细胞贡献报告。外部预测表现和亚型生存结果见验证部分。")
    d.save(STAGE / PAPER)
    index = (ROOT / "00_交付清单.md").read_text(encoding="utf-8")
    previous = "，含两张重画图、配套 CSV、以及论文和网页共同使用的高低风险组基因差异图"
    assert previous in index
    index = index.replace(previous, f"，论文图 1 为[高、中、低风险组的细胞贡献图]({FIGURE_DIR}/{FIGURE}.pdf)，同目录附作图数据。另有患者个人基因图与风险热图")
    (STAGE / "00_交付清单.md").write_text(index, encoding="utf-8")


if __name__ == "__main__":
    main()
