"""Revise the original manuscript using the frozen model's new results."""
import json
from docx import Document
from docx.shared import Cm

from prepare_cohorts import DIST, OUTPUT, ROOT


ORIGINAL = ROOT / "outputs" / "TME_三项交付_20261126" / "04_实验论文" / "黑色素瘤生存风险分解_实验论文.docx"


def change(paragraph, text):
    if paragraph.runs:
        paragraph.runs[0].text = text
        for run in paragraph.runs[1:]:
            run.clear()
    else:
        paragraph.add_run(text)


def replace(doc, prefix, text):
    matches = [p for p in doc.paragraphs if p.text.startswith(prefix)]
    assert len(matches) == 1, prefix
    change(matches[0], text)
    return matches[0]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    d = Document(ORIGINAL)
    g = load(DIST / "cohort-gene-differences.json")
    e = load(OUTPUT / "P10_8类网页模型外部验证.json")
    s = load(OUTPUT / "P8_风险亚型稳定性复核.json")["8_group_sensitivity"]
    replace(d, "原始 scSurv 在 100 次", "原始 scSurv 在 100 次随机划分中的平均测试 C-index 为 0.6345。固定测试组中，8 类和 20 状态模型分别为 0.6440 和 0.6375，差值的 95% 区间跨过 0。网页流程在 90 位 TCGA 留出患者和 51 位 GSE91061 治疗前患者上的 C-index 分别为 0.6506 和 0.5974。高、低风险组呈现表达差异。外部排序和亚型生存差异的稳定性仍需验证。")
    replace(d, "2.4 基因关联", "2.4 风险组基因差异与网页推理")
    replace(d, "对每位患者，用其反卷积权重", "网页沿用固定的单细胞参考和 8 类 Cox 系数。以 TCGA 训练组的风险中位数为阈值，对 90 位留出患者分组。用样本在 5,000 个模型基因上的总计数计算 CPM（每百万计数），比较两组的 log₂(1+CPM)。检验至少在 10% 患者中检出的基因，采用双侧 Mann–Whitney U 检验和 Benjamini–Hochberg 校正。")
    anchor = next(p for p in d.paragraphs if p.text.startswith("2.5 亚型"))
    extra = anchor.insert_paragraph_before("单样本报告另计算基因表达与谱系 Cox 系数的加权 Pearson 相关。使用该样本的反卷积权重，并要求基因在样本中检出、参考细胞加权检出率至少为 5%。网页展示正负方向各最多 5 个基因。")
    extra.paragraph_format.first_line_indent = Cm(.74)
    replace(d, "3.2 患者层面的", "3.2 高低风险组的基因表达差异")
    replace(d, "每位患者保存正、负相关", f"90 位 TCGA 留出患者中，较高风险组 {g['higher']} 人，较低风险组 {g['lower']} 人。共检验 {g['genesTested']:,} 个基因，其中 {g['significant']:,} 个校正后 q<0.05。图 1 在通过校正的基因中按两组平均表达差排序，分别显示两个方向的前 5 个基因。")
    caption = replace(d, "图 1", "图 1  TCGA-SKCM 留出测试组的基因表达差异。暖色表示较高风险组平均表达较高，蓝绿色表示较低风险组平均表达较高。网页使用同一份结果。")
    pic_xml = caption._p.getprevious()
    picture = next(p for p in d.paragraphs if p._p == pic_xml)
    picture.clear()
    picture.add_run().add_picture(str(OUTPUT / "高低风险组基因表达差异.png"), width=Cm(16))
    replace(d, "P051 的 SPARC", "风险分组和组间比较都使用表达信息。图 1 描述两组的表达差异，独立预后价值需在另外的数据中检验。四位测试患者的个人基因关联图和完整排名表随包保存，可与热图中的患者代号对应查看。")
    replace(d, "图 2  455", "图 2  455 位患者的细胞谱系风险分解。患者按 8 类模型总评分由低到高排列。标记为随包个人基因关联图中的 4 位示例患者。")
    replace(d, "把图 2 每列", "把图 2 每列的 8 项相加，与 8 类 Cox 模型自身存档评分的最大绝对差为 4.44×10⁻¹⁶。该 Cox 模型在合并谱系后重新拟合。肿瘤细胞系数为正，T 细胞系数为负，同一行的深浅差异来自各患者的估计比例。")
    replace(d, "用 20 个状态", f"20 状态分型在固定测试组的 log-rank P=0.0124，验证组 P=0.859，五折中两折 P<0.05。测试组 12 项通路比较中有 6 项校正后 P<0.05，ECM、E2F、G2M 均未通过校正。固定 8 类贡献复核时，只用训练组拟合标准化及两类 K-means。测试组 P={s['test']['p']:.4f}，验证组 P={s['validation']['p']:.4f}。重抽训练组 200 次时，测试分组的调整兰德指数中位数为 {s['bootstrap_ari'][1]:.3f}。整体分组较相似，生存差异仍未在验证组重复。")
    replace(d, "网页读入 bulk", "网页读入 bulk RNA-seq 原始计数，在浏览器内估计细胞比例。报告显示风险分数、细胞贡献、参考 KM、图 1 的队列基因差异及上传样本的个人基因排名。90 位留出患者的网页 C-index 为 0.6506。按固定阈值 0.478 分为较低风险 44 人和较高风险 46 人，log-rank P=0.0185。")
    replace(d, "在 GSE91061 的 51", f"在 GSE91061 的 51 位治疗前患者中，20 状态模型 C-index 为 0.5285。用固定的网页参考模型、8 类系数和 TCGA 阈值逐样本重新推理，C-index 为 {e['c_index']:.4f}，患者级 bootstrap 95% CI 为 {e['ci'][0]:.4f}–{e['ci'][1]:.4f}。较高风险 {e['higher']} 人、较低风险 {e['lower']} 人，log-rank P={e['logrank_p']:.4f}。区间包含 0.5，尚无法确认稳定的外部排序能力。")
    replace(d, "单细胞数据缺少逐细胞", "单细胞数据缺少逐细胞线粒体指标，反卷积比例也带有估计误差。组间基因差异来自参与模型计算的同一套表达，个人关联也受参考细胞和权重影响。网页报告用于科研。")
    replace(d, "对 455 位患者，8 类", "8 类模型可以把患者风险分数拆为可核对的细胞贡献。论文和网页使用同一份 TCGA 风险组基因差异结果。独立队列测试已有数值，尚未证实稳定的外部预测或可重复的风险亚型。")
    replace(d, "表达数据可通过 GEO", "表达数据可通过 GEO（GSE115978、GSE91061）及 NCI GDC（TCGA-SKCM）获取。随包提供基因差异表、外部验证结果、亚型复核记录和网页代码。")
    d.save(OUTPUT / "黑色素瘤生存风险分解_实验论文_20261127.docx")
