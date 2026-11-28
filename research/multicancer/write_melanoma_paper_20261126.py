"""Generate the manuscript from the checked melanoma results."""
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "TME_三项交付_20261126"
COURSE = ROOT / "outputs" / "TME_课程交付_20261126"
COARSE = ROOT / "outputs" / "TME_粗分和线粒体复核_20261126"
FILENAME = "黑色素瘤生存风险分解_实验论文.docx"
TITLE = "基于 scSurv 的黑色素瘤生存风险分解与验证"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def font(style, east_asian, size, bold=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().rFonts
    for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + attribute), None)
    fonts.set(qn("w:eastAsia"), east_asian)


def style_document(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.top_margin, s.bottom_margin = Cm(2.05), Cm(1.95)
    s.left_margin = s.right_margin = Cm(2.15)
    s.footer_distance = Cm(0.9)
    normal = doc.styles["Normal"]
    font(normal, "宋体", 11)
    normal.paragraph_format.line_spacing = Pt(17.4)
    normal.paragraph_format.space_after = Pt(7)
    normal.paragraph_format.widow_control = True
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, cn, size, bold, before, after in [
        ("Title", "黑体", 21, True, 0, 18),
        ("Heading 1", "黑体", 15, True, 11, 6),
        ("Heading 2", "黑体", 12.5, True, 8, 4),
        ("Caption", "宋体", 10, False, 5, 8),
    ]:
        style = doc.styles[name]
        font(style, cn, size, bold)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = Pt(15 if name == "Caption" else 27 if name == "Title" else 20)
        style.paragraph_format.keep_with_next = name != "Caption"
    title_ppr = doc.styles["Title"].element.pPr
    for rule in title_ppr.findall(qn("w:pBdr")):
        title_ppr.remove(rule)
    footer = s.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_after = Pt(0)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    props = doc.core_properties
    props.title = TITLE
    props.subject = "GSE115978 与 TCGA-SKCM 生存分析实验研究报告"
    props.author = ""


def text(doc, content):
    p = doc.add_paragraph(content)
    p.paragraph_format.first_line_indent = Cm(.74)
    return p


def h(doc, title, level=1, page=False):
    p = doc.add_heading(title, level=level)
    if page:
        p.paragraph_format.page_break_before = True
        p.paragraph_format.space_before = Pt(0)
    return p


def horizontal_table(doc, caption, columns, values, widths):
    label = doc.add_paragraph(caption, "Caption")
    label.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=0, cols=len(columns))
    table.autofit = False
    for col, width in zip(table.columns, widths):
        col.width = Cm(width)
    props = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for tag in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = OxmlElement("w:" + tag)
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), "4")
        edge.set(qn("w:color"), "D9D9D9")
        borders.append(edge)
    props.append(borders)
    for i, values_row in enumerate([columns, *values]):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values_row)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.line_spacing = Pt(14.6)
            p.paragraph_format.keep_with_next = i < len(values)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(value)
            run.font.size = Pt(10.3)
            run.bold = i == 0
            if i == 0:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "EEF1F4")
                cell._tc.get_or_add_tcPr().append(shd)
    doc.add_paragraph().paragraph_format.line_spacing = Pt(5)


def picture(doc, path, alt, caption, width=16.7):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    visual = p.add_run().add_picture(str(path), width=Cm(width))
    visual._inline.docPr.set("descr", alt)
    doc.add_paragraph(caption, "Caption")


def make_paper():
    base = read_json(COURSE / "沿用" / "repetition_summary.json")
    test = {r["metric"]: r for r in base["results"] if r["split"] == "test"}
    fixed = read_json(COURSE / "沿用" / "reaggregation_validation.json")
    compare = fixed["baseline_comparison_metrics"]
    coarse = read_json(COARSE / "8类粗谱系_固定划分核对.json")
    webpage = read_json(OUT / "03_网页" / "网页代码" / "dist" / "research-model.json")
    case = read_json(OUT / "03_网页" / "网页代码" / "dist" / "project-case.json")
    ext = read_json(COURSE / "实验" / "P10_GSE91061" / "external_validation.json")
    assert base["completed"] == 100 and coarse["test"] == webpage["km"]["n"] == 90
    assert coarse["patients"] == 455 and len(webpage["groups"]) == 8 and ext["patients"] == 51

    doc = Document()
    style_document(doc)
    title = doc.add_paragraph(TITLE, "Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h(doc, "摘要")
    text(doc, "以 GSE115978 的 7,186 个单细胞为参考，对 TCGA-SKCM 的 455 位黑色素瘤患者开展生存分析。"
         "在复现 scSurv 三阶段流程后，将估计的细胞比例合并为 8 类，分别与各类 Cox 系数相乘。"
         "所得 8 项之和为患者的模型风险评分。")
    text(doc, f"原始 scSurv 在 100 次随机划分中的平均测试 C-index 为 {test['c_index']['mean']:.4f}。"
         f"在固定的 90 人测试组，8 类模型和 20 状态模型的 C-index 分别为 {coarse['test_8_group_cox_c_index']:.4f} 和 "
         f"{coarse['test_20_state_c_index']:.4f}，差值的配对 bootstrap 95% 区间为 −0.0792 至 0.0883。"
         f"用网页流程从头估计这 90 人的细胞权重，C-index 为 {webpage['km']['cIndex']:.4f}。"
         "8 类谱系贡献可用于解释患者之间的评分差异。本次比较尚不足以确认粗分能稳定提高预测性能。")
    p = doc.add_paragraph()
    p.add_run("关键词  ").bold = True
    p.add_run("皮肤黑色素瘤　scSurv　反卷积　生存分析　风险分解")
    h(doc, "1 引言")
    text(doc, "黑色素瘤组织的 bulk RNA-seq 同时测到肿瘤细胞、免疫细胞和基质细胞的表达。"
         "TCGA 黑色素瘤研究发现，免疫表达特征与临床结局相关［1］。"
         "单细胞转录组记录了不同细胞的表达差异，可用来解释整体样本中这些信号的来源［2］。")
    text(doc, "scSurv 利用单细胞参考把 bulk 表达估计为多个细胞信号的组合，再拟合这些信号与生存结局的关系［3］。"
         "细胞层面的估计量很多，逐个解读并不方便。"
         "本研究先复现黑色素瘤队列的 scSurv 基线，再在同一测试集比较 20 个细分状态和 8 个较宽的细胞类群。"
         "网页用固定的参考网络与 Cox 系数生成报告，使读者可以查到每项贡献和它们的总分。")

    h(doc, "2 材料与方法")
    h(doc, "2.1 研究数据与预处理", 2)
    text(doc, "单细胞参考取自 GSE115978，共 7,186 个有原始计数和注释的细胞。"
         "TCGA-SKCM 读取 GDC STAR Counts 文件中的 unstranded 原始计数，同名基因的计数相加。"
         "每位患者保留一份肿瘤样本，优先取原发灶。以取样日为生存起点，排除随访时间缺失或无效的记录后，"
         "留下 455 位患者，其中 219 例死亡、236 例删失。")
    text(doc, "单细胞与 bulk 表达按基因符号对齐，沿用 scSurv 的表达过滤和高变基因筛选方法，"
         "最终输入 5,000 个同序基因的原始计数。归一化和 log1p 用于筛选基因。"
         "单细胞样本来源作为批次协变量，以独热编码输入。"
         "公开表达表和注释缺少逐细胞线粒体计数或比例，无法据此核算线粒体比例。")
    h(doc, "2.2 scSurv 复现与评估", 2, page=True)
    text(doc, "变分自编码器将参考细胞表达压缩为潜在状态。反卷积用这些状态对应的参考表达重构患者的 bulk 表达，"
         "并估计各细胞的权重。Cox 模型用训练患者的生存结局拟合风险项。"
         "细胞的训练、验证和测试比例约为 85%、10%、5%。患者的三组人数分别为 275、90、90，"
         "更换患者划分种子，共训练 100 次。")
    text(doc, "用 C-index 评价风险排序，用 1、3、5 年时间依赖 AUC 评价指定时间点的区分能力。"
         "计算 AUC 时在训练集估计删失权重。"
         "用 Kaplan–Meier（KM）曲线展示两组随访结果，以 log-rank 检验比较组间差异。"
         "在同一固定划分上比较各模型，对 C-index 差值做 1,000 次患者级配对 bootstrap。")
    h(doc, "2.3 细胞谱系与风险贡献", 2)
    text(doc, "在潜在空间用 Leiden 划分细胞簇，再按样本核对标志基因和通路。"
         "细簇证据不足时，保留其上级类别。细分分析使用 20 个状态，最终图表和网页使用 8 类，"
         "包括肿瘤细胞、T 细胞、B 细胞、巨噬细胞、成纤维细胞、血管内皮细胞、NK 细胞和未归类参照组。")
    text(doc, "患者 p 的第 k 类贡献记为 H(p,k)=A(p,k)×β(k)，其中 A 为估计比例，β 为训练集拟合的 Cox 系数。"
         "各项相加得到患者的总评分。系数为正时该项抬高评分，为负时拉低评分。未归类组为参照，系数取零。")
    h(doc, "2.4 基因关联与网页推理", 2)
    text(doc, "对每位患者，用其反卷积权重，在参考细胞中计算基因表达量与谱系 Cox 系数的加权 Pearson 相关。"
         "基因须在对应 bulk 样本检出，参考中表达该基因的细胞权重之和须达到 5%。"
         "网页沿用训练好的参考网络和 Cox 系数，从提交的表达表估计新的细胞权重。"
         "分组阈值取训练患者的风险评分中位数。")
    h(doc, "2.5 亚型和独立队列评估", 2)
    text(doc, "将 20 个状态的贡献在训练集标准化后拟合 K-means，以轮廓系数选组数。"
         "验证和测试患者按训练集确定的参数分组。对 12 个基因集计算 ssGSEA 分数，"
         "用 Mann–Whitney 检验比较测试亚型，再做 Benjamini–Hochberg 校正。"
         "临床调整纳入年龄和性别，按分期分层，并用 Schoenfeld 残差检查比例风险假设。"
         "外部评估取 GSE91061 的纳武利尤单抗治疗前样本，生存结局用于评价。")

    h(doc, "3 结果", page=True)
    h(doc, "3.1 复现基线与固定划分结果", 2)
    text(doc, "表 1 汇总 100 次测试的结果。其标准差来自同一队列中不同划分的波动。"
         "按训练组阈值分组后，有 59 次测试的 log-rank P 小于 0.05。")
    horizontal_table(doc, "表 1  原始 scSurv 100 次划分的测试集指标",
                     ("指标", "有效划分数", "均值", "标准差"),
                     [(label, str(test[key]["valid_repetitions"]), f"{test[key]['mean']:.4f}", f"{test[key]['SD']:.4f}") for key, label in
                      [("c_index", "C-index"), ("AUC_1y", "1 年时间依赖 AUC"), ("AUC_3y", "3 年时间依赖 AUC"), ("AUC_5y", "5 年时间依赖 AUC")]],
                     (7.0, 3.1, 3.3, 3.3))
    text(doc, "表 2 的各模型使用同一批 90 位测试患者，其中 43 例死亡。"
         "8 类模型比 20 状态模型的 C-index 高约 0.0065，差值的配对 bootstrap 95% 区间跨过 0。"
         "此划分中，既有粗粒度细胞类型对照的 C-index 为 0.6534。")
    horizontal_table(doc, "表 2  同一固定测试集上的模型结果",
                     ("模型", "C-index"),
                     [("原始 scSurv", f"{compare['original_scSurv_full_reference']['c_index']:.4f}"),
                      ("仅 bulk 表达的 PCA Cox", f"{compare['bulk_PCA_Cox']['c_index']:.4f}"),
                      ("既有粗粒度细胞类型对照", f"{compare['coarse_cell_type_Cox']['c_index']:.4f}"),
                      ("随机聚合对照中位数", f"{fixed['random_aggregation_control']:.4f}"),
                      ("20 状态 Cox", f"{coarse['test_20_state_c_index']:.4f}"),
                      ("最终 8 类谱系 Cox", f"{coarse['test_8_group_cox_c_index']:.4f}")],
                     (11.5, 5.2))
    text(doc, "表 2 的细胞比例取自已保存的反卷积结果。第 3.4 节另用同一批患者的表达文件检验网页。")

    h(doc, "3.2 患者层面的基因风险关联", 2, page=True)
    text(doc, "每位患者保存正、负相关各前 5 个基因，共 4,550 条记录。"
         "图 1 选取测试集风险评分约在第 10、35、65、90 百分位的 4 人，"
         "各画出两个方向的前四个基因。患者代号与风险热图一致。")
    picture(doc, OUT / "01_患者基因风险关联" / "患者基因与模型风险关联.png",
            "四个面板展示四位患者的正负基因关联，横轴为加权 Pearson 相关系数。",
            "图 1  四位测试患者的基因表达与模型风险关联。红色为正相关，蓝色为负相关。")
    text(doc, "P051 的 SPARC 和 PTPRC 的加权相关系数分别为 0.57 和 −0.71。"
         "P311 中，MLANA 为 0.42，LAPTM5 为 −0.72。"
         "患者之间使用的参考细胞权重不同，因此同一基因在图中的相关强度也会变化。"
         "基因能否独立预测预后，仍需在患者层面的生存模型中检验。")

    h(doc, "3.3 细胞谱系贡献与探索性亚型", 2, page=True)
    picture(doc, OUT / "02_细胞状态风险热图" / "细胞状态风险贡献热图.png",
            "455 列患者和 8 行细胞谱系的风险贡献热图。红色为正贡献，蓝色为负贡献。",
            "图 2  455 位患者的细胞谱系风险分解。患者按总评分由低到高排列，四个标记对应图 1。")
    text(doc, "把图 2 每列的 8 项相加，与存档风险评分的最大绝对差为 4.44×10⁻¹⁶。"
         "肿瘤细胞的系数为正，T 细胞的系数为负，故两行呈不同颜色。"
         "同一行在患者之间的深浅差异来自估计比例。")
    text(doc, "60 个细簇中，14 个有候选标志基因支持。35 项可检验的簇与通路组合中，"
         "部分 T 细胞、巨噬细胞和肿瘤细胞簇有正向富集证据。"
         "成纤维细胞和血管生成相关细簇的证据不足，报告采用上级谱系标签。")
    text(doc, "用 20 个状态的贡献划分患者亚型后，测试组得到 19 人和 71 人两组，log-rank P=0.0124。"
         "验证组 P=0.859，五折中只有两折 P 小于 0.05。"
         "测试组的 12 项通路比较中，有 6 项的校正 P 值小于 0.05。"
         "ECM、E2F、G2M 的校正 P 值分别为 0.083、0.121、0.327。"
         "生存差异在不同划分间表现不一致。")

    h(doc, "3.4 网页分析与代表性患者", 2, page=True)
    text(doc, f"网页读入 bulk RNA-seq 原始计数，在浏览器内对齐基因并估计细胞比例。"
         f"报告列出评分、各类贡献、标志基因表达以及样本所属组的参考 KM 曲线。"
         f"用网页流程重新分析固定测试组的 90 份表达文件，C-index 为 {webpage['km']['cIndex']:.4f}。"
         f"按训练组确定的阈值 {case['threshold']:.3f}，较低风险组有 44 人，较高风险组有 46 人，"
         f"组间 log-rank P={webpage['km']['p']:.4f}。")
    picture(doc, OUT / "03_网页" / "网页预览_项目案例.png",
            "网页案例包含风险评分、分组、细胞风险贡献条图和两组参考队列 KM 曲线。",
            "图 3  样本分析网页的去标识案例。粗线标出参考队列内该样本所属组的 KM 曲线。",
            width=14.5)
    text(doc, f"图 3 选用评分最接近较高风险组中位数的样本。该样本评分为 {case['score']:.3f}。"
         "肿瘤细胞贡献为 +0.695，T 细胞为 −0.035，分别是最大正向项和最大负向项。"
         "图中的粗线由较高风险组 46 人的随访资料绘出。")

    h(doc, "4 讨论", page=True)
    text(doc, "使用 8 类谱系后，患者报告可以直接标出哪类细胞对评分的贡献最大。"
         "合并也会舍去同一谱系中的细分信息，例如 CD4 与 CD8 T 细胞之间的差异。"
         "本次 8 类方案相对 20 状态方案只提高了约 0.0065 的 C-index，估计区间较宽。"
         "报告采用粗分的依据是细簇证据和图表的可读性。")
    text(doc, "20 状态模型的临床调整分析使用 407 位临床变量完整的患者。81 位测试患者中，经年龄、性别和分期调整，评分每增加一个训练组标准差的 HR 为 1.50，"
         "95% CI 为 0.93–2.40，P=0.094。评分的 Schoenfeld 检验 P=0.647。"
         "五折平均测试 C-index 为 0.6347。各折使用同一套细胞状态映射，"
         "所得波动主要用来衡量患者划分的影响。")
    text(doc, f"在 GSE91061 的 {ext['patients']} 位治疗前患者中，20 状态模型的 C-index 为 "
         f"{ext['test_C_index']:.4f}，95% CI 为 0.4282–0.6285［4］。"
         "这个区间包含 0.5，表明现有结果无法判定该模型在外部队列是否有稳定的排序能力。"
         "网页使用的 8 类模型目前只有 TCGA-SKCM 内部留出测试结果。")
    text(doc, "单细胞数据缺少逐细胞线粒体指标，表达反卷积给出的比例也带有估计误差。"
         "图 1 的基因关联会随参考细胞、估计权重和 Cox 系数而变化。"
         "网页评分及参考组生存曲线仅供科研。")
    h(doc, "5 结论")
    text(doc, "对 455 位患者，8 类细胞贡献相加都能还原各自的风险评分。"
         "网页可按同一公式分析新提交的 bulk RNA-seq 样本。"
         "8 类模型能说明分数由哪些细胞构成，预测性能还需在独立队列验证。")
    h(doc, "数据与代码")
    text(doc, "表达数据可通过 GEO（GSE115978、GSE91061）和 NCI GDC（TCGA-SKCM）获取。"
         "交付包附两张主图的结果表、复算记录和网页代码。")
    h(doc, "参考文献")
    for ref in [
        "［1］ Cancer Genome Atlas Network. Genomic Classification of Cutaneous Melanoma. Cell, 2015, 161(7), 1681–1696. doi:10.1016/j.cell.2015.05.044.",
        "［2］ Jerby-Arnon L, Shah P, Cuoco MS, et al. A Cancer Cell Program Promotes T Cell Exclusion and Resistance to Checkpoint Blockade. Cell, 2018, 175(4), 984–997.e24. doi:10.1016/j.cell.2018.09.006.",
        "［3］ Mizukoshi C, Kojima Y, Hayashi S, et al. scSurv: a deep generative model for single-cell survival analysis. Bioinformatics, 2026, 42(1), btaf671. doi:10.1093/bioinformatics/btaf671.",
        "［4］ Riaz N, Havel JJ, Makarov V, et al. Tumor and Microenvironment Evolution during Immunotherapy with Nivolumab. Cell, 2017, 171(4), 934–949.e16. doi:10.1016/j.cell.2017.09.028.",
    ]:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = Pt(13.5)
        p.paragraph_format.keep_together = True
        for run in p.runs:
            run.font.size = Pt(9.8)
    dest = OUT / "04_实验论文"
    dest.mkdir(exist_ok=True)
    doc.save(dest / FILENAME)


if __name__ == "__main__":
    make_paper()
