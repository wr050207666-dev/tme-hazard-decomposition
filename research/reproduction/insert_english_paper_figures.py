"""Embed the three final figure assets and align the delivery index."""
import json
from pathlib import Path

from docx import Document
from docx.shared import Cm


HERE = Path(__file__).resolve().parent
STAGE = HERE / "english_figures_review"
FIGURES = STAGE / "00_英文科研图"
ROOT = Path(r"D:\qisieducation\yan\3254c-scSurv-a9fcaef\outputs\TME_最终交付_20261127")
PAPER = "黑色素瘤生存风险分解_实验论文_20261127.docx"
FIGURE_DIR = "代码和结果/04_最新图表及验证/00_英文科研图"


def replace(d, prefix, text):
    matches = [p for p in d.paragraphs if p.text.startswith(prefix)]
    assert len(matches) == 1, prefix
    p = matches[0]
    p.runs[0].text = text
    for run in p.runs[1:]:
        run.clear()
    return p


def main():
    d = Document(ROOT / PAPER)
    manifest = json.loads((FIGURES / "figure_manifest.json").read_text(encoding="utf-8"))
    for i, old in [(1, "Figure 1."), (2, "图 2  455"), (3, "图 3  样本分析网页")]:
        name, = [n for n in manifest if n.startswith(f"F{i:02d}_")]
        caption = replace(d, old, f"Figure {i}. {manifest[name]}")
        image = next(p for p in d.paragraphs if p._p == caption._p.getprevious())
        assert len(image._p.xpath(".//w:drawing")) == 1
        image.clear()
        image.add_run().add_picture(str(FIGURES / (name + ".png")), width=Cm(16))
    replace(d, "图 3 选用评分最接近", "图 3a 展示代表性去标识样本的细胞贡献。其风险分数为 0.670，最接近较高风险组的分数中位数。"
            "肿瘤细胞贡献为 +0.695，T 细胞为 −0.035，分别是最大正向项和最大负向项。"
            "图 3b 较粗的线表示该样本所在组，曲线基于同组 46 位参考患者的随访。")
    files = next(p for p in d.paragraphs if p.text.startswith("表达数据可通过 GEO"))
    replace(d, files.text, files.text + " 英文补充图及独立图注随交付包提供（Figures S01–S15）。")
    d.save(STAGE / PAPER)

    p = ROOT / "00_交付清单.md"
    index = p.read_text(encoding="utf-8")
    old = next(line for line in index.splitlines() if line.startswith("| P7"))
    new = (f"| P7 患者风险构成与风险热图 | [英文科研图]({FIGURE_DIR})含论文图 1–3、英文补充图 S01–S15 和独立图注。"
           "高、中、低风险构成是图 1，逐患者热图是图 2 |")
    index = index.replace(old, new)
    intro = "汇报用图和小论文以 11 月 27 日修订稿为准。"
    assert intro in index
    index = index.replace(intro, f"汇报和论文使用[新版英文科研图]({FIGURE_DIR})及同级小论文。")
    (STAGE / "00_交付清单.md").write_text(index, encoding="utf-8")


if __name__ == "__main__":
    main()
