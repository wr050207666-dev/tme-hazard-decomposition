"""Package the verified 8-lineage figures and the released website."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WEB = ROOT.with_name("tme-pathology-atlas-web")
QA = ROOT.with_name("tme-atlas-preview-qa")
OUT = ROOT / "outputs" / "TME_三项交付_20261126"
GENE = OUT / "01_患者基因风险关联"
HEAT = OUT / "02_细胞状态风险热图"
WEB_OUTPUT = OUT / "03_网页"
SITE = "https://tme-pathology-research-atlas.agilemouse134.chatgpt.site"


def git(*args):
    return subprocess.check_output(["git", "-C", str(WEB), *args], encoding="utf-8").strip()


def release_files():
    assert not git("status", "--short"), "Website source differs from the checked-in release."
    sha = git("rev-parse", "HEAD")
    tracked = git("ls-files", "--", "dist", "inference", "README.md",
                  "package.json", "package-lock.json", "export_reference.py").splitlines()
    for relative in tracked:
        source = WEB / relative
        target = WEB_OUTPUT / "网页代码" / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(source, target)
    shutil.copy2(QA / "最终网页_项目案例.png", WEB_OUTPUT / "网页预览_项目案例.png")
    shutil.copy2(ROOT / "outputs" / "TME_课程交付_20261126" / "展示材料" / "M8_代表性患者案例.pdf",
                 WEB_OUTPUT / "代表性患者案例.pdf")
    (WEB_OUTPUT / "网址.txt").write_text(SITE + "\n", encoding="utf-8")
    return sha


def verify_figures_and_model():
    all_genes = pd.read_csv(GENE / "455位患者_正负关联基因前5.csv")
    selected = pd.read_csv(GENE / "图中4位患者_关联基因.csv")
    heat = pd.read_csv(HEAT / "455位患者_8类风险贡献.csv")
    audit = json.loads((OUT / "图表核对.json").read_text(encoding="utf-8"))
    model = json.loads((WEB_OUTPUT / "网页代码" / "dist" / "research-model.json").read_text(encoding="utf-8"))
    coeff = pd.read_csv(HEAT / "8类细胞谱系Cox系数.csv")
    assert len(heat) == heat["患者代号"].nunique() == 455 and len(heat.columns) == 11
    assert set(heat["患者代号"]) == set(all_genes.patient)
    assert set(selected.patient) == {x["代号"] for x in audit["图中患者"]}
    assert (selected.split == "test").all()
    assert all_genes.weighted_r.abs().max() <= 1.00001
    assert all_genes.weighted_detection.min() >= 0.05
    assert all_genes.groupby(["patient", "direction"]).size().max() == 5
    np.testing.assert_allclose(heat.iloc[:, 3:].sum(axis=1), heat["Cox风险评分"], atol=1e-10, rtol=0)
    assert coeff.group_id.tolist() == [r["key"] for r in model["groups"]]
    np.testing.assert_allclose(coeff.coef, [r["beta"] for r in model["groups"]], atol=1e-12, rtol=0)
    for path in OUT.rglob("*.csv"):
        if path.name == "example-bulk.csv":
            continue
        assert not re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:\b|-)", path.read_text(encoding="utf-8-sig"), re.I), path
    return audit


def guide(audit, sha):
    sample_names = "、".join(item["代号"] for item in audit["图中患者"])
    info = f"""# 黑色素瘤风险图谱与网页交付

2026 年 11 月 26 日

## 01 患者的基因表达与模型风险关联

主图为 [患者基因与模型风险关联.png](01_患者基因风险关联/患者基因与模型风险关联.png)。图中 {sample_names} 是按测试组风险分位选出的 4 位患者。每位显示正、负方向各 4 个关联靠前的基因。使用同一患者代号可在热图和 CSV 中对应查阅。

横轴是患者加权 Pearson 相关系数。对每位患者，用反卷积权重在参考细胞中比较基因表达与 8 类细胞的 Cox 系数。图中基因已在该患者的 bulk 样本检出。相关系数用于筛选模型关联线索。目录内另有 455 位患者各方向排名前 5 的基因表。

## 02 细胞状态风险热图

主图为 [细胞状态风险贡献热图.png](02_细胞状态风险热图/细胞状态风险贡献热图.png)。有 455 列患者和 8 行细胞谱系。格子为估计比例乘以该谱系的 Cox 系数。红色和蓝色分别表示正、负贡献。患者按各项贡献相加得到的风险评分排序。颜色超出范围的贡献在对应 CSV 中保留原值。

## 03 样本分析网页

打开 [TME Atlas 黑色素瘤生存分析]({SITE})。每个样本提交一份 bulk RNA-seq 原始计数文件，可多选。网页报告含风险分组、参考队列 KM 曲线、细胞比例与贡献和基因表达。点「查看项目案例」可打开 TCGA-SKCM 的去标识案例。[一页案例 PDF](03_网页/代表性患者案例.pdf)

网页代码单独放在 `03_网页/网页代码`。本地运行时，在此目录打开终端，执行 `py -3.10 -m http.server 8765 --bind 127.0.0.1 --directory dist`，然后在浏览器打开 `http://127.0.0.1:8765/`。运行成品需要 Python 3.10 或其他可提供静态文件的 HTTP 服务。

## 04 实验论文

《基于 scSurv 的黑色素瘤生存风险分解与验证》按论文体例撰写。正文包括 100 次基线复现、模型对照、两张主图、代表性患者和外部验证。 [Word 稿](04_实验论文/黑色素瘤生存风险分解_实验论文.docx) · [PDF](04_实验论文/黑色素瘤生存风险分解_实验论文.pdf)

## 核对

两张图和网页使用同一组 8 类细胞谱系及 Cox 系数。两张图来自原有 TCGA-SKCM 队列和已保存的反卷积权重。网页使用样本表达估计新权重，再应用固定 Cox 系数。图和随包表格用患者代号标记。网页和报告仅供科研。

网页源代码版本 `{sha}`。图表复算结果见 `图表核对.json`，各文件的 SHA-256 见 `文件校验.json`。
"""
    (OUT / "交付说明.md").write_text(info, encoding="utf-8")


def zip_and_verify():
    files = sorted(path for path in OUT.rglob("*")
                   if path.is_file() and path.name != "文件校验.json")
    checksums = {path.relative_to(OUT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    manifest = OUT / "文件校验.json"
    manifest.write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_path = OUT.with_suffix(".zip")
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in [*files, manifest]:
            archive.write(path, Path(OUT.name) / path.relative_to(OUT))
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files) + 1
        for path, checksum in checksums.items():
            assert hashlib.sha256(archive.read(OUT.name + "/" + path)).hexdigest() == checksum, path
    print(f"Verified {len(files)} files and archive CRC. ZIP bytes: {archive_path.stat().st_size}.")


if __name__ == "__main__":
    WEB_OUTPUT.mkdir(exist_ok=True)
    commit = release_files()
    result = verify_figures_and_model()
    guide(result, commit)
    zip_and_verify()
