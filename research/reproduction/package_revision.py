"""Package the revised manuscript, website, figures and validation evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_cohorts import DIST, HERE, OUTPUT, ROOT


OLD_PACKAGE = ROOT / "outputs" / "TME_三项交付_20261126"
NAME = "TME_交付修订_20261127"


def copy_files(source, destination, filenames):
    destination.mkdir(parents=True, exist_ok=True)
    for file in filenames:
        shutil.copy2(source / file, destination / file)


def package(website_version):
    destination = HERE / NAME
    for folder in ("01_患者基因风险关联", "02_细胞状态风险热图", "03_网页"):
        shutil.copytree(OLD_PACKAGE / folder, destination / folder, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("网页代码"))
    gene = "高低风险组基因表达差异.png"
    diff = "高低风险组_模型基因差异.csv"
    copy_files(OUTPUT, destination / "01_患者基因风险关联", [gene, diff])
    copy_files(DIST, destination / "01_患者基因风险关联", ["cohort-gene-differences.json"])
    site = destination / "03_网页" / "网页代码"
    shutil.copytree(HERE / "site", site, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git*", ".openai"))
    copy_files(OUTPUT, destination / "04_实验论文", sorted(p.name for p in OUTPUT.glob("*实验论文_20261127.*") if p.suffix in {".docx", ".pdf"}))
    copy_files(OUTPUT, destination / "05_补充验证", [
        "P8_风险亚型稳定性复核.json", "P10_8类网页模型外部验证.json",
        "P10_8类网页模型外部逐样本验证.csv", "P10_8类网页模型外部KM.png",
    ])
    code = destination / "05_补充验证" / "复算代码"
    copy_files(HERE, code, ["prepare_cohorts.py", "replay_external.cjs", "assess_subtypes.py", "export_gene_reference.py"])
    (code / "输入说明.md").write_text(
        "脚本的路径为本次本机路径。复算需要原项目的 GSE91061 表达、基因映射和随访文件，"
        "TCGA 留出测试组的 5,000 基因计数和网页重放分数，以及原项目保存的患者贡献、分组与随访。\n",
        encoding="utf-8")

    materials = destination / "06_答辩材料核对"
    materials.mkdir(exist_ok=True)
    (materials / "核对结果.md").write_text(
        "# 答辩和学生材料核对\n\n"
        "核对了现有交付 ZIP、课程交付目录、项目输出、课堂材料和对应的微信文件目录。"
        "查到的中文 148 页 scSurv PPT 是配套课程，中文 22 页 PPT 是基础课教师讲稿。"
        "没有找到单独的中文研究答辩 PPT、学生独立实践提交和实际答辩原始记录。\n\n"
        "课程目录保留英文方案、问答清单、英文视频初稿和 M8 案例。这些可以用于准备答辩。"
        "收到中文答辩稿、学生原始作业及实际答辩记录后，在此目录归档。\n", encoding="utf-8")
    (destination / "交付说明.md").write_text(
        "# TME 风险图谱交付修订\n\n"
        "2026 年 11 月 27 日\n\n"
        f"1. 论文图 1 和网页使用同一份高低风险组基因比较，较高风险 46 人，较低风险 44 人。"
        f"原四位患者关联图仍可与热图中的代号对应。新增的主图和完整结果表放在 01。\n"
        "2. 02 含原 455 位患者的 8 类贡献热图和结果表。\n"
        "3. 03 含独立网页。上传 bulk 计数后可看本样本的正、负风险关联基因和预设标志基因表达。"
        f"线上状态为「{website_version}」，网址以目录内网址文件为准。原案例 PDF 与截图用于记录该案例的风险和细胞贡献。\n"
        "4. 04 含修订论文。05 含 GSE91061 的 8 类网页模型外部检查和亚型稳定性记录。"
        "外部 C-index 0.5974，95% CI 0.4763–0.7111。8 类亚型生存差异未在验证组出现。\n"
        "5. 06 记录已核实的答辩材料及待补项。完整的课程基线、聚类和稳健性实验凭据见原项目 TME_课程交付_20261126。\n",
        encoding="utf-8")
    manifest = {}
    for p in sorted(destination.rglob("*")):
        if p.is_file() and p.name != "文件校验.json":
            manifest[p.relative_to(destination).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    (destination / "文件校验.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = destination.with_suffix(".zip")
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(destination.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(HERE).as_posix())
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(manifest) + 1
        for path, sha in manifest.items():
            assert hashlib.sha256(z.read(NAME + "/" + path)).hexdigest() == sha
    print(f"{archive} | {len(manifest)} checked files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--website-version", required=True)
    package(cli.parse_args().website_version)
