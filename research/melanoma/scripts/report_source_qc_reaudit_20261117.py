"""Document actual source-QC audit findings, preserving historical reports."""
from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qc_reaudit_20261117'
SRC = ROOT / 'data/research_sources/qc_reaudit_20261117'


def main():
    audit = json.loads((OUT / 'source_QC_audit.json').read_text(encoding='utf8'))
    cells = pd.read_csv(OUT / 'per_cell_source_QC_recomputation.csv')
    boundary = cells[cells.mean_E_97_HGNC_mapped_present < 3]
    boundary.to_csv(OUT / 'housekeeping_10_cells_sensitive_to_HPRT_mapping.csv', index=False)
    cells[cells.mean_E_98_denominator_missing_as_zero_sensitivity_only < 3].to_csv(
        OUT / 'housekeeping_16_cells_zero_fill_sensitivity_only.csv', index=False)
    source_inventory = []
    for p in sorted(SRC.iterdir()):
        if p.is_file():
            source_inventory.append({'file':p.name, 'bytes':p.stat().st_size,
                'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    (OUT / 'research_source_file_manifest.json').write_text(json.dumps(source_inventory,indent=2),encoding='utf8')
    assert audit['all_three_local_sizes_match_fresh_official_HTTP_content_length']
    assert all(not x['mitochondrial_reference_matches'] for x in audit['matrices'].values())
    assert len(boundary) == 10
    hk = audit['housekeeping_recomputed']
    assert hk['metrics']['mean_E_96_exact_matches']['below_3'] == 0
    assert hk['metrics']['mean_E_97_HGNC_mapped_present']['below_3'] == 10
    assert audit['training_inputs_and_protocol_unchanged']
    report = '''# 线粒体与 housekeeping 原始数据复核（2026-11-17）

本轮直接重新读取官方 counts、官方已转换的 TPM/E 表和细胞注释，不用当前5000个模型基因反推原始质控。问题是“是否读错、是否下载不全、能否复算原研究筛选”，不是用新的经验阈值挑选细胞。

## 这次得到的结论

1. GEO公开的三份处理文件本地都有，字节数逐一等于本轮官方HTTP响应的Content-Length；重新读到压缩流末尾，CRC及长度校验通过。两张表达表均为23686基因×7186细胞，基因/细胞顺序相同，细胞顺序与注释完全一致，所有行列数、有限非负值检查通过。没有发现这三份文件漏下载、下载截断或把行列读反的证据。
2. 依据原研究hg19/GRCh37参考，从Ensembl官方取得37个线粒体基因的名称和编号；两张发布表都没有匹配到这些基因。去掉连字符会产生MT-TP/MTTP的假匹配；HGNC确认本表MTTP在4q23，是核基因，不能算进线粒体。不能把线粒体比例填0，也不能用核编码的线粒体功能基因代替分子。
3. 已独立复算housekeeping，不再是“完全没算”。但旧名映射会改变10个边界细胞是否过阈值，原作者具体匹配代码尚未取得，因此“已复算”与“完全确认原作者口径”需要区分。

## 下载与读表检查

| 文件 | 本地字节数 | 官方本轮字节数 | 本轮检查 |
|---|---:|---:|---|
| GSE115978_counts.csv.gz | 51508919 | 51508919 | 完整gzip CRC、全部CSV行、整数非负计数 |
| GSE115978_tpm.csv.gz | 238431804 | 238431804 | 完整gzip CRC、全部CSV行、有限非负表达 |
| GSE115978_cell.annotations.csv.gz | 101286 | 101286 | 完整gzip CRC、7186细胞及六列注释 |

官方补充目录和本轮GEO系列记录均列出这三份文件。此检查证明本地与公开发布文件在大小、结构和压缩完整性上一致；没有新下载官方全部文件做逐字节远程哈希比较，不把这些检查说成远程哈希一致。

线粒体比例一般需要同一个细胞的“线粒体基因计数之和/全部基因计数之和”。发布表缺少可识别的线粒体基因行，分子无法恢复；全部基因分母也可能已经受上游筛选影响。这是目前公开处理文件的限制，不等于细胞没有线粒体，也不等于RNA整体没有测到。

还核查了原研究作者代码livnatje/ImmuneResistance，完整代码zip可读且ZIP完整性检查通过；Data/README把额外R数据指向Broad Single Cell Portal的ImmRes_Rfiles.zip。该Portal当前网页注明下载需登录，本轮公开study_files请求返回401。因此尚未取得该额外数据包，不能断言其中必定没有更多表达或质控信息。门户展示39744细胞/60975基因是整个研究页面的统计，未核实为同一批7186个SMART-Seq2细胞，不能直接拿来替代。

GEO及原数据论文说明原始测序reads走dbGaP，不能把GEO三份processed文件称为全部原始测序数据。scSurv的Zenodo17793054页面列的是软件存档，并非该数据集完整测序存档；本轮其文件内容下载返回403，未冒称已检查其中所有文件。PyPI安装也不能补回源表达表缺少的基因。

## housekeeping 实际怎么算、算到了什么

原数据论文Cell2018的方法要求：检测基因数至少1700；参考Tirosh2016的housekeeping基因，逐细胞平均E至少3。E=log2(TPM/10+1)。GEO名为tpm的表已经在这个尺度上，所以本轮直接平均发布E值，没有再次log、总量缩放或用模型5000基因计算。

取得Michorlab/tnbc_scrnaseq研究作者公开的98基因名单，README明确归于Tirosh2016；另取得rheinbaylab/LOY_in_primary_tumors的副本，后者明确删除PRPS1L3，其余97基因与前者逐项一致。原始2016补充表S16的xlsx链接此次返回HTML验证页，未取得有效xlsx。因此名单是有出处且经副本核对的研究代码副本，不能写成“原S16原件已验证”。

98个名字中96个在GEO表达表中直接存在。HPRT是旧名，HGNC:5157确认现名HPRT1，表达表里有HPRT1；PRPS1L3不在表达表中。没有把未测到的基因当作真实测得0。

| 计算口径 | 每细胞平均的基因数 | 达到E≥3 | 低于3 | 最低均值 |
|---|---:|---:|---:|---:|
| 按名单原名与表达表取交集 | 96 | 7186 | 0 | 3.004844 |
| 加入HGNC确认的HPRT→HPRT1映射，仍只用表内基因 | 97 | 7176 | 10 | 2.973866 |
| 缺失项按0、分母取98，仅作为敏感性计算 | 98 | 7170 | 16 | 2.943520 |

为什么会出现差别：这10个细胞的HPRT1发布E值均为0，原来96基因均值约为3.00–3.03，再加入一个0，均值就稍低于3。97基因口径下这10个细胞均值为2.973866–2.999742，分布在8个来源样本。不能只挑“7186全通过”的口径证明数据好，也不能直接断定这10个细胞是坏细胞；需要确认原作者原名取交集还是做过旧名替换，以及缺失基因的分母规则。

直接匹配的96基因结果与公开保留7186个细胞一致，可作为原作者可能按原名取交集的线索，尚不足以证明其实际实现。原研究作者公开仓库未提供上游housekeeping筛选代码，额外R数据仍需相应访问。后续有了原S16及原始筛选实现，可以用已保存的逐基因/逐细胞数据直接核对，不必再次从零准备。

检测基因数也从发布E独立复算：7186/7186细胞与注释no.of.genes完全一致，最低1707，没有低于1700者；整数counts按非零重算则有34个低于1700，不能将两种口径互换。这34个不能因此直接删除。

## 对正在做的100次复现有什么影响

本轮没有调整细胞、没有重建模型输入，也没有改变训练脚本或实验规定。单细胞模型计数、bulk模型计数、患者临床表、基因顺序及两份复现/汇总脚本共6文件的前后SHA256一致。

当前可以报告：本地公开发布文件完整；表格解析与标签对齐通过；原研究检测基因数可精确复现；housekeeping已按明确的多种口径算出实际结果。不能报告：线粒体比例通过、全部原始测序数据已获取、原作者housekeeping筛选实现已完全确认，或整个数据准备所有要求均无缺口。

## 产出与来源

- source_QC_audit.json：完整检查、统计及输入前后哈希。
- per_cell_source_QC_recomputation.csv：7186个细胞的原注释、检测基因数及三种housekeeping均值/阈值判断。
- housekeeping_gene_matching.csv：98基因逐项名称匹配。
- housekeeping_10_cells_sensitive_to_HPRT_mapping.csv：旧名映射影响到的10个边界细胞。
- housekeeping_16_cells_zero_fill_sensitivity_only.csv：缺失补0敏感性口径的16个细胞，不作为正式剔除名单。
- mitochondrial_GRCh37_gene_reference.csv：官方37个线粒体基因及坐标。
- research_source_file_manifest.json：此次保留来源文件及SHA256；部分失败下载保留为HTML或错误日志，不能当作有效附件。
- 核查脚本：scripts/reaudit_source_qc_20261117.py；报告脚本：scripts/report_source_qc_reaudit_20261117.py。

来源：

- GEO官方目录：https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115978/suppl/
- GEO系列记录：https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978
- 原数据论文：https://doi.org/10.1016/j.cell.2018.09.006 （本地PDF提取文本第18–19页）
- 原数据研究作者代码：https://github.com/livnatje/ImmuneResistance
- 98基因研究代码副本：https://github.com/Michorlab/tnbc_scrnaseq/blob/master/data/housekeepers.txt
- 另一明确标注修改的副本：https://github.com/rheinbaylab/LOY_in_primary_tumors/blob/master/Files/tirosh_house_keeping.txt
- HGNC HPRT1：https://rest.genenames.org/fetch/symbol/HPRT1
- HGNC MTTP：https://rest.genenames.org/fetch/symbol/MTTP
- Ensembl GRCh37：https://grch37.rest.ensembl.org/overlap/region/human/MT:1-16569?feature=gene;content-type=application/json
- 原始S16入口：https://pmc.ncbi.nlm.nih.gov/articles/PMC4944528/ （有效原xlsx此次未取得）
'''
    (OUT / '线粒体与housekeeping复核结果.md').write_text(report, encoding='utf8')
    update = ('2026-11-17 原始QC重读更新：GEO三份公开处理文件均完整，字节数与本轮官方HTTP一致；两表达表逐行重读与gzip CRC通过，23686基因×7186细胞同序。GRCh37官方37个线粒体基因未匹配到；MTTP已经HGNC核实为4q23核基因，不能误当MT-TP。housekeeping已实际独立复算：研究代码副本98基因中96原名匹配，7186全部E≥3；HPRT旧名映射至HPRT1后97基因，7176通过、10个边界细胞低于3。原S16原件及原作者名称/缺失分母口径尚未确认；不把已复算写成原始筛选完全复现。额外Broad R数据下载需登录（本轮401），不能断言所有其他来源均无MT资料。详见 `outputs/qc_reaudit_20261117/线粒体与housekeeping复核结果.md`。训练输入与脚本6文件哈希前后不变。此条更新先前“housekeeping完全未算”的状态，不追改历史报告。\n\n')
    for name in ['PROJECT_PROGRESS.md','DOCUMENT_TASK_CHECKLIST.md']:
        p = ROOT / name
        s = p.read_text(encoding='utf8')
        if update not in s:
            first, rest = s.split('\n', 1)
            p.write_text(first+'\n\n'+update+rest.lstrip('\n'),encoding='utf8')
    print('Report and progress updated; original training inputs unchanged.')


if __name__ == '__main__':
    main()
