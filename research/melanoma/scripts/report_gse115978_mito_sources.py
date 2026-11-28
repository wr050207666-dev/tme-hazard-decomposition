"""Finalize source evidence; no changes to frozen input or model results."""
from pathlib import Path
import json,hashlib,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mitochondrial_source_audit_20261113'
s=json.loads((OUT/'source_audit_summary.json').read_text(encoding='utf8'))
cells=pd.read_csv(OUT/'TPM_detected_genes_vs_source.csv')
genes=pd.read_csv(OUT/'TPM_gene_inventory.csv').gene.astype(str)
canonical=['MT-ATP6','MT-ATP8','MT-CO1','MT-CO2','MT-CO3','MT-CYB','MT-ND1','MT-ND2','MT-ND3','MT-ND4','MT-ND4L','MT-ND5','MT-ND6','MT-RNR1','MT-RNR2']
normalized={g:re.sub(r'[._]', '-',g.upper().translate(str.maketrans('‐‑‒–—−','------'))) for g in genes}
nonstandard=[g for g,n in normalized.items() if n.startswith('MT-') or n in canonical]
assert not nonstandard
assert len(cells)==cells.cell_id.nunique()==7186
assert cells.source_minus_TPM_positive.eq(0).all()
assert s['TPM_gene_count']==23686 and s['TPM_and_counts_gene_order_equal']
assert not s['TPM_standard_mito_genes_found'] and not s['TPM_mito_alias_candidates_found']
protocol=json.loads((ROOT/'outputs/scsurv_reproduction_20261112_v2/run_protocol.json').read_text(encoding='utf8'))
for name,expected in protocol['input_sha256'].items():
    h=hashlib.sha256()
    with (ROOT/name).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    assert h.hexdigest()==expected
s['nonstandard_MT_prefix_after_separator_case_normalization']=nonstandard
s['source_gene_metric_interpretation']='Published source no.of.genes is exactly reproduced by positive entries in the published log-TPM table for all 7186 cells. Integer-count positive entries are a different observed metric; original unrounded quantification path not independently reconstructed.'
s['models_inputs_sha256_verified_unchanged']=True
(OUT/'source_audit_summary.json').write_text(json.dumps(s,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
(OUT/'verification_results.json').write_text(json.dumps({'passed':True,'TPM_gzip_complete':True,
    'TPM_cells_checked':7186,'TPM_genes_checked':23686,'same_cell_and_gene_order_as_current':True,
    'source_gene_count_reproduced_cells':7186,'model_inputs_unchanged':True,
    'mitochondrial_QC_completed':False,'models_trained':0},indent=2),encoding='utf8')
report='''# GSE115978 线粒体质控来源核查（2026-11-13）

## 结论

在本轮核查的官方 GEO 三份处理文件、7186 条样本元数据及原论文补充表 S2 中，仍没有取得计算逐细胞线粒体 read-count 比例所需的信息。因此保持“无法从这些发布文件复算”，不填 0、不记为质控通过。不修改已固定输入和昨日模型，不新增重做原始测序的任务。

本结论限于已检查的发布文件和指标，不等同于断言作者没有做过任何上游相关处理，也不声称所有可能渠道都不存在更完整资料。

## 官方 GEO 文件与元数据

官方 FTP 补充目录列出三份文件：GSE115978_cell.annotations.csv.gz、GSE115978_counts.csv.gz、GSE115978_tpm.csv.gz。本地前两份已用于准备；本轮完整取得并检查第三份。

| 检查对象 | 实际发现 |
|---|---|
| count 表 | 23686 个基因，已核对标准线粒体基因及常见别名缺失 |
| 官方 TPM 表 | 完整下载 238431804 字节，读取到 gzip EOF 以核对 CRC；23686 基因、7186 细胞 |
| 两张表达表 | 基因与细胞顺序完全相同；TPM 没有额外基因 |
| TPM 线粒体名字检查 | 标准符号、已列常见别名、MT- 前缀均未发现；大小写、点/下划线及常见连接符规范化后也未发现对应 MT- 特征 |
| 注释表 | 仅 samples、cell.types、treatment.group、Cohort、no.of.genes、no.of.reads 六列，没有线粒体比例 |
| GEO family SOFT | 7186 个样本记录，未发现线粒体比例相关字段/提及 |

文件名中的 TPM 容易误导。GEO 官方数据处理说明明确其值已为 log2[(TPM/10)+1]，不是原始 TPM。不能再把该文件按原始 count 或原始 TPM 使用，也不能用 log 值之和直接冒充 read-count 线粒体比例。当前训练使用 count，不受此发现影响。

官方元数据与目录快照保存在 data/research_sources/mitochondrial_source_review_20261113/，下载片段与首次超时日志不作为完整文件依据；最终完整 gzip 的 SHA256 和字节数见 source_audit_summary.json。

## 原论文补充表 S2

已从出版社公开附件取得有效 xlsx：1-s2.0-S0092867418311784-mmc2.xlsx，工作表 TableS2_scRNAseq.QC，标题为 scRNA-seq 实验质量统计，内容包括各粗类型或实验条件的细胞数量、检测基因数中位数、比对 reads 中位数等。

该表没有逐细胞线粒体比例。它能支持原研究做过质控的来源描述，不能替代本项目缺少的指标。另取得 mmc3.xlsx，确认是 Table S3A/S3B 参考基因及特征集，作为后续注释来源保存，本轮未用于替换现有面板或模型特征。

## 一个得到澄清的旧问题：检测基因数

原注释 no.of.genes 与整数 count 中非零基因数此前在全部细胞上有差异，且 count 重算使 34 个细胞低于 1700。

本轮逐细胞计算发布 log-TPM 表中的非零基因数，7186/7186 个细胞均精确等于原注释 no.of.genes，差值范围为 0 到 0。

这将可观察的口径差异定位到两种发布表达表：原注释数值可由 log-TPM 正值精确复现，整数 count 正值不能复现。因此不能互换两种指标后，直接把那 34 个细胞删除。至于原作者未发布的逐步量化/舍入过程为何造成零值差别，本轮没有独立重建，不擅自断言具体原因。housekeeping 质控仍未独立复算。

明细：TPM_detected_genes_vs_source.csv；基因清单：TPM_gene_inventory.csv。

## 关于“特征输入”在本项目中的含义

一个基因对应一个表达特征，某个细胞/患者在该基因上的测量值就是特征值。单细胞矩阵为 7186 行、5000 列；bulk 矩阵为 423 行、相同顺序的 5000 列。

VAE 的编码器读取一个细胞的 5000 个 count 值，并拼接 32 维来源样本 one-hot 辅助输入，学出 20 维 latent。20 维是学到的数字坐标，不是 20 个已命名细胞类型。

bulk 的 5000 基因表达用于反卷积拟合/重建，不能把它描述为每位患者都直接送进同一个单细胞编码器。Cox 阶段利用前面得到的细胞表示及患者-细胞权重形成风险，生存时间与死亡事件用于监督拟合，不作为基因输入特征。

原细胞类型标签、候选 marker 名单用于注释/解释，不是当前 VAE 的监督标签；年龄、性别、分期未拼入本次基础模型，而是后续临床调整的资料。线粒体比例属于当前方案的 QC 指标，尚未取得，也没有填零作为模型特征。

## 来源

- GEO 系列：https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978
- 官方文件目录：https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115978/suppl/
- GEO 官方格式说明示例：https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3197246
- 原论文：https://pmc.ncbi.nlm.nih.gov/articles/PMC6410377/
- 原表 S2：https://ars.els-cdn.com/content/image/1-s2.0-S0092867418311784-mmc2.xlsx

代码：scripts/check_gse115978_mito_sources.py、scripts/report_gse115978_mito_sources.py。未修改模型输入，没有重新训练。
'''
(OUT/'线粒体来源核查与特征输入说明.md').write_text(report,encoding='utf8')
print('Verified complete official TPM, source gene counts and unchanged model inputs; mitochondrial QC remains unavailable.')
