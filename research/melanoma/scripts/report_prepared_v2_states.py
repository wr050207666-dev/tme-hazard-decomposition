"""Explain and independently check the proposal 7.3 artifacts for the new model."""
from pathlib import Path
import sys
import json
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_deps'))
import numpy as np
import pandas as pd
import scanpy as sc

OUT = ROOT/'outputs/cell_state_annotation_20261113_v2'


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))


def main():
    result=read('annotation_results.json')
    assert read('run_status.json')['phase']=='complete'
    summary=pd.read_csv(OUT/'state_annotation_summary.csv').fillna('')
    evidence=read('sample_paired_state_program_evidence.json')
    metadata=read('state_metadata.json')
    codes=read('state_plot_codes.json')
    derived=sc.read_h5ad(OUT/'cell_states_and_latent.h5ad')
    model=sc.read_h5ad(ROOT/'outputs/scsurv_reproduction_20261112_v2/single_cell_after_scsurv.h5ad',backed='r')
    table=pd.read_csv(OUT/'cell_state_labels_and_scores.csv',index_col=0)
    overlap=pd.read_csv(OUT/'cluster_marker_panel_overlap.csv').fillna('')
    checks={
        'saved_cell_order_matches_model':derived.obs_names.equals(model.obs_names),
        'saved_latent_exactly_matches_new_model':bool(np.array_equal(derived.obsm['X_scsurv'],np.asarray(model.obsm['zl']))),
        'csv_labels_match_h5ad':bool(np.array_equal(table.within_state.to_numpy(),derived.obs.within_state.astype(str).to_numpy())),
        'all_7186_cells_partitioned_once':sum(x['n_cells'] for x in metadata)==7186 and len(table)==7186 and table.index.is_unique,
        'all_59_prior_identity_flags_preserved':bool(np.array_equal(derived.obs.source_identity_review_flag.to_numpy(),model.obs.source_identity_review_flag.to_numpy())),
        'no_overlapping_marker_genes_in_separate_pathways':not bool(set(g for p in read('marker_panel_coverage.json') for g in p['available']) & set(g for p in read('heldout_pathway_panels.json')['panels'].values() for g in p)),
        'summary_counts_match':result['within_type_clusters']==len(summary)==derived.obs.within_state.nunique(),
        'original_file_verification_passed':read('verification_results.json')['all_consistency_checks_passed']}
    model.file.close()
    assert all(checks.values()),checks
    (OUT/'report_verification.json').write_text(json.dumps({'checks':checks,'all_checks_passed':True},indent=2),encoding='utf8')
    names={'Mal':'来源标为恶性的细胞','T.CD4':'CD4 T 细胞','T.CD8':'CD8 T 细胞','T.cell':'其他来源 T 细胞',
        'CAF':'癌相关成纤维细胞（CAF）','Endo.':'内皮细胞','Macrophage':'巨噬细胞','NK':'NK 细胞','B.cell':'B 细胞','Undefined':'来源未确定'}
    lines=['# 新版模型的细胞状态聚类与注释（2026-11-13）','',
        '执行项目文档第 7.3 节。用户已明确要求暂存线粒体质控缺失并继续。使用 2026-11-12 新训练模型，未加载旧状态标签，未重训模型、修改输入或删除细胞。本报告只推进状态注释，不开始患者风险聚合与分型。','',
        '## 先说结果好不好','',
        f"7186 个细胞在整体 latent 上得到 {result['global_clusters']} 个 Leiden 簇；为避免把不同细胞类型的差异直接当成状态，又在已知原类型内划分，得到 {result['within_type_leiden_clusters']} 个 Leiden 簇，另保留 307 个来源未确定细胞为一个未确定组，共 {result['within_type_clusters']} 个候选/未确定单元。这些分组不是 {result['within_type_clusters']} 个已经确认的生物学状态。",
        f"其中 {result['supported_candidate_clusters']} 个候选单元至少有一项预设程序达到沿用的探索性复核规则，主要来自 T 细胞，另有恶性来源细胞的黑色素分化程序。另有 {result['supported_pathway_pairs']} 个通路—簇组合达到规则。说明数据和新版 latent 保留了部分可解释信息；还不能证明数据整体合格或所有目标状态已找到。",'',
        '本次没有得到充分支持的 CAF 功能细分、血管生成功能细分、巨噬细胞目标程序细分或增殖肿瘤状态。支持不足不等于这些细胞不存在，也不能直接归结为数据质量差；候选分组、表达稀疏、跨样本一致性及阈值都会影响结果。','',
        '## 这一步怎样做','',
        '1. 聚类使用新模型保存的 20 维 posterior mean latent；UMAP 只用来画图，不在二维图上聚类。整体邻居数 20、Leiden 分辨率 0.5、种子 42。',
        '2. 类型内细分沿用项目已有规则：邻居数 15、分辨率 0.6、种子 42；另外算 0.3、1.0 和种子 43 的敏感性。不根据本次结果挑一个最好看的参数。',
        '3. marker 用宽基因对象的 22454 个观察基因做比较，数值是按细胞总量归一化后的 log1p 表达，不是 VAE 重建值。分别计算整体簇和类型内簇的前 50 个 marker，Wilcoxon、BH 校正。细胞级 p 值属于聚类后的探索性证据，不作独立患者验证。',
        '4. 保留 18 组预设 marker 面板；逐簇列出正向且 BH≤0.05 的前 50 个 marker 与面板的交集。前 50 未出现某基因，不表示该基因没有表达。',
        '5. 使用原有 Hallmark E2F、G2M、TGF-β、angiogenesis 和 Reactome ECM 通路做打分，去除所有预设 marker 基因，减少重复取证。仍使用同一份数据，不能称独立验证。',
        '6. 同一来源样本内，比较候选簇与其余同类型细胞的分数差，再检查多个样本的方向是否一致。来源样本没有自动当作独立患者。规则与此前冻结的探索性规则相同，包括样本数、来源占比、效应、BH、成组基因和去掉单个基因的敏感性。',
        '7. 没有读取患者生存结局来选簇、定阈值或命名；保留全部来源标签、254 个 QC 标志和 59 个既有身份复核标志。','',
        '## 各类细胞的实际结果','',
        '| 来源类型 | 细胞数 | 候选簇数 | 有预设程序支持的簇数 |','|---|---:|---:|---:|']
    for r in result['by_lineage']:
        lines.append(f"| {names.get(r['lineage'],r['lineage'])} | {r['cells']} | {r['clusters']} | {r['candidate_clusters']} |")
    lines += ['', '表中的 0 不等于该类细胞识别失败。这里检查的是类型内部能否进一步区分目标功能程序；B 细胞没有预设的目标功能细分面板，因此其 0 不作功能筛查失败解释。CAF 等类型内未发现足够差异，也不等于该类型整体不表达 ECM 等相关基因。']
    lines += ['', '## 达到探索性规则的程序及通路','',
        'T_dysfunction_candidate 表示检查点/功能障碍相关候选程序，不能直接翻译成已证明耗竭或有害；cytotoxic_program 表示细胞毒相关表达；T_memory_stemlike_candidate 表示记忆/初始样候选表达。同一簇可以有多个程序，不能强制互斥。','',
        '| 图中编号 | 候选簇 | 程序/通路 | 细胞数 | 可配对来源样本数 | BH q | 前50正向marker与面板交集 |','|---|---|---|---:|---:|---:|---|']
    for r in evidence:
        if not r['passes_exploratory_review']:
            continue
        ov=overlap.loc[(overlap.state_id==r['state_id'])&(overlap.panel==r['program']),'overlap_genes']
        text=ov.iloc[0] if len(ov) else '通路面板；与注释marker不重叠'
        lines.append(f"| {codes[r['state_id']]} | {r['state_id']} | {r['program']} | {r['n_cells']} | {r['n_pairs']} | {r['q_BH']:.4g} | {text or '未进入前50；另见成组表达复核'} |")
    lines += ['', '## 文档目标中尚未得到支持的部分','',
        '| 目标 | 对应检查 | 未通过规则的常见原因（次数可重叠） |','|---|---|---|']
    for lineage,program,label in [('CAF','CAF_activation_candidate','CAF 激活候选'),('CAF','heldout_ECM','CAF 的 ECM'),
        ('CAF','heldout_TGFbeta','CAF 的 TGF-β'),('Endo.','heldout_angiogenesis','内皮的血管生成'),
        ('Mal','proliferation','肿瘤来源细胞增殖'),('Macrophage','macrophage_M2like_candidate','巨噬细胞 M2-like 候选'),
        ('Macrophage','macrophage_SPP1_candidate','巨噬细胞 SPP1 候选')]:
        part=[r for r in evidence if r['lineage']==lineage and r['program']==program]
        reasons=Counter(reason for r in part for reason in r['review_reasons'])
        lines.append(f"| {label} | {sum(r['passes_exploratory_review'] for r in part)}/{len(part)} 个簇达到规则 | "+'; '.join(f'{k}: {v}' for k,v in reasons.most_common(4))+' |')
    lines += ['',
        '恶性来源 Mal__W0 的 E2F 与 G2M 通路均有支持，但小型 proliferation marker 面板没有同时达到规则，因此不直接命名为“已确认增殖肿瘤”。通路结果与 marker 结果应一起报告。',
        f"本轮另有 {result['identity_review_clusters']} 个候选簇触发已有的身份参考表达复核规则，只作提醒，不自动改标签、判双细胞或删除。此前 59 个逐细胞复核标志继续保留；二者是不同层级的提醒。",'',
        '## 图与完整产出','',
        '![新版latent的来源类型、整体簇和类型内候选簇](fig/latent_celltypes_and_clusters.png)','',
        '![来源样本和QC相关信息](fig/latent_samples_and_QC.png)','',
        '![逐簇marker与通路打分](fig/state_marker_pathway_scores.png)','',
        '- state_annotation_summary.csv：每簇细胞数、样本数、候选程序和未确定状态。',
        '- cell_state_labels_and_scores.csv / cell_states_and_latent.h5ad：逐细胞分组、评分和对应 latent。',
        '- global_cluster_top50_markers.csv / within_type_top50_markers.csv：整体及类型内 marker 的实际统计结果。',
        '- cluster_marker_panel_overlap.csv：簇 marker 与预设面板的逐项交集。',
        '- sample_paired_state_program_evidence.json：每个簇—程序的完整样本配对证据和未通过原因。',
        '- marker_panel_coverage.json / heldout_pathway_panels.json：实际可用 marker、通路基因和来源。',
        '- latent_neighborhood_diagnostics.csv / within_type_latent_QC_correlations.csv：邻居、来源样本与已知 QC 指标的描述性诊断，不能直接作为质量通过标准。',
        '- within_lineage_clustering_sensitivity.json：改变分辨率与随机种子的簇数和 ARI；不是全模型重训。',
        '- run_protocol.json / verification_results.json / report_verification.json：设置、输入哈希、不可变性和保存结果核验。','',
        '## 当前可以说什么，不能说什么','',
        '可以说：新版模型完成了文档 7.3 所需的聚类、簇 marker、预设基因集比对和通路打分，有部分程序得到探索性支持，阴性及未确定结果均已保留。',
        '不能说：51 个候选/未确定单元就是 51 个已确认功能状态；线粒体质控已通过；反卷积比例已经验证；已确立抑制性巨噬细胞、CAF风险亚型或有效生存分组。',
        '线粒体问题按用户要求暂存。本轮可解释结果只能增加对部分数据用途的信心，无法恢复线粒体 RNA 占比，也不把数据准备的 all_data_preparation_passed 改为 true。',
        '下一步按文档 7.4，对最终保留的候选/未确定分组计算状态风险贡献，并检查逐状态求和能否还原现有患者风险；不根据风险方向倒推功能命名。']
    (OUT/'新版细胞状态注释结果与解释.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
