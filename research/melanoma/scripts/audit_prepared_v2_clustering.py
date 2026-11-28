"""Check already-computed partitions without changing the primary annotation.

Scope: proposal 7.3 and resolution/seed sensitivity in 8.5. No new model,
survival-based selection, deletion, or replacement of source artifacts.
"""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='4'
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.analysis_deps'))
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import review_cell_states as review

BASE=ROOT/'outputs/cell_state_annotation_20261113_v2'
OUT=ROOT/'outputs/clustering_audit_20261113_v2'
KEYS={'primary_r06_seed42':'within_state','r03_seed42':'within_r03',
      'r10_seed42':'within_r10','r06_seed43':'within_seed43'}


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'audit_protocol.json').exists():raise RuntimeError('Refuse to overwrite completed/started audit')
    paths=[BASE/'cell_states_and_latent.h5ad',BASE/'sample_paired_state_program_evidence.json',
           ROOT/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad',
           ROOT/'data/state_review_protocol_v2.json',ROOT/'scripts/review_cell_states.py']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    protocol=read(ROOT/'data/state_review_protocol_v2.json')
    save('audit_protocol.json',{'source_sha256':hashes,'partitions':KEYS,
        'new_clustering_computed':False,'patient_outcomes_used':False,'primary_annotation_changed':False,
        'rules':protocol,'q_value_families':'BH separately within each complete partition-specific set of tested program pairs',
        'scope':'Descriptive/exploratory same-data sensitivity; do not choose settings solely to make target programs pass'})
    a=sc.read_h5ad(paths[2]);derived=sc.read_h5ad(paths[0])
    assert a.obs_names.equals(derived.obs_names)
    a.obs=derived.obs.copy();a.obsm['X_scsurv']=derived.obsm['X_scsurv'].copy()
    anchors=review.add_identity_scores(a)
    panels=read(ROOT/'data/marker_sets_v1.json')['sets']
    panel_genes={p['id']:p['genes'] for p in panels}
    panel_genes.update(read(BASE/'heldout_pathway_panels.json')['panels'])
    all_evidence={};summaries=[];cluster_rows=[]
    for partition,key in KEYS.items():
        print('Reviewing existing partition',partition,flush=True)
        metadata=review.state_metadata(a,key,anchors)
        rows=review.evidence(a,key,panel_genes,metadata,protocol)
        all_evidence[partition]=rows
        save(partition+'_state_program_evidence.json',rows)
        for m in metadata:
            obs=a.obs.loc[a.obs[key]==m['state_id']]
            candidate=[r['program'] for r in rows if r['state_id']==m['state_id'] and r['passes_exploratory_review'] and not r['program'].startswith('heldout_')]
            pathway=[r['program'] for r in rows if r['state_id']==m['state_id'] and r['passes_exploratory_review'] and r['program'].startswith('heldout_')]
            paired=[r['n_pairs'] for r in rows if r['state_id']==m['state_id']]
            cluster_rows.append({'partition':partition,'state_id':m['state_id'],'lineage':m['lineage'],
                'n_cells':m['n_cells'],'n_samples':m['n_samples'],
                'largest_sample_fraction':m['largest_sample_fraction'],
                'eligible_paired_samples':max(paired) if paired else None,
                'below_30_cells':m['n_cells']<protocol['min_state_cells'],
                'source_dominance_over_half':m['largest_sample_fraction']>protocol['max_single_sample_fraction'],
                'source_identity_review_cells':int(obs.source_identity_review_flag.sum()),
                'QC_flag_fraction':float(obs.outlier_review_flag.mean()),
                'median_detected_genes':float(obs.matrix_detected_genes.median()),
                'supported_programs':';'.join(candidate),'supported_pathways':';'.join(pathway)})
        for lineage in sorted(a.obs.lineage.unique()):
            if lineage=='Undefined':continue
            sub=a.obs.loc[a.obs.lineage==lineage]
            units=[m for m in metadata if m['lineage']==lineage]
            er=[r for r in rows if r['lineage']==lineage]
            summaries.append({'partition':partition,'lineage':lineage,'cells':len(sub),'clusters':len(units),
                'cluster_sizes':';'.join(str(m['n_cells']) for m in sorted(units,key=lambda m:-m['n_cells'])),
                'below_30_cell_clusters':sum(m['n_cells']<protocol['min_state_cells'] for m in units),
                'over_half_one_sample_clusters':sum(m['largest_sample_fraction']>.5 for m in units),
                'max_eligible_paired_samples':max((r['n_pairs'] for r in er),default=None),
                'supported_program_pairs':sum(r['passes_exploratory_review'] and not r['program'].startswith('heldout_') for r in er),
                'supported_pathway_pairs':sum(r['passes_exploratory_review'] and r['program'].startswith('heldout_') for r in er),
                'ARI_vs_primary':float(adjusted_rand_score(sub.within_state,sub[key])),
                'ARI_vs_source_sample':float(adjusted_rand_score(sub.samples,sub[key])),
                'NMI_vs_source_sample':float(normalized_mutual_info_score(sub.samples,sub[key])),
                'interpretation':'Sample association may be biological or technical; no automated batch-failure verdict'})
    original=read(BASE/'sample_paired_state_program_evidence.json')
    reconstructed=all_evidence['primary_r06_seed42']
    assert len(original)==len(reconstructed)
    for x,y in zip(original,reconstructed):
        assert (x['state_id'],x['program'],x['passes_exploratory_review'])==(y['state_id'],y['program'],y['passes_exploratory_review'])
        for key in ['p','q_BH','median_effect_SD']:
            assert (x[key] is None and y[key] is None) or (x[key] is not None and y[key] is not None and abs(x[key]-y[key])<1e-10)
    pd.DataFrame(summaries).to_csv(OUT/'partition_lineage_diagnostics.csv',index=False)
    pd.DataFrame(cluster_rows).to_csv(OUT/'all_partition_cluster_diagnostics.csv',index=False)
    # Match memberships instead of comparing arbitrary cluster IDs across settings.
    matches=[]
    for source in original:
        if not source['passes_exploratory_review']:continue
        mask=(a.obs.within_state==source['state_id']).to_numpy()
        for partition,key in KEYS.items():
            if partition=='primary_r06_seed42':continue
            eligible=[r for r in all_evidence[partition] if r['lineage']==source['lineage'] and r['program']==source['program']]
            best=None
            for r in eligible:
                alt=(a.obs[key]==r['state_id']).to_numpy()
                intersection=int((mask&alt).sum());union=int((mask|alt).sum())
                candidate={'primary_state':source['state_id'],'lineage':source['lineage'],'program':source['program'],
                    'partition':partition,'best_matching_state':r['state_id'],
                    'jaccard':intersection/union,'primary_members_retained':intersection/int(mask.sum()),
                    'alternative_cluster_purity':intersection/int(alt.sum()),
                    'alternative_supports_same_program':r['passes_exploratory_review'],
                    'alternative_q_BH':r['q_BH'],'alternative_n_pairs':r['n_pairs'],
                    'alternative_review_reasons':';'.join(r['review_reasons'])}
                if best is None or candidate['jaccard']>best['jaccard']:best=candidate
            if best:matches.append(best)
    pd.DataFrame(matches).to_csv(OUT/'supported_program_membership_sensitivity.csv',index=False)
    # Re-check observed markers for coarse endothelial clusters; purely diagnostic.
    sub=a[a.obs.lineage=='Endo.'].copy()
    expressed=np.asarray((sub.X>0).sum(axis=0)).ravel()>0
    sc.tl.rank_genes_groups(sub,groupby='within_r03',method='wilcoxon',n_genes=50,
        tie_correct=True,corr_method='benjamini-hochberg',mask_var=expressed,use_raw=False,pts=True)
    sc.get.rank_genes_groups_df(sub,group=None).to_csv(OUT/'endothelial_r03_top50_markers.csv',index=False)
    # A compact static figure makes cluster sizes and source dominance comparable.
    chosen=[x for x in cluster_rows if x['lineage'] in ['CAF','Endo.'] and x['partition'] in ['primary_r06_seed42','r03_seed42']]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,lineage in zip(axes,['CAF','Endo.']):
        rows=[x for x in chosen if x['lineage']==lineage]
        labels=[('r0.6 ' if r['partition'].startswith('primary') else 'r0.3 ')+r['state_id'].split('__')[-1] for r in rows]
        ax.barh(range(len(rows)),[r['n_cells'] for r in rows],color=['#be5a42' if r['source_dominance_over_half'] else '#427a9d' for r in rows])
        ax.axvline(30,color='black',linestyle='--',label='Existing min size: 30')
        ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis();ax.set_xlabel('Cells per cluster');ax.set_title(lineage)
        ax.legend(fontsize=8)
    fig.suptitle('Cluster size check; orange = more than half from one source sample')
    fig.tight_layout();fig.savefig(OUT/'CAF_Endo_cluster_size_check.png',dpi=170,bbox_inches='tight');plt.close(fig)
    unchanged={name:sha(ROOT/name)==value for name,value in hashes.items()}
    assert all(unchanged.values())
    checks={'source_files_unchanged':all(unchanged.values()),'primary_evidence_exactly_reproduced':True,
        'all_partitions_account_for_all_cells':all(sum(x['n_cells'] for x in cluster_rows if x['partition']==p)==7186 for p in KEYS),
        'cross_setting_matches_use_cell_membership':True,'model_not_retrained':True,'primary_labels_not_replaced':True}
    assert all(checks.values())
    save('verification_results.json',{'checks':checks,'source_unchanged':unchanged,'all_checks_passed':True,
        'mitochondrial_QC_completed':False,'biological_states_confirmed':False})
    save('run_status.json',{'phase':'complete','existing_partitions_reviewed':len(KEYS),
        'primary_analysis_changed':False,'risk_aggregation_started':False})
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)


def report():
    frame=pd.read_csv(OUT/'partition_lineage_diagnostics.csv')
    clusters=pd.read_csv(OUT/'all_partition_cluster_diagnostics.csv')
    matches=pd.read_csv(OUT/'supported_program_membership_sensitivity.csv')
    global_counts=pd.read_csv(BASE/'global_cluster_celltype_counts.csv',index_col=0)
    assert read(OUT/'verification_results.json')['all_checks_passed']
    coarse=read(OUT/'r03_seed42_state_program_evidence.json')
    seed=read(OUT/'r06_seed43_state_program_evidence.json')
    primary=read(OUT/'primary_r06_seed42_state_program_evidence.json')
    mixed=global_counts.loc[9]
    assert int(mixed['CAF'])==69 and int(mixed['Endo.'])==83
    lines=['# 当前进度与聚类核查（2026-11-13）','',
        '## 现在到第几步','',
        '按用户列出的顺序，现在执行到第 3 步“细胞状态注释”，并依本次要求停在该步核查聚类。第 1 步有可用输入，但线粒体质控按用户要求暂存，不能称全部完成；第 2 步已跑完；第 3 步计算完成但部分注释不稳，不能把“代码跑完”写成“状态已确认”。','',
        '| 步骤 | 当前这一轮的状态 |','|---|---|',
        '| 1 数据准备 | 已提供单细胞、bulk/生存、共同基因、表达处理、样本协变量及 marker；MT 缺失等原有限制继续保留，样本协变量输入不表示批次影响已完全消除 |',
        '| 2 scSurv baseline | 新输入已从随机初始化完成 VAE、反卷积、Cox 与四项评估；测试 C-index 0.5883，log-rank p=0.6753；反卷积组成尚未独立验证 |',
        '| 3 状态注释 | 整体 14 簇；来源类型内 50 簇加一个来源未确定组；现在核查分组是否过细、来源样本影响以及程序稳定性 |',
        '| 4 风险聚合 | 新版尚未执行；旧版结果不能代替 |',
        '| 5 患者图谱与分型 | 新版尚未执行 |',
        '| 6 对照、临床调整、通路与稳健性验证 | 有历史版本；本轮只有注释相关通路打分、分辨率和种子敏感性，不能称整套验证完成 |','',
        '## 核查结论','',
        '**聚类不是完全失败，但不能把当前分组全部当成可靠功能状态。确实存在小类分得过细、部分簇来源集中，以及注释随参数变化的问题。**','',
        '### 1. 整体聚类没有自动把 CAF 和内皮细胞分开','',
        f"在整体第 9 簇的 {int(mixed.sum())} 个细胞中，来源标为 CAF 的有 69 个，内皮有 83 个，分别占全部 CAF 的 {69/106:.1%} 和全部内皮的 {83/104:.1%}。因此不能把这个整体簇直接叫作纯 CAF 或纯内皮。其 marker 也不是一个已经独立确认的功能标签。",
        '后续“类型内聚类”使用了原研究的细胞类型标签，把 CAF 与内皮先分开后再细分。这是借助来源信息做状态分析，不能说模型已独立识别开这两类细胞。','',
        '### 2. 内皮细胞确实有分组过细的问题，但降低分辨率仍未解决来源比较不足','',
        '104 个内皮在主要分辨率 0.6 下分成 27、23、21、18、15 个细胞的 5 簇，全部低于现有规则的每簇至少 30 个细胞。这个 30 是项目此前冻结的探索性规则，不是原论文规定的通用生物学界限。',
        '分辨率 0.3 时为 44、42、18 个细胞的 3 簇，改善了簇大小；但每簇最多仍只有 1 个来源样本满足“该簇和其余同类型细胞各至少 3 个”的比较条件，而现有规则要求至少 4 个。故不能只靠降低分辨率就确认血管生成状态。','',
        '### 3. CAF 的主要问题不是簇数不稳定，而是跨来源比较不足','',
        '106 个 CAF 分为 37、36、33 个细胞，分辨率从 0.6 改成 0.3、或种子从 42 改成 43，成员分组完全相同（ARI=1）。因此不能简单认定是这两个设置造成 CAF 分簇不稳。',
        '三个簇分别只有 0、3、3 个合格配对来源样本；后两个簇分别有 63.9% 和 51.5% 细胞来自一个样本。CAF 相关表达可能存在，但不够支持跨样本可重复的功能细分。来源差异也可能包含真实生物学差异，不能直接等同技术批次。','',
        '### 4. 巨噬细胞的候选程序会随分组改变','',
        '主要设置下没有巨噬候选程序通过全部规则。分辨率 0.3 时，一个 97 细胞的候选簇在 7 个可配对来源样本中出现 SPP1、C1Q、M2-like 三项程序支持（各 BH q≈0.038）。这是同一个簇的三项相关程序，不是新发现三个独立状态，也不能直接定为“抑制性巨噬细胞”。',
        '换种子或更细设置并未重复这个完整结论，所以应保留为分辨率敏感的候选。不能选择刚好让它通过的设置来宣布成功。','',
        '### 5. T 细胞部分程序较能重复，但精确簇边界并不固定','',
        '| 程序 | 原支持的簇数 | 较粗设置仍支持（按成员最佳对应） | 较细设置仍支持 | 换种子仍支持 |','|---|---:|---:|---:|---:|']
    for program,title in [('T_dysfunction_candidate','检查点/功能障碍相关候选'),('T_memory_stemlike_candidate','记忆/初始样候选'),('cytotoxic_program','细胞毒相关程序')]:
        sub=matches.loc[matches.program==program]
        counts=[int(sub.loc[sub.partition==p,'alternative_supports_same_program'].sum()) for p in ['r03_seed42','r10_seed42','r06_seed43']]
        n=int((sub.partition=='r03_seed42').sum())
        lines.append(f'| {title} | {n} | {counts[0]} | {counts[1]} | {counts[2]} |')
    lines += ['',
        '对应簇按细胞成员的 Jaccard 交集/并集选取，不比较 W0/W1 等编号；不同设置中的编号没有天然对应关系。以上计数不保证一一匹配，同一个粗簇可能对应多个原细簇，因此不是独立重复实验的成功率。',
        '多个设置可保留相似的功能程序，但细胞具体分到哪一小簇会改变。不能因为某个程序能重复，就说 50 个簇的边界全部稳定。','',
        '### 6. 增殖相关信号靠近统计边界，不能描述成没有信号','',
        '主要设置 Mal__W0 的 proliferation marker 面板 q=0.0525，只有 BH 一项未达到 0.05；E2F/G2M 通路已得到支持。换种子后，成员高度重叠的 Mal__W1 面板 q=0.0227，且两条通路仍有支持。',
        '这说明有增殖相关线索，但是否通过严格阈值对分组敏感。每个设置分别对全部可检验组合做 BH 校正，检验组合数变化也会影响 q；不能把过线/不过线差别都归因于生物信号变化，或只挑过线的结果汇报。','',
        '## 参数变化的实际结果','',
        '| 类型 | 设置 | 簇大小 | 小于30细胞的簇数 | 超半数来自同一样本的簇数 | 最多可配对来源数 |','|---|---|---|---:|---:|---:|']
    cn={'CAF':'CAF','Endo.':'内皮','Macrophage':'巨噬','Mal':'肿瘤来源'}
    for _,r in frame.loc[frame.lineage.isin(cn)].iterrows():
        value='—' if pd.isna(r.max_eligible_paired_samples) else str(int(r.max_eligible_paired_samples))
        lines.append(f"| {cn[r.lineage]} | {r.partition} | {r.cluster_sizes} | {r.below_30_cell_clusters} | {r.over_half_one_sample_clusters} | {value} |")
    lines += ['', '![CAF和内皮的簇大小核查](CAF_Endo_cluster_size_check.png)','',
        '## 本次做了什么、下一步应怎样处理','',
        '本次复核已有的 4 套分组，重算每套的样本配对证据，并检查簇大小、来源集中度、成员对应和较粗内皮簇的 marker。原主要设置的证据已逐项复现；6 项一致性核查通过，来源文件哈希不变。没有改主要标签、删除细胞、训练模型或计算新版患者风险聚合。',
        '现阶段先保留第三步核查状态。已有证据支持报告部分 T 细胞程序；CAF 和内皮的精细功能标签继续未确定；巨噬和增殖肿瘤保留参数敏感的候选线索。尚未证明新的聚类参数普遍更好，因此不直接替换主要设置。',
        '进入第四步之前，应明确用于风险汇总的类别及未确定组处理，避免把所有缺少功能支持的计算簇包装成已确认细胞状态。所有参考细胞仍须被覆盖，状态求和必须能还原原患者风险；不能根据患者生存显著性挑分组。',
        '第一步的 MT 项继续暂存；本次不能替代它，也不能验证真实 bulk 的细胞组成。','',
        '文件：partition_lineage_diagnostics.csv（逐类型/设置）、all_partition_cluster_diagnostics.csv（逐簇）、各设置 state_program_evidence.json（完整证据）、supported_program_membership_sensitivity.csv（跨设置成员对应）、endothelial_r03_top50_markers.csv（较粗内皮marker）、verification_results.json（核验）。',
        '方法依据：Scanpy Leiden 的分辨率控制分组粗细，较高值倾向更多簇，参见 https://scanpy.readthedocs.io/en/stable/generated/scanpy.tl.leiden.html 。本报告未将分辨率或现有数值门槛当作质量合格标准。']
    (OUT/'当前进度与聚类核查.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    if '--report-only' in sys.argv:report()
    else:
        main()
        report()
