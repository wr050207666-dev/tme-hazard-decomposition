"""Validate and report the fresh preparation-v2 baseline, after run completes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/scsurv_reproduction_20261112_v2'


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))


def main():
    status=read('run_status.json')
    assert status['phase']=='complete', 'Fresh run must finish before reporting.'
    protocol=read('run_protocol.json')
    verification=read('verification_results.json')
    stages=read('stage_training_summary.json')
    metrics=read('survival_metrics.json')
    scores=pd.read_csv(OUT/'patient_risk_scores.csv',index_col=0)
    history=pd.read_csv(OUT/'training_history.csv')
    assert protocol['fresh_initialization'] and not protocol['old_checkpoint_loaded']
    assert len(stages)==3 and [r['stage'] for r in stages]==['sc','bulk','beta_z']
    assert verification['inputs_unchanged'] and verification['all_training_metrics_finite']
    assert len(scores)==423 and scores.index.is_unique
    assert np.isfinite(scores.risk_score).all()
    assert sum(verification['patient_split_sizes'].values())==423
    threshold=metrics['threshold_training_median']
    assert np.isclose(threshold,scores.loc[scores.split=='train','risk_score'].median())
    assert np.array_equal(scores.high_risk_train_median,scores.risk_score>=threshold)
    risk_rows=[]
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),layout='constrained')
    for ax,name in zip(axes,['train','validation','test']):
        frame=scores[scores.split==name]
        m=metrics['results'][name]
        assert len(frame)==m['n']
        c=float(concordance_index(frame.time_days,-frame.risk_score,frame.event))
        assert np.isclose(c,m['c_index'])
        high=frame.risk_score>=threshold
        if high.any() and (~high).any():
            p=logrank_test(frame.loc[high,'time_days'],frame.loc[~high,'time_days'],
                event_observed_A=frame.loc[high,'event'],event_observed_B=frame.loc[~high,'event']).p_value
            assert np.isclose(p,m['logrank_p_train_median_cut'])
        for mask,label,color in [(~high,'Low risk','#3F8C9D'),(high,'High risk','#C15C5C')]:
            if mask.any():
                km=KaplanMeierFitter()
                km.fit(frame.loc[mask,'time_days']/365.25,frame.loc[mask,'event'],label=f'{label} (n={int(mask.sum())})')
                km.plot_survival_function(ax=ax,ci_show=True,color=color)
        pvalue=m['logrank_p_train_median_cut']
        pstr=f'{pvalue:.3g}' if pvalue is not None else 'NA'
        ax.set_title(f'{name.capitalize()} (n={len(frame)})\nC-index={c:.3f}; log-rank p={pstr}')
        ax.set(xlabel='Years',ylabel='Survival probability',ylim=(0,1.02))
        ax.spines[['top','right']].set_visible(False)
        row={'split':name,'patients':len(frame),'events':int(frame.event.sum()),
             'c_index':c,'logrank_p':pvalue,'high_risk_n':int(high.sum()),'low_risk_n':int((~high).sum())}
        for auc in m['auc']:
            row[f'AUC_{int(auc["years"])}y']=auc['auc']
        risk_rows.append(row)
    fig.savefig(OUT/'baseline_KM.png',dpi=170)
    plt.close(fig)
    pd.DataFrame(risk_rows).to_csv(OUT/'baseline_metrics.csv',index=False,encoding='utf-8-sig')

    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for row in risk_rows:
        axes[0].bar(row['split'],row['c_index'],color={'train':'#496F8B','validation':'#7EA69A','test':'#D49D60'}[row['split']])
        axes[0].text(row['split'],row['c_index']+.015,f"{row['c_index']:.3f}",ha='center')
    axes[0].axhline(.5,color='gray',linestyle='--',linewidth=1)
    axes[0].set(ylim=(0,1),ylabel='C-index',title='Full-reference risk, fixed patient split')
    for name in ['train','validation','test']:
        vals=metrics['results'][name]['auc']
        axes[1].plot([r['years'] for r in vals],[np.nan if r['auc'] is None else r['auc'] for r in vals],'o-',label=name)
    axes[1].set(ylim=(0,1),xticks=[1,3,5],xlabel='Years',ylabel='Time-dependent AUC',title='Training censoring reference; no threshold tuning')
    axes[1].axhline(.5,color='gray',linestyle='--',linewidth=1)
    axes[1].legend()
    for ax in axes: ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'baseline_Cindex_AUC.png',dpi=170)
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,mode,title in zip(axes,['sc','bulk','beta_z'],['VAE','Deconvolution','Cox survival head']):
        f=history[history.stage==mode]
        if mode=='beta_z':
            ax.plot(f.epoch,-f.validation_metric,label='Validation C-index')
            ax.set_ylabel('Validation C-index')
        else:
            ax.plot(f.epoch,f.train_loss,label='Training loss')
            ax.plot(f.epoch,f.validation_metric,label='Validation loss')
            ax.set_ylabel('Loss')
        ax.set_title(title)
        ax.set_xlabel('Epoch (zero-based)')
        ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'three_stage_training_curves.png',dpi=170)
    plt.close(fig)
    def fmt(v,n=3): return '无法估计' if v is None else f'{v:.{n}f}'
    table='\n'.join('| '+r['split']+' | '+str(r['patients'])+' | '+fmt(r['c_index'])+' | '+fmt(r['AUC_1y'])+' | '+fmt(r['AUC_3y'])+' | '+fmt(r['AUC_5y'])+' | '+fmt(r['logrank_p'],4)+' |' for r in risk_rows)
    stage_table='\n'.join(f"| {r['stage']} | {r['epochs_run']} | {r['elapsed_seconds']/60:.1f} | {'是' if not r['hit_max_epochs'] else '否，达到上限'} |" for r in stages)
    elapsed=status['elapsed_seconds']/60
    report=f'''# 新输入 scSurv 复现结果（2026-11-12）

## 实际完成了什么

使用本轮固定的 7186 个单细胞、423 位患者、5000 个顺序一致的共同基因，从随机初始化重新训练 VAE、反卷积和 Cox 三阶段。没有载入旧模型权重，没有按测试结果调整参数。三阶段及后处理评估耗时约 {elapsed:.1f} 分钟，使用 CPU 4 线程。

| 阶段 | 实际训练轮数 | 耗时（分钟） | 按早停结束 |
|---|---:|---:|---|
{stage_table}

原模型结构、损失、默认学习率和早停规则保留。Windows DataLoader 改为 0 个工作进程，避免子进程重复占用内存。输出在新目录，不覆盖历史结果。

## 四项生存评估

患者按结局分层划分；训练与早停分别使用训练和验证患者，测试结局不参与训练或早停。所有患者表达已参与前面的无监督反卷积，这是同队列条件评估，不是外部患者验证。

最终风险使用全部参考细胞的反卷积比例乘原始细胞系数求和。每位患者的比例和已核查接近 1，风险均为有限值。与训练日志中随机细胞子集计算的 C-index 不同，以下统一报告全部参考细胞推断结果。

| 患者组 | 人数 | C-index | 1 年 AUC | 3 年 AUC | 5 年 AUC | log-rank p |
|---|---:|---:|---:|---:|---:|---:|
{table}

高低风险分组统一使用训练患者风险中位数，未在测试集重新选择阈值。时间依赖 AUC 使用训练组删失分布，保留已有 1/3/5 年评估协议。

指标是否较高、KM 是否显著均据实报告；“完整运行”不等于已经证明模型有效或优于对照。新旧模型的输入基因及随机初始化不同，性能差值不能直接称为算法改进。

## 数据准备的处理决定

本轮继续保留原始来源细胞标签和全部参考细胞。59 个细胞附有 source_identity_review_flag，未删除或自动改为其他身份；该标志和细胞类型标签都不作为模型监督目标。原研究身份判断结合的证据多于本项目少量参考基因，不因近邻或单项表达就推翻来源标签。

两份模型输入使用 count；宽基因归一化表达用于注释。固定 A 选基因方式，不为增加 marker 命中数而更换输入。详见 ../data_preparation_v2/数据准备结论与本次复现约定_20261112.md。

## 仍需保留的限制

- 缺少线粒体特征，不能执行对应筛选；原 housekeeping 质控尚未独立复算，来源与矩阵重算基因数口径仍有差异。
- 细胞类型来源有方法依据，但未逐细胞独立重做；59 个复核标记应在后续状态注释中保留。
- 未独立验证反卷积组成准确性；表达重建损失或生存表现不替代此验证。
- 组织采样与诊断起点 OS 时间关系未完整建立；可用病理百分比不等于分子纯度。
- 尚未据本版新结果重做状态注释、风险聚合、分型、对照或稳健性，不能把旧版结果当成本版配套实验。

这些限制保持，数据准备全项通过标志仍为 false；本次完成的是有明确使用约定的可获得数据复现。

## 主要结果文件

- run_protocol.json：输入/代码哈希、随机种子和运行约定。
- training_console.log、training_history.csv、three_stage_training_curves.png：真实训练过程。
- scsurv_1st_end.pt、scsurv_2nd_end.pt、scsurv.pt：三阶段检查点。
- single_cell_after_scsurv.h5ad：潜变量、重建、反卷积映射及细胞系数。
- bulk_after_scsurv.h5ad、patient_risk_scores.csv：患者结果与实际划分。
- baseline_metrics.csv、survival_metrics.json：四项评估及估计状态。
- baseline_KM.png、baseline_Cindex_AUC.png：生存评估图。
- verification_results.json、report_verification.json：输入未变、数值/结果检查。

复跑脚本：scripts/rerun_scsurv_prepared_v2.py。为防覆盖，该脚本拒绝重用已有协议的输出目录；本次没有自动断点加载旧权重。
'''
    (OUT/'本轮scSurv复现结果与说明.md').write_text(report,encoding='utf8')
    (OUT/'report_verification.json').write_text(json.dumps({'passed':True,
        'fresh_initialization_verified':True,'three_stages_verified':True,
        'patients_checked':423,'Cindex_independently_recomputed':True,
        'training_threshold_and_logrank_recomputed':True,
        'source_inputs_unchanged':True},indent=2),encoding='utf8')
    print(pd.DataFrame(risk_rows).to_string(index=False))
    print('Report and three figures complete.')


if __name__=='__main__':
    main()
