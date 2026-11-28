"""Saved-output validation and fixed reports for the 100-run reproduction."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,value):
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');temp.replace(p)
def number(x):return '无法估计' if x is None or pd.isna(x) else f'{float(x):.4f}'

def report_seed(path):
    path=Path(path);metrics=read(path/'survival_metrics.json');p=pd.read_csv(path/'patient_risk_scores.csv',index_col=0,float_precision='round_trip')
    split=read(path/'patient_split.json')['indices'];threshold=metrics['threshold_training_median'];rows=[];curves=[];checks={}
    assert p.index.is_unique and len(p)==455 and np.isfinite(p.risk_score).all()
    assert np.isclose(threshold,p.loc[p.split.eq('train'),'risk_score'].median())
    assert np.array_equal(p.high_risk_train_median,p.risk_score>=threshold)
    inference=np.load(path/'split_inference.npz')
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),layout='constrained')
    for ax,label in zip(axes,['train','validation','test']):
        f=p.loc[p.split.eq(label)];m=metrics['results'][label];high=f.risk_score>=threshold
        assert np.array_equal(inference[label+'_patients'],np.asarray(split[label]))
        assert np.array_equal(p.iloc[split[label]].risk_score.to_numpy(),inference[label+'_risk'])
        eta=inference[label+'_weights'].astype(float)@inference[label+'_beta'].astype(float)
        assert np.allclose(eta,inference[label+'_risk'],rtol=1e-5,atol=1e-5)
        c=float(concordance_index(f.survival_times,-f.risk_score,f.event));assert np.isclose(c,m['c_index'],atol=1e-10)
        lp=None
        if high.any() and (~high).any():
            lp=float(logrank_test(f.loc[high,'survival_times'],f.loc[~high,'survival_times'],event_observed_A=f.loc[high,'event'],event_observed_B=f.loc[~high,'event']).p_value)
            assert np.isclose(lp,m['logrank_p_train_median_cut'],atol=1e-12)
        for mask,name,color in [(~high,'Low risk','#347A91'),(high,'High risk','#BF6154')]:
            if not mask.any():continue
            km=KaplanMeierFitter().fit(f.loc[mask,'survival_times']/365.25,f.loc[mask,'event'],label=f'{name} (n={int(mask.sum())})')
            km.plot_survival_function(ax=ax,color=color,ci_show=True)
            for when,s,lo,hi in zip(km.survival_function_.index,km.survival_function_.iloc[:,0],km.confidence_interval_.iloc[:,0],km.confidence_interval_.iloc[:,1]):
                curves.append({'split':label,'group':name,'years':float(when),'survival':float(s),'lower_95':float(lo),'upper_95':float(hi)})
        ptext='NA' if lp is None else f'{lp:.3g}'
        ax.set_title(f'{label.capitalize()} (n={len(f)}, events={int(f.event.sum())})\nC-index={c:.3f}; log-rank p={ptext}')
        ax.set(xlabel='Years after tumor sample procurement',ylabel='Survival probability',ylim=(0,1.03));ax.spines[['top','right']].set_visible(False)
        row={'seed':metrics['seed'],'split':label,'patients':len(f),'events':int(f.event.sum()),'c_index':c,'logrank_p':lp,'high_risk_n':int(high.sum()),'low_risk_n':int((~high).sum())}
        for a in m['auc']:row[f'AUC_{int(a["years"])}y']=a['auc']
        rows.append(row)
    fig.savefig(path/'baseline_KM.png',dpi=150);plt.close(fig)
    pd.DataFrame(curves).to_csv(path/'KM_curve_points.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(path/'baseline_metrics.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for row in rows:
        axes[0].bar(row['split'],row['c_index'],color={'train':'#426D8E','validation':'#77A28B','test':'#CC9857'}[row['split']])
        axes[0].text(row['split'],row['c_index']+.015,f"{row['c_index']:.3f}",ha='center')
        axes[1].plot([1,3,5],[np.nan if row[f'AUC_{year}y'] is None else row[f'AUC_{year}y'] for year in [1,3,5]],'o-',label=row['split'])
    axes[0].set(ylim=(0,1),ylabel='C-index',title='Original split-specific reference cells')
    axes[1].set(ylim=(0,1),xticks=[1,3,5],xlabel='Years after procurement',ylabel='IPCW time-dependent AUC',title='Additional requested evaluation');axes[1].legend()
    for ax in axes:ax.axhline(.5,color='gray',linestyle='--',linewidth=1);ax.spines[['top','right']].set_visible(False)
    fig.savefig(path/'baseline_Cindex_AUC.png',dpi=150);plt.close(fig)
    hist=pd.read_csv(path/'training_history.csv');fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,stage,title in zip(axes,['sc','bulk','beta_z'],['VAE','Deconvolution','Cox survival head']):
        f=hist[hist.stage.eq(stage)]
        if stage=='beta_z':ax.plot(f.epoch,-f.validation_metric,label='Validation C-index');ax.set_ylabel('C-index')
        else:ax.plot(f.epoch,f.train_loss,label='Train loss');ax.plot(f.epoch,f.validation_metric,label='Validation loss');ax.set_ylabel('Loss')
        ax.set(title=title,xlabel='Epoch (zero based)');ax.legend(fontsize=8);ax.spines[['top','right']].set_visible(False)
    fig.savefig(path/'three_stage_training_curves.png',dpi=150);plt.close(fig)
    save(path/'saved_result_verification.json',{'passed':True,'patients':len(p),'checks':['saved risk reproduces original routine C-index','saved split-specific cell weights and cell coefficients reconstruct risk','training-only median threshold','saved log-rank reproduces independent recomputation','all three split results saved'],
        'scope':'No claim of complete biological QC or independent deconvolution composition accuracy.'})

def summarize(out,final=False):
    out=Path(out);frames=[];paths=[]
    for seed in range(100):
        for p in sorted((out/f'seed_{seed:03d}').glob('attempt_*')):
            if (p/'run_status.json').exists() and read(p/'run_status.json')['phase']=='complete':
                assert read(p/'verification_results.json')['all_passed'] and read(p/'saved_result_verification.json')['passed']
                frames.append(pd.read_csv(p/'baseline_metrics.csv'));paths.append({'seed':seed,'path':str(p.relative_to(out))})
    if not frames:return
    table=pd.concat(frames,ignore_index=True);assert not table[['seed','split']].duplicated().any()
    n=table.seed.nunique()
    if final:assert n==100 and set(table.seed)==set(range(100))
    table.to_csv(out/'all_repetition_metrics.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for split in ['train','validation','test']:
        f=table.loc[table.split.eq(split)]
        for metric in ['c_index','AUC_1y','AUC_3y','AUC_5y','logrank_p']:
            values=f[metric].dropna().to_numpy(float);count=len(values)
            if count==0:continue
            mean=float(values.mean());sd=float(values.std(ddof=1)) if count>1 else None
            half=float(student_t.ppf(.975,count-1)*sd/np.sqrt(count)) if count>1 else None
            summary.append({'split':split,'metric':metric,'valid_repetitions':count,'total_completed_repetitions':n,'mean':mean,'SD':sd,'median':float(np.median(values)),
                'mean_CI95_lower':mean-half if half is not None else None,'mean_CI95_upper':mean+half if half is not None else None,
                'split_range_2p5':float(np.quantile(values,.025)),'split_range_97p5':float(np.quantile(values,.975))})
    save(out/'repetition_summary.json',{'complete_100_repetitions':n==100,'completed':n,'target':100,'results':summary,'run_paths':paths,
        'CI_definition':'Student-t interval for mean across all completed seeded fits; empirical 95% split range reported separately. Not a 100-patient bootstrap or the known original author CI implementation.',
        'logrank_note':'Per-run p-values are retained. Mean/median p-values are descriptive and are not combined inferential tests. Repeated splits share patients.'})
    pd.DataFrame(summary).to_csv(out/'repetition_summary.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for split,color in [('train','#426D8E'),('validation','#77A28B'),('test','#CC9857')]:
        f=table.loc[table.split.eq(split)].sort_values('seed');axes[0].plot(f.seed,f.c_index,'.-',alpha=.8,label=split,color=color)
        vals=[f[f'AUC_{year}y'].mean() for year in [1,3,5]];axes[1].plot([1,3,5],vals,'o-',label=split,color=color)
    axes[0].set(xlabel='Prespecified split seed',ylabel='C-index',ylim=(0,1),title=f'Independent three-stage fits: {n}/100')
    axes[1].set(xlabel='Years after procurement',ylabel='Mean time-dependent AUC',xticks=[1,3,5],ylim=(0,1),title='All completed seeds, no best-seed selection')
    for ax in axes:ax.axhline(.5,color='gray',linestyle='--',linewidth=1);ax.legend();ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'repetition_Cindex_AUC.png',dpi=160);plt.close(fig)
    lines=['# 按用户原论文复现scSurv：100次实验记录','',f'当前完成 **{n}/100次**。'+('全部预定种子已完成。' if n==100 else '**尚未完成100次，当前统计不能当作最终论文复现结论。**'),'',
        '主依据：用户提供的2024预印本，方法第8–10页、比较图Figure 2C。正式发表版只用于版本核对，不替换用户指定论文。',
        '每次均由新模型运行VAE、反卷积、Cox，未复用其他种子的前两阶段。三个阶段的原代码、损失、划分函数及早停保留；Windows CPU仅将DataLoader workers改为0。',
        '单细胞划分按作者实现固定seed=42；患者按事件分层，bulk_seed预定0–99。模型初始化seed=2026111500+bulk_seed。原文没有公布具体种子列表和2024代码快照，这些补足设置在实验前固定。','',
        '## 当前汇总','', '| 数据组 | C-index均值 | 均值95%CI | 不同划分的2.5%–97.5%范围 | 1年AUC均值 | 3年AUC均值 | 5年AUC均值 |', '|---|---:|---|---|---:|---:|---:|']
    lookup={(s['split'],s['metric']):s for s in summary}
    for split in ['train','validation','test']:
        c=lookup[(split,'c_index')];aucs=[lookup.get((split,f'AUC_{year}y'),{}).get('mean') for year in [1,3,5]]
        lines.append(f"| {split} | {number(c['mean'])} | {number(c['mean_CI95_lower'])}–{number(c['mean_CI95_upper'])} | {number(c['split_range_2p5'])}–{number(c['split_range_97p5'])} | "+' | '.join(number(v) for v in aucs)+' |')
    lines+=['','C-index每次使用对应组的细胞和患者；保存分数能复算原程序打印值。置信区间在本文明确采用均值的t区间，另给划分波动范围；原文没有说明其CI的精确构造，不能称公式完全相同。100个划分也不是100个独立外部队列。',
        'AUC、KM、log-rank是需求文档追加的评估，并非这份原论文指定的全部评估。AUC时间点预定1/3/5年，用训练组估计删失分布；无法估计时保留原因与有效次数。KM和log-rank按每次训练风险中位数分组，不用测试结局选阈值，也不汇合100轮风险/生存记录后计算一个p值。','',
        '## 文件及阅读顺序','',
        '- `experiment_protocol.json`：实验前锁定的论文、输入及代码哈希、方法、种子和评估规定。',
        '- `batch_status.json`：实际进度；每个seed目录下`run_status.json`记录当前阶段及epoch。',
        '- `all_repetition_metrics.csv`：每一轮、每一组的C-index、1/3/5年AUC、log-rank及人数。',
        '- `repetition_summary.csv/json`：均值、SD、区间、有效次数；不删除较差轮次。',
        '- 每轮`attempt_01/`：三阶段权重、训练轨迹、患者/细胞实际划分、455人风险、分组阈值、KM和评估图。失败重试另存attempt编号，不以结果好坏重试。',
        '- 每轮`split_inference.npz`：按组保存细胞比例、细胞系数、潜变量均值、患者风险及索引，可复算患者风险。比例在该组细胞中和为1，不能把三组比例直接拼接成一个全参考细胞比例矩阵。',
        '- `seed_000/`预先指定为单次baseline示例；不根据其结果决定是否换成其他轮。','',
        '## 当前可说与不可说','',
        '这批输入为7186细胞、455患者、5000共同bulk HVG，生存起点采用精确样本UUID匹配的SSF采样日期。补回此前漏读的32人。公开GSE115978表达表仍缺线粒体比例计算所需的基因，项目该项质控未完成。5例零天端点依现行正随访规则剔除，论文未明确该细节。已单独核查housekeeping来源。模型基因与作者公开参考重合4948/5000，作者历史TCGA快照及2024实现未完全取得。',
        '较好的预测结果只能说明在这批输入和评估方式下具有相应预测表现，不能证明缺失QC通过；较差结果也不能直接归因于某一项数据准备错误。表达重建损失不是细胞组成准确性验证。',
        '本轮仅复现SKCM baseline和请求的四项评估，不开展聚类、风险聚合、患者分型或额外模型改进。','']
    temp=out/'100次复现进度与结果.md.tmp';temp.write_text('\n'.join(lines),encoding='utf8');temp.replace(out/'100次复现进度与结果.md')
