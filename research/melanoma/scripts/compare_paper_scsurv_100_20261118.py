"""Read-only comparison of all 100 SKCM runs with the user-supplied preprint.

No retraining, cell filtering, alternative models, seed selection or gene-set
changes. Paper plot values are approximate visual reads, not author raw data.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import ast
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import torch
import pymupdf
from lifelines.utils import concordance_index
from lifelines.statistics import logrank_test
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/scsurv_paper_reproduction_20261115_100runs'
PREP = ROOT / 'outputs/data_preparation_paper_20261115'
OUT = ROOT / 'outputs/scsurv_paper_comparison_20261118'
UP = ROOT / 'src/scsurv/data/3254c-scSurv-a9fcaef/src/scsurv'
PAPER = ROOT / 'data/research_sources/scsurv_method_review_20261115/user_original_2024_preprint.pdf'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')


class NoDocs(ast.NodeTransformer):
    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:]
        return node


def main():
    known_error = ROOT / 'outputs/download_and_cohort_audit_20261118/audit_summary.json'
    if known_error.exists() and read(known_error).get('wrongly_excluded_but_eligible_after_reading_followups',0):
        raise RuntimeError('Known OS extraction/cohort error in old 423-patient inputs. Preserve annotated historical comparison; correct and verify new inputs before a new formal baseline comparison.')
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = read(BASE / 'experiment_protocol.json')
    protected = dict(protocol['input_sha256'])
    protected.update(protocol['code_sha256'])
    protected['scripts/run_paper_scsurv_100.py'] = protocol['run_script_sha256']
    before = {name:digest(ROOT / name) for name in protected}
    assert before == protected
    assert digest(PAPER) == protocol['primary_paper_sha256']
    core_equal = {}
    for name in ['workflow.py', 'modules.py', 'exp.py', 'dataset.py', 'utils.py']:
        core_equal[name] = ast.dump(NoDocs().visit(ast.parse((ROOT/'src/scsurv'/name).read_text(encoding='utf8')))) == ast.dump(NoDocs().visit(ast.parse((UP/name).read_text(encoding='utf8'))))
    assert all(core_equal.values())
    runs = []
    frames = []
    patient_splits = set()
    cell_splits = set()
    stage_records = []
    risk_errors = []
    logrank_errors = []
    all_files = ['scsurv_1st_end.pt','scsurv_2nd_end.pt','scsurv.pt','patient_risk_scores.csv','split_inference.npz','survival_metrics.json','baseline_KM.png','baseline_Cindex_AUC.png','three_stage_training_curves.png']
    for seed in range(100):
        candidates = [a for a in (BASE/f'seed_{seed:03d}').glob('attempt_*') if (a/'run_status.json').exists() and read(a/'run_status.json')['phase']=='complete']
        assert len(candidates) == 1, seed
        a = candidates[0]
        for name in all_files:
            assert (a/name).is_file()
        rp = read(a/'run_protocol.json')
        assert rp['bulk_seed'] == seed and rp['torch_seed'] == 2026111500+seed and rp['cell_seed'] == 42
        assert rp['fresh_initialization'] and not rp['old_checkpoint_loaded'] and rp['input_sha256']==protocol['input_sha256']
        assert read(a/'verification_results.json')['all_passed'] and read(a/'saved_result_verification.json')['passed']
        split = read(a/'patient_split.json')
        csplit = read(a/'cell_split.json')
        patient_splits.add(json.dumps(split['indices'], sort_keys=True))
        cell_splits.add(json.dumps(csplit['indices'], sort_keys=True))
        assert {k:len(v) for k,v in split['indices'].items()} == {'train':257,'validation':83,'test':83}
        assert {k:len(v) for k,v in csplit['indices'].items()} == {'train':6109,'validation':718,'test':359}
        s = read(a/'stage_training_summary.json')
        assert len(s)==3 and all(x['frozen_parameters_unchanged'] for x in s)
        stage_records.extend({'seed':seed, **{k:x[k] for k in ['stage','epochs_run','seconds','hit_epoch_limit']}} for x in s)
        metrics = read(a/'survival_metrics.json')
        # Preserve binary float values at the training-median threshold; default
        # decimal parsing can move a boundary sample across >= by one ULP.
        predictions = pd.read_csv(a/'patient_risk_scores.csv', float_precision='round_trip')
        tr = predictions.loc[predictions.split.eq('train')]
        assert np.isclose(float(tr.risk_score.median()), metrics['threshold_training_median'], rtol=0, atol=1e-12)
        for label in ['train','validation','test']:
            d = predictions.loc[predictions.split.eq(label)]
            m = metrics['results'][label]
            c = concordance_index(d.survival_times, -d.risk_score, d.event)
            risk_errors.append(abs(c-m['c_index']))
            high = d.risk_score >= metrics['threshold_training_median']
            p = float(logrank_test(d.loc[high,'survival_times'],d.loc[~high,'survival_times'],event_observed_A=d.loc[high,'event'],event_observed_B=d.loc[~high,'event']).p_value)
            logrank_errors.append(abs(p-m['logrank_p_train_median_cut']))
        frames.append(pd.read_csv(a/'baseline_metrics.csv'))
        runs.append({'seed':seed,'path':str(a.relative_to(ROOT)),'attempt':a.name})
    assert len(patient_splits)==100 and len(cell_splits)==1
    assert max(risk_errors)<1e-12 and max(logrank_errors)<1e-10
    allmetrics = pd.concat(frames,ignore_index=True).sort_values(['seed','split']).reset_index(drop=True)
    master = pd.read_csv(BASE/'all_repetition_metrics.csv').sort_values(['seed','split']).reset_index(drop=True)
    pd.testing.assert_frame_equal(allmetrics,master,check_exact=False,rtol=1e-12,atol=1e-12)
    assert len(allmetrics)==300 and not allmetrics[['seed','split']].duplicated().any()
    stats = []
    for split in ['train','validation','test']:
        d = allmetrics.loc[allmetrics.split.eq(split)]
        for metric in ['c_index','AUC_1y','AUC_3y','AUC_5y']:
            x = d[metric].dropna().to_numpy(float)
            n = len(x)
            sd = float(x.std(ddof=1))
            half = float(t.ppf(.975,n-1)*sd/np.sqrt(n))
            stats.append({'split':split,'metric':metric,'valid_runs':n,'mean':float(x.mean()),'SD':sd,'min':float(x.min()),'max':float(x.max()),'median':float(np.median(x)),
                'mean_t_interval_lower':float(x.mean()-half),'mean_t_interval_upper':float(x.mean()+half),'split_percentile_2p5':float(np.quantile(x,.025)),'split_percentile_97p5':float(np.quantile(x,.975))})
    statsdf = pd.DataFrame(stats)
    statsdf.to_csv(OUT/'all_100_metric_summary.csv',index=False,encoding='utf-8-sig')
    summary = pd.read_csv(BASE/'repetition_summary.csv')
    for x in stats:
        old = summary.loc[summary.split.eq(x['split']) & summary.metric.eq(x['metric'])].iloc[0]
        assert np.isclose(x['mean'],old['mean'],atol=1e-12)
        assert np.isclose(x['mean_t_interval_lower'],old.mean_CI95_lower,atol=1e-12)
    pd.DataFrame(stage_records).to_csv(OUT/'all_100_stage_training_summary.csv',index=False,encoding='utf-8-sig')
    checkpoint_path = UP/'data/SKCM_checkpoint.pt'
    author_state = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    current_state = torch.load(BASE/'seed_000/attempt_01/scsurv.pt',map_location='cpu',weights_only=True)
    ck = {'source':str(checkpoint_path.relative_to(ROOT)), 'sha256':digest(checkpoint_path),
        'author_bulk_decoder_weight_shape':list(author_state['dec_z2p_bulk.h2ld.weight'].shape),
        'current_bulk_decoder_weight_shape':list(current_state['dec_z2p_bulk.h2ld.weight'].shape),
        'author_encoder_input_shape':list(author_state['enc_z.x2h.f.0.weight'].shape),
        'author_bulk_samples_in_public_checkpoint':int(author_state['dec_z2p_bulk.h2ld.weight'].shape[0]),
        'current_bulk_samples':423,
        'evidence':'modules.py ScSurv uses Decoder_p_softmax(..., bulk_num), whose h2ld is Linear(h_dim,x_dim).',
        'limit':'This later public reference checkpoint is not established as the exact 2024 Figure2C cohort or a 100-run aggregate; no sample IDs are recovered from output width.'}
    assert ck['author_bulk_samples_in_public_checkpoint']==459 and ck['current_bulk_samples']==current_state['dec_z2p_bulk.h2ld.weight'].shape[0]
    save('public_checkpoint_dimension_comparison.json',ck)
    author_genes=(UP/'data/SKCM_ref_5000genes.txt').read_text(encoding='utf8').splitlines()
    our_genes=pd.read_csv(PREP/'model_gene_order.csv').gene.astype(str).tolist()
    assert len(set(author_genes))==len(set(our_genes))==5000
    common=set(author_genes)&set(our_genes)
    assert len(common)==4871
    pd.DataFrame({'gene':sorted(set(author_genes)|set(our_genes))}).assign(
        in_author_list=lambda d:d.gene.isin(author_genes),in_current_input=lambda d:d.gene.isin(our_genes)).to_csv(OUT/'author_vs_current_5000_gene_inventory.csv',index=False)
    doc=pymupdf.open(PAPER)
    doc[15].get_pixmap(matrix=pymupdf.Matrix(2,2)).save(OUT/'original_preprint_Figure2_page16.png')
    image=doc.extract_image(doc[15].get_images()[0][0])
    assert image['width']==1400 and image['height']==1000
    (OUT/'original_Figure2C_embedded.png').write_bytes(image['image'])
    text='\n'.join(p.get_text() for p in doc)
    assert '100 different training-' in text and 'scRNA-seq data preprocessing' in text
    paper_read={'paper_sha256':digest(PAPER),'version':'2024 preprint v1 posted 2024-12-15','PDF_page':16,'figure':'Figure2C','dataset':'SKCM','model':'scSurv (purple)',
        'point_approx':.64,'plotted_interval_lower_approx':.57,'plotted_interval_upper_approx':.70,
        'precision':'visual read rounded to two decimals; no author raw numeric table',
        'interval_construction':'caption calls it 95% confidence intervals from 100 splits; exact formula not specified',
        'not_a_precision_or_equivalence_test':True}
    save('paper_Figure2C_visual_read.json',paper_read)
    look={(r['split'],r['metric']):r for r in stats}
    test=look[('test','c_index')]
    test_runs=allmetrics.loc[allmetrics.split.eq('test')]
    diagnostics={'test_Cindex_above_0p5':int((test_runs.c_index>.5).sum()),'test_Cindex_below_0p5':int((test_runs.c_index<.5).sum()),
        'test_logrank_p_below_0p05':int((test_runs.logrank_p<.05).sum()),'test_logrank_p_median':float(test_runs.logrank_p.median()),
        'test_logrank_p_min':float(test_runs.logrank_p.min()),'test_logrank_p_max':float(test_runs.logrank_p.max()),
        'logrank_count_is_descriptive_not_100_independent_replications':True,
        'test_mean_minus_approx_paper_point':test['mean']-.64,
        'public_gene_list_common':4871,'public_gene_list_only':129,'current_gene_list_only':129,
        'unique_patient_splits':100,'unique_cell_splits':1}
    save('comparison_diagnostics.json',diagnostics)
    methods=[
      ['数据来源','GSE115978 + TCGA-SKCM','同来源；7186细胞、423患者','来源一致；历史患者清单未完全对齐'],
      ['原始参考模型样本数','公开checkpoint bulk解码器输出459；2024图中队列未据此确定','423，解码器输出423','已确认公开参考模型规模不同；不是原预印本队列的直接证明'],
      ['共同模型基因','bulk选择5000 HVG；公开参考名单5000','同规则5000，与公开名单共有4871','选择方法对应，具体基因不完全相同'],
      ['组织样本选择','原发优先；无原发用转移；同部位计数最高','原发优先，同优先级总计数最高','规则对应；临床/表达快照不完全相同'],
      ['生存起点','除卵巢外采用样本procurement起点，缺失者排除','SSF精确样本UUID对应采样日，诊断OS减采样日','定义对应；字段经旧SSF恢复，非直接以现代空API字段替代'],
      ['低表达与HVG','约1%表达覆盖、共同基因、bulk HVG','原scSurv_preprocess，过滤阈值按实现整数取整','实现对应；HVG临时标准化后X还原计数'],
      ['样本条件输入','conditional VAE中的来源样本条件','32来源样本one-hot；latent20','实现对应；不等于批次效果已充分证明'],
      ['细胞划分','85/10/5','6109/718/359，作者实现固定seed42','比例/公开实现对应'],
      ['患者划分','事件分层约60/20/20','257/83/83，100个不同bulk_seed','比例和分层规则对应'],
      ['三阶段训练','VAE→冻结→反卷积→冻结→Cox','100次均新初始化并完整训练三阶段','运行及冻结检查通过，不复用前两阶段'],
      ['优化与早停','AdamW；lr .01/.01/.0001；batch1000/1000/500；10轮平滑与10轮耐心','相同；每阶段上限10000','方法对应；实际epochs由早停不同'],
      ['C-index计算','lifelines.concordance_index；原实现按组细胞及患者评估','同函数和范围，原始风险逐组保存并复算','数值计算已核对'],
      ['100次汇总','100种训练/验证/测试划分，图示95%区间','100个患者划分，均值/SD/t区间及经验分位范围','次数对应，具体种子及区间公式未完全对齐'],
      ['具体历史版本','2024论文代码快照、seed列表未明确','保存公开a9fcaef，core AST一致；seed预先固定','不能称逐位一致或完全同条件复现'],
      ['运行环境','历史环境未完全重建','Windows CPU；workers0、pin_memory=False','有运行环境差异，未量化其影响'],
      ['线粒体质控','scSurv SKCM段未要求重筛；项目DOCX7.1明确要求','发布表达表缺少可识别MT基因，比例不可算','项目未完成项保留，不因模型完成而通过'],
      ['housekeeping','GSE115978上游研究要求；不是项目独立追加任务','已有96/97/98口径来源复算，未据此删细胞','归档来源核查，不新增基因筛选'],
      ['其他对照/生物学结果','原文另有其他方法、癌种及模拟真值验证','本轮只完成SKCM的原scSurv和文档四评估','不能宣称整张Figure2或全篇论文已复现；文档对照后续按顺序做']
    ]
    pd.DataFrame(methods,columns=['项目','论文或公开实现','本次实际','对照判断']).to_csv(OUT/'paper_vs_current_methods.csv',index=False,encoding='utf-8-sig')
    estimates=[{'evaluation':name,'paper':'Figure2C SKCM scSurv约0.64（读图）' if name=='C-index' else '原预印本未提供同一SKCM baseline及同一设置的直接对照数值',
        'current':value,'comparability':'可做近似数值对照，非同队列精确检验' if name=='C-index' else '完成文档要求；不能给出相对论文的数值差'}
        for name,value in [('C-index',test['mean']),('1年AUC',look[('test','AUC_1y')]['mean']),('3年AUC',look[('test','AUC_3y')]['mean']),('5年AUC',look[('test','AUC_5y')]['mean']),('KM/log-rank',f"100次分别保存；p<0.05为{diagnostics['test_logrank_p_below_0p05']}/100，非合并检验")]]
    pd.DataFrame(estimates).to_csv(OUT/'paper_vs_current_evaluation.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False})
    fig,ax=plt.subplots(1,2,figsize=(12.2,6.1),layout='constrained')
    x=test_runs.sort_values('seed').c_index.to_numpy()
    ax[0].plot(np.arange(100),x,'.-',color='#426D8E',lw=.8,ms=4,label='本轮100次完整实验')
    ax[0].axhline(test['mean'],color='#1E4857',lw=1.5,label=f"本轮均值：{test['mean']:.4f}")
    ax[0].axhline(.64,color='#9467BD',ls='--',label='论文SKCM：约0.64（读图）')
    ax[0].axhline(.5,color='gray',ls=':',label='0.5参考线')
    ax[0].set(xlabel='预先固定的患者划分seed',ylabel='测试组 C-index',title='全部100次结果，未挑选种子',ylim=(.45,.76))
    ax[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,ncol=2)
    intervals=[(.64,.57,.70,'#9467BD'),(test['mean'],test['mean_t_interval_lower'],test['mean_t_interval_upper'],'#426D8E'),(test['mean'],test['split_percentile_2p5'],test['split_percentile_97p5'],'#CC9857')]
    for y,(m,lo,hi,color) in zip([2,1,0],intervals):
        ax[1].errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt='o',color=color,capsize=5,lw=2)
    ax[1].set(yticks=[2,1,0],yticklabels=['论文图示95%区间\n（读图近似，算法未明确）','本轮均值t区间\n（各次划分患者有重叠）','本轮各次结果的95%范围\n（经验2.5%–97.5%分位数）'],xlabel='测试组 C-index',xlim=(.5,.75),ylim=(-.55,2.55),title='三种区间含义不同，不能直接判定等效')
    for a in ax:a.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'paper_vs_reproduction_Cindex.png',dpi=180);plt.close(fig)
    first=allmetrics.loc[allmetrics.seed.eq(0)&allmetrics.split.eq('test')].iloc[0]
    report=['# scSurv黑色素瘤100次复现与原论文逐项对照','',
      '日期：2026-11-18。任务依据为项目DOCX及用户补充；原方法主依据为用户指定的2024预印本v1（2024-12-15发布），不是拿2026正式版图1C替代。没有调参、重训、删细胞、加基因或开展下游状态分析。','',
      '## 当前结论','',
      f"100次完整VAE、反卷积、Cox已完成，每次结果和权重单独保留。测试C-index均值{test['mean']:.4f}；原文Figure2C的SKCM紫点读图约0.64，当前约低0.01。原文只有图，没有取得对应精确数值，因此不写成精确下降0.0103，更不做显著性或等效性判断。",
      '主要训练与预处理方法和公开实现已对应；具体队列、129个模型基因、历史代码/随机种子及区间算法尚未完全相同，因此目前结论是“流程与100次评估已完成，预测结果在原图附近、略低，但不是完全同条件数值复现”。项目要求的线粒体质控仍未完成，不能用预测结果反向证明通过。','',
      '## 1 数据和方法逐项对照','',
      '| 项目 | 原文或公开实现 | 本次实际 | 判断 |','|---|---|---|---|']
    report += ['| '+' | '.join(x)+' |' for x in methods]
    report += ['', '注：公开checkpoint的459维由模型代码中bulk_num与输出维度的关系确认，它来自后来的公开参考资源。该发现证明公开参考模型和本次423人规模不同，但不能据此断言2024 Figure2C所有实验用459人，更不能恢复患者身份或擅自补36人。','',
      '## 2 四类评估及结果如何理解','',
      '| 数据组 | C-index均值 | SD | 均值t区间 | 划分2.5%–97.5%范围 | 1年AUC | 3年AUC | 5年AUC |',
      '|---|---:|---:|---|---|---:|---:|---:|']
    for split,label in [('train','训练'),('validation','验证'),('test','测试')]:
        c=look[(split,'c_index')]
        report.append(f"| {label} | {c['mean']:.4f} | {c['SD']:.4f} | {c['mean_t_interval_lower']:.4f}–{c['mean_t_interval_upper']:.4f} | {c['split_percentile_2p5']:.4f}–{c['split_percentile_97p5']:.4f} | "+' | '.join(f"{look[(split,f'AUC_{year}y')]['mean']:.4f}" for year in [1,3,5])+' |')
    report += ['',
      f"测试C-index最小{test['min']:.4f}、最大{test['max']:.4f}，99/100次高于0.5，1次低于0.5。说明当前重复划分下通常有高于0.5的排序能力，同时存在划分波动。C-index不是分类准确率，0.6297不能解释成62.97%的患者被正确预测死亡，也不是能否用于临床的证明。",
      '测试1/3/5年AUC均有100个有效值。它们是项目文档要求的补充评估，使用已固定的累计/动态IPCW方法、训练组删失分布和采样起点时间；原预印本未给出相同SKCM baseline设置的1/3/5年AUC，不能说高于或低于论文。',
      f"100次测试组均有各自KM曲线和log-rank。p<0.05为50/100次，p值中位数{diagnostics['test_logrank_p_median']:.4f}，范围{diagnostics['test_logrank_p_min']:.6g}–{diagnostics['test_logrank_p_max']:.4f}。这说明当前训练中位风险阈值下，高低风险分组的显著分离并非每次都出现。100次划分共享患者，不能把50/100当作100次独立验证的成功率，也不把平均p值当总体显著性。log-rank是双侧曲线差异检验，单独p值不证明方向、效应大小或因果关系。",
      f"预先指定的单次baseline例子seed_000：测试C-index={first.c_index:.4f}，log-rank p={first.logrank_p:.4f}；该轮没有显著分组差异。仍保留此预指定例子，不按显著性换种子。总体表现以全部100次为准。",'',
      '## 3 为什么论文误差线与我们的区间看起来不同','',
      '原图SKCM点约0.64，误差线视觉约0.57–0.70。图注称由100次划分计算95%置信区间，但没有明确是均值区间、经验分位数还是其他构造。这里只保留原图近似读数，不把它重命名为某种确定算法。',
      f"我们的均值t区间为{test['mean_t_interval_lower']:.4f}–{test['mean_t_interval_upper']:.4f}；100个划分结果的经验95%范围为{test['split_percentile_2p5']:.4f}–{test['split_percentile_97p5']:.4f}。前者描述所用公式下重复拟合均值的区间，后者描述这批划分的波动，含义不同。重复划分的测试患者重叠，所以t区间也不能当独立患者/外部队列的临床置信区间。不能用区间更窄或两区间重叠，证明更稳定、等效或严格复现成功。",'',
      '## 4 差距的证据和不能下的结论','',
      '已确认差异：公开参考checkpoint的bulk输出459与当前423不同；两份5000基因名单相差各129个；2024具体代码快照、种子列表及置信区间构造未完全确定；使用Windows CPU而非完全重建历史运行环境。当前423人的入排去向、生存起点和样本规则有单独来源记录。',
      '可能影响数值的因素：患者及随访快照不同会改变训练信息和评估病例；基因不同会改变VAE、反卷积和Cox输入；随机划分、初始化及潜变量采样会影响单次拟合。这些是有依据的候选解释，但本次没有做控制其他条件的对照实验，不能给任何因素分配差值大小或断定主因。',
      '未验证的推断：不能把约0.01差距归因于线粒体质控缺失，不能归因于housekeeping旧名处理，也不能说多跑几次或换一个最好种子就能消除。不能为补齐表面数字自行增加患者、强制替换基因或修改网络。',
      '已排查的运行/计算问题：100个不同患者划分、三阶段新初始化记录、参数冻结、各组不重叠且覆盖全部患者/细胞、保存风险复算C-index和log-rank、汇总CSV对应逐轮原文件、核心代码AST和冻结输入哈希。以上排查通过，但不等于证明所有科学假设、细胞组成或数据质量均正确。','',
      '## 5 验收状态与后续顺序','',
      '- 已完成：当前固定输入下100次完整三阶段baseline、四项评估、逐轮文件保存及本轮原文对照。',
      '- 尚未达到：与2024作者完全相同患者/基因/种子/运行环境及区间算法的逐位复现；也未复现论文整张多癌种多方法图或模拟真值验证。',
      '- 数据准备缺口保留：DOCX7.1要求的线粒体比例质控不可计算，未完成，不填0。housekeeping来源复算已做，但不作为项目新增筛选。',
      '- 下一步按DOCX：在明确上述限制的基础上处理第3步状态注释，之后第4步状态贡献聚合、第5步患者图谱/分型，再完成既定四类对照、多因素Cox、通路与稳健性验证。历史探索结果不能直接冒充本次baseline配套结果。',
      '- 本次不为追到约0.64改参数、不新增其他癌种或文档外对照、不把当前结果表述为已通过全部QC。','',
      '## 6 阅读入口与可追溯文件','',
      '- paper_vs_reproduction_Cindex.png：全部100次测试C-index和三种区间含义的对照。',
      '- original_preprint_Figure2_page16.png、original_Figure2C_embedded.png：直接从用户原PDF渲染/提取的图。',
      '- paper_Figure2C_visual_read.json：原图读数及近似精度说明。',
      '- paper_vs_current_methods.csv、paper_vs_current_evaluation.csv：逐项方法和评估对照。',
      '- all_100_metric_summary.csv、all_100_stage_training_summary.csv：100次统计和300段训练记录。',
      '- public_checkpoint_dimension_comparison.json、author_vs_current_5000_gene_inventory.csv：公开参考模型维度、逐基因差异。',
      '- verification_results.json：本次独立核查与输入前后哈希。',
      '- 原始100次结果仍位于outputs/scsurv_paper_reproduction_20261115_100runs/，未修改模型输入、参数或逐轮结果。',
      '- 论文依据：用户PDF第8–10页方法，第16页Figure2C。原数据/临床来源依据：outputs/data_preparation_paper_20261115/及outputs/qc_reaudit_20261117/。','']
    (OUT/'100次复现与原论文逐项对照.md').write_text('\n'.join(report),encoding='utf8')
    after={name:digest(ROOT/name) for name in protected}
    assert before==after
    save('verification_results.json',{'passed':True,'complete_unique_seed_attempts':100,'per_split_metric_rows':300,'unique_patient_splits':len(patient_splits),'unique_cell_splits':len(cell_splits),
        'core_AST_equal_to_saved_author':core_equal,'all_300_Cindex_recomputed_from_saved_risks':True,'max_Cindex_abs_error':max(risk_errors),
        'all_300_logrank_recomputed_from_saved_risks':True,'max_logrank_abs_error':max(logrank_errors),'all_100_summary_matches_per_run':True,
        'protected_hashes_before':before,'protected_hashes_after':after,'new_models_trained':0,'cells_removed':0,'MT_QC_completed':False})
    print(json.dumps({'completed':100,'test_Cindex_mean':test['mean'],'paper_point_visual_approx':.64,'test_logrank_below_0p05':50,'public_checkpoint_bulk_dim':459,'current_bulk_dim':423,'verification_passed':True},ensure_ascii=False))


if __name__=='__main__':
    main()
