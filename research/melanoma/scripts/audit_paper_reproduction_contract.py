"""Record the exact reproduction scope and source-level alignment checks.

Does not replace missing procurement dates with collection dates or diagnosis.
Does not modify prior model inputs or fit a new model.
"""
from pathlib import Path
import json,ast,hashlib,collections
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/scsurv_paper_alignment_20261115'
UP=ROOT/'src/scsurv/data/3254c-scSurv-a9fcaef'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


class RemoveDocs(ast.NodeTransformer):
    def generic_visit(self,node):
        node=super().generic_visit(node)
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
            node.body=node.body[1:]
        return node


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    equality={}
    for name in ['workflow.py','modules.py','exp.py','dataset.py','utils.py']:
        a=ROOT/'src/scsurv'/name;b=UP/'src/scsurv'/name
        equality[name]={'AST_equal_excluding_docstrings':ast.dump(RemoveDocs().visit(ast.parse(a.read_text(encoding='utf8'))))==ast.dump(RemoveDocs().visit(ast.parse(b.read_text(encoding='utf8')))),
            'current_sha256':digest(a),'upstream_sha256':digest(b)}
    src=ROOT/'data/research_sources/scsurv_reproduction_alignment_20261115/gdc_samples_expanded.json'
    data=read(src);assert len(data['data']['hits'])==data['data']['pagination']['total']==470
    metadata={s['submitter_id']:s for c in data['data']['hits'] for s in c.get('samples',[])}
    files=sorted((ROOT/'data/TCGA-SKCM/star_counts').glob('*.tsv'))
    ledger=[]
    for p in files:
        s=metadata.get(p.stem,{})
        ledger.append({'expression_sample_id':p.stem,'exact_sample_metadata_found':bool(s),
            'days_to_sample_procurement':s.get('days_to_sample_procurement'),
            'days_to_collection':s.get('days_to_collection'),
            'paper_endpoint_ready':isinstance(s.get('days_to_sample_procurement'),(int,float)),
            'decision':'do_not_substitute_another_sample_or_timing_field'})
    numeric=[s for s in metadata.values() if isinstance(s.get('days_to_sample_procurement'),(int,float))]
    ref=UP/'src/scsurv/data/SKCM_ref_5000genes.txt'
    genes=ref.read_text(encoding='utf8').splitlines();assert len(genes)==len(set(genes))==5000
    result={'date':'2026-11-15','objective':'Reproduce scSurv baseline and C-index, time-dependent AUC, KM and log-rank; no extension analysis',
        'core_code_comparison':equality,'all_core_AST_checks_equal':all(x['AST_equal_excluding_docstrings'] for x in equality.values()),
        'source_samples_total':len(metadata),'expression_samples':len(files),
        'exact_expression_sample_matches':sum(x['exact_sample_metadata_found'] for x in ledger),
        'exact_expression_sample_procurement_available':sum(x['paper_endpoint_ready'] for x in ledger),
        'exact_expression_sample_collection_available':sum(isinstance(x['days_to_collection'],(int,float)) for x in ledger),
        'other_procurement_records':len(numeric),'other_procurement_records_all_zero':all(s['days_to_sample_procurement']==0 for s in numeric),
        'other_procurement_sample_suffixes':dict(collections.Counter(s['submitter_id'][-1] for s in numeric)),
        'author_gene_list':{'path':str(ref.relative_to(ROOT)),'sha256':digest(ref),'genes':5000},
        'metadata_source_sha256':digest(src),
        'training_started':False,'previous_outputs_modified':False,
        'unresolved':'Paper procurement-time field is missing for all 473 exact expression sample IDs. Do not silently map different vial/sample IDs or replace with collection/diagnosis dates.'}
    (OUT/'alignment_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'expression_sample_timing_audit.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# scSurv 复现执行要求与当前核对','',
        '当前主任务仅为按原论文和原始实现复现 GSE115978 + TCGA-SKCM 的 VAE、反卷积、Cox，得到 baseline，并完成 C-index、time-dependent AUC、KM 和 log-rank。聚类、风险聚合、患者分型暂停。','',
        '## 完成条件','',
        '1. 原论文、上游代码和本次配置逐项对应，所有差异明列。输入基因、样本选择、生存起点不能自行替换后仍宣称严格复现。',
        '2. 从随机初始化运行三阶段，保存权重、随机种子、实际训练/验证/测试划分、早停轨迹和患者风险。',
        '3. 输出三组 C-index、预先固定时间点的 AUC、使用训练确定阈值的 KM 及 log-rank，记录删失处理与无法估计项。测试结局不能参与训练、早停或选阈值。',
        '4. 复现核查依据是方法是否对应、运行和计算是否正确、上述交付是否齐全。结果不显著也如实交付，不以“看起来好”或“必须超过0.64”为验收规则。',
        '5. 先交付固定划分 baseline。原论文100次划分及区间属于另一层重复性结论，单次baseline不能冒充已重复100次；本次不擅自扩展为其他癌种或模型改进。','',
        '## 已核对的事实','',
        '- 当前5个核心代码文件与保存的上游版本，去除注释后 AST 一致。',
        '- 上游包中存在实际的 SKCM_ref_5000genes.txt，5000个基因不重复，可作为作者发布特征的直接核查依据。',
        '- 从GDC完整取得470个病例、1384个样本的当前元数据，全部473个表达样本可精确匹配。',
        '- 这473个表达样本的 days_to_sample_procurement 均为空。462个样本有 days_to_collection，不能未经核实替代。',
        '- 另435条记录的 procurement 非空且均为0，其样本编号后缀为Z，不是当前表达样本编号。不能以同患者或相似条码直接拼接。','',
        '## 当前未执行的依赖步骤','',
        '严格按论文采样起点的生存时间仍需核对原作者处理口径或可靠的样本对应来源。因此本次未启动新训练，未删除患者或使用替代时间，也未把诊断起算的旧结果改名为严格复现结果。此前单次0.5883的基线保留为历史项目设置结果。','',
        '原始元数据：data/research_sources/scsurv_reproduction_alignment_20261115/gdc_samples_expanded.json；逐表达样本核查：expression_sample_timing_audit.json。',
        'GDC检索接口文档：https://docs.gdc.cancer.gov/API/Users_Guide/Search_and_Retrieval/']
    (OUT/'复现要求与当前核对.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:result[k] for k in ['all_core_AST_checks_equal','expression_samples','exact_expression_sample_matches','exact_expression_sample_procurement_available','exact_expression_sample_collection_available','training_started']},ensure_ascii=False))


if __name__=='__main__':main()
