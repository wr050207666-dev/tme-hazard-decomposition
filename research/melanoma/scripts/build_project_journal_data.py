"""Collect existing results for a dated workbook; no experiment is executed."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
import csv,json,hashlib,math,re
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/project_journal_20261110"
WORK=OUT / "work"
TZ=timezone(timedelta(hours=8))
EXPERIMENT_DIRS=["data_preparation_audit","research_v1","research_v2_state_review","document_pipeline_v1","data_preparation_v2","SKCM"]
SHEETS=[];REPRESENTED={}

def read(path): return json.loads((ROOT/path).read_text(encoding="utf8"))
def text(v):
    if isinstance(v,(dict,list)): return json.dumps(v,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    if isinstance(v,float) and not math.isfinite(v): return None
    return v
def table(name,title,note,records,widths=None):
    headers=list(dict.fromkeys(k for row in records for k in row))
    values=[[text(row.get(k)) for k in headers] for row in records]
    if any(isinstance(x,str) and len(x)>32700 for row in values for x in row): raise ValueError("Excel cell limit in "+name)
    SHEETS.append({"name":name,"title":title,"note":note,"headers":headers,"rows":values,"widths":widths or []})
    return SHEETS[-1]
def records(path,key=None):
    x=read(path)
    if key: return x[key]
    return x["data"] if isinstance(x,dict) and "schema" in x and "data" in x else x
def source_table(name,title,note,path,key=None):
    rows=records(path,key)
    rows=[{"值":v} for v in rows] if rows and not isinstance(rows[0],dict) else rows
    table(name,title,note,rows);REPRESENTED[path]=name
def read_csv(path):
    with (ROOT/path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);rows=[]
        for raw in reader:
            row={}
            for k,v in raw.items():
                if v=="": row[k]=None
                elif v in ["True","False"]: row[k]=v=="True"
                elif re.fullmatch(r"-?(?:0|[1-9]\d*)",v) and not(k.endswith("id") or k in ["sample_type","sample_type_code"]): row[k]=int(v)
                elif re.fullmatch(r"-?(?:\d+\.\d*|\d*\.\d+)(?:[Ee][+-]?\d+)?",v): row[k]=float(v)
                else: row[k]=v
            rows.append(row)
    return rows
def csv_table(name,title,note,path):
    table(name,title,note,read_csv(path));REPRESENTED[path]=name
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
def classify(path):
    s=path.name.lower()
    if path.suffix==".png": return "实际结果图"
    if path.suffix==".pt": return "保存的模型权重"
    if path.suffix in [".h5ad",".npz",".npy"]: return "表达或结果矩阵"
    if "verification" in s or "checks" in s: return "一致性核查结果"
    if "manifest" in s or "protocol" in s or "contract" in s: return "参数或来源记录"
    if path.suffix==".md": return "该版本结果说明"
    if path.suffix==".log": return "实际运行日志"
    return "机器可读结果表或统计记录"
def matrix_info(path):
    try:
        if path.suffix==".npz":
            with np.load(path,allow_pickle=False) as d: return "; ".join(k+":"+str(d[k].shape) for k in d.files)
        if path.suffix==".npy": return str(np.load(path,mmap_mode="r").shape)
    except Exception as e: return "未展开 "+type(e).__name__
    return ""

def main():
    WORK.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name in EXPERIMENT_DIRS: paths.extend(p for p in (ROOT / "outputs" / name).rglob("*") if p.is_file())
    paths.extend(p for p in (ROOT/"outputs").glob("*.log"))
    paths=sorted(paths,key=lambda p:str(p.relative_to(ROOT)))
    byday=Counter(datetime.fromtimestamp(p.stat().st_mtime,TZ).strftime("%Y-%m-%d") for p in paths)
    overview=[
        {"项目":"项目名称","当前记录":"TME HazardDecomp scSurv 黑色素瘤细胞状态风险分解"},
        {"项目":"截至日期","当前记录":"2026-11-10 中国标准时间"},
        {"项目":"目前阶段","当前记录":"按原方案7.1重新核对数据准备；新版输入尚未训练"},
        {"项目":"当前判断","当前记录":"已有一轮历史探索结果；没有证明优于bulk模型或获得稳定预后亚型"},
        {"项目":"当前缺口","当前记录":"MT比例不可计算；反卷积组成准确性未独立验证；OS起点与采样时点关系尚未完整建立"},
        {"项目":"结果范围","当前记录":f"盘点已有 {len(paths)} 个输出文件，含 {sum(p.suffix=='.png' for p in paths)} 张图；完整目录逐文件列出，未把新台账自身计入实验结果"},
        {"项目":"明细收录","当前记录":"转入预测、状态、患者贡献、临床、通路、稳健性和新版QC等可读明细；全部结果图嵌入图表画廊"},
        {"项目":"大型文件","当前记录":"H5AD、NPZ、NPY和PT原件不转换成海量单元格，在文件清单列出路径、尺寸或大小及SHA256"},
        {"项目":"版本解释","当前记录":"SKCM为原复现；research_v1和状态复核为11月7日；document_pipeline_v1为11月8日；data_preparation_v2为11月10日新输入"},
        {"项目":"日期依据","当前记录":"结果文件最后修改时间与已有运行日志、对话记录核对。复制或重新导出可能改变文件时间；未伪造无法确认的实验日期"},
        {"项目":"更新方式","当前记录":"在每日进展追加日期与工作；结果为本次快照，不会自动读取磁盘。新增实验后需更新结果表和文件清单"},
        {"项目":"解释边界","当前记录":"分数不是死亡概率；贡献不是因果责任；个人风险画像不是治疗方案；代码核查通过不代表科学假设成立"},
    ]
    table("项目总览","scSurv 项目进展与实际结果","先看每日进展，再查对应版本的结果明细。",overview,[24,115])
    daily=[
        ["2026-11-05","原始复现","整理7186个参考细胞、423位患者和5000个模型基因，运行VAE、反卷积与生存头。","已保存原始训练输入、三阶段权重和患者风险。","训练日志测试C-index约0.588；全队列C-index约0.656。两种口径不同，不能把全队列表现当测试性能。","全队列表达参与反卷积；其组成准确性没有独立真值验证。","统一评分口径，按方案开展状态注释与风险分解。","outputs/SKCM 与两份运行日志；日期据文件时间与日志归属"],
        ["2026-11-06","记录待补","未找到可独立归属到当天的新结果文件。","不据此推断当天完全没有工作。","无可确认的新增实验结果。","缺少当天独立记录。","保留空缺，不补造实验。","本次文件盘点未发现当天新增或改写的结果文件"],
        ["2026-11-07","第一轮分析与状态复核","完成QC盘点、临床补核、统一评估、39个候选状态探索；再在类型内形成59个候选单元并跨来源样本复核。","13个程序组合达到探索规则；合并为20个分解类别，保留未确定和身份复核组。","原模型完整参考测试C-index0.602；1/3/5年AUC约0.606/0.655/0.652；初版4组测试log-rank p约0.600。CAF丰度与ECM评分训练相关rho约0.800。","增殖肿瘤候选87细胞中85个来自同一样本；47个T.cell标签细胞有浆细胞相关身份疑问；部分精细聚类敏感。","统一使用复核状态，补齐文档对照和稳健性；不强行命名。","outputs/data_preparation_audit、research_v1、research_v2_state_review"],
        ["2026-11-08","文档统一交付与生存头验证","统一423×20患者风险组成，完成S1/S2、四类对照、临床/病理/通路比较、五类图；补做原生存头5折和100次训练患者bootstrap。","统一结果已生成；模型表现和亚型仍是同队列探索性结论。","S1/S2训练p0.00103、验证p0.764、测试p0.500；生存头五折C-index均值0.639、折间SD0.024；固定预测bootstrap1000次、分型200次。","亚型未在留出患者中显示显著差异；五折和系数bootstrap固定VAE/反卷积，未覆盖全流程变化。","复查关键环节的验证含义，不把有文件等同于已证明有效。","outputs/document_pipeline_v1 及其 survival_refit"],
        ["2026-11-09","流程讲解与验证范围澄清","暂停新计算，逐步讲解数据、VAE/KL、反卷积、生存头和风险画像。","明确表达重建与组成准确性验证不同。","没有新增模型指标；确认反卷积组成准确性尚未独立验证。","原先容易把跑通、重建评估、组成验证混用；后续分解依赖权重与状态定义。","依文档和项目顺序返回数据准备，再逐项处理。","本对话2026-11-09的梳理；不虚构新产出文件"],
        ["2026-11-10","重新核对数据准备","定位原研究QC；重读单细胞与473份STAR表，补逐细胞/基因理由；在共同候选池做单细胞样本感知HVG。","生成新准备版本，尚未配套训练。","单细胞7186×22454；患者423人；共同低表达过滤后15137基因，最终同顺序5000基因；与旧模型重合1398；16项一致性检查通过。","34个细胞在重算指标中低于1700，原注释均通过，口径不可互换；MT缺失；housekeeping未独立重算；组织采样与OS时点仍有局限。","仍停在7.1，先处理或明确数据限制；进入7.2后如用新基因集必须配套重训。","outputs/data_preparation_v2；本次台账只整理已有结果"],
    ]
    table("每日进展","每日进展 2026年11月5日至10日","日期来自已有记录。结果文件数按文件最后修改日统计，不能当作当天实验次数。",[
        dict(zip(["日期","阶段","当天工作","当日情况","实际结果","遇到问题","后续计划","依据"],row))|{"结果文件数":byday.get(row[0],0)} for row in daily],[14,25,66,48,80,66,62,75,15])
    issues=[
        ["P01","数据准备","MT基因缺失","未解决","当前矩阵和已检查常见别名均缺失，无法计算百分比。","不可宣称完成高MT过滤。","继续核对同数据集可用来源与缺失原因；无特征时明确不可执行，不造0。","取得可用特征才能计算，否则保留未完成。","7.1"],
        ["P02","数据准备","来源与重算检测基因数不同","已记录并处理口径","所有7186细胞存在差异；34个重算低于1700，源注释均不低于1700。","错误替换指标会误删已发表细胞。","保留双指标和逐细胞理由；差异原因不作无依据推断。","保留双指标与来源规则，不能称全套QC独立复现。","7.1"],
        ["P03","数据准备","原housekeeping筛选未独立复算","来源限制","原研究方法已找到；本地未复算对应表达。","来源QC与本地复算须区分。","记录原研究处理，不另增文档外实验任务。","披露来源核查范围。","7.1"],
        ["P04","数据准备","单细胞HVG与历史bulk HVG不同","新输入已修正","新旧5000基因仅重合1398。","旧权重不能冒充新输入的训练结果。","完成7.1核对后按7.2配套训练，并保留历史基线。","新训练记录、输入版本和权重一致。","7.1与7.2"],
        ["P05","数据准备","分期缺失和冲突","缺失已保留","379人分期可归组；2人矛盾分期不猜测。","临床调整使用完整病例，样本量会减少。","保留源值和缺失，不由表达插补。","纳排与实际拟合样本明确。","7.1与8.2"],
        ["P06","数据准备","病理肿瘤百分比不是分子纯度","已区分","423样本有精确匹配病理百分比；分子纯度未取得。","不能混称RNA或DNA purity。","使用明确命名的可用协变量，分子估计保持缺失。","字段名称和解释不混用。","7.1"],
        ["P07","数据准备","OS起点与采样时点关系","未完整建立","334份转移灶与89份原发灶；OS数值源核对一致。","较晚采样与诊断起点可能有选择或时间错位。","在同一数据源核对可用采样字段；无法建立时写清解释限制。","可用时间链或明确无法确认。","7.1"],
        ["P08","反卷积","组成准确性未独立验证","验证缺口","目前只有表达重建评估，没有逐患者真实组成对照。","风险分解依赖估计权重。","在进入相关阶段时按文档核对验证要求；不让预测性能替代组成证据。","只能报告被实际支持的验证层级。","7.2与验证解释"],
        ["P09","状态注释","部分目标状态证据不足","探索性结果","CAF/血管生成/普遍增殖肿瘤等功能细分未充分确立。","不得为得到预期结论强行命名。","完成前序后按marker、通路和来源样本证据复核。","支持不足保留unresolved。","7.3"],
        ["P10","状态注释","样本主导与精细分辨率敏感","已检出","增殖候选85/87来自Mel110；检查点集合Jaccard范围较宽。","可能将样本差异误当通用状态。","保留来源配对与参数敏感性结果。","结论限定于证据范围。","7.3与8.5"],
        ["P11","患者分型","S1/S2留出集差异不显著","未验证成功","验证p0.764，测试p0.500。","不能称已验证预后亚型。","前序可靠后依预定规则复核，禁止按测试显著性选分组。","留出结果照实报告，不保证必须显著。","7.5与8.4"],
        ["P12","稳健性","验证固定VAE与反卷积","范围已说明","五折生存头重训及100次系数bootstrap均固定前两阶段。","未覆盖全流程训练变化。","按方案核对需要的重训层级，并明确已执行范围。","条件验证与全流程验证分开表述。","8.5"],
    ]
    table("问题与计划","当前问题与按顺序的后续计划","不设虚构负责人和截止日期；后续计算尚未在本轮执行。",[dict(zip(["编号","环节","问题","状态","已有依据","影响","下一步处理","完成或披露条件","文档位置"],r)) for r in issues],[11,18,40,25,70,55,75,65,18])
    stages=[
        ["7.1","单细胞准备","已重建，QC部分受限","7186×22454；原始count、log1p和逐项记录","MT不可计算；来源QC不等于全部本地复算"],
        ["7.1","TCGA与共同基因","已重建，仍有限制","423患者；两份同顺序5000基因count","采样时点与纯度定义仍需保留限制"],
        ["7.1","Marker集","候选面板与覆盖已整理","18组面板，覆盖发布/注释/共同池/HVG","覆盖不等于状态成立"],
        ["7.2","scSurv复现","历史版本已运行","三阶段权重、latent、混合权重、患者风险","新版输入尚未训练；组成准确性未独立验证"],
        ["7.3","状态注释","历史探索已完成一轮复核","59候选单元、13程序组合、20分解类别","20类包含未确定和身份复核组"],
        ["7.4","风险聚合","历史计算完成","423×20贡献、丰度、有效系数、正向份额","加和正确不证明生物贡献准确"],
        ["7.5","患者图谱与分型","历史图谱已生成，分型未验证成功","个体图、热图、探索性S1/S2","验证/测试生存差异不显著"],
        ["8.1至8.3","对照临床通路","历史分析已生成","四类对照、完整病例Cox、通路检验","未证明优于bulk或因果作用"],
        ["8.5","稳健性","条件验证已生成","1000/200/100次bootstrap、5折与分辨率/PH","前两阶段冻结，不是全流程重训"],
    ]
    table("阶段核对","按文档核对阶段与证据","当前重新推进停留在7.1；历史产物完整保留。",[dict(zip(["文档位置","步骤","当前状态","实际产出","解释限制"],r)) for r in stages],[18,30,48,78,78])

    doc="outputs/document_pipeline_v1/";v1="outputs/research_v1/";v2="outputs/research_v2_state_review/"
    core=[]
    def metric(version,item,value,unit,meaning,src):core.append({"版本":version,"指标":item,"实际数值":value,"单位或口径":unit,"解释":meaning,"来源":src})
    baseline=read(doc+"baseline_metrics.json")
    for split,r in baseline["metrics"].items():
        metric("历史统一评分",split+" C-index",r["c_index"],"风险排序","固定保存模型与完整参考评分",doc+"baseline_metrics.json")
    sub=read(doc+"patient_subtype_summary.json")
    for split in ["train","validation","test"]: metric("统一20类分型",split+" log-rank p",sub[split]["logrank_p"],"p值","训练选组数；验证/测试无显著生存差异",doc+"patient_subtype_summary.json")
    ref=read(doc+"survival_refit/refit_report_summary.json")
    for k in ["CV_mean_C","CV_fold_SD","bootstrap_repeats"]:metric("条件生存头重训",k,ref[k],"按指标定义","VAE/反卷积固定，不能对比成算法改进",doc+"survival_refit/refit_report_summary.json")
    for directory in ["single_cell","bulk_common"]:
        m=read("outputs/data_preparation_v2/"+directory+"/preparation_manifest.json")
        for k,value in m.items():
            if isinstance(value,(int,float,bool)):metric("新版数据准备 "+directory,k,value,"按字段定义","没有配套模型训练","outputs/data_preparation_v2/"+directory+"/preparation_manifest.json")
    table("核心结果","各版本核心结果与解释","统计不显著和数据不足均保留；数值不是同一版本时不直接比较。",core,[32,50,20,25,78,90])
    prediction=[]
    for label,path in [("2026-11-07 初版",v1+"baseline_controls.json"),("2026-11-08 20类统一版",doc+"baseline_controls.json")]:
        for model,splits in read(path).items():
            for split,r in splits.items():
                if not isinstance(r,dict) or "c_index" not in r:continue
                row={"版本":label,"模型":model,"数据部分":split,"人数":r.get("n"),"C-index":r["c_index"],"训练阈值KM log-rank p":r.get("logrank_p_train_median_cut")}
                for a in r.get("auc",[]):row[str(a["years"])+"年AUC"]=a["auc"]
                ci=r.get("bootstrap_fixed_prediction_ci",{});row["固定预测CI下限"]=ci.get("lower");row["固定预测CI上限"]=ci.get("upper")
                row["来源"]=path;prediction.append(row)
        REPRESENTED[path]="预测与对照"
    table("预测与对照","同版本预测与四类对照","原scSurv、bulk-only、粗类型比例；随机聚合的逐次结果在稳健性明细。",prediction)
    source_table("状态注释","复核后的20个分解类别","包含状态未确定、身份复核；不是20种均已验证的功能状态。",doc+"state_annotation_table.json")
    cell_path=doc+"single_cell_state_labels.json"
    cell_fields=["index","samples","cell.types","lineage","state_id","within_state","reviewed_state","review_status","raw_beta_z"]
    table("细胞状态标签","7186个参考细胞的实际标签与系数","转入标签及系数列；58列完整原表在文件清单定位。新版数据准备未复制这些结果。",[{k:r.get(k) for k in cell_fields} for r in records(cell_path)])
    REPRESENTED[cell_path]="细胞状态标签（标签与系数列；完整原表保留索引）"
    evidence=[]
    for name in ["v1_sample_paired_evidence.json","v2_sample_paired_evidence.json","within_r03_sample_evidence.json","within_r10_sample_evidence.json","within_seed43_sample_evidence.json"]:
        path=v2+name
        evidence.extend({"证据版本":name,**r} for r in records(path));REPRESENTED[path]="状态证据"
    table("状态证据","全部候选状态样本证据","完整保留通过与未通过规则的记录；来源样本未自动等同独立供者。",evidence)
    source_table("簇Marker","复核版本各类型内簇的marker","细胞层面探索性差异；不把细胞当独立患者重复。",doc+"within_lineage_cluster_markers.json")
    source_table("患者状态贡献","患者逐状态风险贡献 423乘20","contribution为分数分量；positive_share不是死亡概率；effective_beta为患者状态内加权系数。",doc+"patient_state_contributions.json")
    source_table("患者预测分型","患者风险与探索性S1 S2","保存的历史模型分数；未用于新版基因集训练。",doc+"patient_predictions.json")
    clinical=[]
    for kind,file in [("多因素Cox","clinical_cox_coefficients.json"),("临床PH检验","clinical_ph_test.json")]:
        clinical.extend({"结果类型":kind,**r} for r in records(doc+file));REPRESENTED[doc+file]="临床与PH"
    clinical.extend({"结果类型":"状态丰度PH检验",**r} for r in read(doc+"state_abundance_PH_tests.json")["rows"])
    table("临床与PH","临床调整与比例风险检验","多因素Cox用训练完整病例拟合；训练内p值不能独立证明新预测能力。",clinical)
    pathway=[]
    pathway.extend({"结果类型":"亚型特征检验",**r} for r in read(doc+"subtype_biological_tests.json")["tests"])
    pathway.extend({"结果类型":"CAF与ECM一致性",**r} for r in read(v2+"ECM_pathway_coherence.json")["tests"])
    table("通路与生物特征","通路与亚型生物特征的实际检验","只在训练患者检验并校正；CAF粗类型一致性不等于CAF风险亚型成立。",pathway)
    source_table("患者生物特征","423位患者的通路免疫与病理特征","用于同队列描述与训练内检验，非独立外部验证。",doc+"subtype_biological_features.json")
    robust=[]
    robust.extend({"结果类型":"条件特征Cox五折",**r} for r in read(doc+"conditional_feature_model_cv.json")["folds"])
    random=read(doc+"random_aggregation_control.json")
    robust.extend({"结果类型":"随机状态聚合",**r} for r in random["runs"])
    robust.extend({"结果类型":"功能划分敏感性",**r} for r in read(v2+"functional_resolution_sensitivity.json")["comparisons"])
    robust.extend({"结果类型":"归一化敏感性",**r} for r in read(doc+"annotation_normalization_sensitivity.json")["comparisons"])
    table("稳健性明细","条件交叉验证与逐次敏感性结果","不等同整条模型重训；简单随机超越比例不冒充严格置换p值。",robust)
    cv=read(doc+"survival_refit/scsurv_head_cross_validation.json")
    folds=[]
    for f in cv["folds"]:
        row={"折":f["fold"],"训练人数":len(f["train_ids"]),"验证人数":len(f["validation_ids"]),"测试人数":len(f["test_ids"]),"测试C-index":f["metrics"]["c_index"],"训练轮数":f["training"]["epochs_run"]}
        for a in f["metrics"]["auc"]:row[str(a["years"])+"年AUC"]=a["auc"]
        row["训练阈值"]=f["train_risk_median"];folds.append(row)
    table("生存头五折","原scSurv生存头五折重训","冻结VAE和反卷积；各折原始Cox分数有任意偏移，不直接混合计算总C-index。",folds)
    source_table("逐患者OOF","每位患者恰好一次外层测试的预测","分组用该折训练阈值；合并KM的常规p仅作探索描述，未校正交叉拟合依赖。",doc+"survival_refit/out_of_fold_predictions.json")
    source_table("神经系数Bootstrap","神经状态系数对比与100次重训不确定性","状态均值减全参考均值；固定表示、权重、状态和验证集，近似Wald CI/p与BH q。",doc+"survival_refit/neural_state_coefficient_inference.json","rows")
    source_table("状态丰度Cox","20个状态丰度的单变量Cox关联","每训练SD的丰度关联；与神经网络系数不是同一个估计对象。",doc+"state_abundance_cox_associations.json","rows")
    csv_table("新版细胞QC","逐细胞QC与保留理由","发布原注释和重算指标不互换；缺失MT不写零；MAD标志不自动删除。","outputs/data_preparation_v2/single_cell/cell_qc_decisions.csv")
    csv_table("新版基因筛选","单细胞全部23686基因的筛选记录","检测细胞数在保留细胞上计算；本项目准备阈值为至少3个细胞。","outputs/data_preparation_v2/single_cell/gene_filter_decisions.csv")
    csv_table("共同基因筛选","共同基因池与最终模型基因","共同低表达规则：单细胞至少71、bulk至少4；随后按单细胞来源样本选择HVG。","outputs/data_preparation_v2/bulk_common/common_gene_decisions.csv")
    csv_table("新版患者临床","423位患者可用临床字段","病理肿瘤百分比不是分子纯度；缺失和冲突不插补。","outputs/data_preparation_v2/bulk_common/patient_clinical.csv")
    csv_table("患者纳排","473份表达文件逐样本纳排","同病例优先06转移灶，再01原发灶；未知或非正生存时间不纳入。","outputs/data_preparation_v2/bulk_common/sample_inclusion_exclusion.csv")
    csv_table("表达文件核查","473份STAR表达核查","读取unstranded；重复符号求和；基因行变动不静默补零。","outputs/data_preparation_v2/bulk_common/expression_file_audit.csv")
    markers=read("outputs/data_preparation_v2/bulk_common/marker_cross_dataset_coverage.json")
    table("Marker覆盖","18组候选marker的两数据集覆盖","候选面板不是经本项目验证的完整signature；marker不在模型基因不等于不表达。",markers)
    # Collect supplementary scalar/nested results, with large row tables kept in the file index.
    supplement=[]
    def flatten(x,prefix=""):
        if isinstance(x,dict):
            for k,v in x.items():
                if k in ["source_sha256","sha256","input_signature"]:continue
                yield from flatten(v,prefix+"/"+k)
        elif isinstance(x,list) and len(x)<=30 and all(not isinstance(v,(dict,list)) for v in x):yield prefix,text(x)
        elif isinstance(x,list):
            for i,v in enumerate(x):
                # Keep each nested observation together rather than repeating its
                # source path for every leaf; numeric headline tables stay typed.
                yield prefix+"/"+str(i),text(v)
        else:yield prefix,text(x)
    skip_parts=["clinical_source_audit.json","annotation_normalization_sensitivity.json","qc_flag_exclusion_sensitivity.json"]
    for p in paths:
        rel=p.relative_to(ROOT).as_posix()
        if p.suffix!=".json" or rel in REPRESENTED or p.name in skip_parts or p.stat().st_size>1024*1024:continue
        obj=read(rel)
        # Already tabulated orient-table data stays in its source; small metadata retained.
        if isinstance(obj,dict) and "schema" in obj and "data" in obj:obj=obj["data"]
        for key,val in flatten(obj):
            if val is None or isinstance(val,(str,bool,int,float)):
                chunks=[val[i:i+30000] for i in range(0,len(val),30000)] if isinstance(val,str) and len(val)>30000 else [val]
                for i,part in enumerate(chunks):supplement.append({"来源":rel,"字段路径":key+(" part"+str(i+1) if len(chunks)>1 else ""),"数值":part if isinstance(part,(int,float)) and not isinstance(part,bool) else None,"文本或状态":str(part) if isinstance(part,bool) else part if isinstance(part,str) else None})
    table("补充结果字段","其余结果参数与统计字段","按原文件字段路径保留数值；原始大表和全部二进制在文件清单定位。",supplement)
    inventory=[];images=[]
    for i,p in enumerate(paths,1):
        rel=p.relative_to(ROOT).as_posix();version=p.relative_to(ROOT/"outputs").parts[0]
        date=datetime.fromtimestamp(p.stat().st_mtime,TZ).strftime("%Y-%m-%d")
        shape=matrix_info(p)
        if p.suffix==".json":
            obj=read(rel)
            shape="记录数 "+str(len(obj["data"]) if isinstance(obj,dict) and "schema" in obj and "data" in obj else len(obj))
        method=REPRESENTED.get(rel,"补充字段或文件原件索引")
        if p.suffix==".png":method="嵌入图表画廊";images.append({"id":f"F{len(images)+1:02}","date":date,"version":version,"path":str(p),"relative":rel,"caption":p.stem})
        if p.suffix in [".h5ad",".npz",".npy",".pt"]:method="大型矩阵或权重原件索引，不展开到单元格"
        inventory.append({"文件编号":f"R{i:03}","版本":version,"文件日期":date,"文件名":p.name,"相对位置":rel,"类型":classify(p),"大小MiB":p.stat().st_size/2**20,"收录位置或方式":method,"对象尺寸或记录数":shape,"SHA256":sha(p)})
    table("文件清单","全部211个既有产出文件清单","日期为Asia/Shanghai最后修改日；相对位置以项目根目录为起点，上传云文档后本地路径不会自动成为在线链接。",inventory)
    table("图表索引","全部40张实际结果图","同一图片在两个目录的副本仍分别列出；全部嵌入图表画廊，不把示意图当实验结果。",[{"图编号":im["id"],"日期":im["date"],"版本":im["version"],"图片":im["caption"],"来源":im["relative"]} for im in images])
    # Clear one-to-one coverage and version controls without rewriting any source artifact.
    assert len(paths)==211 and len(images)==40
    assert len(records(doc+"patient_state_contributions.json"))==423*20
    assert sum(r["n_cells"] for r in records(doc+"state_annotation_table.json"))==7186
    for s in SHEETS:
        assert len(s["name"])<=31
        assert all(len(row)==len(s["headers"]) for row in s["rows"])
    payload={"sheets":SHEETS,"images":images,"source_file_count":len(paths),"as_of":"2026-11-10","project_root":str(ROOT)}
    (WORK / "journal_data.json").write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print(json.dumps({"sheets":len(SHEETS),"source_files":len(paths),"images":len(images),"rows":{s["name"]:len(s["rows"]) for s in SHEETS}},ensure_ascii=True,indent=2))

if __name__=="__main__":main()
