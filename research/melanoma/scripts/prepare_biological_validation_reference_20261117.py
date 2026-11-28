"""Read-only reference audit for planned state/pathway validation; no fitting."""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='1'
import json,hashlib,itertools,collections
from datetime import datetime,timezone,timedelta
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/biological_validation_preparation_20261117'
PREP=ROOT/'outputs/data_preparation_paper_20261115'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def strings(ds):return [v.decode() if isinstance(v,bytes) else str(v) for v in ds[:]]
def column(group,name):
    d=group[name]
    if isinstance(d,h5py.Group):
        cats=strings(d['categories']);codes=d['codes'][:];assert (codes>=0).all()
        return [cats[int(k)] for k in codes]
    return strings(d)
def metadata(path):
    with h5py.File(path,'r') as f:
        vi=f['var'].attrs.get('_index','_index');oi=f['obs'].attrs.get('_index','_index')
        out={'genes':strings(f['var'][vi]),'cells':strings(f['obs'][oi])}
        for key in ['samples','cell.types']:
            if key in f['obs']:out[key]=column(f['obs'],key)
        return out
def gmt(path):
    result={}
    for line in path.read_text(encoding='utf8').splitlines():
        f=line.split('\t');assert len(f)>=3
        assert f[0] not in result
        result[f[0]]=set(g.split(',')[0] for g in f[2:] if g)
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model_sc=PREP/'single_cell_model_counts.h5ad';model_bulk=PREP/'bulk_model_counts.h5ad'
    protocol=ROOT/'outputs/scsurv_paper_reproduction_20261115_100runs/experiment_protocol.json'
    protected={str(p.relative_to(ROOT)):sha(p) for p in [model_sc,model_bulk,protocol]}
    widepath=ROOT/'outputs/data_preparation_v2/single_cell/single_cell_annotation.h5ad'
    sc=metadata(widepath);bulk=metadata(PREP/'bulk_annotation.h5ad');model=metadata(model_sc);mb=metadata(model_bulk)
    assert sc['cells']==model['cells'] and model['genes']==mb['genes']
    assert len(sc['cells'])==7186 and len(model['genes'])==5000
    panels=rd(PREP/'marker_sets.json')['sets'];markers=set(g for p in panels for g in p['genes']);assert len(markers)==75
    hp=ROOT/'data/research_sources/hallmark_2020.gmt';rp=ROOT/'data/research_sources/reactome_2022.gmt'
    h=gmt(hp);r=gmt(rp);assert len(h)==50 and len(r)==1818
    oldr=ROOT/'data/research_sources/reactome_2022_complete.gmt.part'
    assert sha(oldr)==sha(rp),'Old complete-named .part and current .gmt differ; review rather than silently substitute'
    specs=[
        ('ECM','CAF','Extracellular Matrix Organization R-HSA-1474244',r,rp,'https://reactome.org/content/detail/R-HSA-1474244'),
        ('TGFbeta','CAF','TGF-beta Signaling',h,hp,'https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_TGF_BETA_SIGNALING.html'),
        ('E2F','Mal','E2F Targets',h,hp,'https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_E2F_TARGETS.html'),
        ('G2M','Mal','G2-M Checkpoint',h,hp,'https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_G2M_CHECKPOINT.html'),
        ('Angiogenesis','Endo.','Angiogenesis',h,hp,'https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/HALLMARK_ANGIOGENESIS.html')]
    universes={'sc_annotation':set(sc['genes']),'bulk_annotation':set(bulk['genes']),'model':set(model['genes'])}
    records=[];selected={}
    for key,lineage,name,library,source,url in specs:
        genes=library[name];selected[key]=genes
        x={'id':key,'intended_context':lineage,'source_name':name,'source_file':str(source.relative_to(ROOT)),
            'cached_version':'Reactome_2022' if source==rp else 'MSigDB_Hallmark_2020','definition_url':url,
            'all_genes':sorted(genes),'n_source':len(genes),'overlapping_predefined_markers':sorted(genes&markers),
            'n_removed_predefined_markers':len(genes&markers)}
        for label,universe in universes.items():
            available=genes&universe;nonmarker=available-markers
            x[label]={'n_available':len(available),'n_missing':len(genes-universe),'available_genes':sorted(available),
                'missing_genes':sorted(genes-universe),'n_available_after_marker_exclusion':len(nonmarker),'genes_after_marker_exclusion':sorted(nonmarker)}
        records.append(x)
    overlaps=[]
    for a,b in itertools.combinations(selected,2):
        x,y=selected[a],selected[b];sx=x-markers;sy=y-markers
        overlaps.append({'a':a,'b':b,'intersection_n':len(x&y),'jaccard':len(x&y)/len(x|y),
            'overlap_genes':sorted(x&y),'nonmarker_intersection_n':len(sx&sy),
            'sc_available_nonmarker_intersection_n':len(sx&sy&universes['sc_annotation'])})
    type_counts=collections.Counter(sc['cell.types']);sample_counts=collections.defaultdict(collections.Counter)
    for typ,sample in zip(sc['cell.types'],sc['samples']):sample_counts[typ][sample]+=1
    types=[]
    for typ,total in sorted(type_counts.items()):
        counts=sample_counts[typ];top,count=counts.most_common(1)[0]
        types.append({'source_cell_type':typ,'cells':total,'source_samples_with_cells':len(counts),
            'largest_source_sample':top,'cells_in_largest_source':count,'largest_source_fraction':count/total,
            'per_source_counts':dict(sorted(counts.items()))})
    checks={'same_model_genes_same_order':model['genes']==mb['genes'],'same_reference_cell_order':sc['cells']==model['cells'],
        'all_reference_cells_accounted_for':sum(type_counts.values())==7186,'all_18_panels_and_75_markers_preserved':len(panels)==18 and len(markers)==75,
        'five_existing_validation_programs_found':len(records)==5,'excluded_marker_genes_absent_from_nonmarker_lists':all(not (set(x['sc_annotation']['genes_after_marker_exclusion'])&markers) for x in records),
        'libraries_have_expected_unique_sets':len(h)==50 and len(r)==1818,
        'historical_complete_reactome_cache_identical':sha(oldr)==sha(rp),
        'protected_training_inputs_and_protocol_unchanged':all(sha(ROOT/p)==v for p,v in protected.items())}
    assert all(checks.values()),checks
    result={'created_Asia_Shanghai':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'scope':'Reference preparation and metadata audit only; no gene-set scoring, clustering, risk fitting, enrichment tests or state labels created.',
        'universes':{k:len(v) for k,v in universes.items()},'reference_cells':7186,'source_samples':len(set(sc['samples'])),
        'sample_note':'Counts are source sample labels, not verified independent patient counts. Do not equate 32 samples to 32 patients.',
        'gene_symbol_policy':'Exact symbols; no inferred aliases added. Missing gene lists retained.',
        'programs':records,'program_pair_overlaps':overlaps,'source_type_distribution':types,
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [hp,rp,PREP/'marker_sets.json',widepath]},
        'protected_files_sha256':protected,'checks':checks,
        'interpretation_limits':['Gene present means matrix feature exists, not expressed in every cell or proof of pathway activation.',
            'Marker exclusion separates gene lists; it does not create independent samples or experiments.',
            'Enrichment background must be genes actually eligible for the specific test, not the entire genome by default.',
            'Source-library cardinality and hash equality verify local consistency, not identity with a newer database release.',
            'The original published type annotations are summarized, not independently confirmed here.']}
    save('validation_reference_audit.json',result)
    e=next(x for x in overlaps if {x['a'],x['b']}=={'E2F','G2M'})
    names={'ECM':'ECM组织','TGFbeta':'TGF-β相关','E2F':'E2F靶基因','G2M':'G2M检查点','Angiogenesis':'血管生成相关'}
    text=['# 生物学验证准备与实际核查','',f"记录时间：{result['created_Asia_Shanghai']}。",'',
        '本次完成的是方案中通路验证所需的参考材料核查。原项目已有扣除预设marker的通路准备代码，本次复用同一组5个程序，核查新bulk-HVG输入覆盖、通路间重叠及参考细胞来源。未训练模型、未聚类、未做富集显著性检验，不能写成细胞状态或功能已验证。','',
        '## 实际覆盖','', '| 程序 | 名单基因数 | 单细胞宽表可用 | 模型5000中可用 | 扣除75个预设marker后宽表可用 | 扣除marker后模型可用 |', '|---|---:|---:|---:|---:|---:|']
    for x in records:text.append(f"| {names[x['id']]} | {x['n_source']} | {x['sc_annotation']['n_available']} | {x['model']['n_available']} | {x['sc_annotation']['n_available_after_marker_exclusion']} | {x['model']['n_available_after_marker_exclusion']} |")
    text+=['','模型5000列用于复现训练，不是后续解释时唯一可查的表达范围。上述宽表来自固定的单细胞注释表达；bulk宽表覆盖及逐基因缺失名单另见JSON。这里的“可用”只代表有相应基因行，尚未证明程序活跃。','',
        '## 命名与通路证据的重叠','',
        f"E2F与G2M原名单共有{e['intersection_n']}个基因，Jaccard={e['jaccard']:.4f}；扣除全部75个预设marker后，仍共有{e['nonmarker_intersection_n']}个基因，其中{e['sc_available_nonmarker_intersection_n']}个在单细胞宽表可用。两项通路同时有信号，不能当作两份完全独立的证据。",'',
        '以下只列出预设marker与各程序重叠的具体基因。后续准备非marker打分时，按原项目既有做法扣除全部75个参考marker，而不是看结果后临时决定扣哪些。','']
    for x in records:text.append(f"- {names[x['id']]}："+('、'.join(x['overlapping_predefined_markers']) or '无')+'。')
    text+=['','从名单中扣除marker，解决的是直接重复使用命名基因的问题。剩余基因仍来自同一批RNA数据，且可能相关，不能把这种检查称为独立生物实验验证。','',
        '## 原发布细胞标签及来源分布','', '| 来源标签 | 细胞数 | 有该类细胞的来源样本数 | 最大来源样本 | 该来源细胞数 | 占该类比例 |', '|---|---:|---:|---|---:|---:|']
    for t in types:text.append(f"| {t['source_cell_type']} | {t['cells']} | {t['source_samples_with_cells']} | {t['largest_source_sample']} | {t['cells_in_largest_source']} | {t['largest_source_fraction']:.1%} |")
    text+=['','这些是原发布标签，不是新聚类或身份确认。32个来源样本也不能自动作为32位独立患者。后续每个候选状态需记录自身来源分布，不能仅用较粗类型在多个样本出现，替代该状态自身的来源证据。未设置一个临时细胞数阈值，把它包装成生物学真假的金标准。','',
        '## 后续怎样使用','',
        '1. 先确认细胞身份，再检查状态marker，不能只靠一个增殖基因命名为增殖肿瘤。CAF的ECM/TGF-β、恶性来源的E2F/G2M、内皮的血管生成程序均按方案作为待检验预期，不强行要求命中。',
        '2. 使用实际观察表达核查程序，不拿模型重建表达给模型自己作独立验证；区分全程序与扣marker程序，说明共享基因和实际背景。',
        '3. 后续正式检验需记录比较对象、细胞/来源样本数、效应方向、效应大小、多重检验校正及不确定性。当前没有生成任何p值或q值。',
        '4. 在文档要求的不同聚类分辨率、交叉验证和bootstrap工作中检查结论是否依赖某次选择。具体实现按后续阶段明确，不把这份参考表当作完成上述验证。',
        '5. 患者分型的通路差异和单细胞状态的程序证据分别报告，bulk相关表达不自动证明某一种细胞是唯一来源。','',
        '## 本次交付','',
        '- validation_reference_audit.json：5个程序完整基因名单、扣marker名单、三类表达范围覆盖、10对程序重叠、所有粗类型逐来源计数及来源哈希。',
        '- 本说明：可直接阅读的覆盖表、来源分布和后续使用限制。',
        f"- {len(checks)}项一致性检查通过；训练输入和实验规定哈希未改变。没有读取患者生存结局来挑选程序，也未改变正在运行的100次实验。",'',
        '## 来源','',
        '本地固定版本：Hallmark_2020共50组，Reactome_2022共1818组。旧complete.gmt.part与现用reactome_2022.gmt内容哈希相同；文件后缀本身不能判断其是否完整。网页用于核对程序定义，不以当前网页名单静默替换本地版本。','']
    for x in records:text.append(f"- {names[x['id']]}：{x['definition_url']}")
    (OUT/'生物学验证准备与实际核查.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print(json.dumps({'coverage':[{k:x[k] for k in ['id','n_source','n_removed_predefined_markers']}|{'sc':x['sc_annotation']['n_available'],'model':x['model']['n_available'],'nonmarker_sc':x['sc_annotation']['n_available_after_marker_exclusion']} for x in records],'E2F_G2M':e,'source_types':types,'checks':checks},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
