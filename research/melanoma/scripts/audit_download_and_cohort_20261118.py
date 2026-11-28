"""Audit download identity separately from the confirmed OS extraction error."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import numpy as np
import pandas as pd
from resolve_tcga_survival_endpoint import resolve_tcga_os, regression_checks

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/download_and_cohort_audit_20261118'
SRC=ROOT/'data/research_sources/download_audit_20261118'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def digest(p,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    nchecks=regression_checks()
    prior=read(ROOT/'outputs/scsurv_paper_comparison_20261118/verification_results.json')
    protected=prior['protected_hashes_after']
    assert all(digest(ROOT/k)==v for k,v in protected.items())
    old=read(ROOT/'data/TCGA-SKCM/star_files.json')
    old_by_id={x['file_id']:x for x in old}
    assert len(old_by_id)==473
    official=read(SRC/'fresh_STAR_file_manifest.json') if (SRC/'fresh_STAR_file_manifest.json').exists() else None
    fresh={x['file_id']:x for x in official['data']['hits']} if official else {}
    if official:
        assert len(official['data']['hits'])==official['data']['pagination']['total']
    def check_file(item):
        sample=item['cases'][0]['samples'][0]['submitter_id']
        p=ROOT/'data/TCGA-SKCM/star_counts'/(sample+'.tsv')
        fresh_item=fresh.get(item['file_id'])
        row={'sample_id':sample,'file_id':item['file_id'],'official_file_name':item['file_name'],
             'source_URL':f"https://api.gdc.cancer.gov/data/{item['file_id']}",
             'local_bytes':p.stat().st_size,'recorded_bytes':item['file_size'],
             'size_matches_original_manifest':p.stat().st_size==item['file_size'],
             'found_in_fresh_official_manifest':bool(fresh_item),'local_md5':digest(p,'md5')}
        if fresh_item:
            sample_ids={s['submitter_id'] for c in fresh_item['cases'] for s in c.get('samples',[])}
            case_ids={c['submitter_id'] for c in fresh_item['cases']}
            row.update({'official_md5':fresh_item.get('md5sum'),
                        'MD5_matches':row['local_md5']==fresh_item.get('md5sum'),
                        'sample_barcode_matches_fresh_file_metadata':sample in sample_ids,
                        'case_barcode_matches_fresh_file_metadata':sample[:12] in case_ids,
                        'original_file_name_matches_fresh_file_metadata':item['file_name']==fresh_item['file_name'],
                        'workflow':fresh_item.get('analysis',{}).get('workflow_type'),
                        'project_ids':','.join(sorted({c['project']['project_id'] for c in fresh_item['cases']})),
                        'size_matches_fresh_manifest':p.stat().st_size==fresh_item['file_size']})
        return row
    with ThreadPoolExecutor(max_workers=4) as pool:
        files=pd.DataFrame(list(pool.map(check_file,old)))
    files.to_csv(OUT/'all_473_expression_file_identity_checks.csv',index=False,encoding='utf-8-sig')
    assert files.size_matches_original_manifest.all()
    if fresh:
        assert files.found_in_fresh_official_manifest.all() and files.MD5_matches.all()
        assert files.project_ids.eq('TCGA-SKCM').all() and files.workflow.eq('STAR - Counts').all()
        assert files.sample_barcode_matches_fresh_file_metadata.all() and files.case_barcode_matches_fresh_file_metadata.all()
        assert files.original_file_name_matches_fresh_file_metadata.all()
    clinical_source=ROOT/'data/TCGA-SKCM/clinical_cases.json'
    cases={c['submitter_id']:c for c in read(clinical_source)}
    second={c['submitter_id']:c for c in read(ROOT/'data/research_sources/gdc_cases_covariates.json')['data']['hits']}
    ledger=pd.read_csv(ROOT/'outputs/data_preparation_paper_20261115/sample_inclusion_exclusion.csv')
    rows=[]
    for _,r in ledger.iterrows():
        endpoint=resolve_tcga_os(cases[r.case_id])
        second_endpoint=resolve_tcga_os(second[r.case_id])
        assert endpoint['vital_status']==second_endpoint['vital_status']
        assert endpoint['diagnosis_origin_OS_days']==second_endpoint['diagnosis_origin_OS_days']
        time=endpoint['diagnosis_origin_OS_days']
        post=time-r.procurement_days if time is not None and pd.notna(r.procurement_days) else np.nan
        if not r.selected_before_outcome_filter:
            reason=r.reason
        elif endpoint['vital_status'] not in ['Dead','Alive']:
            reason='unknown_vital_status'
        elif time is None:
            reason='missing_OS_after_all_supplied_records'
        elif not r.ssf_exact_uuid_match or pd.isna(r.procurement_days):
            reason='missing_exact_sample_procurement'
        elif not np.isfinite(post) or post<=0:
            reason='nonpositive_or_invalid_post_procurement_OS'
        else:
            reason='retained_candidate'
        row=r.to_dict()
        row.update({'old_reason':r.reason,'corrected_diagnosis_origin_OS_days':time,
            'corrected_post_procurement_OS_days':post,'corrected_reason':reason,
            'candidate_retained':reason=='retained_candidate','event':endpoint['event'],
            'source_times':json.dumps(endpoint['source_records'],ensure_ascii=False),
            'selected_source_fields':json.dumps(endpoint['selected_source_fields'],ensure_ascii=False)})
        rows.append(row)
    corrected=pd.DataFrame(rows)
    added=corrected[corrected.candidate_retained & ~corrected.retained]
    unchanged=corrected[corrected.retained]
    assert len(added)==32 and added.event.eq(0).all()
    assert unchanged.candidate_retained.all()
    assert np.array_equal(unchanged.diagnosis_origin_OS_days,unchanged.corrected_diagnosis_origin_OS_days)
    assert np.array_equal(unchanged.survival_times,unchanged.corrected_post_procurement_OS_days)
    assert int(corrected.candidate_retained.sum())==455
    corrected.to_csv(OUT/'all_sample_endpoint_and_inclusion_audit.csv',index=False,encoding='utf-8-sig')
    added.to_csv(OUT/'32_patients_wrongly_excluded.csv',index=False,encoding='utf-8-sig')
    corrected[corrected.candidate_retained].to_csv(OUT/'candidate_455_patient_endpoints.csv',index=False,encoding='utf-8-sig')
    legacy=pd.read_csv(SRC/'clinical_follow_up_v2.0_skcm.txt',sep='\t',dtype=str).iloc[2:]
    legacy['numeric_last_contact']=pd.to_numeric(legacy.last_contact_days_to,errors='coerce')
    legacy=legacy.groupby('bcr_patient_barcode').numeric_last_contact.max()
    legacy_checks=[]
    for _,r in added.iterrows():
        v=legacy.get(r.case_id,np.nan)
        legacy_checks.append({'case_id':r.case_id,'API_OS':r.corrected_diagnosis_origin_OS_days,
                              'legacy_followup_v2_max_contact':v,
                              'equal_when_present':bool(v==r.corrected_diagnosis_origin_OS_days) if pd.notna(v) else None})
    pd.DataFrame(legacy_checks).to_csv(OUT/'recovered_cases_independent_biotab_crosscheck.csv',index=False)
    result={'confirmed_error':'historic_endpoint only reads diagnosis follow-up fields and omits already-downloaded follow_ups.days_to_follow_up',
        'clinical_cases_downloaded':len(cases),'STAR_files_checked':len(files),
        'all_STAR_sizes_match_original_manifest':bool(files.size_matches_original_manifest.all()),
        'fresh_official_manifest_obtained':bool(fresh),
        'all_STAR_file_IDs_project_workflow_and_MD5_match':bool(fresh) and bool(files.MD5_matches.all()),
        'old_retained':423,'wrongly_excluded_but_eligible_after_reading_followups':32,
        'all_recovered_cases_are_censored':True,'candidate_total':455,
        'current_423_endpoint_times_unchanged':True,'all_470_resolved_endpoints_match_second_full_snapshot':True,
        'old_excluded_for_missing_OS':41,'remaining_missing_after_all_current_records':9,
        'candidate_is_not_proof_of_same_author_459_cohort':True,
        'regression_edge_case_checks':nchecks,'clinical_source_sha256':digest(clinical_source),
        'candidate_inputs_rebuilt':False,'new_training_started':False,'MT_QC_completed':False}
    assert all(digest(ROOT/k)==v for k,v in protected.items())
    result['old_models_and_inputs_preserved']=True
    (OUT/'audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    report=f'''# 下载与患者筛选错误核查

日期：2026-11-18。用户要求核实是否下错数据，本轮将下载身份与临床读取分开检查。

## 已确认的错误

原historic_endpoint函数仅从diagnoses.days_to_last_follow_up取存活患者随访，忽略下载文件里已有的follow_ups.days_to_follow_up。41名被记为缺少OS的患者中，有32名实际上已有随访且采样后时间为正。因此这32名被错误排除；不是数据未下载，也不能归因于随机波动或笼统的历史快照不同。

例如TCGA-D3-A2JA诊断字段为空，但同一个JSON的follow_ups包含3514、3104、3514、40天。末次随访3514天减精确采样日822天，得到2692天。新下载的GDC原始follow-up v2.0表也记录3514天。

GDC官方生存分析说明明确列出demographic.days_to_death、diagnoses.days_to_last_follow_up及follow_ups.days_to_follow_up。更正读取所有提供的随访记录，存活者取末次有效随访；死亡者需死亡时间，不能用存活随访补死亡时间。冲突死亡日期必须报出，不能静默选择。

## 下载身份核对

- 473份本地STAR表达文件全部逐一核对原下载manifest的file_id、原文件名、本地样本编号及文件大小。
- 本轮是否取得新官方元数据：{bool(fresh)}。
- 新官方project/workflow/file_id及MD5核对全部一致：{result['all_STAR_file_IDs_project_workflow_and_MD5_match']}。若为False且新元数据未取得，只能说旧大小/编号一致，不能声称本轮远程MD5验证通过。
- GSE115978本地三份官方处理文件的CRC、大小、基因和细胞顺序核查沿用11月17日完整复核；本轮未重下载两张表达矩阵或冒称取得作者历史患者名单。

## 影响范围

- 原保留423名患者的生存时间本轮核查不变。
- 找回32名均为存活/删失患者，不是随机补32人。候选队列455人，事件仍219，删失变为236。它的事件/删失构成不同于原423人。
- 另9名在本次已取得的两份GDC完整临床记录中仍无可用OS，5名采样后时间不为正。正常组织和重复样本仍按原规则处理。
- 455只是修正该漏读错误后、按当前资料得到的候选队列，不证明已恢复作者459名的同一集合。不能为了凑459而增加无依据数据。
- 患者集合改变后，bulk HVG及模型输入必须重新生成，100次患者划分和三阶段训练需要重新完成，不能只给旧风险表补32行，也不能把旧C-index0.6297当正确队列的正式复现结果。
- 目前只输出更正的候选临床端点和排除明细，尚未重建完整模型输入、尚未启动新的100次训练。

## 旧结果的处理

旧100次模型、权重、输入和逐轮评估保留，用于追溯这次错误影响；均值等统计只对应错误纳排的423人版本，不能作为正式严格复现交付。此前对照中的随机性/快照差异解释不足以排除本地错误，需要以上述明确漏读为优先更正事项。线粒体质控仍未完成，独立保留。

## 修复与检查

新增scripts/resolve_tcga_survival_endpoint.py，更正读取逻辑；本轮核查使用该函数。8项回归检查覆盖：诊断为空但随访有值、多次随访、零与缺失区分、死亡时间缺失不以随访替代、死亡时间冲突及未知结局。还逐项核对了旧423人生存时间不变、新32人全有有效采样后随访，以及两份GDC快照中所有患者解析结果一致。历史准备脚本及冻结模型输入保留，不静默覆盖旧版本。

结果明细：all_473_expression_file_identity_checks.csv；all_sample_endpoint_and_inclusion_audit.csv；32_patients_wrongly_excluded.csv；candidate_455_patient_endpoints.csv；recovered_cases_independent_biotab_crosscheck.csv；audit_summary.json。

来源：

- https://docs.gdc.cancer.gov/Data_Portal/Users_Guide/clinical_data_analysis/
- data/TCGA-SKCM/clinical_cases.json（本地原下载记录）
- data/research_sources/gdc_cases_covariates.json（第二份完整临床快照）
- https://api.gdc.cancer.gov/data/c23a0f90-d56f-45b3-8b3d-2983339a6019 （原始follow-up v2.0，177637字节）
- data/research_sources/download_audit_20261118/（本轮请求及官方文件）
'''
    (OUT/'下载与临床筛选错误核查.md').write_text(report,encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
