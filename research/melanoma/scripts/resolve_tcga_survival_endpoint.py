"""Extract TCGA OS endpoints from all supplied clinical records.

The old historic_endpoint helper omitted follow_ups. Keep old frozen datasets
intact; use this resolver when rebuilding corrected inputs. No death-time
imputation from a living follow-up and no fabricated missing values.
"""
import math


def numeric_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def resolve_tcga_os(case):
    demo = case.get('demographic') or {}
    vital = demo.get('vital_status')
    diagnoses = case.get('diagnoses') or []
    followups = case.get('follow_ups') or []
    records = []
    if vital == 'Dead':
        for source, value in [('demographic.days_to_death', demo.get('days_to_death'))] + [
                (f'diagnoses[{i}].days_to_death', d.get('days_to_death')) for i,d in enumerate(diagnoses)]:
            if numeric_time(value):
                records.append({'field':source,'days':float(value)})
        values = sorted({r['days'] for r in records})
        if len(values) > 1:
            raise ValueError(f"Conflicting death times for {case.get('submitter_id')}: {values}")
        time = values[0] if values else None
    elif vital == 'Alive':
        for source, value in [('demographic.days_to_last_follow_up', demo.get('days_to_last_follow_up'))] + [
                (f'diagnoses[{i}].days_to_last_follow_up', d.get('days_to_last_follow_up')) for i,d in enumerate(diagnoses)] + [
                (f'follow_ups[{i}].days_to_follow_up', f.get('days_to_follow_up')) for i,f in enumerate(followups)]:
            if numeric_time(value):
                records.append({'field':source,'days':float(value)})
        time = max((r['days'] for r in records), default=None)
    else:
        time = None
    return {'vital_status':vital,'event':int(vital=='Dead') if vital in ['Dead','Alive'] else None,
            'diagnosis_origin_OS_days':time,'source_records':records,
            'selected_source_fields':[r['field'] for r in records if r['days']==time]}


def regression_checks():
    assert resolve_tcga_os({'demographic':{'vital_status':'Alive'},'diagnoses':[{'days_to_last_follow_up':None}],
        'follow_ups':[{'days_to_follow_up':3514},{'days_to_follow_up':40}]})['diagnosis_origin_OS_days']==3514
    assert resolve_tcga_os({'demographic':{'vital_status':'Alive'},'diagnoses':[{'days_to_last_follow_up':50}],
        'follow_ups':[{'days_to_follow_up':100}]})['diagnosis_origin_OS_days']==100
    assert resolve_tcga_os({'demographic':{'vital_status':'Alive'},'follow_ups':[{'days_to_follow_up':0}]})['diagnosis_origin_OS_days']==0
    assert resolve_tcga_os({'demographic':{'vital_status':'Alive'},'follow_ups':[{'days_to_follow_up':None}]})['diagnosis_origin_OS_days'] is None
    assert resolve_tcga_os({'demographic':{'vital_status':'Dead'},'follow_ups':[{'days_to_follow_up':100}]})['diagnosis_origin_OS_days'] is None
    assert resolve_tcga_os({'demographic':{'vital_status':'Dead','days_to_death':200},'diagnoses':[{'days_to_death':200}]})['diagnosis_origin_OS_days']==200
    try:
        resolve_tcga_os({'demographic':{'vital_status':'Dead','days_to_death':200},'diagnoses':[{'days_to_death':300}]})
    except ValueError:
        pass
    else:
        raise AssertionError('Conflicting death dates must not be silently selected')
    assert resolve_tcga_os({'demographic':{'vital_status':'Unknown'},'follow_ups':[{'days_to_follow_up':100}]})['diagnosis_origin_OS_days'] is None
    return 8
