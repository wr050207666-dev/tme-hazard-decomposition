from datetime import datetime, timedelta, timezone
import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time
from contextlib import contextmanager

from cohort_inputs import ROOT, PROJECTS, SOURCE, SCOPE, readiness, read_json, write_json


TZ=timezone(timedelta(hours=8))
DEADLINE=datetime(2026,11,25,13,0,tzinfo=TZ)
OUTPUT=ROOT/'outputs'/'paper_baseline_seed0'
STATUS=OUTPUT/'queue_status.json'
SUMMARY=OUTPUT/'c_index_summary.csv'
ENV=os.environ.copy()
ENV.update(NUMBA_NUM_THREADS='2',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
JOBS=ROOT/'data'/'bulk'/'download_status_bulk.json'
PENDING_REF={
    'OV':(624, ROOT/'data'/'single_cell'/'download_ovarian.py'),
    'CESC':(37804, ROOT/'data'/'single_cell'/'resume_cervical_core.py'),
}
BULK_PID=27792
INITIAL_PREP_PID=43104


def now():
    return datetime.now(TZ)


def alive(pid):
    if not pid:
        return False
    kernel=ctypes.windll.kernel32
    handle=kernel.OpenProcess(0x1000,False,pid)
    if not handle:
        return False
    code=ctypes.c_ulong()
    kernel.GetExitCodeProcess(handle,ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value==259


@contextmanager
def single_supervisor():
    import msvcrt
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'queue.lock').open('a+b') as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            guard.seek(0)
            msvcrt.locking(guard.fileno(),msvcrt.LK_UNLCK,1)


def report(project):
    for p in sorted((OUTPUT/project).glob('attempt_*/result.json'),reverse=True):
        d=read_json(p)
        if d['status']=='completed':
            return d,p.parent
    return None,None


def summary(statuses):
    keys=('project','status','single_cell_source','source_limits','patients_train','patients_validation',
          'patients_test','test_c_index','patient_splits','inputs','detail')
    tmp=SUMMARY.with_suffix('.csv.part')
    with tmp.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for p,s in statuses.items():
            r,path=report(p)
            row=dict(project='TCGA-'+p,status=s['status'],single_cell_source=SOURCE[p],source_limits=SCOPE.get(p,''),
                     detail=s.get('reason',''))
            if r:
                row.update({f'patients_{g}':r['groups'][g]['patients'] for g in ('train','validation','test')})
                row.update(test_c_index=r['groups']['test']['c_index'],patient_splits=str(path/'patient_splits.csv'),
                           inputs=r['inputs'])
            writer.writerow(row)
    try:
        tmp.replace(SUMMARY)
    except PermissionError:
        # Excel can hold the current CSV open. Queue JSON stays current.
        pass


def launch_fit(project,stage):
    base=OUTPUT/project
    data_dir=base/'inputs'
    data_dir.mkdir(parents=True,exist_ok=True)
    if stage=='prepare':
        job=base/'preparation'
    else:
        attempts=list(base.glob('attempt_*'))
        next_idx=max([int(p.name.split('_')[-1]) for p in attempts]+[0])+1
        job=base/f'attempt_{next_idx:02}'
    job.mkdir(parents=True,exist_ok=True)
    log=job/'pipeline.log'
    cmd=['py','-3.10','-u',str(ROOT/'run_cohort.py'),stage,project,str(data_dir)]
    if stage=='train':
        cmd+=['--attempt-dir',str(job)]
    with log.open('a',encoding='utf-8') as stream:
        stream.write(f'\n{now().isoformat()} starting {project} {stage}\n')
        stream.flush()
        process=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=ENV,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    return process,project,stage,log


def launch_transfer(path, name):
    with (OUTPUT/f'{name}.log').open('a',encoding='utf-8') as stream:
        return subprocess.Popen(['py','-3.13','-u',str(path)],cwd=ROOT,stdout=stream,
                                stderr=subprocess.STDOUT,env=ENV,creationflags=subprocess.CREATE_NO_WINDOW)


def tail(log):
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-4000))
        lines=stream.read().decode('utf-8',errors='replace').splitlines()
    return lines[-1] if lines else ''


def run():
    active=None
    transfers={}
    retries={}
    transfer_retry={}
    final_logged=False
    with single_supervisor():
        print('Queue PID',os.getpid(),'deadline',DEADLINE.isoformat(),flush=True)
        while True:
            stamp=now()
            if active and active[0].poll() is not None:
                process, project, stage, log=active
                key=(project,stage)
                if process.returncode:
                    count,_,_=retries.get(key,(0,None,''))
                    retries[key]=(count+1,stamp+timedelta(minutes=2),tail(log))
                    print(stamp.isoformat(),project,stage,'exit',process.returncode,tail(log),flush=True)
                else:
                    retries.pop(key,None)
                    print(stamp.isoformat(),project,stage,'completed',flush=True)
                active=None

            statuses={}
            prepare_running=alive(INITIAL_PREP_PID)
            for p in PROJECTS:
                current, folder=report(p)
                if current:
                    statuses[p]=dict(status='completed',test_c_index=current['groups']['test']['c_index'],
                                     result=str(folder/'result.json'),splits=str(folder/'patient_splits.csv'),
                                     groups=current['groups'],source_limits=SCOPE.get(p))
                    continue
                if active and active[1]==p:
                    statuses[p]=dict(status=active[2],pid=active[0].pid,log=str(active[3]),last_log=tail(active[3]))
                    continue
                if p=='SKCM' and prepare_running:
                    statuses[p]=dict(status='prepare',pid=INITIAL_PREP_PID)
                    continue
                try:
                    missing=readiness(p)
                except (OSError,ValueError) as error:
                    missing=[str(error)]
                if missing:
                    statuses[p]=dict(status='waiting_for_data',reason='; '.join(missing))
                    continue
                prepared=(OUTPUT/p/'inputs'/'inputs.json').is_file()
                stage='train' if prepared else 'prepare'
                count, next_try, issue=retries.get((p,stage),(0,None,''))
                if count>=3:
                    statuses[p]=dict(status='needs_review',reason=issue)
                    continue
                if next_try and stamp<next_try:
                    statuses[p]=dict(status='retry_wait',reason=issue)
                    continue
                statuses[p]=dict(status='ready',next_stage=stage)
                if not active and stamp<DEADLINE:
                    try:
                        active=launch_fit(p,stage)
                    except OSError as error:
                        retries[(p,stage)]=(count+1,stamp+timedelta(minutes=2),str(error))
                        statuses[p]=dict(status='retry_wait',reason=str(error))
                    else:
                        statuses[p]=dict(status=stage,pid=active[0].pid,log=str(active[3]))
                        print(stamp.isoformat(),p,stage,'pid',active[0].pid,flush=True)

            if stamp<DEADLINE:
                transfer_queue={}
                try:
                    meta=read_json(JOBS)
                    if meta['failed_files']:
                        transfer_queue['GDC_range_repair']=ROOT/'data'/'retry_failed_bulk.py'
                    if meta['status']=='running' and not alive(BULK_PID):
                        transfer_queue['GDC_bulk_transfer']=ROOT/'data'/'acquire_tcga_bulk.py'
                except (OSError,ValueError):
                    pass
                for project,(pid,path) in PENDING_REF.items():
                    if not alive(pid) and statuses[project]['status']=='waiting_for_data':
                        needs=statuses[project].get('reason','')
                        if (project=='OV' and '.h5ad' in needs) or (project=='CESC' and ('.mtx.gz' in needs or 'Sample5.csv' in needs)):
                            transfer_queue[project+'_reference']=path
                for name,path in transfer_queue.items():
                    proc=transfers.get(name)
                    if proc and proc.poll() is None:
                        continue
                    if stamp<transfer_retry.get(name,stamp):
                        continue
                    try:
                        transfers[name]=launch_transfer(path,name)
                    except OSError as error:
                        print(stamp.isoformat(),name,str(error),flush=True)
                    transfer_retry[name]=stamp+timedelta(minutes=12)

            complete=sum(s['status']=='completed' for s in statuses.values())
            write_json(STATUS,dict(local_time=stamp.isoformat(),deadline=DEADLINE.isoformat(),
                supervisor_pid=os.getpid(),completed=complete,total=len(PROJECTS),
                state='completed' if complete==len(PROJECTS) else 'deadline_reached' if stamp>=DEADLINE else 'running',
                projects=statuses,transfer_processes={k:v.pid for k,v in transfers.items() if v.poll() is None}))
            summary(statuses)
            if complete==len(PROJECTS):
                print(stamp.isoformat(),'All cohorts complete.',flush=True)
                return
            if stamp>=DEADLINE:
                if not final_logged:
                    print(stamp.isoformat(),'Reached deadline. Preserving active work.',flush=True)
                    final_logged=True
                if active is None:
                    return
            time.sleep(45)


if __name__=='__main__':
    run()

