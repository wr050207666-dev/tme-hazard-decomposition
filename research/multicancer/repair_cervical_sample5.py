import concurrent.futures
import hashlib
import re
import shutil
import sys
from pathlib import Path

import requests

sys.path.insert(0,str(Path(__file__).resolve().parent/'data'/'single_cell'))
from resume_cervical_core import BASE, URL, dense_check, put

SOURCE=BASE/'Sample5.csv.ranges.part'
REPAIRED=BASE/'Sample5.csv.verified-repair.part'
FINAL=BASE/'Sample5.csv'
SIZE=793887292
HOLES=((289570816,290455552),(754892800,754974720))


def retrieve(start,stop):
    extent=f'{start}-{stop}/{SIZE}'
    for attempt in range(14):
        try:
            with requests.get(URL+FINAL.name,params={'offset':start,'check':attempt},
                              headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},
                              timeout=(7,12)) as response:
                if response.status_code!=206 or response.headers.get('Content-Range') not in (f'bytes {extent}',extent):
                    raise ValueError(f'Unexpected range status {response.status_code}')
                chunk=response.content
                if len(chunk)!=stop-start+1 or b'\x00' in chunk:
                    raise ValueError('Response has incorrect length or includes null bytes')
                return start,chunk
        except (requests.RequestException,ValueError) as error:
            print(start,'retry',attempt+1,str(error),flush=True)
    raise RuntimeError(f'Could not retrieve required bytes {start}-{stop}')


def main():
    if FINAL.exists():
        print('Sample5.csv already recovered',flush=True)
        return
    if SOURCE.stat().st_size!=SIZE:
        raise ValueError('Local partial file length does not match BioStudies.')
    spans=[]
    for lo,hi in HOLES:
        spans.append((lo-8192,lo-1))
        for start in range(lo,hi,128*1024):
            spans.append((start,min(hi,start+128*1024)-1))
        spans.append((hi,hi+8191))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        chunks=list(pool.map(lambda pair:retrieve(*pair),spans))
    with SOURCE.open('rb') as f:
        for start,chunk in chunks:
            f.seek(start)
            local=f.read(len(chunk))
            if not local==chunk and any(local):
                raise ValueError(f'Bytes near {start} changed outside the missing ranges.')
    shutil.copyfile(SOURCE,REPAIRED)
    with REPAIRED.open('r+b') as f:
        for start,chunk in chunks:
            f.seek(start)
            f.write(chunk)
    info=dense_check(REPAIRED)
    with REPAIRED.open('rb') as f:
        md5=hashlib.file_digest(f,'md5').hexdigest()
    with REPAIRED.open('rb') as f:
        sha256=hashlib.file_digest(f,'sha256').hexdigest()
    REPAIRED.rename(FINAL)
    put(BASE/'Sample5.csv.status.json',dict(status='verified',file=FINAL.name,source=URL+FINAL.name,
        expected_bytes=SIZE,bytes=SIZE,md5=md5,sha256=sha256,repaired_ranges=HOLES,**info))
    print('Sample5 verified',info,sha256,flush=True)


if __name__=='__main__':
    main()

