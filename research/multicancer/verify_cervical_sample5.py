"""Verify the shared Cell Ranger feature index against the intact Sample 5 CSV rows."""
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import mmread

from cohort_inputs import SC, write_json


BASE=SC/'E-MTAB-11948'


def sha256(path, opener=open):
    with opener(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify():
    catalogue=BASE/'sample1features.tsv.gz'
    catalogue_hash=sha256(catalogue,gzip.open)
    for i in (2,3,4,6):
        if sha256(BASE/f'sample{i}features.tsv.gz',gzip.open)!=catalogue_hash:
            raise ValueError('The five intact samples must have the same feature order.')
    with gzip.open(catalogue,'rt',newline='') as f:
        features=[r[1] for r in csv.reader(f,delimiter='\t')]
    locations={}
    for i,symbol in enumerate(features):
        locations.setdefault(symbol,[]).append(i)
    barcode_file=BASE/'sample5barcodes.tsv.gz'
    with gzip.open(barcode_file,'rt') as f:
        labels=[f'Sample5_{s.strip()}' for s in f]
    by_barcode={label:i for i,label in enumerate(labels)}
    if len(by_barcode)!=len(labels):
        raise ValueError('Sample 5 has repeated source barcodes.')

    matrix=BASE/'sample5matrix.mtx.gz'
    with gzip.open(matrix,'rb') as f:
        raw=mmread(f).tocsr()
    if raw.shape!=(len(features),len(labels)) or raw.dtype.kind not in ('i','u') or (raw.data<0).any():
        raise ValueError('Sample 5 matrix must match the feature and barcode counts and contain nonnegative integers.')

    csv_file=BASE/'Sample5.csv.ranges.part'
    matched=0
    expressed=0
    damaged=[]
    ambiguous=[]
    with csv_file.open('rb') as f:
        ids=next(csv.reader([f.readline().decode('utf-8-sig')]))[1:]
        if not ids or len(ids)!=len(set(ids)):
            raise ValueError('Invalid cell list in Sample5.csv')
        order=np.array([by_barcode[c] for c in ids])
        lookup=np.full(len(by_barcode),-1,dtype=np.int32)
        lookup[order]=np.arange(len(order))
        for line in f:
            head,_,body=line.partition(b',')
            name=head.decode().strip('"')
            if b'\0' in body:
                damaged.append(name)
                continue
            observed=np.fromstring(body.decode('ascii'),sep=',',dtype=np.int64)
            if observed.size!=len(order):
                raise ValueError(f'Unexpected CSV column count for {name}')
            candidates=locations.get(name,[])
            if len(candidates)!=1:
                ambiguous.append(name)
                continue
            row=candidates[0]
            a,b=raw.indptr[row:row+2]
            columns=lookup[raw.indices[a:b]]
            keep=columns>=0
            expected=np.zeros(len(order),dtype=np.int64)
            expected[columns[keep]]=raw.data[a:b][keep]
            if not np.array_equal(observed,expected):
                raise ValueError(f'Sample 5 count disagreement for {name}')
            matched+=1
            expressed+=int(np.any(expected))
    # The expected count was determined by reading the depositor's 13,651-cell CSV.
    if (matched,expressed,len(order),len(damaged))!=(28919,27258,13651,2):
        raise ValueError('Sample 5 validation evidence differs from the audited deposit.')
    info=dict(source='E-MTAB-11948',sample=5,feature_catalogue=catalogue.name,
              shared_feature_catalogue_samples=[1,2,3,4,6],feature_tsv_sha256=catalogue_hash,
              matrix=matrix.name,matrix_gzip_sha256=sha256(matrix),barcodes=barcode_file.name,
              features=len(features),cells=len(labels),csv_cells=len(order),matched_genes=matched,
              genes_with_matched_nonzero_counts=expressed,ambiguous_csv_genes=ambiguous,
              corrupted_csv_rows=damaged,
              method='Read the deposited sparse sample 5 counts using the identical official feature index from the other five samples. Compared every intact, uniquely named gene across every deposited CSV cell.')
    write_json(BASE/'sample5_verified_feature_order.json',info)
    print('Verified Sample 5 feature order:',matched,'genes',len(order),'CSV cells',len(labels),'matrix cells',flush=True)


if __name__=='__main__':
    verify()
