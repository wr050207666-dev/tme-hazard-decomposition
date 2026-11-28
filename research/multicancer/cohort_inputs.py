from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
SC=DATA/'single_cell'
LEG=DATA/'bulk'/'legacy_bcr_metadata'
PROJECTS=('SKCM','LUAD','BRCA','COAD','HNSC','LIHC','STAD','CESC','OV','KIRC','BLCA','LUSC')
SOURCE={
  'SKCM':'GSE115978','LUAD':'GSE131907','BRCA':'GSE176078','COAD':'GSE132465+GSE144735',
  'HNSC':'GSE164690','LIHC':'GSE149614','STAD':'GSE183904','CESC':'E-MTAB-11948',
  'OV':'CELLxGENE SPECTRUM All cells, f8f7f2b0','KIRC':'Li et al. Mendeley g67bkbnhhg.1',
  'BLCA':'GSE129845 normal human bladder reference','LUSC':'GSE148071 histology-filtered candidate reference',
}
SCOPE={
 'KIRC':'Cited kidney study, exact scSurv subset not published.',
 'BLCA':'Publication-listed reference. Human normal bladder only; no mouse cells.',
 'LUSC':'Alternative lung squamous reference. Original Qian count endpoint unavailable.',
 'OV':'Publication collection, current public All cells version; exact scSurv snapshot unconfirmed.',
 'CESC':'E-MTAB-11948 Sample 5 uses the deposited sparse matrix and the identical feature index from the other five samples, verified against the intact CSV counts.',
}
sys.path.insert(0,str(ROOT/'src'))

def write_json(path,data):
    tmp=path.with_suffix('.json.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)

def digest(path,method='md5'):
    h=hashlib.new(method)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def bulk_dir(project):
    if project=='SKCM':
        return DATA/'TCGA-SKCM_GDC_STAR_Counts_20261123'
    return DATA/'bulk'/('TCGA-'+project)

def required_reference(project):
    ov=SC/'CELLxGENE_OV'/'MSK_SPECTRUM_All_cells.f8f7f2b0.h5ad'
    files={
      'SKCM':['GSE115978/GSE115978_counts.csv.gz','GSE115978/GSE115978_cell.annotations.csv.gz'],
      'LUAD':['GSE131907/GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz','GSE131907/GSE131907_Lung_Cancer_cell_annotation.txt.gz'],
      'BRCA':['GSE176078/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz'],
      'COAD':['GSE132465/GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt.gz','GSE132465/GSE132465_GEO_processed_CRC_10X_cell_annotation.txt.gz',
              'GSE144735/GSE144735_processed_KUL3_CRC_10X_raw_UMI_count_matrix.txt.gz','GSE144735/GSE144735_processed_KUL3_CRC_10X_annotation.txt.gz'],
      'LIHC':['GSE149614/GSE149614_HCC.scRNAseq.S71915.count.txt.gz','GSE149614/GSE149614_HCC.metadata.updated.txt.gz'],
      'HNSC':['GSE164690/GSE164690_RAW.tar'],'STAD':['GSE183904/GSE183904_RAW.tar'],
      'CESC':[f'E-MTAB-11948/{name}' for name in ('sample5_verified_feature_order.json','sample5matrix.mtx.gz','sample5barcodes.tsv.gz')]
              +[f'E-MTAB-11948/sample{i}{name}.gz' for i in (1,2,3,4,6) for name in ('matrix.mtx','barcodes.tsv','features.tsv')],
      'OV':[str(ov.relative_to(SC))],
      'KIRC':['KIRC_Li2022_Mendeley/RCC_upload_final_raw_counts.h5ad'],
      'BLCA':['BLCA_GSE129845_normal_reference/GSE129845_RAW.tar'],
      'LUSC':['LUSC_GSE148071_candidate/GSE148071_RAW.tar','LUSC_GSE148071_candidate/lusc_sample_evidence.json'],
    }
    return [SC/p for p in files[project]]

def file_paths(project):
    base=bulk_dir(project)
    cat=base/'gdc_file_metadata.json'
    specimens=base/'gdc_sample_procurement_by_file.json'
    bcr=LEG/('TCGA-'+project)
    legacy=[bcr/f'nationwidechildrens.org_{k}_{project.lower()}.txt' for k in ('ssf_tumor_samples','clinical_patient')]
    return base,cat,specimens,*legacy

def readiness(project):
    base,cat,*companion=file_paths(project)
    missing=[p.name for p in (cat,*companion,*required_reference(project)) if not p.is_file()]
    if not cat.is_file():
        return missing
    files=json.loads(cat.read_text(encoding='utf-8'))['files']
    absent=sum(not (base/r['file_id']/r['file_name']).is_file() for r in files)
    if absent:
        missing.append(f'{absent}/{len(files)} GDC expression files')
    return missing

def biotab(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f,delimiter='\t')
        first=next(reader);second=next(reader);third=next(reader)
        if len(second)!=len(first) or not any(x.startswith('CDE_ID') for x in third):
            raise ValueError(f'Unrecognized BCR Biotab headers: {path.name}')
        keys=[b.strip() or a.strip() for a,b in zip(first,second)]
        return [{k:v.strip() for k,v in zip(keys,r) if k} for r in reader if r and r[0].strip()]

def number(raw):
    try:
        x=float(raw)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):
        return None

def counts_file(base,row):
    p=base/row['file_id']/row['file_name']
    if p.stat().st_size!=row['file_size'] or digest(p)!=row['md5sum']:
        raise ValueError(f'GDC MD5 failed: {p.name}')
    d=pd.read_csv(p,sep='\t',comment='#',usecols=['gene_id','gene_name','unstranded'],
                  dtype={'gene_id':str,'gene_name':str,'unstranded':np.int32})
    d=d.loc[d['gene_id'].str.startswith('ENSG',na=False)].reset_index(drop=True)
    if (d['unstranded']<0).any():
        raise ValueError('Negative read counts.')
    return d

def make_bulk(project,output):
    base,cat,specimens,ssf,clinical=file_paths(project)
    metadata=json.loads(cat.read_text(encoding='utf-8'))['files']
    samples={r['file_id']:r for r in json.loads(specimens.read_text(encoding='utf-8'))['records']}
    dates={}
    for r in biotab(ssf):
        key=r.get('bcr_sample_uuid','').lower()
        t=number(r.get('days_to_sample_procurement'))
        if key and t is not None:
            if key in dates and dates[key]!=t:
                raise ValueError(f'Conflicting procurement values for sample {key}')
            dates[key]=t
    care={}
    for r in biotab(clinical):
        k=r.get('bcr_patient_barcode','').upper()
        if k.startswith('TCGA-'):
            if k in care:
                raise ValueError(f'Legacy clinical table repeats {k}')
            care[k]=r
    options={}
    for r in metadata:
        sid=samples.get(r['file_id'])
        if not sid or sid['case_id']!=r['cases'][0]['case_id']:
            raise ValueError('Specimen and expression case identifiers disagree.')
        options.setdefault(sid['patient_id'],[]).append((r,sid['sample']))
    first=None
    bulk_rows=[]
    patients=[]
    excluded=[]
    sample_priority={'Primary Tumor':0,'Metastatic':1,'Additional Metastatic':1,
                     'Recurrent Tumor':2,'Additional - New Primary':2}
    for i,(patient,items) in enumerate(sorted(options.items())):
        c=care.get(patient,{})
        vital=c.get('vital_status','').strip().lower()
        endpoint=number(c.get('days_to_death') if vital=='dead' else
                        c.get('days_to_last_followup',c.get('days_to_last_follow_up')))
        if vital not in ('alive','dead') or endpoint is None or endpoint<0:
            excluded.append(dict(patient=patient,reason='valid death or last contact missing'))
            continue
        ranked=[(sample_priority.get(s.get('sample_type'),99),r,s) for r,s in items if s]
        if not ranked or min(t for t,_,_ in ranked)>=99:
            excluded.append(dict(patient=patient,reason='exact tumor specimen unavailable'))
            continue
        best=min(t for t,_,_ in ranked)
        tied=[(r,s) for t,r,s in ranked if t==best]
        if len(tied)>1:
            assayed=[(int((table:=counts_file(base,r))['unstranded'].sum()),r,s,table) for r,s in tied]
            _,chosen,sample,table=sorted(assayed,key=lambda x:(-x[0],x[1]['file_id']))[0]
        else:
            chosen,sample=tied[0]
            table=None
        date=0. if project=='OV' else dates.get(sample['sample_id'].lower())
        if date is None or endpoint<date:
            excluded.append(dict(patient=patient,sample_id=sample['submitter_id'],reason='missing procurement or endpoint before procurement'))
            continue
        if table is None:
            table=counts_file(base,chosen)
        if first is None:
            first=table
        if not np.array_equal(table['gene_id'].to_numpy(),first['gene_id'].to_numpy()):
            raise ValueError(f'Inconsistent GDC gene ordering for {patient}')
        bulk_rows.append(table['unstranded'].to_numpy(copy=True))
        patients.append(dict(patient=patient,case_id=chosen['cases'][0]['case_id'],file_id=chosen['file_id'],
            expression_file=str((base/chosen['file_id']/chosen['file_name']).relative_to(ROOT)),
            sample_id=sample['submitter_id'],sample_type=sample['sample_type'],procurement_days=date,
            endpoint_days=endpoint,survival_times=endpoint-date,vital_status=vital.title(),event=int(vital=='dead')))
        if (i+1)%100==0:
            print(project,'bulk cases checked',i+1,'/',len(options),flush=True)
    if not patients or len(set(x['event'] for x in patients))!=2:
        raise ValueError('No estimable cohort after audit.')
    names=pd.Index(first['gene_name'])
    take=(~names.duplicated(keep=False)) & names.notna() & (names!='')
    genes=names[take].tolist()
    write_json(output/'patient_input.json',dict(project=project,raw_cases=len(options),eligible=len(patients),patients=patients,excluded=excluded,
        survival_rule='GDC BCR clinical time minus specimen-specific SSF procurement days. OV uses diagnosis as time zero.',
        selection_rule='Primary tumor first, then metastatic. Highest total STAR unstranded reads for equally ranked specimens.',
        specimen_source=str(ssf.relative_to(ROOT)),clinical_source=str(clinical.relative_to(ROOT))))
    return patients,genes,np.stack(bulk_rows)[:,take]


@dataclass
class Reference:
    path: Path
    cells: list
    batches: list
    tag: str
    member: str | None = None
    separator: str = '\t'
    features: list | None = None
    matrix_key: str | None = None

@contextmanager
def source_text(path, member=None):
    if member:
        with ExitStack() as stack:
            archive=stack.enter_context(tarfile.open(path))
            buffer=stack.enter_context(io.BufferedReader(archive.extractfile(member)))
            while buffer.peek(2)[:2]==b'\x1f\x8b':
                expanded=stack.enter_context(gzip.GzipFile(fileobj=buffer, mode="rb"))
                buffer=stack.enter_context(io.BufferedReader(expanded))
            stream=stack.enter_context(io.TextIOWrapper(buffer,encoding='utf-8-sig'))
            yield stream
    else:
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8-sig',newline='') as stream:
            yield stream

def dense(path, tag, annotation=None, separator='\t', member=None, full_header=False):
    with source_text(path,member) as stream:
        header=next(csv.reader([stream.readline()],delimiter=separator))
    cells=header if full_header else header[1:]
    if not cells or len(cells)!=len(set(cells)):
        raise ValueError(f'Invalid cell IDs in {member or path.name}')
    if annotation:
        annotation_path, index, batch=annotation
        obs=pd.read_csv(annotation_path,sep=separator,usecols=[index,batch],dtype=str).set_index(index)
        if not obs.index.is_unique or set(cells)!=set(obs.index) or obs[batch].isna().any():
            raise ValueError(f'Annotation mismatch in {annotation_path.name}')
        batches=obs.loc[cells,batch].tolist()
    else:
        batches=[tag]*len(cells)
    return Reference(path,cells,batches,tag,member,separator)

def tsv_lines(path,member=None):
    with source_text(path,member) as stream:
        return [r.rstrip('\r\n').split('\t') for r in stream if r.strip()]

def sparse(path,tag,barcodes,features,matrix,archive=True):
    batches=None
    if archive:
        cells=[r[0] for r in tsv_lines(path,barcodes)]
        genes=[r[min(1,len(r)-1)] for r in tsv_lines(path,features)]
        if path.name.startswith('GSE176078'):
            with tarfile.open(path) as source:
                candidates=[n for n in source.getnames() if n.endswith('/metadata.csv')]
            if len(candidates)!=1:
                raise ValueError('Published breast cancer sample annotation missing.')
            with source_text(path,candidates[0]) as stream:
                table=pd.read_csv(stream,index_col=0,dtype=str)
            key=next((x for x in ('orig.ident','sample','Sample','sample_id') if x in table),None)
            if not key or not table.index.is_unique or set(table.index)!=set(cells) or table[key].isna().any():
                raise ValueError(f'Breast cancer metadata does not match barcodes, columns={table.columns.tolist()}')
            batches=table.loc[cells,key].tolist()
    else:
        cells=[r[0] for r in tsv_lines(barcodes)]
        genes=[r[min(1,len(r)-1)] for r in tsv_lines(features)]
    if not cells or len(cells)!=len(set(cells)) or not genes:
        raise ValueError(f'Invalid feature/barcode list: {tag}')
    return Reference(path,cells,batches or [tag]*len(cells),tag,matrix if archive else None,features=genes)

def values(node):
    if isinstance(node,h5py.Group):
        levels=values(node['categories'])
        codes=node['codes'][:]
        return np.array([levels[i] if i>=0 else '' for i in codes],dtype=object)
    if 'categories' in node.attrs:
        levels=values(node.file[node.attrs['categories']])
        return np.array([levels[i] if i>=0 else '' for i in node[:]],dtype=object)
    return node.asstr()[:] if node.dtype.kind in 'OSU' else node[:]

def h5_reference(path, project):
    with h5py.File(path) as source:
        mat='raw/X' if project=='OV' and 'raw/X' in source else 'X'
        var=source['raw/var'] if mat=='raw/X' else source['var']
        name_key=next((key for key in ('feature_name','name','gene_symbol','_index') if key in var),None)
        if not name_key:
            raise ValueError('H5AD has no recognized gene IDs.')
        features=[str(g) for g in values(var[name_key])]
        obs=source['obs']
        index=obs.attrs.get('_index','_index')
        key=next((k for k in ('orig.ident','author_sample_id','sample_id','sample','Sample','donor_id','individual') if k in obs),None)
        if not key:
            raise ValueError(f'H5AD sample field not found: {list(obs)}')
        cells=values(obs[index]).tolist()
        batches=values(obs[key]).tolist()
        if not cells or len(set(cells))!=len(cells) or any(not b for b in batches):
            raise ValueError(f'H5AD cell IDs or {key} annotations invalid.')
    return Reference(path,cells,batches,path.stem,features=features,matrix_key=mat)

def group_triplets(path, wanted=None):
    with tarfile.open(path) as archive:
        files=archive.getnames()
    by_name={Path(n).name:n for n in files}
    reps=[]
    for basename, member in sorted(by_name.items()):
        if not basename.endswith('_matrix.mtx.gz'):
            continue
        tag=basename.removesuffix('_matrix.mtx.gz')
        if wanted and tag.split('_')[0] not in wanted:
            continue
        reps.append(sparse(path,tag,by_name[tag+'_barcodes.tsv.gz'],by_name.get(tag+'_features.tsv.gz') or by_name[tag+'_genes.tsv.gz'],
                           member))
    if not reps:
        raise ValueError(f'No usable MatrixMarket groups in {path.name}')
    return reps

def reference_parts(project):
    p=required_reference(project)
    if project=='SKCM':
        return [dense(p[0],'GSE115978',(p[1],'cells','samples'),',')]
    if project=='LUAD':
        return [dense(p[0],'GSE131907',(p[1],'Index','Sample'))]
    if project=='COAD':
        return [dense(p[i],p[i].parent.name,(p[i+1],'Index','Sample')) for i in (0,2)]
    if project=='LIHC':
        return [dense(p[0],'GSE149614',(p[1],'Cell','sample'),full_header=True)]
    if project=='STAD':
        with tarfile.open(p[0]) as archive:
            files=[n for n in archive.getnames() if n.endswith('.csv.gz')]
        return [dense(p[0],Path(n).name.split('_')[0],separator=',',member=n) for n in sorted(files)]
    if project=='HNSC':
        return group_triplets(p[0])
    if project=='BLCA':
        return group_triplets(p[0],{'GSM3723357','GSM3723358','GSM3723359'})
    if project=='BRCA':
        root='Wu_etal_2021_BRCA_scRNASeq/'
        return [sparse(p[0],'GSE176078',root+'count_matrix_barcodes.tsv',
                       root+'count_matrix_genes.tsv',root+'count_matrix_sparse.mtx')]
    if project=='CESC':
        verification=read_json(p[0])
        checked_features=p[0].parent/verification['feature_catalogue']
        ref5=sparse(p[1],'sample5',p[2],checked_features,p[1],False)
        if (len(ref5.features),len(ref5.cells))!=(verification['features'],verification['cells']):
            raise ValueError('Sample 5 matrix metadata has changed since verification.')
        refs=[ref5]
        for i in range(3,len(p),3):
            matrix,barcodes,features=p[i:i+3]
            refs.append(sparse(matrix,matrix.name.split('matrix')[0],barcodes,features,matrix,False))
        return refs
    if project in ('KIRC','OV'):
        return [h5_reference(p[0],project)]
    if project=='LUSC':
        evidence=json.loads(p[1].read_text(encoding='utf-8'))
        accepted=set(evidence['squamous_sample_ids'])
        samples=evidence['samples']
        if len(samples)!=len(accepted) or {row['sample'] for row in samples}!=accepted:
            raise ValueError('The verified LUSC sample list is inconsistent.')
        # GSE148071 headers contain cell IDs only. Each data row starts with a gene.
        refs=[dense(p[0],row['sample'],member=row['archive_member'],full_header=True)
              for row in samples]
        if any(len(ref.cells)!=row['cells'] for ref,row in zip(refs,samples)):
            raise ValueError('LUSC expression headers differ from the verified cell counts.')
        return refs
    raise ValueError(project)

def exact_counts(raw):
    if (not np.isfinite(raw).all() or (raw<0).any() or
        (raw>np.iinfo(np.int32).max).any() or not np.array_equal(raw,np.floor(raw))):
        raise ValueError('Values must be finite, nonnegative integer raw counts.')
    return raw.astype(np.int32,copy=False)

def put_dense(ref, cell_sel, rows, gene_idx, target, detected):
    with source_text(ref.path,ref.member) as stream:
        next(stream)
        seen=set()
        duplicates=set()
        for line in stream:
            name,sep,tail=line.partition(ref.separator)
            j=gene_idx.get(name.strip('"'))
            if j is None:
                continue
            if j in seen:
                duplicates.add(j)
                continue
            counts=np.fromstring(tail,sep=ref.separator,dtype=np.float64)
            if not sep or counts.size!=len(ref.cells):
                raise ValueError(f'Unexpected row length: {ref.tag} {name}')
            target[rows,j]=exact_counts(counts[cell_sel])
            seen.add(j)
        for j in duplicates:
            target[rows,j]=0
        detected.update(seen-duplicates)

def gene_positions(features,gene_idx):
    idx=pd.Index(features)
    unique=~idx.duplicated(keep=False)
    return np.array([gene_idx.get(g,-1) if use else -1 for g,use in zip(features,unique)],dtype=np.int32)

def put_mtx(ref, cell_sel, rows, gene_idx, target, detected):
    import itertools
    gene_map=gene_positions(ref.features,gene_idx)
    cell_map=np.full(len(ref.cells),-1,dtype=np.int32)
    cell_map[cell_sel]=np.arange(rows.start,rows.stop)
    detected.update(gene_map[gene_map>=0].tolist())
    with source_text(ref.path,ref.member) as stream:
        head=next(stream).split()
        if head[:3]!=['%%MatrixMarket','matrix','coordinate'] or head[4]!='general':
            raise ValueError(f'Unexpected MatrixMarket header: {head}')
        dims=next(line for line in stream if not line.startswith('%'))
        n_genes,n_cells,n_records=map(int,dims.split())
        if (n_genes,n_cells)!=(len(ref.features),len(ref.cells)):
            raise ValueError(f'MatrixMarket dimensions differ for {ref.tag}')
        actual=0
        while batch:=list(itertools.islice(stream,100000)):
            triples=np.fromstring(''.join(batch),dtype=np.float64,sep=' ').reshape(-1,3)
            actual+=len(triples)
            gi=triples[:,0].astype(np.int64)-1
            ci=triples[:,1].astype(np.int64)-1
            if (gi<0).any() or (gi>=n_genes).any() or (ci<0).any() or (ci>=n_cells).any():
                raise ValueError(f'Out-of-range MatrixMarket coordinates: {ref.tag}')
            gg=gene_map[gi]
            cc=cell_map[ci]
            valid=(gg>=0)&(cc>=0)
            np.add.at(target,(cc[valid],gg[valid]),exact_counts(triples[valid,2]))
        if actual!=n_records:
            raise ValueError(f'Truncated MatrixMarket file: {ref.tag}')

def put_h5(ref,cell_sel,rows,gene_idx,target,detected):
    gmap=gene_positions(ref.features,gene_idx)
    detect=np.flatnonzero(gmap>=0)
    if not detect.size:
        raise ValueError(f'No matching gene names in {ref.path.name}')
    detected.update(gmap[detect].tolist())
    with h5py.File(ref.path) as source:
        node=source[ref.matrix_key]
        shape=tuple(node.shape if isinstance(node,h5py.Dataset) else node.attrs['shape'])
        if shape!=(len(ref.cells),len(ref.features)):
            raise ValueError('H5AD expression dimensions do not match annotations.')
        if isinstance(node,h5py.Dataset):
            for i,cell in enumerate(cell_sel,rows.start):
                target[i,gmap[detect]]=exact_counts(node[cell,:][detect])
            return
        encoding=node.attrs.get('encoding-type',node.attrs.get('h5sparse_format',''))
        ix=node['indices']
        val=node['data']
        ptr=node['indptr'][:]
        if encoding in ('csr_matrix','csr'):
            for i,cell in enumerate(cell_sel,rows.start):
                a,b=ptr[cell:cell+2]
                g=gmap[ix[a:b]]
                use=g>=0
                np.add.at(target[i],g[use],exact_counts(val[a:b][use]))
        elif encoding in ('csc_matrix','csc'):
            lookup=np.full(len(ref.cells),-1,dtype=np.int32)
            lookup[cell_sel]=np.arange(rows.start,rows.stop)
            for f in detect:
                a,b=ptr[f:f+2]
                cells=lookup[ix[a:b]]
                use=cells>=0
                np.add.at(target[:,gmap[f]],cells[use],exact_counts(val[a:b][use]))
        else:
            raise ValueError(f'Unknown H5AD sparse encoding: {encoding}')

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def _prepare(project,output):
    import anndata as ad
    import scanpy as sc

    output.mkdir(parents=True,exist_ok=True)
    missing=readiness(project)
    if missing:
        raise ValueError(f'{project}: missing data {missing}')
    work=output/'bulk_raw_work.npy'
    if work.exists() and (output/'bulk_genes_work.json').exists():
        patients=read_json(output/'patient_input.json')['patients']
        genes=read_json(output/'bulk_genes_work.json')
        bulk=np.load(work,mmap_mode='r')
    else:
        patients,genes,bulk=make_bulk(project,output)
    candidates=np.flatnonzero(np.count_nonzero(bulk,axis=0)>=int(len(patients)*.01))
    candidates=candidates[np.argsort(np.array(genes,dtype=str)[candidates])]
    gene_idx={genes[k]:j for j,k in enumerate(candidates)}
    refs=reference_parts(project)
    total=sum(len(r.cells) for r in refs)
    if total<1000:
        raise ValueError(f'Only {total} reference cells. Official VAE batch uses 1,000.')
    rng=np.random.RandomState(0)
    selected=np.sort(rng.choice(total,10000,replace=False)) if total>10000 else np.arange(total)
    print(project,'single cells raw / selected:',total,len(selected),'bulk patients:',len(patients),flush=True)
    scratch=output/'sc_work.npy'
    target=np.lib.format.open_memmap(scratch,mode='w+',dtype=np.int32,
                                    shape=(len(selected),len(candidates)),fortran_order=True)
    cells=[]
    batches=[]
    original=[]
    detected=set()
    offset=0
    for ref in refs:
        indexes=selected[(selected>=offset)&(selected<offset+len(ref.cells))]-offset
        offset+=len(ref.cells)
        if not indexes.size:
            continue
        rows=slice(len(cells),len(cells)+len(indexes))
        original.extend(ref.cells[i] for i in indexes)
        cells.extend(f'{ref.tag}:{ref.cells[i]}' for i in indexes)
        batches.extend(f'{ref.tag}:{ref.batches[i]}' for i in indexes)
        print(project, ref.tag,len(indexes),'selected',flush=True)
        if ref.matrix_key:
            put_h5(ref,indexes,rows,gene_idx,target,detected)
        elif ref.features is not None:
            put_mtx(ref,indexes,rows,gene_idx,target,detected)
        else:
            put_dense(ref,indexes,rows,gene_idx,target,detected)
    if len(set(cells))!=len(selected):
        raise ValueError('Reference cells are not uniquely identified.')
    minimum=int(len(selected)*.01)
    kept=[]
    for j in range(0,len(candidates),256):
        v=np.count_nonzero(target[:,j:j+256],axis=0)
        kept.extend(j+i for i in np.flatnonzero(v>=minimum) if j+i in detected)
    if not kept:
        raise ValueError('No genes passed the common expression filter.')
    bulk_indices=candidates[kept]
    data=ad.AnnData(bulk[:,bulk_indices].astype(np.float32))
    data.var_names=[genes[i] for i in bulk_indices]
    sc.pp.normalize_total(data)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data,n_top_genes=5000)
    hvg=np.flatnonzero(data.var['highly_variable'].to_numpy())
    col=np.asarray(kept)[hvg]
    final_genes=data.var_names[hvg].tolist()
    if not final_genes:
        raise ValueError('No high-variability feature passed.')
    result=np.lib.format.open_memmap(output/'sc_counts.npy',mode='w+',dtype=np.int32,
                                    shape=(len(selected),len(col)),fortran_order=False)
    for start in range(0,len(selected),256):
        result[start:start+256]=target[start:start+256,col]
    result.flush()
    del result,target
    np.save(output/'bulk_counts.npy',bulk[:,bulk_indices[hvg]],allow_pickle=False)
    del bulk
    pd.DataFrame(dict(cell_id=cells,source_cell_id=original,samples=batches)).to_csv(
        output/'reference_cells.csv',index=False)
    write_json(output/'inputs.json',dict(
        project=project,reference=SOURCE[project],source_limits=SCOPE.get(project),
        reference_paths=[str(r.relative_to(ROOT)) for r in required_reference(project)],
        reference_total=total,reference_selected=len(cells),reference_batches=len(set(batches)),
        cell_order=cells,patient_order=[r['patient'] for r in patients],genes=final_genes,
        sc_shape=[len(cells),len(final_genes)],bulk_shape=[len(patients),len(final_genes)],
        gene_presence_minimum={'bulk':int(len(patients)*.01),'single_cell':minimum},
        paper_method='Common genes, 1% presence in both inputs, normalize/log for bulk HVG selection only. Feed raw integer counts.',
        reference_sampling_seed=0,outcome='overall survival',input_format='Both NPY matrices use samples or cells as rows, same ordered gene symbols as columns.'))
    scratch.unlink()
    print(project,'inputs complete',len(cells),len(patients),len(final_genes),flush=True)

def prepare(project, output):
    import msvcrt
    import time

    output.mkdir(parents=True, exist_ok=True)
    with (output/'.prepare.lock').open('a+b') as guard:
        while True:
            guard.seek(0)
            try:
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(5)
        try:
            if (output/'inputs.json').exists():
                return
            _prepare(project,output)
        finally:
            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)
