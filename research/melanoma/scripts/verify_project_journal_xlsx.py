"""Read-only export verification of the project journal workbook."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from collections import defaultdict
import json,math

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/project_journal_20261110"
NS={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main","r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}

def main():
    file=OUT / "scSurv项目每日进展与全部结果.xlsx"
    payload=json.loads((OUT / "work/journal_data.json").read_text(encoding="utf8"))
    layout=json.loads((OUT / "work/workbook_layout.json").read_text(encoding="utf8"))["sheets"]
    expected={s["name"]:s for s in payload["sheets"]}
    pos={s["name"]:s for s in layout}
    checks=[]
    def check(condition,message):
        if not condition: raise AssertionError(message)
        checks.append(message)
    with ZipFile(file) as z:
        strings=[]
        if "xl/sharedStrings.xml" in z.namelist():
            root=ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings=["".join(e.itertext()) for e in root.findall("s:si",NS)]
        root=ET.fromstring(z.read("xl/workbook.xml"))
        names=[e.get("name") for e in root.findall("s:sheets/s:sheet",NS)]
        check(names==[s["name"] for s in layout],"Worksheet order and all 31 sheet names match")
        rel=ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets={e.get("Id"):e.get("Target") for e in rel}
        sheet_paths={e.get("name"):targets[e.get('{'+NS['r']+'}id')] for e in root.findall("s:sheets/s:sheet",NS)}
        def filepath(name):
            s=sheet_paths[name].replace('\\','/')
            return s.lstrip('/') if s.startswith('/') else 'xl/'+s
        errors=[]
        def rows(name):
            with z.open(filepath(name)) as f:
                for _,el in ET.iterparse(f,events=("end",)):
                    if el.tag!='{'+NS['s']+'}row':continue
                    row={}
                    for cell in el.findall('s:c',NS):
                        addr=cell.get('r');kind=cell.get('t');v=cell.find('s:v',NS)
                        value=v.text if v is not None else None
                        if kind=='s':value=strings[int(value)] if value is not None else ''
                        elif kind=='inlineStr':value=''.join(cell.find('s:is',NS).itertext())
                        elif kind=='b':value=value=='1'
                        elif kind=='e':errors.append((name,addr,value))
                        elif kind in ['str','d']:pass
                        elif value is not None:
                            try:value=float(value)
                            except ValueError:pass
                        row[addr]=value
                    yield int(el.get('r')),row
                    el.clear()
        for name in names:
            if name=='图表画廊':continue
            data=expected[name];cfg=pos[name]
            count=0;first=None;last=None
            for number,values in rows(name):
                if cfg['first']<=number<=cfg['last']:
                    count+=1
                    if first is None:first=values
                    last=values
            check(count==len(data['rows']),name+' full row count preserved: '+str(count))
            check(first is not None and last is not None,name+' first and last records exported')
        check(not errors,'No cached Excel error values in any result sheet')
        imcount=sum(z.read(n).count(b'<xdr:pic>')+z.read(n).count(b'<pic>') for n in z.namelist() if n.startswith('xl/drawings/drawing') and n.endswith('.xml'))
        if imcount==0:
            imcount=sum(sum(1 for e in ET.fromstring(z.read(n)).iter() if e.tag.endswith('}pic')) for n in z.namelist() if n.startswith('xl/drawings/drawing') and n.endswith('.xml'))
        check(imcount==40,'All 40 original figure instances embedded')
        daily=pos['每日进展'];counts=[]
        for n,row in rows('每日进展'):
            if daily['first']<=n<=daily['last']:counts.append(row.get('I'+str(n)))
        check(counts==[24.,0.,74.,78.,0.,35.],'Daily COUNTIFS recalculates to the 211 recorded source-file dates')
        states=pos['患者状态贡献'];source=expected['患者状态贡献'];field=source['headers'].index('contribution')
        def letter(n):
            s=''
            while n>=0:s=chr(65+n%26)+s;n=n//26-1
            return s
        total=defaultdict(float)
        for n,row in rows('患者状态贡献'):
            if states['first']<=n<=states['last']:total[row['A'+str(n)]]+=row[letter(field)+str(n)]
        pred=expected['患者预测分型'];ix=pred['headers'].index('index');ir=pred['headers'].index('risk_full_reference')
        err=max(abs(total[row[ix]]-row[ir]) for row in pred['rows'])
        check(err<1e-7,'Exported 8460 state contributions still sum to all 423 saved patient risk scores')
        check(len(total)==423,'All patient contribution IDs preserved')
        qc=expected['新版细胞QC'];col=letter(qc['headers'].index('pct_counts_mt'));cfg=pos['新版细胞QC'];nonmissing=0
        for n,row in rows('新版细胞QC'):
            if cfg['first']<=n<=cfg['last'] and row.get(col+str(n)) is not None:nonmissing+=1
        check(nonmissing==0,'Unavailable mitochondrial fractions remain blank rather than numeric zero')
        for name in ['新版患者临床','患者纳排','患者预测分型']:
            data=expected[name];cfg=pos[name]
            header='sample_type_code' if name=='患者预测分型' else 'sample_type'
            j=data['headers'].index(header);column=letter(j)
            for n,row in rows(name):
                if cfg['first']<=n<=cfg['last']:
                    value=row.get(column+str(n))
                    if value!=data['rows'][n-cfg['first']][j]:raise AssertionError('Sample-type text code changed: '+name+' '+str(n)+' '+repr(value))
            check(True,name+' sample-type codes preserve leading zeros without literal quote characters')
    result={"passed":True,"checks":checks,"workbook_bytes":file.stat().st_size,"sheets":len(layout),"embedded_figures":40,"source_files":211,"max_exported_risk_sum_error":err}
    (OUT/'work/export_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))

if __name__=='__main__':main()
