from pathlib import Path
import json
import pandas as pd
root=Path(r'D:\qisieducation\yan\scSurv-main')
base=root/'outputs/end/GSE115978_marker核对_20261123'
clu=root/'outputs/end/GSE115978聚类核对_20261122'
sets=json.loads((root/'data/marker_sets_v1.json').read_text(encoding='utf-8'))
ref={
'project':'课题方案：TME-HazardDecomp-scSurv.docx 第4、7.3、8.3节（课题提出的候选细胞状态与 marker 示例）',
'melanoma':'Tirosh et al., Science 2016, DOI 10.1126/science.aad0501, PMCID PMC4944528; melanoma cell types/states context',
'tcell':'Li et al., Cell 2018, DOI 10.1016/j.cell.2018.11.043, PMCID PMC7253294; melanoma T-cell state/program context',
'macrophage':'Bill et al., Science 2023, DOI 10.1126/science.ade2292, PMCID PMC10755760; CXCL9:SPP1 macrophage polarity context',
'dataset':'Jerby-Arnon et al., Cell 2018, DOI 10.1016/j.cell.2018.09.006, PMCID PMC6410377; melanoma single-cell/T-cell exclusion context'}
refsurl={
'project':'项目内部文件；非外部文献',
'melanoma':'https://doi.org/10.1126/science.aad0501',
'tcell':'https://doi.org/10.1016/j.cell.2018.11.043',
'macrophage':'https://doi.org/10.1126/science.ade2292',
'dataset':'https://doi.org/10.1016/j.cell.2018.09.006'}
audit=pd.read_csv(base/'marker逐基因表达核对.csv',encoding='utf-8-sig')
rows=[]
for panel in sets['sets']:
    tags=panel.get('sources',[])
    for g in panel['genes']:
        one=audit[(audit.panel_id==panel['id']) & (audit.gene==g)].iloc[0]
        rows.append({'marker基因':g,'所属面板':panel['id'],'面板用途':panel['role'],'目标大类':one.get('target_labels',''),'来源标签':';'.join(tags),'来源说明':' | '.join(ref[t] for t in tags),'来源链接':' | '.join(refsurl[t] for t in tags),'项目注释':panel.get('note',''),'本次表达矩阵存在':one['表达矩阵中存在'],'目标大类检出率':one['目标细胞检出率'],'最高非目标类别':one['最高非目标类别'],'最高非目标检出率':one['最高非目标检出率'],'检出率差_百分点':one['检出率差_百分点'],'可比较样本数':one['原始标签可比较的样本数'],'样本内目标组平均表达更高比例':one['样本内目标组均值更高的比例'],'单基因文献定位是否已记录':'未记录到逐基因页码/表格定位；这里记录的是面板来源，不冒称每个基因均由该文献逐项验证'})
prov=pd.DataFrame(rows)
prov.to_csv(base/'marker逐基因来源与GSE表达核对.csv',index=False,encoding='utf-8-sig')
# Cluster-level interpretation of the GSE-guided r0.3 partition, using existing per-cell marker panel checks.
old=pd.read_csv(clu/'GSE对照调整版_逐细胞聚类标签.csv',encoding='utf-8-sig')
cell=pd.read_csv(clu/'逐细胞聚类与marker核对.csv',encoding='utf-8-sig')
joined=old.merge(cell[['cell_id','top_marker_panel','expected_marker_panel','marker_panel_match']],on='cell_id',how='left',validate='one_to_one')
outrows=[]
for cid,g in joined.groupby('GSE对照调整版聚类',sort=True):
    n=len(g); counts=g['GSE原始大类'].value_counts(); top=counts.index[0]
    scored=g[g['marker_panel_match'].notna()]
    tops=scored['top_marker_panel'].value_counts()
    outrows.append({'调整版簇':cid,'细胞数':n,'原标签最多的大类':top,'原标签最多类比例':counts.iloc[0]/n,'原标签组成':'; '.join(f'{k}:{v} ({v/n:.1%})' for k,v in counts.items()),'marker可比较细胞数':len(scored),'marker最高面板最多项':tops.index[0] if len(tops) else '', 'marker面板匹配率_可比较细胞':float(scored['marker_panel_match'].mean()) if len(scored) else None,'marker核对解释':'大类一致性线索；不能证明簇内所有细分状态身份'})
pd.DataFrame(outrows).to_csv(clu/'GSE对照调整版_簇级marker核对.csv',index=False,encoding='utf-8-sig')
print('gene provenance rows',len(prov),'missing',prov.loc[~prov['本次表达矩阵存在'],'marker基因'].tolist())
print(pd.DataFrame(outrows)[['调整版簇','细胞数','原标签最多的大类','原标签最多类比例','marker可比较细胞数','marker面板匹配率_可比较细胞']].to_string(index=False))
