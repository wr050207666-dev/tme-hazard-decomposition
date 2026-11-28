from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps
import csv
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'outputs'/'end'/'图'
ARC=ROOT/'outputs'/'end'/'历史图_改名之前_20261122'
font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',20)
font2=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',19)
labels=['B细胞','CAF/成纤维','内皮','巨噬细胞','肿瘤细胞','NK细胞','CD4 T记忆/干样①','CD4 T细胞毒','CD4 T功能障碍','CD4 T记忆/干样②','CD4 T其他','CD8 T记忆/干样','CD8 T功能障碍/毒性','CD8 T细胞毒','CD8 T功能障碍','CD8 T其他','T细胞功能障碍/毒性','T细胞记忆/干样①','T细胞记忆/干样②','T细胞其他','未注释细胞']
# Rebuild figure 03 from archived original for a clean title and colored legend.
p=FIG/'03_潜在空间与细胞状态.png'; im=Image.open(ARC/p.name).convert('RGB'); d=ImageDraw.Draw(im)
d.rectangle((1260,190,2030,270),fill='white'); d.text((1645,230),'细胞状态分组',font=font,fill='black',anchor='mm')
d.rectangle((1080,1360,2120,1665),fill='white'); d.text((1600,1388),'细胞状态名称',font=font,fill='black',anchor='mm')
old=Image.open(ARC/p.name).convert('RGB')
cols=[(1120,1442,1140),(1350,1442,1370),(1628,1442,1648)]
for i,label in enumerate(labels):
 col,row=divmod(i,7); cx,y0,tx=cols[col]; y=y0+row*27
 color=old.getpixel((cx,y))
 d.ellipse((cx-7,y-7,cx+7,y+7),fill=color)
 d.text((tx,y),label,font=font2,fill='black',anchor='lm')
im.save(p)
# Rebuild Figure 04 row labels and replace the footer that could be read as validation.
p=FIG/'04_细胞状态Cox系数.png'; im=Image.open(ARC/p.name).convert('RGB'); d=ImageDraw.Draw(im)
d.rectangle((0,95,557,1370),fill='white')
for i,label in enumerate(labels[:20]): d.text((545,142+i*62.3),label,font=font2,fill='black',anchor='rm')
d.rectangle((0,1510,1988,1581),fill='white')
d.text((994,1545),'HR反映细胞状态丰度与患者风险的统计关系，不能用来证明细胞分类正确。',font=font2,fill='black',anchor='mm')
im.save(p)
# Rebuild Figure 05 from archived original; keep patient tick labels intact.
p=FIG/'05_个体风险贡献.png'; im=Image.open(ARC/p.name).convert('RGB'); d=ImageDraw.Draw(im)
d.rectangle((2845,575,3758,1070),fill='white')
palette=list(colormaps['tab20'].colors)+list(colormaps['Dark2'].colors)
xs=[2870,3165,3460]; y0,dy=610,31
for i,label in enumerate(labels):
 col,row=divmod(i,7); x,y=xs[col],y0+row*dy; rgb=tuple(round(c*255) for c in palette[i])
 d.rectangle((x,y-8,x+27,y+8),fill=rgb); d.text((x+36,y),label,font=font2,fill='black',anchor='lm')
d.rectangle((0,1380,3760,1439),fill='white')
d.text((1880,1410),'左图按状态拆分患者风险分数；右图只显示正向贡献占比，不代表细胞比例。',font=font2,fill='black',anchor='mm')
im.save(p)
# Refresh Figure 06 from archive with the same 21 names.
p=FIG/'06_患者风险图谱.png'; im=Image.open(ARC/p.name).convert('RGB'); d=ImageDraw.Draw(im)
d.rectangle((0,45,480,1495),fill='white')
for i,label in enumerate(labels): d.text((465,91+i*67.2),label,font=font2,fill='black',anchor='rm')
im.save(p)

