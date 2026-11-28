from pathlib import Path
from datetime import datetime
import shutil
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'outputs' / 'end' / '图'
ARCHIVE = ROOT / 'outputs' / 'end' / '历史图_改名之前_20261122'
FONT = ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc', 23)
FONT_SMALL = ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc', 20)

# Names follow the source broad cell annotation and the expression programs already
# present in the saved state map. Repeated states are distinguished by group number.
labels = [
    'B细胞', 'CAF/成纤维细胞', '内皮细胞', '巨噬细胞', '肿瘤细胞', 'NK细胞',
    'CD4 T：记忆样组1', 'CD4 T：细胞毒状态', 'CD4 T：功能障碍状态', 'CD4 T：记忆样组2', 'CD4 T：其他表达组',
    'CD8 T：记忆样状态', 'CD8 T：功能障碍/细胞毒状态', 'CD8 T：细胞毒状态', 'CD8 T：功能障碍状态', 'CD8 T：其他表达组',
    'T细胞：功能障碍/细胞毒状态', 'T细胞：记忆样组1', 'T细胞：记忆样组2', 'T细胞：其他表达组', '来源未注明细胞'
]

# Keep a byte-for-byte archive of the 12 figures before changing any labels.
ARCHIVE.mkdir(parents=True, exist_ok=True)
for p in FIG.glob('*.png'):
    if not p.name.startswith('_crop_'):
        shutil.copy2(p, ARCHIVE / p.name)

# Figure 03: rename the center-panel title and its 21-item legend. Leave the original
# broad-type panel and continuous scSurv coefficient panel unchanged.
p = FIG / '03_潜在空间与细胞状态.png'
im = Image.open(p).convert('RGB')
d = ImageDraw.Draw(im)
d.rectangle((1260, 196, 2020, 252), fill='white')
d.text((1640, 220), '细胞状态分组', font=FONT, fill='black', anchor='mm')
# Cover only the explanatory legend header and the text, preserving colored dots.
d.rectangle((1080, 1360, 2120, 1665), fill='white')
d.text((1600, 1387), '细胞状态名称', font=FONT, fill='black', anchor='mm')
cols = [1140, 1360, 1640]
y0, dy = 1425, 32
for i, label in enumerate(labels):
    col, row = divmod(i, 7)
    x = cols[col]
    d.text((x, y0 + row * dy), label, font=FONT_SMALL, fill='black', anchor='lm')
im.save(p)

# Figure 04: 20 fitted state rows; the unassigned S21 reference is excluded by the Cox model.
p = FIG / '04_细胞状态Cox系数.png'
im = Image.open(p).convert('RGB')
d = ImageDraw.Draw(im)
d.rectangle((0, 95, 557, 1370), fill='white')
# Figure row centers are evenly spaced in the plotting area.
for i, label in enumerate(labels[:20]):
    y = 142 + i * 62.3
    d.text((545, y), label, font=FONT_SMALL, fill='black', anchor='rm')
im.save(p)

# Figure 05: replace the 21-item legend text; colored swatches stay in their original positions.
p = FIG / '05_个体风险贡献.png'
im = Image.open(p).convert('RGB')
d = ImageDraw.Draw(im)
# Mask the entire legend block, then redraw it cleanly with the same tab20/Dark2 palette.
d.rectangle((2845, 575, 3758, 1070), fill='white')
from matplotlib import colormaps
palette = list(colormaps['tab20'].colors) + list(colormaps['Dark2'].colors)
cols_x = [2870, 3165, 3460]
y0, dy = 610, 31
for i, label in enumerate(labels):
    col, row = divmod(i, 7)
    x, y = cols_x[col], y0 + row * dy
    rgb = tuple(round(c * 255) for c in palette[i])
    d.rectangle((x, y - 8, x + 27, y + 8), fill=rgb)
    d.text((x + 36, y), label, font=FONT_SMALL, fill='black', anchor='lm')
# Remove the old uncertainty sentence from the note while preserving its meaning.
d.rectangle((0, 1327, 3760, 1438), fill='white')
d.text((1880, 1380), '左图按状态拆分患者风险分数；右图只显示正向贡献占比，不代表细胞比例。', font=FONT_SMALL, fill='black', anchor='mm')
im.save(p)

# Figure 06: replace the 21 row labels. Keep values, order, colors and patient grouping unchanged.
p = FIG / '06_患者风险图谱.png'
im = Image.open(p).convert('RGB')
d = ImageDraw.Draw(im)
d.rectangle((0, 45, 480, 1495), fill='white')
for i, label in enumerate(labels):
    y = 91 + i * 67.2
    d.text((465, y), label, font=FONT_SMALL, fill='black', anchor='rm')
im.save(p)

# Save a clear name map outside the clean figure directory.
map_path = ROOT / 'outputs' / 'end' / '21类细胞状态图例名称_20261122.csv'
with map_path.open('w', encoding='utf-8-sig', newline='') as f:
    import csv
    w = csv.writer(f)
    w.writerow(['原图编号', '新图显示名称', '说明'])
    for i, label in enumerate(labels, 1):
        note = '原数据大类名称' if i <= 6 else ('来源未注明，不作为具体细胞类别' if i == 21 else '按已有表达分组名称显示')
        w.writerow([f'S{i:02}', label, note])

print('Updated figures:', ', '.join(['03', '04', '05', '06']))
print('Archived old figures at:', ARCHIVE)
print('Name map:', map_path)
