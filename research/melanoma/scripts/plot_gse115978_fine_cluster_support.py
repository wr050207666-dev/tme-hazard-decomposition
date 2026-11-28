from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(r'D:\qisieducation\yan\scSurv-main')
out = root / 'outputs' / 'end' / 'GSE115978聚类核对_20261122'
src = out / '类型内62个聚类marker证据核对.csv'
df = pd.read_csv(src, encoding='utf-8-sig')
font_path = r'C:\Windows\Fonts\msyhl.ttc'
font_manager.fontManager.addfont(font_path)
font_name = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams['font.family'] = font_name
plt.rcParams['axes.unicode_minus'] = False
order = ['B细胞','CAF/成纤维','CD4 T细胞','CD8 T细胞','NK细胞','内皮细胞','巨噬细胞','未细分CD4/CD8的T细胞','肿瘤细胞','未注释']
summary = df.groupby('原始大类', sort=False).agg(
    总细胞数=('细胞数','sum'),
    有表达支持细胞=('细胞数', lambda x: 0),
)
supported = ~df['表达证据'].eq('未达到细状态命名的表达证据门槛')
for label in order:
    part = df[df['原始大类'].eq(label)]
    summary.loc[label, '总细胞数'] = part['细胞数'].sum()
    summary.loc[label, '有表达支持细胞'] = part.loc[supported.loc[part.index], '细胞数'].sum()
summary = summary.reindex(order).fillna(0)
fig, ax = plt.subplots(figsize=(12,6.5), layout='constrained')
labels = summary.index.tolist()
total = summary['总细胞数'].astype(int).to_numpy()
support = summary['有表达支持细胞'].astype(int).to_numpy()
not_support = total-support
x = range(len(labels))
ax.bar(x, not_support, color='#b7c5d1', label='未获得细分状态表达支持（按原大类保留）')
ax.bar(x, support, bottom=not_support, color='#347f9e', label='获得预设状态表达支持')
ax.set_xticks(list(x), labels, rotation=28, ha='right')
ax.set_ylabel('细胞数')
ax.set_xlabel('GSE115978 原始细胞大类')
ax.set_title('类型内聚类：有多少细胞获得细分状态表达支持', pad=16)
ax.legend(loc='upper right', frameon=False)
ax.grid(axis='y', alpha=.2)
for i, (n, s) in enumerate(zip(total, support)):
    ax.text(i, n+25, f'{s:,}/{n:,} 个细胞', ha='center', va='bottom', fontsize=9)
ax.set_ylim(0, max(total)*1.18)
fig.savefig(out/'03_类型内聚类表达支持.png', dpi=220, bbox_inches='tight')
plt.close(fig)
print(f'updated {out / "03_类型内聚类表达支持.png"}')

