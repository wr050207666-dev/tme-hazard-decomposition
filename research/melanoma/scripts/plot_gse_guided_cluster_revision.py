from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(r'D:\qisieducation\yan\scSurv-main')
out=root/'outputs/end/GSE115978聚类核对_20261122'
font_path=r'C:\Windows\Fonts\msyhl.ttc'
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.family']=font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams['axes.unicode_minus']=False
counts=pd.read_csv(out/'GSE对照调整版_聚类与原始标签细胞数.csv',index_col=0,encoding='utf-8-sig')
# Convert counts to within-cluster proportions for a like-for-like cluster composition view.
prop=counts.div(counts.sum(axis=1),axis=0)
rename={'?':'未注明(?)','B.cell':'B细胞','CAF':'CAF/成纤维','Endo.':'内皮细胞','Macrophage':'巨噬细胞','Mal':'肿瘤细胞','NK':'NK细胞','T.CD4':'CD4 T细胞','T.CD8':'CD8 T细胞','T.cell':'未细分CD4/CD8的T细胞'}
prop=prop.rename(columns=rename)
fig,ax=plt.subplots(figsize=(13,6.7),layout='constrained')
im=ax.imshow(prop.to_numpy(),aspect='auto',cmap='Blues',vmin=0,vmax=1)
ax.set_xticks(range(len(prop.columns)),prop.columns,rotation=35,ha='right')
ax.set_yticks(range(len(prop.index)),[f'聚类 {i}' for i in prop.index])
ax.set_xlabel('GSE115978 原始细胞大类标签（未注明不代表细胞类型）')
ax.set_ylabel('GSE对照调整版 Leiden 聚类（分辨率 0.3）')
ax.set_title('调整版聚类与 GSE115978 原始大类的对应情况',pad=16)
for i in range(prop.shape[0]):
    for j in range(prop.shape[1]):
        v=prop.iat[i,j]
        if v>=.03:
            ax.text(j,i,f'{v:.0%}',ha='center',va='center',fontsize=9,color='white' if v>.55 else 'black')
cb=fig.colorbar(im,ax=ax,pad=.02); cb.set_label('该聚类中细胞所占比例')
fig.savefig(out/'04_GSE对照调整后聚类对照.png',dpi=220,bbox_inches='tight')
plt.close(fig)
metrics=pd.read_csv(out/'不同分辨率与GSE大类标签对应比较.csv',encoding='utf-8-sig')
best=metrics.loc[metrics['ARI'].idxmax()]
text=f'''# GSE 标签对照调整版聚类

## 做了什么

按项目原来的做法，保留已训练好的 scSurv latent（20维）和 KNN 邻接图设置（20 个邻居、随机种子 42），只比较 Leiden 分辨率 0.2–2.0。用 GSE115978 自带的原始细胞大类标签计算 ARI、NMI 和“多数标签对应比例”，作为这份数据内的聚类调整依据。旧版 0.5 分辨率结果没有覆盖，仍保留在原文件中。

## 调整结果

- 调整版采用分辨率 {best['分辨率']:.1f}，得到 {int(best['聚类数'])} 个簇。
- 该分辨率在本次测试范围内 ARI 最高（{best['ARI']:.3f}）；NMI={best['NMI']:.3f}；多数标签对应比例={best['多数标签对应比例_描述值']:.1%}。没有小于 10 个细胞的簇。
- 原版分辨率 0.5 有 13 个簇；其 ARI={metrics.loc[metrics['分辨率'].eq(.5),'ARI'].iloc[0]:.3f}，NMI={metrics.loc[metrics['分辨率'].eq(.5),'NMI'].iloc[0]:.3f}，多数标签对应比例={metrics.loc[metrics['分辨率'].eq(.5),'多数标签对应比例_描述值'].iloc[0]:.1%}。
- 调整版对照仍不是完全一类一簇：CD8/NK 有混合，CAF/内皮仍明显混合；“未注明(?)”细胞也分散在多个簇。因此这是更贴合 GSE 原始标签的分辨率版本，不是已证明正确的细胞分类。

## 怎么解释

这一步确实根据 GSE115978 的核对结果调整了 Leiden 分辨率；它没有重新训练 VAE，也没有按每个细胞的标签直接硬塞聚类。因为调整依据和评估标签来自同一份 GSE 数据，调整版只能说“在这份数据上更贴近原始标签”，不能称为独立验证。用于正式生物学结论时，仍需结合 marker/通路结果；本项目当前的细分状态证据中，13/62 个类型内簇有预设表达程序支持，held-out pathway panel 通过数为 0。

## 输出

- `不同分辨率与GSE大类标签对应比较.csv`：全比分辨率指标。
- `GSE对照调整版_逐细胞聚类标签.csv`：每个细胞的旧版和调整版标签。
- `GSE对照调整版_聚类与原始标签细胞数.csv`：调整版逐簇原始标签计数。
- `04_GSE对照调整后聚类对照.png`：调整版逐簇组成图。
'''
(out/'GSE标签对照调整版_方法与结果.md').write_text(text,encoding='utf-8')
print('wrote revised clustering figure and report')
