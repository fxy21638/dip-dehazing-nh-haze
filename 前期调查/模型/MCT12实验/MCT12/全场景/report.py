"""Render a compact Chinese report from the full-resolution run."""
from pathlib import Path
import csv
from statistics import mean
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('分组汇总')
diff=read('逐图对比')
github=read('../结果/同口径明细')
def table(cols,lines):
    return '\n'.join('| '+' | '.join(line)+' |' for line in [cols,['---']+['---:']*(len(cols)-1)]+lines)
def num(row,k,d=4):
    return f'{float(row[k]):.{d}f}' if row[k] else '—'
def group(name):
    return table(['版本','PSNR ↑ dB','RGB SSIM ↑','ΔE00 ↓','极浓雾 SSIM ↑','高频误差 ↓','高频余弦 ↑','高频强度比 ≈ 1'],[[x['Method'].replace('保纹理','十一版保纹理')]+[num(x,k,5 if 'SSIM' in k else 4) for k in ['PSNR','RGB_SSIM','DE00','Extreme_SSIM','Extreme_HF_RMSE','Extreme_HF_cos','Extreme_HF_ratio']] for x in rows if x['Group']==name])
def detail():
    return table(['图号','极浓雾占比','PSNR ↑','RGB SSIM ↑','ΔE00 ↓','极浓雾 SSIM ↑','极浓雾高频误差 ↓'],[[x['ID'],num(x,'Extreme_pct',2)+'%']+[num(x,'第十二版_'+k,5 if 'SSIM' in k else 3) for k in ['PSNR','RGB_SSIM','DE00','Extreme_SSIM','Extreme_HF_RMSE']] for x in diff if x['Group'] in ['原验证集','Dense-Haze'] and x['ID'] not in ['N52','N55']])
def validation():
    items=[[x['Method'],num(x,'PSNR'),num(x,'RGB_SSIM',5),num(x,'DE00')] for x in rows if x['Group']=='原验证集' and x['Method'] in ['第九版','第十版','第十一版','第十二版','十二版增强']]
    for m in ['GitHub ep13','GitHub ep29']:
        items.append([m]+[str(round(mean(float(x[k]) for x in github if x['Method']==m),5)) for k in ['psnr','ssim','de00_mean']])
    return table(['方法','PSNR ↑ dB','RGB SSIM ↑','ΔE00 ↓'],items)
def split():
    return table(['分组','张数','极浓雾有效图','PSNR ↑','RGB SSIM ↑','ΔE00 ↓','极浓雾高频误差 ↓'],[[x['Group'],x['Images'],x['WithExtreme']]+[num(x,k,5 if 'SSIM' in k else 4) for k in ['PSNR','RGB_SSIM','DE00','Extreme_HF_RMSE']] for x in rows if x['Method']=='第十二版'])
body=f"""# 60 个场景的去雾表现

[打开交互对比](全场景对比.html) · [六组原尺寸裁剪](代表场景局部对照.png) · [逐图版本对比](逐图对比.csv) · [全部 420 组指标](逐图完整指标.csv)

**建议保留第十一版作为默认输出。** 第十二版在浓雾区域稍微增强了纹理，两版整图几乎一样。若优先考虑颜色和真实细节，第十一版的平均误差更小。十二版增强适合查看弱轮廓，遇到细枝和织物需要对照参考图判断。

## 除图 52、55 以外的 58 张

与有雾输入相比，第十二版在 58 张图上均提高了 PSNR 和 RGB SSIM，并降低了色差。平均 PSNR 提高 14.05 dB，平均色差从 22.741 降至 4.542。第九版到第十版的提升最大，第十版到第十一版进一步降低了极浓雾高频误差。第十二版相对第十一版的变化要小得多。

{group('其他58张')}

- 第十二版在 44 张图的整图 SSIM 上升，14 张下降，平均变化 +0.000095。增幅最大的 N54 为 +0.000515，降幅最大的 N41 为 −0.000637。两张图的变化都小于 0.001。
- PSNR 在 4 张上升，54 张下降，平均降低 0.0098 dB。色差在 7 张减小，51 张增大，平均增加 0.0029。数值方向较一致，幅度很小。
- 55 张存在极浓雾像素。高频强度比在 53 张上升，但只有 16 张高频误差变小。十二版增强把平均强度比拉到 0.705，同时高频误差升至 9.160。增强后的边缘更重，仍有部分细节与无雾参考对不上。

## 单独看其余 8 张留出图

这 8 张包含 NH-HAZE 51、53、54 和 Dense-Haze 07、18、25、30、33。它们没有参与本轮训练和权重选择，但在历次比较中已看过，不能视为全新盲测。

{group('留出其余8张')}

在这组图里，第十版平均色差最低。第十一版平均 PSNR 最高、极浓雾高频误差最低。第十二版整图 SSIM 有 4 张升、4 张降，平均只高 0.000038。8 张的 PSNR 均略降，7 张色差略增，7 张极浓雾高频误差略增。

### 第十二版逐图结果

{detail()}

N51、N53 的 PSNR、SSIM 和 ΔE00 都优于 GitHub 两个公开检查点。N54 的 SSIM 略高，但 PSNR 和颜色保真度均落后。D30、D33 的整图指标较好，D07 和 D25 的结构相似度较低。

## 纹理和失真

![六个场景的同位置裁剪](代表场景局部对照.png)

图中五列使用同一位置的原始像素。标题行的差值按整图计算。默认选区由有雾图的雾区覆盖与局部对比度决定，裁剪图不参与模型选择或整图打分。

- **N54 与 N53**　N54 的树枝轮廓可见，远处草叶仍混在一起。N53 的紫色立杆和绿色坡面都恢复了，杆边和地表颗粒比参考图软。N53 的极浓雾高频误差从 12.627 降至 12.622，改善很小。
- **N41 与 N33**　N41 的地面裂缝边缘仍模糊。N33 是 58 张中第十二版 PSNR 和 SSIM 最低、色差最高的场景，PSNR 20.888 dB、SSIM 0.55976、ΔE00 6.703。枝叶粘连，参考图的蓝绿色偏淡。两张分别属于训练集和近似视角组。
- **D25 与 D30**　D25 约 79.52% 的像素被判为极浓雾，建筑窗框和树枝仍有粘连。D30 的整图 PSNR 达到 26.601 dB，但暗部衣物的红黄颜色和分层仍然丢失。只看全图平均会漏掉这类局部失真。

## GitHub 同图比较

{validation()}

仅比较 NH-HAZE 51–55。GitHub 分数取自项目公开的 [ep13](https://github.com/fxy21638/dip-dehazing-nh-haze/blob/main/前期调查/数据/metrics_v2/v3_ft3_ep13_51-55.csv) 和 [ep29](https://github.com/fxy21638/dip-dehazing-nh-haze/blob/main/前期调查/数据/metrics_v2/v3_ft3_ep29_51-55.csv) 逐图 CSV。没有完整权重和原始预测图，未在本机复跑。第十二版的五图三项均值都略优于这两个检查点。其余场景和极浓雾局部缺少对应数据，无法据此判断哪个模型普遍更好。

## 第十二版分组结果

{split()}

前五行是互不重叠的分组，其余为汇总。第十至十二版使用 36 张 NH-HAZE 训练图和 9 张开发图，另有 5 张近似视角图单列。第九版的训练划分不同。60 张和 58 张均含训练图，只描述现有结果。

### 全部 60 张均值

{group('全部场景')}

## 查看与复核

[留出图](全图对照/01.jpg) · [01–10](全图对照/02.jpg) · [11–20](全图对照/03.jpg) · [21–30](全图对照/04.jpg) · [31–40](全图对照/05.jpg) · [41–50](全图对照/06.jpg)

[分组汇总](分组汇总.csv) · [变化统计](版本变化统计.csv) · [第十二版训练方法](../方法与复现.md) · [图 52、55 专项评测](../README.md)

本轮读取保存的 1600 × 1200 原图与对应无雾参考，没有重训。每张图等权。整体按 RGB 计算 PSNR、SSIM，按 CIEDE2000 计算平均色差。雾区由有雾图估计，局部 SSIM 用亮度，局部色度误差用 Lab 的 a、b 分量。高频误差按亮度减去高斯平滑结果后与参考的均方根误差计算。高频余弦越高表示结构方向更相似，强度比越接近 1 表示能量越接近参考。N06、N29、N31 的极浓雾区域为空，不计入该区域均值。N20、N22、N27、N52 的极浓雾覆盖不足 1%，区域分数对选区敏感。

评测代码见 [measure.py](measure.py)、[summary.py](summary.py) 和 [verify.py](verify.py)。与旧表重合的 45 条整图和 180 条局部记录已核对，另用旧版 CPU 程序复算 N01、N21、N54、D25。整图三项指标的最大绝对差均小于 0.000003。
"""
(root/'README.md').write_text(body,encoding='utf-8')
