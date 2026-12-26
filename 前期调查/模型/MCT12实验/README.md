# 深度引导的小波去雾与 60 个场景对比

[全场景评测](MCT12/全场景/README.md) · [图 52、55 与固定深度消融](MCT12/README.md) · [训练方法](MCT12/方法与复现.md) · [逐图指标](MCT12/全场景/逐图完整指标.csv)

在 DehazeFormer-MCT 和多频带纹理重建的基础上，第十二版引入从有雾图估计的相对深度，使用双向注意力和两级 Haar 小波预测亮度细节。RTX 4060 Laptop 微调阶段完成 3024 步，按开发集选取第 24 步权重。第十一版推理流程保持冻结。

| NH-HAZE 51–55 | PSNR ↑ | RGB SSIM ↑ | ΔE00 ↓ |
|---|---:|---:|---:|
| PG-Refine v3 ep13 | 24.7533 | 0.75527 | 5.0300 |
| PG-Refine v3 ep29 | 24.6882 | 0.75789 | 5.0895 |
| 第十一版 | 24.7799 | 0.76008 | 4.9736 |
| 第十二版 | 24.7718 | 0.76019 | 4.9763 |

PG-Refine 两行来自仓库已有 CSV，未复跑。五张验证图经过多次观察。60 张总览包含训练和开发样本，仅供分析。第十二版的 SSIM 略高，颜色和高频重建误差略逊于第十一版，极浓雾下细枝粘连和暗部失色仍然存在。

![六处局部裁剪](MCT12/全场景/代表场景局部对照.png)

## 离线浏览和验证

下载本分支后，在浏览器中打开 [全场景对比.html](MCT12/全场景/全场景对比.html)，保留同级目录结构。页面包含 480 × 360 压缩预览，指标在 1600 × 1200 原图上计算。原始数据集、全分辨率推理目录、环境和缓存未纳入提交。可在本目录用 Node.js 执行下列检查。

```powershell
node MCT12/全场景/check.cjs
```

## 运行第十二版

在本目录安装 [依赖](requirements.txt)，并按硬件环境选择对应 PyTorch。代码已附推理所需的 MCT 微调权重、十一版纹理网络和十二版小波网络。另需下载官方 [Depth Anything V2 Small 权重](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/blob/main/depth_anything_v2_vits.pth)，放到 `MCT12/depth_anything_v2_vits.pth`。将以下命令中的输入路径换成待去雾的照片。

```powershell
python -m pip install -r requirements.txt
python -X utf8 -m MCT12.run --input input.png --out output.png
python -X utf8 -m MCT12.run --input input.png --out detail.png --detail
```

可加 `--cpu` 使用 CPU。上述单图推理无需无雾参考图。仅重算汇总表可用 `python -X utf8 -m MCT12.全场景.summary`。

## 实验范围与来源

- 完整训练与逐像素复核依赖额外数据。NH-HAZE 位于仓库根目录的 `课程设计/任务3-图像去雾/`，Dense-Haze 位于本目录的 `Dehamer/rtx8/Dense-Haze/`。全场景重新打分还需要各版本完整输出，包括第九版历史 PNG。这里保留第九版的对照指标与公共函数，早期实验的全部训练材料未包含在内。
- [MCT 主干](MCT10/dehazeformer.py) 与仓库已有的 `参考项目/DehazeFormer/demo_space/models/dehazeformer.py` 仅有排版差异，见 [MIT 许可](MCT10/LICENSE-DehazeFormer)。从头重训 MCT 还需官方初始权重。
- 深度估计采用 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) 的 Small 模型，保留[上游许可](MCT12/depth_anything_v2/LICENSE)。仅对图像预处理及设备选择做了适配。深度融合借鉴 [UDPNet](https://arxiv.org/abs/2601.06909)，未使用其整网权重。
