# 参考项目拉取与实测记录（任务三 · NH-HAZE 去雾）

> 记录日期：2026-12-23　｜　机器：本机 Windows（AMD R7 7840HS + Radeon 780M 核显，**无 NVIDIA / CUDA**，27.7 GB 内存）
> 目的：把官方开源参考项目拉下来，在本机 CPU 上跑通并对齐论文指标，验证"这条路我们能走"。

---

## 1. 已拉取的仓库（`大作业\参考项目\`）

| 目录 | 来源仓库 | 是否运行 | 说明 |
|---|---|---|---|
| `Dehamer\` | https://github.com/Li-Chongyi/Dehamer （CVPR 2022 官方，MIT） | ✅ **已跑通并精确复现** | NH-HAZE 验证集 51–55：**PSNR 20.66 / SSIM 0.6844**（与官方权重文件名 `PSNR2066_SSIM06844` 完全一致）；另写 `run_all_nh_cpu.py` 跑全 55 幅：**23.90 dB / 0.7361**（01–50 为 24.22 / 0.7413，51–55 为 20.66 / 0.6844，前后差 3.56 dB） |
| `DehazeFormer\` | https://github.com/IDKiro/DehazeFormer （IEEE TIP 2023 官方，MIT） | ✅ **已跑通 Demo 权重** | 官方 HuggingFace Demo 空间（IDKiro/DehazeFormer_Demo）的 MCT 混合数据权重，1.23 M 参数；51–55：**24.34 dB / 0.7326**；全 55 幅：**24.81 dB / 0.7406**（约 2 秒/张 CPU） |
| `DW-GAN\` | https://github.com/liuh127/NTIRE-2021-Dehazing-DWGAN （CVPRW 2021 官方，NTIRE'21 非均匀去雾冠军） | ✅ **已跑通（51–55）** | 官方 `dehaze.pkl`（206.8 MB，经系统代理从 Google Drive 下载）在 CPU 上跑 51–55：**21.28 dB / 0.7138**（论文 21.51 / 0.7111），约 31 s/张；已打 CPU/加载兼容补丁 |
| `Two-branch\` | https://github.com/liuh127/NTIRE-2021-Dehazing-Two-branch （NTIRE'21 亚军官方） | ⏸ 仅拉取代码 | 留作以后"自己训练"参考（官方权重同样只挂 Google Drive，未下载） |

> 下载方式：`codeload.github.com` 直连可用（`github.com` 网页/`git clone` 被本机网络策略拦截），所以用 `curl https://codeload.github.com/<owner>/<repo>/zip/refs/heads/main` 下 zip 解压。网络补充：系统代理 `127.0.0.1:7890` 打开后，`drive.google.com` / `github.com` / `huggingface.co` 经代理可达（curl 须显式加 `-x http://127.0.0.1:7890`）；`hf-mirror.com`、`pypi.tuna.tsinghua.edu.cn`、`download.pytorch.org`、`api.github.com` 无代理可达。

---

## 2. 环境（一次装好）

虚拟环境在会话工作区 `.venv`（Python 3.12.10），已装：

| 包 | 版本 |
|---|---|
| torch | 2.16.0+cpu |
| torchvision | 0.29.2+cpu |
| timm | 1.0.32 |
| safetensors | 0.8.0 |
| 其他 | numpy、opencv-python-headless、pillow、scipy、scikit-image 0.26.0、matplotlib、tqdm、pyyaml |

**换机器/给队友复现时的安装命令**（Windows，普通网络即可）：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm safetensors pyyaml tqdm numpy pillow scikit-image opencv-python-headless matplotlib
```

---

## 3. Dehamer：权重、数据摆放、补丁、运行结果

### 3.1 权重来源（官方 Google Drive 不可达 → 用 HF 镜像的逐位一致副本）

- 官方 README 给的 Google Drive 文件夹 `1YZnKreDfqbs_GHB76Ko4qtifpPWPbCwU` 在本机无法访问；百度网盘 `pan.baidu.com/s/1i6A_Vjq-WUSLUJYMyYvlew`（密码 `1tap`）可尝试手动下载。
- 本次使用 HuggingFace 镜像站上的社区镜像 **`dronefreak/dehamer-nh-haze`**（README 注明为官方权重原样转发，权重未改动）：
  - 下载地址：`https://hf-mirror.com/dronefreak/dehamer-nh-haze/resolve/main/model.safetensors`（约 530 MB，本机速度 ~2 MB/s，约 4–5 分钟）
  - 已保存到：`参考项目\Dehamer\ckpts\NH\model.safetensors`（同目录有 `config.json`、`README_hf_mirror.md`）
  - 该 `model.safetensors` 是从官方 `PSNR2066_SSIM06844.pt` 无损转出的纯权重（去掉 `module.` 前缀、去掉 101 个未使用张量），`config.json` 里记录了原 `.pt` 的 SHA-256；镜像作者实测 20.66 / 0.6844，与本组本次实测一致，可认为等价。
- 想用官方原版 `.pt` 时：把 `PSNR2066_SSIM06844.pt` 放到 `ckpts/NH/`，脚本会自动优先读 `model.safetensors`、找不到才读 `.pt`（见补丁说明）。

### 3.2 数据摆放（已就绪）

从 `课程设计\任务3-图像去雾` 复制 51–55 号 5 对图到 Dehamer 官方要求的 `valid_NH` 结构：

```
参考项目\Dehamer\data\valid_NH\
├─ input\  51_hazy.png … 55_hazy.png   （从任务3 附件原样复制）
├─ gt\     51_GT.png … 55_GT.png
└─ val_list.txt   （51_hazy.png … 55_hazy.png，每行一个）
```

> 其余 01–50 训练图不用复制：全 55 幅评估改用本组脚本 `run_all_nh_cpu.py`（直接 `--data-dir ..\..\课程设计\任务3-图像去雾 --ids all` 读取原始 110 张 PNG），见 3.5 节。

### 3.3 对官方代码打的 4 处最小兼容补丁（原文件已备份为 `.orig`）

官方脚本是 2022 年环境（Python 3.7 + 旧 scikit-image + CUDA），直接跑会报错，打了以下**只改环境兼容、不改算法**的补丁：

| 文件 | 原问题（Python 3.12 / 现代库 / 无 CUDA） | 改法 |
|---|---|---|
| `src/utils.py` | `from distutils import filelist`：Python 3.12 已移除 `distutils`，且未使用 | 删除该行 |
| `src/utils.py` | `measure.compare_ssim(..., multichannel=True)`：skimage ≥0.19 已移除 `compare_ssim`，`multichannel` 改名 | 改用 `skimage.metrics.structural_similarity(..., data_range=1, channel_axis=-1)`（等价口径：RGB 三通道，7×7 均匀窗） |
| `src/test_PSNR.py` | `torch.load(ckpts_dir)`：CPU 上无 `map_location` 会报错；且不支持 safetensors；无 CUDA 时 `DataParallel` 不需要 | 无 CUDA 时不套 `DataParallel`；`torch.load(..., map_location='cpu', weights_only=False)` 并去 `module.` 前缀；若 `model.safetensors` 存在则用 `safetensors.torch.load_file` 加载 |
| `src/test_PSNR.py` | `num_workers=24`：Windows 下多进程 dataloader 不稳且慢 | 改为 `num_workers=0` |

（另：`NH` 分支的 `ckpts_dir` 改为优先取 `./ckpts/NH/model.safetensors`，找不到才用官方 `.pt` 路径。）

### 3.4 运行命令与结果

```powershell
cd "D:\05-个人数据\知识库\100-课程\数字图像处理\大作业\参考项目\Dehamer"
<你的python> src\test_PSNR.py --dataset-name NH
```

实测输出：

```
--- Testing starts! ---
val_psnr: 20.66, val_ssim: 0.6844
validation time is 99.7086
```

- 5 张 1600×1200 推理 + 评测约 **100 秒**（约 20 秒/张，纯 CPU），包含读图、保存结果图；
- 模型加载 + 启动约 80 秒，总耗时约 179 秒；
- 去雾结果图已保存到 `参考项目\Dehamer\NH_results\51_hazy.png … 55_hazy.png`；
- **结论：官方 Dehamer 代码在本机 CPU 上完全跑通，指标与论文/权重文件名一致（20.66 / 0.6844），可复现。**

### 3.5 Dehamer 全 55 幅实测（`run_all_nh_cpu.py`）

```powershell
cd "参考项目\Dehamer"
<你的python> run_all_nh_cpu.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir NH_results_all --ids all
```

| 范围 | PSNR | SSIM | 备注 |
|---|---|---|---|
| 全 55 幅 | **23.90 dB** | **0.7361** | PSNR 范围 18.24–28.52，SSIM 范围 0.5146–0.9063；总耗时 857.0 s（约 14.3 分钟，15.6 s/张） |
| 01–50（官方训练集） | **24.22 dB** | **0.7413** | 最高 01 号 28.52 dB、最低 33 号 19.77 dB |
| 51–55（官方验证集） | **20.66 dB** | **0.6844** | 51: 18.24/0.6076、52: 23.87/0.7443、53: 22.35/0.6871、54: 20.13/0.7322、55: 18.71/0.6511；均值与官方 `val_psnr: 20.66, val_ssim: 0.6844` 完全对齐 |

- **关键发现：01–50 比 51–55 高 3.56 dB**，印证了 Dehamer 在训练分片上"接近背答案"的假设；因此**不能把 Dehamer 在 01–50 上的输出当作无偏教师**，这与融合创新方向里"对 `J_dh` 做随机退化增强"的设计一致。
- 输出目录：`参考项目\Dehamer\NH_results_all\`（`XX_dehamer.png` × 55 + `metrics.csv`，列：id,psnr,ssim,sec）。

---

## 4. DehazeFormer 官方 Demo（MCT 混合数据权重）实测

- 来源：DehazeFormer 官方 GitHub README 的 HuggingFace Demo 空间 `IDKiro/DehazeFormer_Demo`（经 `hf-mirror.com` 下载，含 `app.py`、`models/dehazeformer.py`、`saved_models/dehazeformer.pth`，已放到 `参考项目\DehazeFormer\demo_space\`）。
- 模型：DehazeFormer 的 **MCT 变体**，1.23 M 参数，官方说明"用混合数据集训练，对真实雾图效果更好"；输入缩放到 `[-1, 1]`，输出 clamp 到 `[-1,1]` 后转 `[0,1]`。
- 本组写了批量推理脚本 `参考项目\DehazeFormer\run_demo_on_nh.py`（统一用 PSNR=`10*log10(1/MSE)`、SSIM=skimage `structural_similarity(data_range=1, channel_axis=-1)` 口径，与 Dehamer 官方测试一致）：

```powershell
cd "参考项目\DehazeFormer"
<你的python> run_demo_on_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_results --ids 51-55
<你的python> run_demo_on_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_results_all --ids all
```

| 评估范围 | 输入（有雾） | DCP（本组基线） | Dehamer（官方权重） | DehazeFormer-Demo（MCT 混合权重） | DW-GAN（官方权重） |
|---|---|---|---|---|---|
| **51–55（官方验证集）** | 11.34 dB / 0.4063 | 13.31 dB / 0.4702 | **20.66 dB / 0.6844** | **24.34 dB / 0.7326** | **21.28 dB / 0.7138** |
| 全 55 幅 | 11.40 dB / 0.4329 | 12.29 dB / 0.4720 | **23.90 dB / 0.7361**（01–50: 24.22 / 0.7413） | **24.81 dB / 0.7406**（范围 20.73–29.11） | 未跑（可选，约 30 分钟） |

逐图耗时：DehazeFormer **约 2.0–2.2 秒/张**（全 55 幅 114.5 秒）；Dehamer 全 55 幅总耗时 857.0 s（约 15.6 s/张，启动另需约 60–80 s）；DW-GAN 约 31 s/张 + 启动约 40–60 s。逐图明细见 `DehazeFormer\nh_results\metrics.csv`、`DehazeFormer\nh_results_all\metrics.csv`、`Dehamer\NH_results_all\metrics.csv`、`DW-GAN\nh_output\metrics.csv`。

**全 55 幅逐图胜负（Dehamer vs DehazeFormer）**：
- PSNR：DehazeFormer 胜 **49/55**；Dehamer 只在 6 张上更高（**08、09、10、43、46、49**，全部在 01–50）；51–55 上 DehazeFormer 5 张全胜。
- SSIM：DehazeFormer 胜 31/55、Dehamer 胜 24/55（Dehamer 在 01–50 上接近 GT，SSIM 仍有竞争力）。
- **逐像素 oracle 上限（用 GT 逐像素选更优者，统一整像素口径，仅作上限参考）**：全 55 幅 DH+DF **26.65 / 0.8192**；01–50 **26.74 / 0.8208**；51–55 **25.77 / 0.8034**。51–55 上再加 DW-GAN：DF+DG **26.55 / 0.8271**、DH+DG 24.23 / 0.7788、DH+DF+DG **27.47 / 0.8561**。

> ⚠️ **复现口径提醒**：这个 24.34 dB 是「官方 HuggingFace Demo 的混合数据权重」的实测值，不是 DehazeFormer 论文里 NH-HAZE 专项训练的 20.47/0.7310；混合训练集是否包含 NH-HAZE 训练分片（01–50）尚未核实（其训练代码在 `IDKiro/MCT` 仓库）。报告里可作为"更强的现成参考模型"单独一行、注明来源与训练数据，不要写成"DehazeFormer 论文 NH-HAZE 成绩"。另：模型名里的 MCT 指官方 Demo 使用的混合数据训练权重（`IDKiro/MCT` 通用图像转换仓库），未发现 NH-HAZE 训练分片泄漏证据（01–50 与 51–55 仅差 0.52 dB），但"训练集组成"仍需声明为"官方未逐项列明"。

**视觉对比**（`参考项目\对比图_51-55_hazy_Dehamer_DehazeFormer_DWGAN_GT.jpg`，从上到下：hazy / Dehamer / DehazeFormer-MCT / DW-GAN / GT，从左到右 51–55；旧版 4 行图 `对比图_51-55_hazy_Dehamer_DehazeFormer_GT.jpg` 也保留）：
- Dehamer：烟基本去掉、结构保留好，但整体观感偏灰、对比度偏低，木堆/树丛边缘有轻微涂抹感；
- DehazeFormer-MCT：整体更接近 GT 的对比度与色彩，暗部更黑、画面更"锐"，有轻微过增强/偏饱和倾向；
- DW-GAN：**残余烟最明显**（51–54 的中景/背景仍有灰蒙蒙的雾感，尤其 53、54），色彩较自然、对比度偏低；SSIM（0.7138）高于 Dehamer，但 PSNR 仅 21.28，单模型不如 DehazeFormer-MCT；
- 三模型都证明：**深度方法在 51–55 上比 DCP（13.31 dB）高 8–11 dB**，与本组前期判断一致。

---

## 4.5 DW-GAN（NTIRE'21 冠军）实测

### 4.5.1 权重来源与 CPU 兼容补丁

- 官方 Google Drive 文件 `dehaze.pkl`（文件 id `1h_HaRWwvx-ViCCKJK9oODlwS_lWNxt4B`）；系统代理开启后经 `curl -x http://127.0.0.1:7890 -L` 下载，**206,840,651 B**，用时 45.7 s（约 4.5 MB/s），保存到 `DW-GAN\weights\dehaze.pkl`。
- 官方 README 的 ImageNet 初始化权重链接（Drive id `1aZQyF16pziCxKlo7BvHHkrMwb8-RurO_` / Res2Net release `res2net101_v1b_26w_4s-0812c246.pth`）均已 404。检查 `dehaze.pkl`：`OrderedDict` 1102 个 key，**无 `module.` 前缀**；顶层为 `dwt_branch`（98 keys）、`knowledge_adaptation_branch`（1002 keys，其中 936 个含 `encoder`）和 `fusion` —— 说明 dehaze.pkl 已含完整 encoder 权重，推理不需要 ImageNet 初始化文件。
- 官方代码为 torch 1.6 + CUDA 环境，本机打了最小 CPU/新库兼容补丁（原文件备份同目录 `.orig`）：

| 文件 | 原问题 | 改法 |
|---|---|---|
| `model.py` | 构造 `knowledge_adaptation_UNet` 时硬加载 `./weights/res2net101_v1b_26w_4s-0812c246.pth`，缺文件直接报错；且未 `import os` | 加 `import os`；仅当该 ImageNet 文件存在时才加载初始化（推理权重随后由 `dehaze.pkl` `strict=True` 完整覆盖，已实测无缺失/多余 key） |
| `test.py` | `torch.load('./weights/dehaze.pkl')` 无 `map_location`，CPU 上报错；无 CUDA 时 `DataParallel` 多余；pkl 无 `module.` 前缀 | `torch.load(..., map_location='cpu', weights_only=False)`；仅 `torch.cuda.is_available()` 时套 `DataParallel` |
| `test.py` | `torchvision.utils.save_image(..., range=(0,1))` 在 torchvision 0.29 报 `make_grid() got an unexpected keyword argument 'range'` | 改为 `frame_out[0].clamp(0,1)` → uint8 → PIL 保存（等价于旧版 clamp 到 [0,1] 后写 PNG，并 print 进度） |
| `run_dwgan_nh.py`（本组新增） | 官方 `test.py` 无逐图指标、无批量 CSV | 按官方上下两段切分推理（`hazy[:,0:1152,:]` 与 `hazy[:,48:1200,:]` 各前向一次，再拼 `up[:, :600]` + `down[:, 552:]` 回 1200 行）；`torch.set_num_threads(6)`；输出 `XX_dwgan.png` + `metrics.csv`（id,psnr,ssim,sec），指标口径与 Dehamer/DehazeFormer 统一（float [0,1]，clamp 后算 PSNR/SSIM） |

### 4.5.2 运行命令与结果

```powershell
cd "参考项目\DW-GAN"
<你的python> run_dwgan_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_output --ids 51-55
```

模型参数量 **51.51M**；加载+启动约 40–60 s，推理约 **31 s/张**（1600×1200，纯 CPU）。

| 图号 | PSNR (dB) | SSIM | 耗时 |
|---|---|---|---|
| 51 | 21.11 | 0.6478 | 33.9 s |
| 52 | 22.78 | 0.7424 | 33.5 s |
| 53 | 20.48 | 0.7033 | 31.5 s |
| 54 | 21.35 | 0.7405 | 31.2 s |
| 55 | 20.70 | 0.7351 | 29.0 s |
| **均值** | **21.28** | **0.7138** | 约 31 s/张 |

- 论文/Dehamer 补充材料报 DW-GAN NH-HAZE **21.51 / 0.7111**；本组实测 **21.28 / 0.7138**（PSNR −0.23 dB、SSIM +0.0027），已很接近，差异应来自输出 clamp+uint8 取整/计分细节（官方 `test.py` 自身不做该 clamp 以外的后处理），**管线验证可跑通**。
- 输出：`DW-GAN\nh_output\51_dwgan.png … 55_dwgan.png` 与 `metrics.csv`；`DW-GAN\nh_input\` 为 51–55 的输入副本（供官方 `test.py` 用），`nh_one\`、`nh_output_test\` 为试跑目录（可删）。
- **全 55 幅未跑**（约 30 分钟，`run_dwgan_nh.py --ids all`）；若要把 DW-GAN 纳入融合专家，建议补跑 01–50 检查它是否同样在训练分片上偏高。

### 4.5.3 对融合创新方向的新证据（51–55，整像素 oracle 上限）

| 组合 | PSNR / SSIM（51–55 均值） | 相对 DehazeFormer 单模型（24.34） |
|---|---|---|
| DehazeFormer + Dehamer（原双专家） | 25.77 / 0.8034 | +1.43 dB / +0.071 |
| **DehazeFormer + DW-GAN** | **26.55 / 0.8271** | **+2.21 dB / +0.095** |
| Dehamer + DW-GAN | 24.23 / 0.7788 | −0.11 dB / +0.046 |
| **三专家 DH + DF + DG** | **27.47 / 0.8561** | **+3.13 dB / +0.124** |

- 虽然 DW-GAN 单体最弱（21.28 dB），但它与 DehazeFormer-MCT 的误差**互补性比 Dehamer 更强**：DF+DG 的 oracle 比 DF+DH 高 0.78 dB / +0.024 SSIM，三专家上限又再高 0.92 dB / +0.029 SSIM。
- 解读：DW-GAN 与 DehazeFormer 是不同架构/不同训练数据（NTIRE'21 NH 冠军 vs MCT 混合数据），残雾位置和过增强位置不重合，适合作为 **D1 融合网络的第二/第三专家候选**；Dehamer 的贡献更多在结构/亮度先验（且 01–50 偏高 3.56 dB，需要退化增强才能当无偏教师）。
- ⚠️ oracle 是"用 GT 逐像素选更优者"的事后上限，不含可学性；是否真能转化为融合网络增益，需要按 `任务三_融合创新方向建议.md` 的 D1 方案在 01–50 交叉验证。另 DW-GAN 仅实测了 51–55，01–50 输出分布未知。

---

## 5. 后续可做（按优先级）

1. **（可选）DW-GAN 跑全 55 幅**（约 30 分钟）：`run_dwgan_nh.py --data-dir "..\..\课程设计\任务3-图像去雾" --out-dir nh_output_all --ids all`；确认 01–50 上是否也有"背答案"偏移，并给 D1 融合提供第三专家全量特征/消融。
2. **DehazeFormer 的 NH 专项权重**：官方 GoogleDrive/BaiduPan 里可能有 `save_models/NH` 权重（README 没逐一列），拿到后可按官方 `test.py --model dehazeformer-b --dataset NH --exp NH` 复现 20.47；目前在 hf-mirror 上只找到 RESIDE/RS-Haze 的 `dronefreak/dehazeformer-*`，没有 NH 版。
3. **融合创新主线 D1+D3**：按 `前期调查\任务三_融合创新方向建议.md` 做 PG-Fusion + 失真画像；新增证据：可把 DW-GAN 输出作为候选特征/第三专家做 A6 类消融（去掉 Dehamer / 去掉 DW-GAN / 只留 DF+DW-GAN），并把 Dehamer 的退化增强写进训练。
4. **Two-branch**：未下载权重、未运行，仅代码留作以后自己训练参考；如要做可查其 README 的 Drive 链接（需代理）。
5. **组内共享**：如果队友电脑要复现，直接按第 2 节装环境 + 用本目录已有权重/脚本即可；注意 `参考项目\` 目前约 1.2 GB（实测 1173 MB：Dehamer 权重 0.53 GB + DW-GAN 权重 0.21 GB + 各模型输出图 + 仓库），拷贝时别用微信压缩转发。

---

## 6. 附：本次新增文件一览

```
参考项目/
├─ README_参考项目运行记录.md              ← 本文件
├─ 对比图_51-55_hazy_Dehamer_DehazeFormer_GT.jpg        ← 旧版 4 行 × 5 列（hazy/DH/DF/GT）
├─ 对比图_51-55_hazy_Dehamer_DehazeFormer_DWGAN_GT.jpg  ← 新版 5 行 × 5 列（+DW-GAN）
├─ Dehamer/                               ← 官方仓库（已打 4 处 CPU 兼容补丁，.orig 为备份）
│   ├─ ckpts/NH/model.safetensors         ← NH-HAZE 官方权重（HF 镜像，530 MB）
│   ├─ data/valid_NH/                     ← 51–55 验证集（从附件复制）+ val_list.txt
│   ├─ run_all_nh_cpu.py                  ← 全 55 幅 CPU 推理脚本（本组写）
│   ├─ NH_results/                        ← 51–55 去雾结果 PNG（Dehamer 官方脚本）
│   └─ NH_results_all/                    ← 全 55 幅结果（XX_dehamer.png）+ metrics.csv
├─ DehazeFormer/                          ← 官方仓库
│   ├─ demo_space/                        ← 官方 HF Demo（app.py / models / saved_models/dehazeformer.pth）
│   ├─ run_demo_on_nh.py                  ← 批量推理脚本（本组写）
│   ├─ nh_results/                        ← 51–55 结果 + metrics.csv
│   └─ nh_results_all/                    ← 全 55 幅结果 + metrics.csv
├─ DW-GAN/                                ← 官方仓库（已打 CPU 兼容补丁，.orig 为备份）
│   ├─ weights/dehaze.pkl                 ← 官方权重（206.8 MB，经代理下载）
│   ├─ run_dwgan_nh.py                    ← 51–55 CPU 推理 + 指标脚本（本组写）
│   ├─ nh_input/                          ← 51–55 输入副本（供官方 test.py 用）
│   └─ nh_output/                         ← 51–55 结果（XX_dwgan.png）+ metrics.csv
└─ Two-branch/                            ← 官方仓库（未运行）
```