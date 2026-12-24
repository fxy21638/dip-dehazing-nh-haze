# 数字图像处理大作业：NH-HAZE 非均匀烟雾去雾

课程：数字图像处理（2024 级电子信息工程）  
当前进度：任务三第二轮创新改进（D0–D4）已完成，待队友盲评与组内决策。

## 目录结构

| 路径 | 说明 |
|---|---|
| `前期调查/` | 选题调查、总体调查报告、第二轮改进计划与阶段报告、评价脚本、指标 CSV 与诊断图 |
| `前期调查/脚本/` | `09_评价体系v2.py`、`10_目视审查包.py`、`11_pg_refine_train.py`、`12_pg_refine_infer.py`、`13_pg_guard.py`、`14_hardcase_visual.py` 等 |
| `前期调查/数据/` | 指标 CSV（含 `metrics_v2/`）与实验记录 |
| `前期调查/模型/PGRefine/` | 本轮 PG-Refine 小权重（`fold0/`、`fold0_stage1b/`）与训练日志；推理输出目录已忽略 |
| `前期调查/模型/PGRefineV3/` | 第三轮 PG-Refine v3 结构细化网络权重（`run1/` 本机 CPU 版；`gpu_ft3/`、`gpu_ft3_b48/` 云端 GPU 版，含 `val_log.csv`） |
| `前期调查/模型/云算力_round3/` | AutoDL 云端回收的全部结果：`ckpt/`（DF 微调 ft1–ft5 权重与日志）、`out/`（ft3/ft4 输出、v3 在 01–50 与 51–55 的推理图和 `metrics.csv`）、`scripts/`；两张 `.tgz` 为原始打包，可删除 |
| `参考项目/` | 第三方参考项目代码与我们的运行记录（权重/数据/大输出已忽略） |
| `课程设计/` | 原始数据与任务资料（本仓库不跟踪原始图片数据） |

## 当前最佳候选

> 2026-12-24 第三轮（云算力微调）更新：新主候选为 **DF 微调(ft3) + PG-Refine v3 结构细化版**，51–55 最终测试 PSNR **24.7533 / SSIM 0.7553 / ΔE00 5.0300**（指标版 `gpu_ft3/best.pt`，ep13）；“清晰版” `gpu_ft3/ep29.pt` 为 24.6882 / 0.7579 / 5.0895，六处顽固问题中 #04/#07/#09 的 100% 裁片明显更清晰，#02/#03/#21 受有雾图信息缺失限制仅小幅改善。详见 `任务三_项目交接文档.md` 第 9 节与 `前期调查/图/第三轮/`。下列旧候选内容保留作对照。

- 基线：DehazeFormer-MCT（官方 Demo 权重）
- 候选：PG-Refine（141.3k 参数，`fold0_stage1b/best.pt`）+ 安全守护（`13_pg_guard.py`，参数：`sat_match=1.0, sat_extra=0.01, dark_clamp=1.0, dark_thr=0.03, dehalo=0.06`）
- 51–55 最终一次测试：PSNR **24.5160**（+0.1741 dB）、SSIM **0.7413**（+0.0089）、ΔE00 **5.1241**（基线 5.1512）、GSI −15.7%；严格“两类失真指标改善≥10%”闸门尚未完全通过，盲评未完成。
- 详细结果见 `前期调查/任务三_第二轮执行结果_阶段报告.md`。
- 全量 55 张统一复跑（2026-12-23）：PSNR **24.9494**（基线合并值 24.8102，+0.1392 dB）、SSIM **0.7479**（+0.0076）、ΔE00 **4.8025**（−0.0077）；逐图四栏合成图在 `前期调查/图/全量55张对比/`（55 张单图 + 5 张分页总览，可由 `15_full55_compare.py` 重建）。

## 复现命令（节选）

```powershell
# 评价体系 v2（示例：01–50）
python 前期调查\脚本\09_评价体系v2.py --data-dir 课程设计\任务3-图像去雾 `
  --pred-dir 前期调查\模型\PGRefine\pred_fold0_stage1b --pattern "{id}_pgrefine.png" `
  --ids 01-50 --out-csv 前期调查\数据\metrics_v2\PGRefine_01-50.csv

# 安全守护后处理
python 前期调查\脚本\13_pg_guard.py --data-dir 课程设计\任务3-图像去雾 `
  --base-dir 参考项目\DehazeFormer\nh_results_all `
  --pred-dir 前期调查\模型\PGRefine\pred_fold0_stage1b --ids 01-50 `
  --out-dir 前期调查\模型\PGRefine\pred_stage1b_guard_v2 --suffix guard `
  --sat-match 1.0 --sat-extra 0.01 --dark-clamp 1.0 --dark-thr 0.03 --dehalo 0.06

# 全量 55 张推理 → 安全守护 → 指标 → 四栏对比图
python 前期调查\脚本\12_pg_refine_infer.py --ckpt 前期调查\模型\PGRefine\fold0_stage1b\best.pt `
  --ids 01-55 --out-dir 前期调查\模型\PGRefine\pred_full55_final
python 前期调查\脚本\13_pg_guard.py --data-dir 课程设计\任务3-图像去雾 `
  --base-dir 参考项目\DehazeFormer\nh_results_all `
  --pred-dir 前期调查\模型\PGRefine\pred_full55_final --ids 01-55 `
  --out-dir 前期调查\模型\PGRefine\pred_full55_final_guard --suffix guard `
  --sat-match 1.0 --sat-extra 0.01 --dark-clamp 1.0 --dark-thr 0.03 --dehalo 0.06 --fog-gain 0.0
python 前期调查\脚本\09_评价体系v2.py --data-dir 课程设计\任务3-图像去雾 `
  --pred-dir 前期调查\模型\PGRefine\pred_full55_final_guard --pattern "{id}_guard.png" `
  --ids all --out-csv 前期调查\数据\metrics_v2\PGRefine_final_full55.csv --label "PG-Refine+guard"
python 前期调查\脚本\15_full55_compare.py `
  --cand-dir 前期调查\模型\PGRefine\pred_full55_final_guard --ids 01-55 `
  --out-dir 前期调查\图\全量55张对比
```

## 说明

为避免 GitHub 单个文件 100 MB 限制与仓库体积膨胀，原始数据集（约 472 MB）、第三方权重与推理输出（约 1.2 GB）、PG-Refine 推理图目录（约 1.7 GB）不纳入 Git，仍保存在本地对应目录；脚本可重建这些输出。`fold0/` 与 `fold0_stage1b/` 的小体积权重（各约 0.6 MB/文件）与指标 CSV 已纳入版本管理。