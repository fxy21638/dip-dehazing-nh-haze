# -*- coding: utf-8 -*-
"""
融合创新方向的先导探测：在 NH-HAZE 51–55 上量化 Dehamer 与 DehazeFormer-MCT 的误差互补性，
以及几种"零训练"融合/后处理规则的真实效果（用于判断哪条创新路线值得做）。

前置产物（由 参考项目/ 下的运行产生）：
  - 参考项目/Dehamer/NH_results/5X_hazy.png            （Dehamer 输出，官方权重）
  - 参考项目/DehazeFormer/nh_results/5X_dehazeformer.png（DehazeFormer-MCT 输出）
  - 参考项目/DehazeFormer/nh_results_all/               （全 55 幅）
  - 课程设计/任务3-图像去雾/XX_hazy.png、XX_GT.png
用法： python 04_融合互补性探测.py
"""
import os
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn
from skimage.color import rgb2lab, lab2rgb, rgb2hsv
from scipy.ndimage import minimum_filter, uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", ".."))
T3 = os.path.join(BASE, "课程设计", "任务3-图像去雾")
DH = os.path.join(BASE, "参考项目", "Dehamer", "NH_results")
DF = os.path.join(BASE, "参考项目", "DehazeFormer", "nh_results")
DF_ALL = os.path.join(BASE, "参考项目", "DehazeFormer", "nh_results_all")


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def psnr(a, b):
    return 10 * np.log10(1 / max(np.mean((a - b) ** 2), 1e-12))


def ev(a, b):
    return psnr(a, b), ssim_fn(a, b, data_range=1, channel_axis=-1)


def dark_channel_mean(hz):
    """粗糙的雾浓度代理：15×15 暗通道最小值 → 31×31 均值平滑"""
    dc = hz.min(2)
    return uniform_filter(minimum_filter(dc, size=15), size=31)


def main():
    ids = range(51, 56)
    keys = ["dehamer", "dehazeformer", "equal_avg", "global_best_alpha", "pixel_oracle",
            "darkchannel_weight", "lab_L_df_ab_dh", "orig_fill"]
    out = {k: [] for k in keys}
    for i in ids:
        gt = load(os.path.join(T3, f"{i:02d}_GT.png"))
        hz = load(os.path.join(T3, f"{i:02d}_hazy.png"))
        a = load(os.path.join(DH, f"{i:02d}_hazy.png"))            # Dehamer
        b = load(os.path.join(DF, f"{i:02d}_dehazeformer.png"))    # DehazeFormer-MCT
        out["dehamer"].append(ev(a, gt))
        out["dehazeformer"].append(ev(b, gt))
        out["equal_avg"].append(ev(0.5 * a + 0.5 * b, gt))
        # 逐像素 oracle：每像素选误差更小的模型（仅作上限参考，用到了 GT）
        out["pixel_oracle"].append(ev(np.where(np.abs(a - gt) < np.abs(b - gt), a, b), gt))
        # 单幅最优全局混合系数 α（b 占 α）
        best = min(((psnr((1 - t) * a + t * b, gt), t) for t in np.linspace(0, 1, 21)), key=lambda x: -x[0])
        out["global_best_alpha"].append(best)
        # 规则 1：暗通道（雾越浓越信任 DehazeFormer）
        d = dark_channel_mean(hz)
        w = 1 / (1 + np.exp(-(d - 0.35) / 0.06))[..., None]
        out["darkchannel_weight"].append(ev((1 - w) * a + w * b, gt))
        # 规则 2：Lab 通道混合（L 用 DehazeFormer，a/b 用 Dehamer）
        La, Lb = rgb2lab(a), rgb2lab(b)
        mix = np.clip(lab2rgb(np.stack([Lb[..., 0], La[..., 1], La[..., 2]], -1)), 0, 1)
        out["lab_L_df_ab_dh"].append(ev(mix, gt))
        # 规则 3：暗通道低（近无雾）的像素回填原图；d 越大（雾越浓）越用模型输出
        w0 = np.clip((d - 0.15) / 0.15, 0, 1)[..., None]
        out["orig_fill"].append(ev(w0 * (0.5 * a + 0.5 * b) + (1 - w0) * hz, gt))

    print("=== 51–55 均值 ===")
    for k in keys:
        if k == "global_best_alpha":
            print(f"{k:20s}: PSNR {np.mean([x[0] for x in out[k]]):.2f} dB (平均 α={np.mean([x[1] for x in out[k]]):.2f})")
        else:
            print(f"{k:20s}: PSNR {np.mean([x[0] for x in out[k]]):.2f} dB, SSIM {np.mean([x[1] for x in out[k]]):.4f}")

    # 32×32 分块 oracle（块级选择上限）
    B = 32
    P, S = [], []
    for i in ids:
        gt = load(os.path.join(T3, f"{i:02d}_GT.png"))
        a = load(os.path.join(DH, f"{i:02d}_hazy.png"))
        b = load(os.path.join(DF, f"{i:02d}_dehazeformer.png"))
        h, w = gt.shape[:2]
        hb, wb = h // B, w // B
        H, W = hb * B, wb * B
        blk = lambda x: x[:H, :W].reshape(hb, B, wb, B, -1).mean((1, 3))
        win = blk((a - gt) ** 2).mean(-1) < blk((b - gt) ** 2).mean(-1)
        wmap = np.kron(win, np.ones((B, B)))[..., None]
        res = np.where(wmap, a[:H, :W], b[:H, :W])
        P.append(psnr(res, gt[:H, :W]))
        S.append(ssim_fn(res, gt[:H, :W], data_range=1, channel_axis=-1))
    print(f"{'block32_oracle':20s}: PSNR {np.mean(P):.2f} dB, SSIM {np.mean(S):.4f}")
    print("注：pixel_oracle 用到了 GT，仅表示误差互补的上界；零训练规则均 ≤ 单模型最优。")


if __name__ == "__main__":
    main()