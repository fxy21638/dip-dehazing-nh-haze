# -*- coding: utf-8 -*-
"""PG-Refine v3 推理：输入有雾图 + DF 基线输出，输出 XX_pgrefine_v3.png。
用法: python 20_pg_refine_v3_infer.py --ckpt <best.pt> --ids 01-50 --out-dir <目录>
"""
import argparse
import importlib.util
import os
import numpy as np
from PIL import Image
import torch

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
TRAIN_SCRIPT = os.path.join(ROOT, "前期调查", "脚本", "19_pg_refine_v3_train.py")


def parse_ids(spec):
    if spec.lower() == "all":
        return [f"{i:02d}" for i in range(1, 56)]
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += [f"{i:02d}" for i in range(int(a), int(b) + 1)]
        elif part.strip():
            out.append(f"{int(part):02d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default="01-50")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--suffix", default="pgrefine_v3")
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--df-dir", default=DF_DIR, help="DF 基线或微调后 DF 输出目录")
    ap.add_argument("--df-pattern", default="{id}_dehazeformer.png")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("v3", TRAIN_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = m.PGRefineV3(base=ck["args"]["base"])
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"ckpt {args.ckpt} epoch {ck.get('epoch')} val_psnr {ck.get('val_psnr'):.4f} val_ssim {ck.get('val_ssim'):.4f}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with torch.no_grad():
        for sid in parse_ids(args.ids):
            I = np.asarray(Image.open(os.path.join(args.data_dir, f"{sid}_hazy.png")).convert("RGB"), np.uint8)
            J = np.asarray(Image.open(os.path.join(args.df_dir, args.df_pattern.format(id=sid))).convert("RGB"), np.uint8)
            out, _ = net(m.to_t(I), m.to_t(J))
            Image.fromarray((out[0].permute(1, 2, 0).numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(
                os.path.join(args.out_dir, f"{sid}_{args.suffix}.png"))
            print(sid, "done", flush=True)


if __name__ == "__main__":
    main()
