# -*- coding: utf-8 -*-
"""PG-Refine（Line B）推理脚本：读取训练好的 best.pt，对指定图像输出精修结果。
用法:
  python 12_pg_refine_infer.py --ckpt <best.pt> --ids 01-50 --out-dir <输出目录>
  python 12_pg_refine_infer.py --ckpt <best.pt> --ids 51-55 --out-dir <输出目录>
"""
import argparse
import importlib.util
import os
import time
import numpy as np
from PIL import Image
import torch

ROOT = r"D:\05-个人数据\知识库\100-课程\数字图像处理\大作业"
DATA = os.path.join(ROOT, "课程设计", "任务3-图像去雾")
DF_DIR = os.path.join(ROOT, "参考项目", "DehazeFormer", "nh_results_all")
TRAIN_SCRIPT = os.path.join(ROOT, "前期调查", "脚本", "11_pg_refine_train.py")


def load_train_module():
    spec = importlib.util.spec_from_file_location("pg_train", TRAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_ids(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend([f"{i:02d}" for i in range(int(a), int(b) + 1)])
        else:
            out.append(f"{int(part):02d}")
    return out


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def rgb_to_tensor(u8):
    return torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default="01-50")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--df-dir", default=DF_DIR)
    ap.add_argument("--save-df", action="store_true", help="同时把 DF 基线复制为 {id}_df.png 便于比较")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--suffix", default="pgrefine")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    mod = load_train_module()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck.get("args", {})
    model = mod.PGRefine(cin=16, base=int(targs.get("base", 12)))
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(args.out_dir, exist_ok=True)
    ids = parse_ids(args.ids)
    print(f"loaded {args.ckpt} epoch={ck.get('epoch')} val_psnr={ck.get('val_psnr')} ids={len(ids)}", flush=True)
    for sid in ids:
        t0 = time.time()
        I = read_rgb(os.path.join(args.data_dir, f"{sid}_hazy.png"))
        J = read_rgb(os.path.join(args.df_dir, f"{sid}_dehazeformer.png"))
        # 支持 {id}_hazy.png / {id}_dehazeformer.png 两种命名（DF 输出就是前者）
        if J.shape != I.shape:
            raise RuntimeError(f"shape mismatch {sid}")
        with torch.no_grad():
            out, delta = model(rgb_to_tensor(I), rgb_to_tensor(J))
        out8 = (np.clip(out[0].permute(1, 2, 0).numpy(), 0, 1) * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(out8).save(os.path.join(args.out_dir, f"{sid}_{args.suffix}.png"))
        if args.save_df:
            Image.fromarray(J).save(os.path.join(args.out_dir, f"{sid}_df.png"))
        d = delta[0].abs().mean().item()
        print(f"{sid}: {time.time()-t0:.1f}s  |delta|mean={d:.4f}  out range [{out8.min()},{out8.max()}]", flush=True)


if __name__ == "__main__":
    main()