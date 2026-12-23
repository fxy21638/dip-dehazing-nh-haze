# -*- coding: utf-8 -*-
"""DW-GAN (NTIRE-2021) NH-HAZE CPU runner.
用法:
  python run_dwgan_nh.py --data-dir ..\..\课程设计\任务3-图像去雾 --out-dir nh_output --ids 51-55
输出:
  <out-dir>\XX_dwgan.png 以及 <out-dir>\metrics.csv (id,psnr,ssim,sec)
口径: 与 Dehamer run_all_nh_cpu.py / DehazeFormer 一致，PSNR=10*log10(1/MSE)，SSIM=skimage(data_range=1, channel_axis=-1)。
"""
import argparse, csv, os, re, time
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

from model import fusion_net

p = argparse.ArgumentParser()
p.add_argument('--data-dir', required=True)
p.add_argument('--out-dir', default='nh_output')
p.add_argument('--ckpt', default='./weights/dehaze.pkl')
p.add_argument('--ids', default='51-55')
p.add_argument('--threads', type=int, default=6)
args = p.parse_args()

torch.set_num_threads(args.threads)
os.makedirs(args.out_dir, exist_ok=True)

def parse_ids(s):
    out = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out

ids = parse_ids(args.ids)
print('loading fusion_net ...', flush=True)
net = fusion_net()
sd = torch.load(args.ckpt, map_location='cpu', weights_only=False)
net.load_state_dict(sd, strict=True)
net.eval()
n_params = sum(v.numel() for v in net.parameters())
print(f'loaded {args.ckpt} | params={n_params/1e6:.2f}M | ids={ids[0]}..{ids[-1]} ({len(ids)} imgs)', flush=True)

rows = []
csv_path = os.path.join(args.out_dir, 'metrics.csv')
with torch.no_grad():
    for idx, i in enumerate(ids):
        sid = f'{i:02d}'
        hazy_p = os.path.join(args.data_dir, f'{sid}_hazy.png')
        gt_p = os.path.join(args.data_dir, f'{sid}_GT.png')
        t0 = time.time()
        hazy = np.asarray(Image.open(hazy_p).convert('RGB'), dtype=np.float32) / 255.0
        gt = np.asarray(Image.open(gt_p).convert('RGB'), dtype=np.float32) / 255.0
        h = torch.from_numpy(hazy).permute(2, 0, 1).unsqueeze(0)
        up = h[:, :, 0:1152, :]
        down = h[:, :, 48:1200, :]
        out_up = net(up)
        out_down = net(down)
        out = torch.cat([out_up[:, :, 0:600, :], out_down[:, :, 552:, :]], dim=2)
        out = out[0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        psnr = float(10.0 * np.log10(1.0 / np.mean((out - gt) ** 2)))
        ssim = float(ssim_fn(gt, out, data_range=1.0, channel_axis=-1))
        sec = time.time() - t0
        Image.fromarray((out * 255.0 + 0.5).astype(np.uint8)).save(os.path.join(args.out_dir, f'{sid}_dwgan.png'))
        rows.append((sid, f'{psnr:.4f}', f'{ssim:.4f}', f'{sec:.1f}'))
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['id', 'psnr', 'ssim', 'sec'])
            w.writerows(rows)
        print(f'{sid}: DW-GAN {psnr:.2f} dB / {ssim:.4f}  ({sec:.1f}s)  [{idx+1}/{len(ids)}]', flush=True)

if rows:
    ps = [float(r[1]) for r in rows]; ss = [float(r[2]) for r in rows]
    print(f'DONE mean PSNR {np.mean(ps):.2f} dB / SSIM {np.mean(ss):.4f} over {len(rows)} imgs', flush=True)