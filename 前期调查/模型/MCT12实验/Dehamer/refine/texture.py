"""局部频带融合。推理仅使用有雾输入和单次 Dehamer 的 PNG 结果。"""
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "任务3-图像去雾"
BASE = HERE.parent / "结果" / "去雾图"
DEST = HERE / "结果"
WEIGHT = HERE / "band_net.pt"
SCALES = (1.2, 3.6, 9.0)


def read(path):
    x = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
    if x is None:
        raise ValueError(path)
    return x


def gray(im):
    return cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.float32)


def smooth(x, s):
    return cv.GaussianBlur(x,(0,0),s)


def pool(x):
    h,w = x.shape[:2]
    return cv.resize(x,(max(w//8,1),max(h//8,1)),interpolation=cv.INTER_AREA)


def bands(y):
    prev = y
    for sigma in SCALES:
        low = smooth(y,sigma)
        yield prev-low
        prev = low


def statistics(y1,y2,target=None):
    """每 8×8 取均值，再在相邻单元上统计，采样点只在低分辨率上计算权重。"""
    def stat(x):
        return cv.blur(pool(x),(3,3))
    features = [stat(y1)/128-1,stat(y2)/128-1]
    moments, detail = [], []
    truth = bands(target) if target is not None else None
    for a,b in zip(bands(y1),bands(y2)):
        aa,bb,ab = stat(a*a),stat(b*b),stat(a*b)
        sa,sb = np.sqrt(aa+.25),np.sqrt(bb+.25)
        corr = ab/(sa*sb)
        features.extend([np.log(sa),np.log(sb),corr])
        if truth is not None:
            t = next(truth)
            moments.append(np.stack([aa,bb,ab,stat(t*a),stat(t*b),stat(t*t)],-1))
        else:
            detail.append((a,b))
    x = np.stack(features,-1)
    if truth is not None:
        return x,np.stack(moments,-2)
    return x,detail


class BandNet(nn.Module):
    """每个位置、每个频带预测两个有界系数。"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(11,48),nn.SiLU(),nn.Linear(48,32),
                                 nn.SiLU(),nn.Linear(32,6))

    def forward(self,x):
        z = self.net(x).reshape(*x.shape[:-1],3,2)
        # 输入和恢复图的细节不一致时，避免注入非同源的信号。
        rho = x[...,4::3].clamp(0,1)
        a = 5 * rho * torch.sigmoid(z[...,0]-1.5)
        b = 1 + .65*torch.tanh(z[...,1])
        return a,b


def load():
    state = torch.load(WEIGHT,map_location="cpu",weights_only=True)
    if state["train_ids"] != list(range(1,51)):
        raise ValueError("细节模型训练划分错误")
    net = BandNet()
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def texture_delta(y1,y2,net):
    x,detail = statistics(y1,y2)
    alpha,beta = net(torch.from_numpy(x))
    out = np.zeros_like(y2)
    # 单一尺度可能把传感器噪声当成纹理，同时检查细、中两个频带。
    reliability = np.clip((.7*x[...,4]+.3*x[...,7]-.5)/.4,0,1)
    reliability = reliability**2*(3-2*reliability)
    gate = cv.resize(reliability,y2.shape[::-1])
    for k,(ha,hb) in enumerate(detail):
        a = cv.resize(alpha[...,k].numpy(),y2.shape[::-1])
        b = cv.resize(beta[...,k].numpy(),y2.shape[::-1])
        # 高相关区域注入细节。极低相关处只轻微抑制已有的高频毛刺。
        out += gate*(a*ha+(b-1)*hb)
        if k==0:
            out -= .10*(1-gate)*hb
    # 软限幅防止在物体轮廓两侧生成过强的明暗边。
    return 22*np.tanh(out/22)
