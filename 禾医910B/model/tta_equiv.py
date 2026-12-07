# -*- coding: utf-8 -*-
"""验证 app/vision.py 的 TTA 实现与实验脚本 four_way_fusion.get_v7 数值等价。

做法：取 pd_v3 test 的前 40 张，分别用
  (a) app 的 _v7_forward（新加的 TTA4）
  (b) four_way_fusion 的 TTA4 逻辑（独立实现）
算 softmax 概率，逐张比对最大绝对误差。若 < 1e-5 即等价。
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, "/home/ma-user/work/new/app")
sys.path.insert(0, "/home/ma-user/work/new/model")

import vision
from eval_v3 import CLASSES27
from torchvision import transforms
from PIL import Image

PD = "/home/ma-user/work/data/pd_v3/test"
DEV = "cpu"

eng = vision.get_engine()
net = eng.net
net.eval()

IMNET = ([0.485,0.456,0.406],[0.229,0.224,0.225])
def ref_tta(img):
    acc = None
    for size, flip in ((224,False),(224,True),(288,False),(288,True)):
        im = img.convert("RGB")
        if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        tf = transforms.Compose([transforms.Resize(int(size*1.15)),
                                 transforms.CenterCrop(size),
                                 transforms.ToTensor(),
                                 transforms.Normalize(*IMNET)])
        x = tf(im).unsqueeze(0)
        with torch.no_grad():
            lg = net(x)[0]
        acc = lg if acc is None else acc+lg
    return torch.softmax(acc/4.0, 0)

files=[]
for c in sorted(os.listdir(PD)):
    d=os.path.join(PD,c)
    if not os.path.isdir(d) or c not in CLASSES27: continue
    for f in sorted(os.listdir(d))[:2]:
        if f.lower().endswith((".jpg",".jpeg",".png")):
            files.append(os.path.join(d,f))
    if len(files)>=40: break

errs=[]
for p in files[:40]:
    img = Image.open(p).convert("RGB")
    with torch.no_grad():
        lg_app,_ = eng._v7_forward(img)
    p_app = torch.softmax(lg_app,0)
    p_ref = ref_tta(img)
    errs.append(float((p_app-p_ref).abs().max()))

errs=np.array(errs)
print("n=%d  max_abs_err=%.3e  mean=%.3e  all_close(<1e-5)=%s" %
      (len(errs), errs.max(), errs.mean(), bool((errs<1e-5).all())))
print("TTA_ON =", vision.TTA_ON)
