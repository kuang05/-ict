# -*- coding: utf-8 -*-
"""诊断 PlantNet 在批量推理时卡在哪一步（faulthandler 180s 打栈）。"""
import faulthandler
import glob
import os
import sys
import time

faulthandler.dump_traceback_later(180, repeat=False)

sys.path.insert(0, "/home/ma-user/work/new/model")
sys.path.insert(0, "/home/ma-user/work/new/app")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

import vision  # noqa: E402

eng = vision.get_engine()
print("loaded pn:", eng.plantnet is not None, flush=True)
print("PN size:", vision.PLANTNET_SIZE, "layer:", vision.PLANTNET_LAYER, flush=True)
W = eng.plantnet["w"]
B = eng.plantnet["b"]
print("W shape:", tuple(W.shape), "B:", tuple(B.shape), flush=True)
bb = eng.plantnet["backbone"]
print("backbone blocks:", len(bb.blocks), flush=True)

f = sorted(glob.glob("/home/ma-user/work/data/pd_v3/test/*/*.jpg"))[0]
print("test img:", f, flush=True)

size = vision.PLANTNET_SIZE
tf = transforms.Compose([
    transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

t0 = time.time()
x = tf(Image.open(f).convert("RGB")).unsqueeze(0)
print("preprocess %.2fs input=%s" % (time.time() - t0, tuple(x.shape)), flush=True)

bi = min(vision.PLANTNET_LAYER, len(bb.blocks) - 1)
g = {}


def hk(m, i, o):
    g["h"] = o[0] if isinstance(o, tuple) else o


hd = bb.blocks[bi].register_forward_hook(hk)
t0 = time.time()
with torch.no_grad():
    bb(x)
hd.remove()
print("fwd %.2fs feat=%s" % (time.time() - t0, tuple(g["h"].shape)), flush=True)

t = g["h"][:, 1:].float().mean(1)
t0 = time.time()
ps_ = torch.stack([torch.softmax(t @ W[i].T + B[i], dim=1) for i in range(W.shape[0])])
print("probe %.2fs -> %s" % (time.time() - t0, tuple(ps_.shape)), flush=True)

# 小批量（8 张）测吞吐
files = sorted(glob.glob("/home/ma-user/work/data/pd_v3/test/*/*.jpg"))[:8]
t0 = time.time()
with torch.no_grad():
    for p in files:
        xi = tf(Image.open(p).convert("RGB")).unsqueeze(0)
        g.clear()
        hd = bb.blocks[bi].register_forward_hook(hk)
        bb(xi)
        hd.remove()
print("8 imgs total %.2fs (%.2fs/img)" % (time.time() - t0, (time.time() - t0) / 8),
      flush=True)
print("DONE", flush=True)
