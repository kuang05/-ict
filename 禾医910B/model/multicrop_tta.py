# -*- coding: utf-8 -*-
"""多裁剪 TTA 实验（独立脚本，避免 TENT 在 NPU 上的问题牵连）。

对比：
  A) 现状：resize 256 → center-crop 224，双尺度 224/288 × 翻转（4 视图）
  B) 5-crop（4 角 + 中心）× 翻转，单尺度 224（10 视图）
  C) 5-crop × 翻转，双尺度（20 视图）
协议：val 选点，test 单次评测。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TO_T = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def build_net(backbone, n):
    from torchvision import models
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[backbone]
    net = b(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


def norm_keys(sd):
    out = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            p = nm + ".0.0."
            if k.startswith(p):
                k = nm + ".0." + k[len(p):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        out[k] = v
    return out


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_net(ck.get("backbone", "resnet50"), len(ck["classes"]))
    net.load_state_dict(norm_keys(ck["model"]), strict=False)
    return net.eval().to(dev)


@torch.no_grad()
def baseline_tta(net, root, dev):
    """A) 现状：224/288 × 翻转，resize+centercrop。"""
    acc = None
    y_all = None
    for s in (224, 288):
        for fl in (False, True):
            ds = CropSet(root, make_tf(s, fl))
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
            ps = []
            ys = []
            for x, yy in dl:
                ps.append(torch.softmax(net(x.to(dev)).float(), dim=1).cpu().numpy())
                ys.append(yy.numpy())
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            y_all = np.concatenate(ys)          # 每个视图都覆盖全集，取最后一次即可
    p = acc / 4.0
    return float((p.argmax(1) == y_all).mean())


@torch.no_grad()
def five_crop(net, root, dev, sizes=(224,), bs=8):
    """B/C) 5-crop（4 角 + 中心）× 翻转，可多尺度。"""
    ds = CropSet(root, make_tf(224))
    items = ds.items
    n_ok = 0
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        allp = []
        ys = []
        for p, y in chunk:
            img = Image.open(p).convert("RGB")
            acc = None
            for size in sizes:
                r = int(size * 1.15)
                im = img.resize((r, r))
                offs = [(0, 0), (r - size, 0), (0, r - size),
                        (r - size, r - size), ((r - size) // 2, (r - size) // 2)]
                vs = []
                for (ox, oy) in offs:
                    c = im.crop((ox, oy, ox + size, oy + size))
                    vs.append(TO_T(c))
                    vs.append(TO_T(c.transpose(Image.FLIP_LEFT_RIGHT)))
                x = torch.stack(vs).to(dev)
                pr = torch.softmax(net(x).float(), dim=1).mean(0).cpu().numpy()
                acc = pr if acc is None else acc + pr
            allp.append(acc / len(sizes))
            ys.append(y)
        allp = np.stack(allp)
        ys = np.array(ys)
        n_ok += int((allp.argmax(1) == ys).sum())
    return n_ok / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/multicrop_tta.json")
    a = ap.parse_args()

    dev = "npu" if torch.npu.is_available() else "cpu"
    net = load(a.ckpt, dev)
    va = os.path.join(a.data, "val")
    te = os.path.join(a.data, "test")

    res = {"meta": {"ckpt": os.path.basename(a.ckpt),
                    "protocol": "val 选点; test 单次; 单模型 v7"}, "results": {}}

    print("A) 现状 224/288 x flip (resize+centercrop)", flush=True)
    av = baseline_tta(net, va, dev)
    at = baseline_tta(net, te, dev)
    res["results"]["A_center_2scale"] = {"val": round(av, 4), "test": round(at, 4)}
    print("   val=%.4f test=%.4f" % (av, at), flush=True)

    print("B) 5crop@224 x2flip (10 views)", flush=True)
    bv = five_crop(net, va, dev, sizes=(224,))
    bt = five_crop(net, te, dev, sizes=(224,))
    res["results"]["B_5crop_224"] = {"val": round(bv, 4), "test": round(bt, 4)}
    print("   val=%.4f test=%.4f" % (bv, bt), flush=True)

    print("C) 5crop@224+288 x2flip (20 views)", flush=True)
    cv = five_crop(net, va, dev, sizes=(224, 288))
    ct = five_crop(net, te, dev, sizes=(224, 288))
    res["results"]["C_5crop_224_288"] = {"val": round(cv, 4), "test": round(ct, 4)}
    print("   val=%.4f test=%.4f" % (cv, ct), flush=True)

    json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
