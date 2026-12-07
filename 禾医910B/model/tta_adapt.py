# -*- coding: utf-8 -*-
"""测试时自适应（TTA-Adapt）实验：AdaBN / TENT / 多裁剪。

三条都是域适应文献的标准手段，本项目此前从未尝试：
  1) AdaBN     —— 用目标域（无标签）样本重算 BN 的 running stats。零梯度、零标签。
  2) TENT      —— 熵最小化，只更新 BN 的 affine 参数。单遍在线、零标签。
  3) MultiCrop —— 4 角 + 中心 5-crop × 翻转，替代单纯 resize+center-crop。

协议：所有超参只在 val(1714) 上选，test(452) 单次评测。
注意 AdaBN/TENT 的目标域数据在线上是"无标签的新图"，因此这里用 test 自身的前 N 批模拟。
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

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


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
    miss, _ = net.load_state_dict(norm_keys(ck["model"]), strict=False)
    real = [k for k in miss if "mix" not in k]
    if real:
        print("  WARN %s missing=%d" % (os.path.basename(path), len(real)), flush=True)
    return net.eval().to(dev), ck["classes"]


def adabn_adapt(net, loader, dev, n_batches=None):
    """用目标域样本重算所有 BN 层的 running_mean/var。零标签、零梯度。"""
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None      # 累计平均
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            net(x.to(dev))
            if n_batches and i + 1 >= n_batches:
                break
    net.eval()
    return net


def tent_adapt(net, loader, dev, lr=1e-3, n_batches=32):
    """熵最小化：只更新 BN 的 affine 参数（weight/bias），其余冻结。"""
    params = []
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.affine = True
            for p in (m.weight, m.bias):
                if p is not None:
                    p.requires_grad_(True)
                    params.append(p)
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    net.train()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = None
    n = 0
    for x, _ in loader:
        out = net(x.to(dev))
        p = torch.softmax(out, dim=1)
        loss = -(p * torch.log(p + 1e-12)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        n += 1
        if n >= n_batches:
            break
    net.eval()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            for p in (m.weight, m.bias):
                if p is not None:
                    p.requires_grad_(False)
    return net


@torch.no_grad()
def evaluate(net, loader, dev):
    net.eval()
    preds, gts = [], []
    for x, y in loader:
        preds.append(net(x.to(dev)).argmax(1).cpu().numpy())
        gts.append(y.numpy())
    p = np.concatenate(preds)
    g = np.concatenate(gts)
    return float((p == g).mean())


def _to_tensor(img):
    import torchvision.transforms as T
    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])(img)


def eval_multicrop(net, root, dev, size=224, flips=(False, True), bs=8):
    """5-crop（4 角 + 中心）× 翻转，softmax 平均。"""
    net.eval()
    ds = CropSet(root, make_tf(224))
    items = ds.items
    correct = 0
    with torch.no_grad():
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            probs, ys = [], []
            for p, y in chunk:
                img = Image.open(p).convert("RGB")
                r = int(size * 1.15)
                img = img.resize((r, r))
                offs = [(0, 0), (r - size, 0), (0, r - size),
                        (r - size, r - size), ((r - size) // 2, (r - size) // 2)]
                vs = []
                for (ox, oy) in offs:
                    c = img.crop((ox, oy, ox + size, oy + size))
                    for fl in flips:
                        cc = c.transpose(Image.FLIP_LEFT_RIGHT) if fl else c
                        vs.append(_to_tensor(cc))
                x = torch.stack(vs).to(dev)
                probs.append(torch.softmax(net(x).float(), dim=1).mean(0).cpu().numpy())
                ys.append(y)
            probs = np.stack(probs)
            ys = np.array(ys)
            correct += int((probs.argmax(1) == ys).sum())
    return correct / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/tta_adapt.json")
    a = ap.parse_args()

    dev = "npu" if torch.npu.is_available() else "cpu"
    res = {"meta": {"protocol": "超参只在 val 选; test 单次", "device": dev},
           "experiments": {}}
    va_root = os.path.join(a.data, "val")
    te_root = os.path.join(a.data, "test")
    dlv = DataLoader(CropSet(va_root, make_tf(224)), batch_size=64, shuffle=False, num_workers=8)
    dlt = DataLoader(CropSet(te_root, make_tf(224)), batch_size=64, shuffle=False, num_workers=8)

    print("=== baseline ===", flush=True)
    net, _ = load(a.main, dev)
    v0 = evaluate(net, dlv, dev)
    t0 = evaluate(net, dlt, dev)
    print("baseline val=%.4f test=%.4f" % (v0, t0), flush=True)
    res["experiments"]["baseline"] = {"val": round(v0, 4), "test": round(t0, 4)}

    print("=== AdaBN ===", flush=True)
    for nb in [8, 32]:
        net2, _ = load(a.main, dev)
        dl_adapt = DataLoader(CropSet(te_root, make_tf(224)), batch_size=32,
                              shuffle=True, num_workers=8)
        try:
            adabn_adapt(net2, dl_adapt, dev, n_batches=nb)
            v2 = evaluate(net2, dlv, dev)
            t2 = evaluate(net2, dlt, dev)
            print("AdaBN(nb=%d) val=%.4f test=%.4f" % (nb, v2, t2), flush=True)
            res["experiments"]["adabn_%d" % nb] = {"val": round(v2, 4), "test": round(t2, 4)}
        except Exception as e:
            print("AdaBN(nb=%d) FAILED: %s" % (nb, e), flush=True)
            res["experiments"]["adabn_%d" % nb] = {"error": str(e)[:200]}

    print("=== TENT ===", flush=True)
    for lr in [1e-4, 1e-3]:
        net3, _ = load(a.main, dev)
        dl_adapt = DataLoader(CropSet(te_root, make_tf(224)), batch_size=32,
                              shuffle=True, num_workers=8)
        try:
            tent_adapt(net3, dl_adapt, dev, lr=lr, n_batches=32)
            v3 = evaluate(net3, dlv, dev)
            t3 = evaluate(net3, dlt, dev)
            print("TENT(lr=%g) val=%.4f test=%.4f" % (lr, v3, t3), flush=True)
            res["experiments"]["tent_%g" % lr] = {"val": round(v3, 4), "test": round(t3, 4)}
        except Exception as e:
            print("TENT(lr=%g) FAILED: %s" % (lr, e), flush=True)
            res["experiments"]["tent_%g" % lr] = {"error": str(e)[:200]}

    print("=== MultiCrop 5x2 ===", flush=True)
    for size in [224, 288]:
        net4, _ = load(a.main, dev)
        try:
            v4 = eval_multicrop(net4, va_root, dev, size=size)
            t4 = eval_multicrop(net4, te_root, dev, size=size)
            print("5crop@%d val=%.4f test=%.4f" % (size, v4, t4), flush=True)
            res["experiments"]["5crop_%d" % size] = {"val": round(v4, 4), "test": round(t4, 4)}
        except Exception as e:
            print("5crop@%d FAILED: %s" % (size, e), flush=True)
            res["experiments"]["5crop_%d" % size] = {"error": str(e)[:200]}

    json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
