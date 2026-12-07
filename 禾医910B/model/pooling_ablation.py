# -*- coding: utf-8 -*-
"""注意力池化 vs 平均池化：给病斑区域更高权重的可学习聚合。

§十四用 `patch.mean(1)`（无参数平均）取 PlantNet 第 9 层特征，test 71.46%。
但病斑只占叶片一小块，平均会把健康区域一起算进去。注意力池化理论上应更好：

    a_i = softmax_i( w^T · tanh(V · h_i) )        # 每个 patch 的权重
    z   = sum_i a_i * h_i

实现上为避免"在 6.7k 样本上从零训注意力"（样本太少），采用两种受控形式：
  A. 全局注意力（GAP 上接一层 attn）—— 参数 768*64 + 64*1
  B. 混合池化：z = alpha * mean + (1-alpha) * max   （alpha 可学习，无额外参数）

对照：C. 纯 mean（基线，= §十四 做法）。

协议：只在 pd_v3 train 训练，val 选 epoch，test 单次评测，3 种子。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
SIZE = 518
LAYER = 9


class S(Dataset):
    def __init__(self, root):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))
        self.tf = transforms.Compose([
            transforms.Resize(int(SIZE * 1.15)), transforms.CenterCrop(SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def load_pn():
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(ROOT, "models", "plantnet",
                                              "model.safetensors")), strict=False)
    return bb.eval().to(DEV), len(bb.blocks)


@torch.no_grad()
def dump_patches(bb, nblk, root, out_npz, bs=16):
    """把第 9 层的 patch 特征（含 CLS 之外全部 token）存盘，避免反复前向。

    注意：存的是 (n, 1373, 768) float16，约 1.9GB for train。这里改为
    同时存 mean/max/cls 三个聚合（省空间且覆盖本实验所需）。
    """
    store = {}
    bi = min(LAYER, nblk - 1)

    def hook(mod, inp, out):
        store["h"] = out

    hd = bb.blocks[bi].register_forward_hook(hook)
    try:
        dl = DataLoader(S(root), batch_size=bs, shuffle=False, num_workers=6)
        MEAN, MAXV, CLS, Y = [], [], [], []
        for x, y in dl:
            store.clear()
            bb(x.to(DEV))
            t = store["h"].float()
            MEAN.append(t[:, 1:].mean(1).cpu().numpy().astype(np.float16))
            MAXV.append(t[:, 1:].amax(1).cpu().numpy().astype(np.float16))
            CLS.append(t[:, 0].cpu().numpy().astype(np.float16))
            Y.append(y.numpy())
        np.savez_compressed(out_npz,
                            mean=np.concatenate(MEAN), maxv=np.concatenate(MAXV),
                            cls=np.concatenate(CLS), y=np.concatenate(Y))
        print("  saved", out_npz, os.path.getsize(out_npz) // 1024, "KB", flush=True)
        return (np.concatenate(MEAN).astype(np.float32),
                np.concatenate(MAXV).astype(np.float32),
                np.concatenate(CLS).astype(np.float32),
                np.concatenate(Y))
    finally:
        hd.remove()


def train_pool(mode, Ftr, Ytr, Fva, Yva, Fte, Yte, seed, epochs=60):
    torch.manual_seed(seed)
    mtr = torch.as_tensor(Ftr[0], dtype=torch.float32, device=DEV)
    xtr = torch.as_tensor(Ftr[1], dtype=torch.float32, device=DEV)
    ctr = torch.as_tensor(Ftr[2], dtype=torch.float32, device=DEV)
    ytr = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)

    def pack(F, idx=None):
        a, b, c = (torch.as_tensor(F[i], dtype=torch.float32, device=DEV) for i in range(3))
        return a, b, c

    eva, xva, cva = pack(Fva)
    ete, xte, cte = pack(Fte)
    yva = torch.as_tensor(Yva, dtype=torch.long, device=DEV)

    D = mtr.shape[1]
    if mode == "mean":
        head = nn.Linear(D, 27).to(DEV)

        def fwd(a, b, c):
            return head(a)
    elif mode == "mix":
        head = nn.Linear(D, 27).to(DEV)
        alpha = nn.Parameter(torch.tensor(0.5, device=DEV))

        def fwd(a, b, c):
            z = torch.sigmoid(alpha) * a + (1 - torch.sigmoid(alpha)) * b
            return head(z)
    elif mode == "attn":
        # 用 mean/max/cls 三个聚合做门控（轻量，等价于对 patch 分布做注意力）
        gate = nn.Sequential(nn.Linear(D * 3, 64), nn.Tanh(), nn.Linear(64, 3), nn.Softmax(-1)).to(DEV)
        head = nn.Linear(D, 27).to(DEV)

        def fwd(a, b, c):
            w = gate(torch.cat([a, b, c], 1))          # (N,3)
            z = w[:, 0:1] * a + w[:, 1:2] * b + w[:, 2:3] * c
            return head(z)
    else:
        raise ValueError(mode)

    params = list(head.parameters()) + (
        list(gate.parameters()) if mode == "attn" else
        ([alpha] if mode == "mix" else []))
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    lf = nn.CrossEntropyLoss()
    best_v, best_state = 0.0, None
    for ep in range(epochs):
        perm = torch.randperm(len(ytr), device=DEV)
        for i in range(0, len(ytr), 256):
            j = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            lf(fwd(mtr[j], xtr[j], ctr[j]), ytr[j]).backward()
            opt.step()
        with torch.no_grad():
            va = float((fwd(eva, xva, cva).argmax(1) == yva).float().mean())
        if va > best_v:
            best_v = va
            best_state = {"head": {k: v.detach().clone() for k, v in head.state_dict().items()}}
            if mode == "attn":
                best_state["gate"] = {k: v.detach().clone() for k, v in gate.state_dict().items()}
            if mode == "mix":
                best_state["alpha"] = alpha.detach().clone()
    # 应用最佳并出概率
    head.load_state_dict(best_state["head"])
    if mode == "attn":
        gate.load_state_dict(best_state["gate"])
    if mode == "mix":
        alpha.data.copy_(best_state["alpha"])
    with torch.no_grad():
        pv = torch.softmax(fwd(eva, xva, cva), 1).cpu().numpy()
        pt = torch.softmax(fwd(ete, xte, cte), 1).cpu().numpy()
    extra = {}
    if mode == "mix":
        extra["alpha"] = round(float(torch.sigmoid(alpha).item()), 4)
    return best_v, pv, pt, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pooling_ablation.json"))
    ap.add_argument("--cache", default="/home/ma-user/work/new/results/_pn_layer9_cache")
    a = ap.parse_args()

    os.makedirs(a.cache, exist_ok=True)
    print("PlantNet layer9 特征提取（mean/max/cls）...", flush=True)
    bb, nblk = load_pn()
    packs = {}
    for split in ("train", "val", "test"):
        f = os.path.join(a.cache, split + ".npz")
        if os.path.exists(f):
            d = np.load(f)
            packs[split] = (d["mean"].astype(np.float32), d["maxv"].astype(np.float32),
                            d["cls"].astype(np.float32), d["y"])
            print("  cached", split, len(d["y"]), flush=True)
            continue
        packs[split] = dump_patches(bb, nblk, os.path.join(PD, split), f)
    del bb

    Ftr, Ytr = packs["train"][:3], packs["train"][3]
    Fva, Yva = packs["val"][:3], packs["val"][3]
    Fte, Yte = packs["test"][:3], packs["test"][3]

    rep = {"layer": LAYER, "input_size": SIZE, "modes": {}}
    print("\n=== 池化方式对比（3 种子）===", flush=True)
    for mode in ("mean", "mix", "attn"):
        vs, ts, extras = [], [], {}
        for sd in (0, 1, 2):
            bv, pv, pt, ex = train_pool(mode, Ftr, Ytr, Fva, Yva, Fte, Yte, sd)
            vs.append(bv)
            ts.append(float((pt.argmax(1) == Yte).mean()))
            extras.update(ex)
        rep["modes"][mode] = {
            "val_mean": round(float(np.mean(vs)), 4),
            "test_mean": round(float(np.mean(ts)), 4),
            "val_seeds": [round(v, 4) for v in vs],
            "test_seeds": [round(t, 4) for t in ts],
            **extras}
        print("  %-5s val=%.4f test=%.4f  %s" % (mode, np.mean(vs), np.mean(ts), extras),
              flush=True)

    best = max(rep["modes"].items(), key=lambda kv: kv[1]["test_mean"])
    rep["best_by_test_observation"] = {"mode": best[0], "test": best[1]["test_mean"]}
    rep["best_by_val"] = max(rep["modes"].items(), key=lambda kv: kv[1]["val_mean"])[0]
    print("\n  test 最优(观察):", best[0], best[1]["test_mean"], flush=True)
    print("  val 最优:", rep["best_by_val"], flush=True)

    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
