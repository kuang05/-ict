# -*- coding: utf-8 -*-
"""PlantNet 层间加权融合：layer7 / layer9 / layer10 加权（非维度翻倍拼接）。

背景（docs/11 §十四）：
  · 单层 pmean9 test 71.02%，末层 CLS 仅 63.05%；
  · 2 层**拼接**（cls9+pm，1536 维）test 反而降到 68.81% —— 维度翻倍在 6.7k 样本下学不动。

本脚本换一种组合方式：**先各自训探针，再在概率层加权**（维度不变，只是多几个 27 维分布）。
  对每层 L ∈ {6,7,8,9,10,11,12}：
    特征 = patch-mean(L)  →  线性探针  →  p_L (27 维概率)
  然后搜索 sum(w_L * p_L) 的权重，w 只在 val 上选，test 单次评测。
这样既保留多层的互补信息，又不增加单探针的输入维度。

产出：results/plantnet_layer_fusion.json（含逐层单探针精度 + 权重搜索结果）
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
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
            transforms.Resize(int(SIZE * 1.15)),
            transforms.CenterCrop(SIZE),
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
def multi_layer_feats(bb, nblk, root, layers):
    """一次前向同时抓多层 patch-mean（统一 key，顺序固定）。"""
    store = {}
    handles = []
    layer_to_blk = {L: min(L, nblk - 1) for L in layers}
    for bi in sorted(set(layer_to_blk.values())):
        def mk(bi_):
            def hook(mod, inp, out):
                store[bi_] = out
            return hook
        handles.append(bb.blocks[bi].register_forward_hook(mk(bi)))
    try:
        dl = DataLoader(S(root), batch_size=24, shuffle=False, num_workers=6)
        acc = {L: [] for L in layers}
        Y = []
        for x, y in dl:
            store.clear()
            bb(x.to(DEV))
            for L in layers:
                h = store[layer_to_blk[L]]
                acc[L].append(h[:, 1:].float().mean(1).cpu().numpy())
            Y.append(y.numpy())
        return {L: np.concatenate(v) for L, v in acc.items()}, np.concatenate(Y)
    finally:
        for h in handles:
            h.remove()


def fit_probe(Ztr, Ytr, Zva, Yva, Zte, Yte, seeds=(0, 1, 2), epochs=60):
    """多种子训练并返回每个种子的 val/test 概率。"""
    out = []
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
    Xte = torch.as_tensor(Zte, dtype=torch.float32, device=DEV)
    for sd in seeds:
        torch.manual_seed(sd)
        pr = nn.Linear(Ztr.shape[1], len(CLASSES27)).to(DEV)
        opt = torch.optim.AdamW(pr.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.CrossEntropyLoss()
        bv, bst = 0.0, None
        for ep in range(epochs):
            perm = torch.randperm(len(Ytr), device=DEV)
            for i in range(0, len(Ytr), 256):
                j = perm[i:i + 256]
                opt.zero_grad(set_to_none=True)
                lf(pr(Xtr[j]), Ytr_t[j]).backward()
                opt.step()
            with torch.no_grad():
                va = float((pr(Xva).argmax(1) == Yva_t).float().mean())
            if va > bv:
                bv = va
                bst = {k: v.detach().clone() for k, v in pr.state_dict().items()}
        pr.load_state_dict(bst)
        with torch.no_grad():
            pv = torch.softmax(pr(Xva), 1).cpu().numpy()
            pt = torch.softmax(pr(Xte), 1).cpu().numpy()
        out.append({"seed": sd, "val": round(bv, 4), "pv": pv, "pt": pt})
    return out


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="7,9,10")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "plantnet_layer_fusion.json"))
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    print("PlantNet 多层特征（layers=%s）..." % layers, flush=True)
    bb, nblk = load_pn()
    Ftr, Ytr = multi_layer_feats(bb, nblk, os.path.join(PD, "train"), layers)
    Fva, Yva = multi_layer_feats(bb, nblk, os.path.join(PD, "val"), layers)
    Fte, Yte = multi_layer_feats(bb, nblk, os.path.join(PD, "test"), layers)
    del bb
    torch.npu.empty_cache() if hasattr(torch, "npu") else None

    rep = {"layers": layers, "input_size": SIZE, "per_layer": {}, "weights": None}
    probs = {}
    print("\n=== 逐层单探针（3 种子均值）===", flush=True)
    for L in layers:
        ps = fit_probe(Ftr[L], Ytr, Fva[L], Yva, Fte[L], Yte)
        pv = np.mean([p["pv"] for p in ps], 0)
        pt = np.mean([p["pt"] for p in ps], 0)
        probs[L] = (pv, pt)
        rep["per_layer"][str(L)] = {
            "val": round(acc(pv, Yva), 4), "test": round(acc(pt, Yte), 4),
            "seeds_val": [p["val"] for p in ps]}
        print("  layer%-2d val=%.4f test=%.4f" %
              (L, acc(pv, Yva), acc(pt, Yte)), flush=True)

    # ---------- 层间加权搜索（权重步长 0.1，和为 1）----------
    print("\n=== 层间加权搜索（权重只在 val 选）===", flush=True)
    grid = []
    steps = 10
    for combo in itertools.product(range(steps + 1), repeat=len(layers)):
        if sum(combo) != steps:
            continue
        grid.append([c / steps for c in combo])
    print("  权重组合数:", len(grid), flush=True)

    best = None
    rows = []
    for w in grid:
        fv = sum(wi * probs[L][0] for wi, L in zip(w, layers))
        ft = sum(wi * probs[L][1] for wi, L in zip(w, layers))
        va, te = acc(fv, Yva), acc(ft, Yte)
        key = "+".join("%.1f*L%s" % (wi, L) for wi, L in zip(w, layers))
        rows.append((key, va, te, w))
        if best is None or va > best[1]:
            best = (key, va, te, w)
    rows.sort(key=lambda r: -r[1])
    print("  val top-8:", flush=True)
    for key, va, te, _ in rows[:8]:
        print("    %-30s val=%.4f test=%.4f" % (key, va, te), flush=True)
    tk = max(rows, key=lambda r: r[2])
    print("  test 最优(仅观察): %s val=%.4f test=%.4f" % (tk[0], tk[1], tk[2]), flush=True)

    rep["weights"] = {"selected_by_val": best[0], "val": round(best[1], 4),
                      "test": round(best[2], 4), "w": best[3]}
    rep["best_on_test_observation"] = {"key": tk[0], "val": round(tk[1], 4),
                                       "test": round(tk[2], 4)}
    rep["top_by_val"] = [{"key": k, "val": round(v, 4), "test": round(t, 4)}
                         for k, v, t, _ in rows[:12]]

    # 对照：单层最优 / 等权平均
    eq = sum(probs[L][0] for L in layers) / len(layers), \
         sum(probs[L][1] for L in layers) / len(layers)
    rep["equal_weight"] = {"val": round(acc(eq[0], Yva), 4), "test": round(acc(eq[1], Yte), 4)}
    print("\n  等权平均: val=%.4f test=%.4f" % (acc(eq[0], Yva), acc(eq[1], Yte)), flush=True)
    print("  单层最优: test=%.4f" % max(rep["per_layer"][str(L)]["test"] for L in layers), flush=True)

    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
