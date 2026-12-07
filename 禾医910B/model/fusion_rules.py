# -*- coding: utf-8 -*-
"""融合规则消融：算术平均之外的三类标准融合法。

现有交付用的是**算术平均**（0.2*v7 + 0.4*dino + 0.4*pn9），test 72.35%。
但集成学习中还有三种标准融合规则，本项目从未试过：

  A. 算术平均（baseline）
  B. 几何平均 (prod p_i^w_i，归一化) —— 对"共同认可"的类更敏感，抑制单成员极端自信
  C. 对数概率加权和（= 几何平均的概率形式，但可在 log 域加温度 T）
  D. 排名融合 RRF（只用秩，不用分数）—— 对概率标定差异免疫
  E. 取最大值 (max) 与中位数 (median)

关键：这些规则对"成员概率标定差异"的敏感度不同。
v7/v11 是真 softmax，DINOv2/PlantNet 的线性探针概率往往过度自信——
几何平均和 RRF 理论上更稳健。

协议：权重仍只在 val 选（对每种规则各自搜一遍），test 单次评测。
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
from torchvision import models, transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
CK = os.path.join(ROOT, "model", "checkpoints")
NCLS = len(CLASSES27)
EPS = 1e-9


class Raw(Dataset):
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

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return Image.open(p).convert("RGB"), y


def mkdl(ds, bs):
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4,
                      collate_fn=lambda b: ([x[0] for x in b], [x[1] for x in b]))


def nk(sd):
    o = {}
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
        o[k] = v
    return o


def get_v7():
    ck = torch.load(os.path.join(CK, "best_v7_portable.pt"), map_location="cpu",
                    weights_only=False)
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(ck["classes"]))
    net.load_state_dict(nk(ck["model"]), strict=False)
    net.eval().to(DEV)
    out = {}
    for split in ("val", "test"):
        acc = None
        ys = None
        for size, flip in ((224, False), (224, True), (288, False), (288, True)):
            dl = DataLoader(CropSet(os.path.join(PD, split), make_tf(size, flip)),
                            batch_size=64, shuffle=False, num_workers=6)
            ps, yy = [], []
            with torch.no_grad():
                for x, y in dl:
                    ps.append(torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy())
                    yy.append(y.numpy())
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            ys = np.concatenate(yy)
        out[split] = (acc / 4.0, ys)
    return out


def get_dinos():
    from transformers import AutoModel
    d = np.load(os.path.join(CK, "dinov2_probe.npz"), allow_pickle=True)
    W = torch.as_tensor(d["weight"], dtype=torch.float32, device=DEV)
    B = torch.as_tensor(d["bias"], dtype=torch.float32, device=DEV)
    bb = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2plant")).eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    out = {}
    for split in ("val", "test"):
        ds = Raw(os.path.join(PD, split))
        ps, ys = [], []
        with torch.no_grad():
            for imgs, y in mkdl(ds, 32):
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                z = bb(pixel_values=x).last_hidden_state[:, 0]
                ps.append(torch.softmax(z @ W.T + B, 1).cpu().numpy())
                ys.append(np.array(y))
        out[split] = (np.concatenate(ps), np.concatenate(ys))
    return out


def get_pn():
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(ROOT, "models", "plantnet",
                                              "model.safetensors")), strict=False)
    bb.eval().to(DEV)
    d = np.load(os.path.join(CK, "plantnet9_probe.npz"), allow_pickle=True)
    W = torch.as_tensor(d["weight"], dtype=torch.float32, device=DEV)
    B = torch.as_tensor(d["bias"], dtype=torch.float32, device=DEV)
    L = int(d["layer"][0])
    S = int(d["size"][0])
    tf = transforms.Compose([transforms.Resize(int(S * 1.15)), transforms.CenterCrop(S),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    store = {}
    bi = min(L, len(bb.blocks) - 1)

    def hook(m, i, o):
        store["h"] = o
    hd = bb.blocks[bi].register_forward_hook(hook)
    out = {}
    try:
        for split in ("val", "test"):
            ds = Raw(os.path.join(PD, split))
            ps, ys = [], []
            with torch.no_grad():
                for imgs, y in mkdl(ds, 12):
                    x = torch.stack([tf(im) for im in imgs]).to(DEV)
                    store.clear()
                    bb(x)
                    t = store["h"][:, 1:].float().mean(1)
                    per = [torch.softmax(t @ W[i].T + B[i], 1).cpu().numpy()
                           for i in range(W.shape[0])]
                    ps.append(np.mean(per, 0))
                    ys.append(np.array(y))
            out[split] = (np.concatenate(ps), np.concatenate(ys))
    finally:
        hd.remove()
    return out


# ---------------- 融合规则 ----------------
def fuse(rule, ps, ws, T=1.0):
    """ps: list of (N,C) probs; ws: list of weights。返回 (N,C) 分数。"""
    if rule == "arith":
        return sum(w * p for w, p in zip(ws, ps))
    if rule == "geom":
        logp = sum(w * np.log(np.maximum(p, EPS)) for w, p in zip(ws, ps))
        e = np.exp(logp)
        return e / np.maximum(e.sum(1, keepdims=True), EPS)
    if rule == "logT":
        # 温度缩放后的 log 概率加权和（T<1 锐化，T>1 平滑）
        logp = sum(w * np.log(np.maximum(p, EPS)) for w, p in zip(ws, ps)) / T
        e = np.exp(logp - logp.max(1, keepdims=True))
        return e / np.maximum(e.sum(1, keepdims=True), EPS)
    if rule == "rrf":
        N, C = ps[0].shape
        sc = np.zeros((N, C))
        for w, p in zip(ws, ps):
            order = np.argsort(-p, axis=1)
            for r in range(C):
                sc[np.arange(N), order[:, r]] += w / (60.0 + r + 1)
        return sc
    if rule == "max":
        return np.max(np.stack(ps) * np.array(ws)[:, None, None], axis=0)
    if rule == "median":
        return np.median(np.stack(ps), axis=0)
    raise ValueError(rule)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fusion_rules.json"))
    a = ap.parse_args()

    print("收集三成员概率...", flush=True)
    mem = {"v7": get_v7(), "dinos": get_dinos(), "pn9": get_pn()}
    names = list(mem)
    Yva = mem["v7"]["val"][1]
    Yte = mem["v7"]["test"][1]
    Pva = [mem[n]["val"][0] for n in names]
    Pte = [mem[n]["test"][0] for n in names]
    for n in names:
        print("  %-6s val=%.4f test=%.4f" % (n, acc(mem[n]["val"][0], Yva),
                                             acc(mem[n]["test"][0], Yte)), flush=True)

    rep = {"members": {n: {"val": round(acc(mem[n]["val"][0], Yva), 4),
                           "test": round(acc(mem[n]["test"][0], Yte), 4)} for n in names},
           "rules": {}}
    steps = 10
    combos = [tuple(c) for c in itertools.product(range(steps + 1), repeat=3)
              if sum(c) == steps]

    for rule in ("arith", "geom", "logT", "rrf", "max", "median"):
        Tgrid = [1.0] if rule != "logT" else [0.5, 0.75, 1.0, 1.5, 2.0]
        best = None
        for T in Tgrid:
            for c in combos:
                w = [x / steps for x in c]
                fv = fuse(rule, Pva, w, T)
                va = acc(fv, Yva)
                if best is None or va > best[1]:
                    best = (w, va, T)
        fv = fuse(rule, Pva, best[0], best[2])
        ft = fuse(rule, Pte, best[0], best[2])
        key = rule + (("(T=%.2f)" % best[2]) if rule == "logT" else "")
        rep["rules"][key] = {"weights": [round(x, 1) for x in best[0]],
                             "val": round(acc(fv, Yva), 4),
                             "test": round(acc(ft, Yte), 4)}
        print("  %-12s w=%s val=%.4f test=%.4f" %
              (key, [round(x, 1) for x in best[0]], acc(fv, Yva), acc(ft, Yte)), flush=True)

    # 固定现行权重 0.2/0.4/0.4 的跨规则对照（不重新选权重）
    fix = [0.2, 0.4, 0.4]
    rep["fixed_weights_0.2_0.4_0.4"] = {}
    for rule in ("arith", "geom", "rrf"):
        fv = fuse(rule, Pva, fix)
        ft = fuse(rule, Pte, fix)
        rep["fixed_weights_0.2_0.4_0.4"][rule] = {"val": round(acc(fv, Yva), 4),
                                                  "test": round(acc(ft, Yte), 4)}
        print("  [fixed] %-6s val=%.4f test=%.4f" % (rule, acc(fv, Yva), acc(ft, Yte)),
              flush=True)

    best_rule = max(rep["rules"].items(), key=lambda kv: kv[1]["val"])
    rep["selected_by_val"] = {"rule": best_rule[0], **best_rule[1]}
    print("\nval 选定:", best_rule[0], best_rule[1], flush=True)
    print("对照 现行算术平均 0.2/0.4/0.4: test 0.7235", flush=True)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
