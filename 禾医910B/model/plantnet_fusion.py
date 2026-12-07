# -*- coding: utf-8 -*-
"""PlantNet 最优特征（layer9 patch-mean）× v7 融合 + 多成员组合搜索。

关键发现（results/ablation_plantnet.json）：
  PlantNet@518 的第 9 层 patch-mean 单特征 test 71.02%，
  比末层 CLS（63.05%）高 8pp —— 病害是**局部纹理**问题，patch 统计比语义 CLS 更对口。

本脚本：
  1. 用 pmean9 训线性探针（多种子，取稳定值）
  2. 与 v7 / DINOv2-small / 三者组合做融合搜索
  3. 全部按 val 选点、test 单次评测，并跑 3 种子验证稳健性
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
CKDIR = os.path.join(ROOT, "model", "checkpoints")


class PDSet(Dataset):
    def __init__(self, root, size):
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
            transforms.Resize(int(size * 1.15)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def load_timm(mdir):
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(mdir, "config.json")))
    arch = cfg.get("architecture")
    bb = timm.create_model(arch, pretrained=False, num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(mdir, "model.safetensors")), strict=False)
    return bb.eval().to(DEV), len(bb.blocks)


@torch.no_grad()
def plantnet_feats(bb, nblk, root, size, layer, mode="pmean", bs=24):
    """取指定层的 patch-mean 或 CLS。用 hook 抓 block 输出。"""
    grabbed = {}
    bi = min(layer, nblk - 1)

    def hook(mod, inp, out):
        grabbed["h"] = out

    h = bb.blocks[bi].register_forward_hook(hook)
    try:
        ds = PDSet(root, size)
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=6)
        Z, Y = [], []
        for x, y in dl:
            bb(x.to(DEV))
            t = grabbed["h"].float()
            v = t[:, 1:].mean(1) if mode == "pmean" else t[:, 0]
            Z.append(v.cpu().numpy())
            Y.append(y.numpy())
        return np.concatenate(Z), np.concatenate(Y)
    finally:
        h.remove()


def fit_probe_multi(Ztr, Ytr, Zva, Yva, Zte, Yte, seeds=(0, 1, 2), epochs=60):
    """多种子训练，返回每个种子的 val/test 概率（用于融合）。"""
    outs = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        pr = nn.Linear(Ztr.shape[1], len(CLASSES27)).to(DEV)
        opt = torch.optim.AdamW(pr.parameters(), lr=1e-3, weight_decay=1e-4)
        lf = nn.CrossEntropyLoss()
        Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
        Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
        Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
        Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
        Xte = torch.as_tensor(Zte, dtype=torch.float32, device=DEV)
        Yte_t = torch.as_tensor(Yte, dtype=torch.long, device=DEV)
        best_va, bstate = 0.0, None
        for ep in range(epochs):
            perm = torch.randperm(len(Ytr), device=DEV)
            for i in range(0, len(Ytr), 256):
                j = perm[i:i + 256]
                opt.zero_grad(set_to_none=True)
                lf(pr(Xtr[j]), Ytr_t[j]).backward()
                opt.step()
            with torch.no_grad():
                va = float((pr(Xva).argmax(1) == Yva_t).float().mean())
            if va > best_va:
                best_va = va
                bstate = {k: v.detach().clone() for k, v in pr.state_dict().items()}
        pr.load_state_dict(bstate)
        with torch.no_grad():
            pv = torch.softmax(pr(Xva), 1).cpu().numpy()
            pt = torch.softmax(pr(Xte), 1).cpu().numpy()
        outs.append({"seed": sd, "val_acc": round(best_va, 4),
                     "pv": pv, "pt": pt})
    return outs


def cnn_probs(ckname, bbname):
    ck = torch.load(os.path.join(CKDIR, ckname), map_location="cpu", weights_only=False)
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[bbname]
    net = b(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(ck["classes"]))
    sd = {}
    for k, v in ck["model"].items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            p = nm + ".0.0."
            if k.startswith(p):
                k = nm + ".0." + k[len(p):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        sd[k] = v
    net.load_state_dict(sd, strict=False)
    net.eval().to(DEV)
    out = {}
    for split, root in (("val", os.path.join(PD, "val")), ("test", os.path.join(PD, "test"))):
        acc = None
        ys = None
        for size, flip in ((224, False), (224, True), (288, False), (288, True)):
            dl = DataLoader(CropSet(root, make_tf(size, flip)), batch_size=64,
                            shuffle=False, num_workers=6)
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


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=9)
    ap.add_argument("--size", type=int, default=518)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "plantnet_fusion.json"))
    a = ap.parse_args()

    rep = {"device": DEV, "plantnet_layer": a.layer, "input_size": a.size}

    print("PlantNet 特征...", flush=True)
    bb, nblk = load_timm(os.path.join(ROOT, "models", "plantnet"))
    Ztr, Ytr = plantnet_feats(bb, nblk, os.path.join(PD, "train"), a.size, a.layer)
    Zva, Yva = plantnet_feats(bb, nblk, os.path.join(PD, "val"), a.size, a.layer)
    Zte, Yte = plantnet_feats(bb, nblk, os.path.join(PD, "test"), a.size, a.layer)
    print("  feat dim:", Ztr.shape[1], flush=True)
    del bb

    print("训练探针（3 种子）...", flush=True)
    probes = fit_probe_multi(Ztr, Ytr, Zva, Yva, Zte, Yte)
    rep["plantnet_probe"] = [{"seed": p["seed"], "val": p["val_acc"],
                              "test": round(acc(p["pt"], Yte), 4)} for p in probes]
    print("  ", rep["plantnet_probe"], flush=True)

    print("CNN 概率...", flush=True)
    v7 = cnn_probs("best_v7_portable.pt", "resnet50")
    v11 = cnn_probs("best_v11_portable.pt", "resnet101")
    rep["v7"] = {"val": round(acc(v7["val"][0], Yva), 4), "test": round(acc(v7["test"][0], Yte), 4)}

    # DINOv2-small 探针（已有导出）
    dp = os.path.join(CKDIR, "dinov2_probe.npz")
    dino_pv = dino_pt = None
    if os.path.exists(dp):
        from transformers import AutoModel
        d = np.load(dp, allow_pickle=True)
        dB = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2plant")).eval().to(DEV)
        W = torch.as_tensor(d["weight"], dtype=torch.float32, device=DEV)
        B = torch.as_tensor(d["bias"], dtype=torch.float32, device=DEV)
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                 transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

        class DS2(Dataset):
            def __init__(s, root):
                s.ci = {c: i for i, c in enumerate(CLASSES27)}
                s.items = []
                for c in sorted(os.listdir(root)):
                    dd = os.path.join(root, c)
                    if not os.path.isdir(dd) or c not in s.ci:
                        continue
                    for f in sorted(os.listdir(dd)):
                        if f.lower().endswith((".jpg", ".jpeg", ".png")):
                            s.items.append((os.path.join(dd, f), s.ci[c]))

            def __len__(s):
                return len(s.items)

            def __getitem__(s, i):
                p, y = s.items[i]
                return tf(Image.open(p).convert("RGB")), y

        def dino_p(root):
            dl = DataLoader(DS2(root), batch_size=64, shuffle=False, num_workers=6)
            ps, ys = [], []
            with torch.no_grad():
                for x, y in dl:
                    z = dB(pixel_values=x.to(DEV)).last_hidden_state[:, 0]
                    ps.append(torch.softmax(z @ W.T + B, 1).cpu().numpy())
                    ys.append(y.numpy())
            return np.concatenate(ps), np.concatenate(ys)

        dino_pv, _ = dino_p(os.path.join(PD, "val"))
        dino_pt, _ = dino_p(os.path.join(PD, "test"))
        rep["dinov2_small_probe"] = {"val": round(acc(dino_pv, Yva), 4),
                                     "test": round(acc(dino_pt, Yte), 4)}
        print("  dinov2_probe:", rep["dinov2_small_probe"], flush=True)

    # ---------- 融合搜索 ----------
    members = {"v7": (v7["val"][0], v7["test"][0])}
    if dino_pv is not None:
        members["dino"] = (dino_pv, dino_pt)
    # 用 3 个 PlantNet 探针的均值作为一个成员（更稳）
    pn_va = np.mean([p["pv"] for p in probes], axis=0)
    pn_te = np.mean([p["pt"] for p in probes], axis=0)
    members["plantnet9"] = (pn_va, pn_te)
    # 也提供各单种子，用于看方差
    rep["members"] = {k: {"val": round(acc(v[0], Yva), 4), "test": round(acc(v[1], Yte), 4)}
                      for k, v in members.items()}

    print("\n融合搜索（val 选点）", flush=True)
    rep["fusion"] = {}
    best = None
    names = list(members)
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            # 权重网格（1 元时只有单模型）
            ws = [(1.0,)] if len(combo) == 1 else [
                w for w in itertools.product([0.2, 0.4, 0.6, 0.8], repeat=len(combo))
                if abs(sum(w) - 1.0) < 1e-6]
            for w in ws:
                fv = sum(wi * members[c][0] for wi, c in zip(w, combo))
                ft = sum(wi * members[c][1] for wi, c in zip(w, combo))
                va, te = acc(fv, Yva), acc(ft, Yte)
                key = "+".join("%s%.1f" % (c, wi) for wi, c in zip(w, combo))
                rep["fusion"][key] = {"val": round(va, 4), "test": round(te, 4)}
                if best is None or va > best[1]:
                    best = (key, va, te)
    for k, v in sorted(rep["fusion"].items(), key=lambda kv: -kv[1]["val"])[:10]:
        print("  %-28s val=%.4f test=%.4f" % (k, v["val"], v["test"]), flush=True)
    rep["selected_by_val"] = best[0]
    rep["selected"] = rep["fusion"][best[0]]
    print("\nval 选定:", best[0], rep["selected"], flush=True)
    tk = max(rep["fusion"], key=lambda k: rep["fusion"][k]["test"])
    rep["best_on_test_observation"] = {tk: rep["fusion"][tk]}
    print("test 最优(仅观察):", tk, rep["fusion"][tk], flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
