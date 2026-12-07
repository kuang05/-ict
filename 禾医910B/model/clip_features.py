# -*- coding: utf-8 -*-
"""CLIP 特征：第四种模型族（语言-图像对比预训练），项目从未试过。

已有三族：
  · ResNet50（ImageNet 监督）
  · DINOv2-small（自监督，ViT）
  · PlantNet ViT-B（植物专用自监督）
CLIP 是**图文对比**预训练，其特征空间与前三者不同源，理论上误差相关性会更低。

两种用法：
  A. 零样本：用「a photo of {class} leaf with {disease}」的文本原型做分类（无需训练）
  B. 特征 + 线性探针：取 image encoder 的 CLS（与 DINOv2 同法）

测 A 看零样本能力，测 B 看特征质量，再与现有三路融合比较。
"""
import argparse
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
MDIR = os.path.join(ROOT, "models", "clip")
SIZE = 224

# 27 类 → 自然语言描述
CROP_CN = {}
DESC = {}


def build_prompts():
    """为 27 类生成文本提示。用英文（CLIP 英文更强），保留病害学名关键词。"""
    out = {}
    for c in CLASSES27:
        crop, _, dis = c.partition("___")
        crop = crop.replace("_", " ").replace(",", "")
        d = dis.replace("_", " ")
        if d.lower() == "healthy":
            out[c] = "a close-up photo of a healthy %s leaf" % crop
        else:
            out[c] = "a close-up photo of a %s leaf with %s disease" % (crop, d)
    return out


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
            transforms.Normalize([0.48145466, 0.4578275, 0.40821073],
                                 [0.26862954, 0.26130258, 0.27577711]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def load_clip():
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(MDIR).eval().to(DEV)
    p = CLIPProcessor.from_pretrained(MDIR)
    return m, p


@torch.no_grad()
def image_feats(model, root, bs=32):
    dl = DataLoader(S(root), batch_size=bs, shuffle=False, num_workers=6)
    Z, Y = [], []
    for x, y in dl:
        f = model.get_image_features(pixel_values=x.to(DEV))
        f = f / f.norm(dim=-1, keepdim=True)
        Z.append(f.float().cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Z), np.concatenate(Y)


@torch.no_grad()
def text_feats(model, proc, prompts):
    toks = proc(text=prompts, return_tensors="pt", padding=True, truncation=True)
    t = model.get_text_features(**{k: v.to(DEV) for k, v in toks.items()})
    t = t / t.norm(dim=-1, keepdim=True)
    return t.float().cpu().numpy()


def fit_probe(Ztr, Ytr, Zva, Yva, Zte, Yte, seeds=(0, 1, 2), epochs=60):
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
                bv, bst = va, {k: v.detach().clone() for k, v in pr.state_dict().items()}
        pr.load_state_dict(bst)
        with torch.no_grad():
            pv = torch.softmax(pr(Xva), 1).cpu().numpy()
            pt = torch.softmax(pr(Xte), 1).cpu().numpy()
        out.append({"val": bv, "pv": pv, "pt": pt})
    return out


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "clip_features.json"))
    a = ap.parse_args()

    model, proc = load_clip()
    prompts_map = build_prompts()
    names = [prompts_map[c] for c in CLASSES27]
    T = text_feats(model, proc, names)
    print("CLIP 加载完成 | text proto:", T.shape, "| logit_scale:",
          float(model.logit_scale.exp()), flush=True)

    rep = {"model": "openai/clip-vit-base-patch32", "size": SIZE,
           "protocol": "官方 split；零样本用文本原型；探针只用 train", "results": {}}

    Ztr, Ytr = image_feats(model, os.path.join(PD, "train"))
    Zva, Yva = image_feats(model, os.path.join(PD, "val"))
    Zte, Yte = image_feats(model, os.path.join(PD, "test"))
    print("feat dim:", Ztr.shape[1], flush=True)

    # A. 零样本
    scale = float(model.logit_scale.exp())
    zs_va = (Zva @ T.T) * scale
    zs_te = (Zte @ T.T) * scale
    rep["results"]["zero_shot"] = {"val": round(acc(zs_va, Yva), 4),
                                   "test": round(acc(zs_te, Yte), 4)}
    print("零样本: val=%.4f test=%.4f" %
          (rep["results"]["zero_shot"]["val"], rep["results"]["zero_shot"]["test"]),
          flush=True)

    # B. 线性探针（3 种子）
    ps = fit_probe(Ztr, Ytr, Zva, Yva, Zte, Yte)
    pv = np.mean([p["pv"] for p in ps], 0)
    pt = np.mean([p["pt"] for p in ps], 0)
    rep["results"]["linear_probe"] = {"val": round(acc(pv, Yva), 4),
                                      "test": round(acc(pt, Yte), 4),
                                      "seeds_val": [round(p["val"], 4) for p in ps]}
    print("线性探针: val=%.4f test=%.4f" %
          (rep["results"]["linear_probe"]["val"], rep["results"]["linear_probe"]["test"]),
          flush=True)

    np.savez_compressed(os.path.join(ROOT, "results", "_clip_probs.npz"),
                        pv=pv, pt=pt, yv=Yva, yt=Yte,
                        zs_va=zs_va, zs_te=zs_te)
    rep["note"] = "概率已存 results/_clip_probs.npz，供融合实验使用"
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
