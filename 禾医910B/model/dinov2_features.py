# -*- coding: utf-8 -*-
"""DINOv2 特征质量测试：冻结骨干 + 线性探针 / kNN，在 PlantDoc 跨域上评估。

为什么这样测：DINOv2 现成分类头是 PlantVillage 同域训练的（零样本 38.27%），
但它作为**自监督基础模型**的价值在特征本身。标准做法是：
  冻结 DINOv2 骨干 → 提取 CLS 特征 → 只用目标域 train 训练线性探针。
与 v7 的端到端微调相比，这能判断"DINOv2 特征是否天生更适合跨域"。

同时跑 kNN（无需训练），作为特征线性可分性的纯指标。
"""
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

DEV = "cpu"
try:
    if torch.npu.is_available():
        DEV = "npu"
except Exception:
    pass

TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TF_AUG = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PDSet(Dataset):
    def __init__(self, root, tf, cls_index):
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in cls_index:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), cls_index[c]))
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def main():
    from transformers import AutoModel

    data = os.environ.get("PD_DATA", "/home/ma-user/work/data")
    root_pd = os.path.join(data, "pd_v3")
    model_dir = os.path.join(ROOT, "models", "dinov2plant")
    cls_index = {c: i for i, c in enumerate(CLASSES27)}

    print("device:", DEV, flush=True)
    backbone = AutoModel.from_pretrained(model_dir).eval().to(DEV)
    feat_dim = backbone.config.hidden_size
    print("DINOv2 hidden_size:", feat_dim, flush=True)

    @torch.no_grad()
    def extract(root, tf, bs=64):
        ds = PDSet(root, tf, cls_index)
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=6)
        Z, Y = [], []
        for x, y in dl:
            out = backbone(pixel_values=x.to(DEV))
            z = out.last_hidden_state[:, 0]          # CLS token
            Z.append(z.float().cpu().numpy())
            Y.append(y.numpy())
        print("  extracted", root, len(ds), flush=True)
        return np.concatenate(Z), np.concatenate(Y)

    print("提取特征...", flush=True)
    Ztr, Ytr = extract(os.path.join(root_pd, "train"), TF)
    Zva, Yva = extract(os.path.join(root_pd, "val"), TF)
    Zte, Yte = extract(os.path.join(root_pd, "test"), TF)

    def l2n(a):
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)

    rep = {"model": "dinov2-small (frozen backbone)", "feat_dim": feat_dim,
           "n": {"train": len(Ytr), "val": len(Yva), "test": len(Yte)}, "device": DEV}

    # ---------- kNN（无训练）----------
    Ztrn, Zvan, Zten = l2n(Ztr), l2n(Zva), l2n(Zte)
    for name, Zx, Yx in (("val", Zvan, Yva), ("test", Zten, Yte)):
        sims = Zx @ Ztrn.T                      # (N, 6720)
        idx = sims.argmax(1)
        pred = Ytr[idx]
        rep["knn_" + name] = round(float((pred == Yx).mean()), 4)
        print("kNN %s top1=%.4f" % (name, rep["knn_" + name]), flush=True)

    # ---------- 线性探针 ----------
    probe = nn.Linear(feat_dim, len(CLASSES27)).to(DEV)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
    Xte = torch.as_tensor(Zte, dtype=torch.float32, device=DEV)
    Yte_t = torch.as_tensor(Yte, dtype=torch.long, device=DEV)
    n, bs, best = len(Ytr), 256, 0.0
    for ep in range(60):
        perm = torch.randperm(n, device=DEV)
        tot = nb = 0
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = lossf(probe(Xtr[j]), Ytr_t[j])
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        with torch.no_grad():
            va = float((probe(Xva).argmax(1) == Yva_t).float().mean())
        if va > best:
            best = va
            with torch.no_grad():
                te = float((probe(Xte).argmax(1) == Yte_t).float().mean())
            rep["probe_best"] = {"val": round(best, 4), "test": round(te, 4), "ep": ep + 1}
        if (ep + 1) % 10 == 0:
            print("probe ep%02d loss=%.4f val=%.4f (best=%.4f)" % (ep + 1, tot / nb, va, best),
                  flush=True)

    out = os.path.join(ROOT, "results", "dinov2_features.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
