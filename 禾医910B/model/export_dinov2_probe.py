# -*- coding: utf-8 -*-
"""导出 DINOv2 线性探针为独立小文件（384x27，可直接随仓分发）。

为什么单独导出：app 侧只需"主干输出 CLS 特征 → 一个 Linear"，把探针固化成
`dinov2_probe.npz`（约 42KB）后，加载逻辑不依赖整份 HF checkpoint 的类注册，
也便于与 v7 的概率按权重融合出去。

训练方式（results/hetero_ensemble.json）：
  冻结 DINOv2-small 主干 → CLS(384) → Linear(27)，仅在 pd_v3 train 上训练，
  按 val 选最佳 epoch（best val 74.04%）。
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

TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PDSet(Dataset):
    def __init__(self, root, tf, ci):
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), ci[c]))
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models", "dinov2plant"))
    ap.add_argument("--out", default=os.path.join(ROOT, "model", "checkpoints", "dinov2_probe.npz"))
    a = ap.parse_args()

    from transformers import AutoModel
    dev = "cpu"
    try:
        if torch.npu.is_available():
            dev = "npu"
    except Exception:
        pass
    bb = AutoModel.from_pretrained(a.model_dir).eval().to(dev)
    D = bb.config.hidden_size
    ci = {c: i for i, c in enumerate(CLASSES27)}

    @torch.no_grad()
    def feats(root):
        ds = PDSet(root, TF, ci)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6)
        Z, Y = [], []
        for x, y in dl:
            Z.append(bb(pixel_values=x.to(dev)).last_hidden_state[:, 0].float().cpu().numpy())
            Y.append(y.numpy())
        return np.concatenate(Z), np.concatenate(Y)

    print("extract...", flush=True)
    Ztr, Ytr = feats(os.path.join(a.pd, "train"))
    Zva, Yva = feats(os.path.join(a.pd, "val"))
    Zte, Yte = feats(os.path.join(a.pd, "test"))

    probe = nn.Linear(D, len(CLASSES27)).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=dev)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=dev)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=dev)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=dev)
    Xte = torch.as_tensor(Zte, dtype=torch.float32, device=dev)
    Yte_t = torch.as_tensor(Yte, dtype=torch.long, device=dev)

    best_va, best_state, best_ep = 0.0, None, 0
    for ep in range(60):
        perm = torch.randperm(len(Ytr), device=dev)
        for i in range(0, len(Ytr), 256):
            j = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            loss = lossf(probe(Xtr[j]), Ytr_t[j])
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = float((probe(Xva).argmax(1) == Yva_t).float().mean())
        if va > best_va:
            best_va, best_ep = va, ep + 1
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}

    probe.load_state_dict(best_state)
    with torch.no_grad():
        te = float((probe(Xte).argmax(1) == Yte_t).float().mean())
    w = probe.weight.detach().cpu().numpy().astype(np.float32)
    b = probe.bias.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(a.out, weight=w, bias=b, classes=np.array(CLASSES27),
                        feat_dim=np.array([D]), val_acc=np.array([best_va]),
                        test_acc=np.array([te]), best_ep=np.array([best_ep]))
    sz = os.path.getsize(a.out)
    print("saved %s (%.1f KB) | val=%.4f test=%.4f ep=%d"
          % (a.out, sz / 1024, best_va, te, best_ep), flush=True)
    json.dump({"probe": os.path.basename(a.out), "feat_dim": int(D),
               "val": round(best_va, 4), "test": round(te, 4), "best_ep": best_ep,
               "size_kb": round(sz / 1024, 1),
               "protocol": "frozen DINOv2-small CLS -> Linear(27), trained on pd_v3 train only"},
              open(os.path.join(ROOT, "results", "dinov2_probe.json"), "w"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
