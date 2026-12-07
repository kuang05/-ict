# -*- coding: utf-8 -*-
"""DINOv2-Large（304M, 1024-dim, 24 layers）特征消融 + 融合。

与 §十四 的 PlantNet(ViT-B, 768-dim, 12 layers) 对比：
  · 参数 3.5 倍，特征 1024 维，层数翻倍；
  · 该权重是在 40 类植物病害上 LoRA 微调过的 DINOv2-Large（非纯自监督）。

沿用 §十四 得出的结论：**中间层 patch-mean 优于末层 CLS**。这里扫 layer
{12, 16, 20, 24} 的 patch-mean，各自训 3 种子线性探针，再与现有成员融合。
权重只在 val 选，test 单次评测。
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
_BS = 6
MDIR = os.path.join(ROOT, "models", "dinov2L")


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


def load_dinov2L():
    from transformers import Dinov2Config, Dinov2Model
    from safetensors.torch import load_file
    sd = load_file(os.path.join(MDIR, "model.safetensors"))
    bk = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    cfg = Dinov2Config(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                       intermediate_size=4096, patch_size=14, image_size=SIZE,
                       num_register_tokens=0, layerscale_value=1.0, use_swiglu_ffn=False,
                       hidden_act="gelu", layer_norm_eps=1e-6,
                       )
    m = Dinov2Model(cfg)
    miss, unexp = m.load_state_dict(bk, strict=False)
    assert not miss and not unexp, (len(miss), len(unexp))
    return m.eval().to(DEV)


@torch.no_grad()
def feats_at(bb, root, layers, bs=None):
    bs = bs or _BS
    dl = DataLoader(S(root), batch_size=bs, shuffle=False, num_workers=4)
    acc = {L: [] for L in layers}
    Y = []
    for x, y in dl:
        out = bb(pixel_values=x.to(DEV), output_hidden_states=True)
        hs = out.hidden_states            # (emb, L1..L24)
        n = len(hs) - 1
        for L in layers:
            h = hs[min(L, n)].float()
            acc[L].append(h[:, 1:].mean(1).cpu().numpy())
        Y.append(y.numpy())
    return {L: np.concatenate(v) for L, v in acc.items()}, np.concatenate(Y)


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
    ap.add_argument("--layers", default="12,16,20,24")
    ap.add_argument("--size", type=int, default=518)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "dinov2L_ablation.json"))
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    global SIZE
    SIZE = a.size
    _BS = a.bs

    print("DINOv2-Large 特征（layers=%s, size=%d, bs=%d）..." % (layers, SIZE, _BS), flush=True)
    bb = load_dinov2L()
    Ftr, Ytr = feats_at(bb, os.path.join(PD, "train"), layers)
    Fva, Yva = feats_at(bb, os.path.join(PD, "val"), layers)
    Fte, Yte = feats_at(bb, os.path.join(PD, "test"), layers)
    del bb

    rep = {"model": "dinov2-large-plant-disease", "params_M": 304.4,
           "hidden": 1024, "n_layers": 24, "size": SIZE,
           "per_layer": {}, "probs": {}}
    print("\n=== 逐层 patch-mean（3 种子）===", flush=True)
    probs = {}
    for L in layers:
        ps = fit_probe(Ftr[L], Ytr, Fva[L], Yva, Fte[L], Yte)
        pv = np.mean([p["pv"] for p in ps], 0)
        pt = np.mean([p["pt"] for p in ps], 0)
        probs[L] = (pv, pt)
        rep["per_layer"][str(L)] = {"val": round(acc(pv, Yva), 4),
                                    "test": round(acc(pt, Yte), 4),
                                    "seeds_val": [round(p["val"], 4) for p in ps]}
        print("  layer%-2d val=%.4f test=%.4f" % (L, acc(pv, Yva), acc(pt, Yte)), flush=True)
        # 存概率供后续融合
        np.savez_compressed(os.path.join("/tmp", "d2L_L%d.npz" % L), pv=pv, pt=pt)

    best = max(rep["per_layer"].items(), key=lambda kv: kv[1]["val"])
    rep["best_by_val"] = {"layer": best[0], **best[1]}
    best_t = max(rep["per_layer"].items(), key=lambda kv: kv[1]["test"])
    rep["best_by_test_observation"] = {"layer": best_t[0], **best_t[1]}
    print("\n  val 最优: layer%s (val=%.4f test=%.4f)" %
          (best[0], best[1]["val"], best[1]["test"]), flush=True)
    print("  test 最优: layer%s (test=%.4f)" % (best_t[0], best_t[1]["test"]), flush=True)
    print("  对照 PlantNet9: val 76.14% / test 71.46%", flush=True)

    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
