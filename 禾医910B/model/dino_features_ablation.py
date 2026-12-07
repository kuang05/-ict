# -*- coding: utf-8 -*-
"""DINOv2 特征工程：逐层/多层融合 + 池化策略，找最优特征提取方式。

当前只用 last_hidden_state[:,0]（末层 CLS）。但病害识别依赖**局部纹理**，
末层 CLS 偏语义、可能损失细节。本实验系统地比对：

  A. 不同层的 CLS（layer 6/9/12）
  B. 不同层的 mean-pool（对 patch token 取平均，保留纹理统计）
  C. CLS + patch-mean 拼接
  D. 多尺度输入（224 与 448，后者更适合细粒度）

每种表示都训一个线性探针，按 val 选最佳，test 单次评测。
用法：python model/dino_features_ablation.py --model-dir models/plantnet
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


def _load_backbone(mdir):
    """优先 transformers；若是 timm 格式（config 没有 model_type）则走 timm。

    PlantNet 的权重是 timm 格式（architecture: vit_base_patch14_reg4_dinov2），
    transformers 的 AutoModel 不认识它——必须用 timm.create_model 加载。
    """
    cfgp = os.path.join(mdir, "config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    if cfg.get("model_type") or cfg.get("architectures"):
        from transformers import AutoModel
        bb = AutoModel.from_pretrained(mdir).eval().to(DEV)
        c = bb.config
        return bb, getattr(c, "num_hidden_layers", 12), getattr(c, "hidden_size", 768),             getattr(c, "patch_size", 14)
    import timm
    arch = cfg.get("architecture") or "vit_base_patch14_reg4_dinov2"
    ncls = int(cfg.get("num_classes") or 0)
    print("  timm arch:", arch, "num_classes:", ncls, flush=True)
    bb = timm.create_model(arch, pretrained=False, num_classes=ncls)
    from safetensors.torch import load_file
    sd = load_file(os.path.join(mdir, "model.safetensors"))
    miss, unexp = bb.load_state_dict(sd, strict=False)
    print("  load: missing=%d unexpected=%d" % (len(miss), len(unexp)), flush=True)
    bb = bb.eval().to(DEV)
    return bb, len(bb.blocks), bb.embed_dim, bb.patch_embed.patch_size[0]


def _is_timm(bb):
    return not hasattr(bb, "config")


@torch.no_grad()
def extract_multi(bb, root, size, layers=(6, 9, 12), bs=32):
    """返回 {name: ndarray}，含各层 CLS / patch-mean / 拼接。

    两种后端的取层方式不同：
      · transformers：forward(output_hidden_states=True) 直接给 tuple；
      · timm：forward 不返回中间层，用 forward hook 在指定 block 上抓输出。
    """
    ds = PDSet(root, size)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=6)
    acc = {}
    Y = []
    timm_mode = _is_timm(bb)
    grabbed = {}
    handles = []
    if timm_mode:
        nblk = len(bb.blocks)
        pick = sorted({min(L, nblk - 1) for L in layers})
        # 用固定 key 预先建槽：hook 里只做赋值，绝不在遍历中增删字典
        # （之前 grabbed.clear() + hook 写入并发触发 "dictionary changed size during iteration"）
        for bi in pick:
            grabbed[bi + 1] = None

            def mk(bi_, store=grabbed):
                def hook(mod, inp, out):
                    store[bi_ + 1] = out
                return hook
            handles.append(bb.blocks[bi].register_forward_hook(mk(bi)))
        pick_map = {L: min(L, nblk - 1) + 1 for L in layers}
    try:
        for x, y in dl:
            if timm_mode:
                bb(x.to(DEV))
                hs = {L: grabbed[pick_map[L]] for L in layers
                      if grabbed.get(pick_map[L]) is not None}
            else:
                out = bb(pixel_values=x.to(DEV), output_hidden_states=True)
                n = len(out.hidden_states) - 1
                hs = {L: out.hidden_states[min(L, n)] for L in layers}
            for L in layers:
                if L not in hs:
                    continue
                h = hs[L].float()
                acc.setdefault(f"cls{L}", []).append(h[:, 0].cpu().numpy())
                acc.setdefault(f"pmean{L}", []).append(h[:, 1:].mean(1).cpu().numpy())
            Y.append(y.numpy())
    finally:
        for h in handles:
            h.remove()
    Y = np.concatenate(Y)
    for L in layers:
        if f"cls{L}" not in acc:
            continue
        a = np.concatenate(acc[f"cls{L}"])
        b = np.concatenate(acc[f"pmean{L}"])
        acc[f"cls{L}"] = a
        acc[f"pmean{L}"] = b
        acc[f"cls{pmean_n(L)}"] = np.concatenate([a, b], axis=1)
    return acc, Y


def pmean_n(L):
    return f"{L}+pm"


def fit_probe(Ztr, Ytr, Zva, Yva, Zte, Yte, epochs=60, lr=1e-3):
    D = Ztr.shape[1]
    probe = nn.Linear(D, len(CLASSES27)).to(DEV)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-4)
    lf = nn.CrossEntropyLoss()
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
    Xte = torch.as_tensor(Zte, dtype=torch.float32, device=DEV)
    Yte_t = torch.as_tensor(Yte, dtype=torch.long, device=DEV)
    best_va, best_te = 0.0, 0.0
    for ep in range(epochs):
        perm = torch.randperm(len(Ytr), device=DEV)
        for i in range(0, len(Ytr), 256):
            j = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            lf(probe(Xtr[j]), Ytr_t[j]).backward()
            opt.step()
        with torch.no_grad():
            va = float((probe(Xva).argmax(1) == Yva_t).float().mean())
        if va > best_va:
            best_va = va
            with torch.no_grad():
                best_te = float((probe(Xte).argmax(1) == Yte_t).float().mean())
    return best_va, best_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models", "dinov2plant"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "dino_feat_ablation.json"))
    ap.add_argument("--sizes", default="224")
    a = ap.parse_args()

    bb, nlayers, hidden, patch = _load_backbone(a.model_dir)
    print("model:", os.path.basename(a.model_dir), "| layers:", nlayers,
          "| hidden:", hidden, "| patch:", patch, flush=True)

    layers = tuple(sorted({max(1, nlayers // 2), max(1, nlayers * 3 // 4), nlayers}))
    rep = {"model": os.path.basename(a.model_dir), "n_layers": nlayers,
           "hidden": hidden, "patch": patch, "layers_tested": list(layers),
           "sizes": {}, "best": None}
    best = None

    for size in [int(s) for s in a.sizes.split(",")]:
        print("\n=== input size %d ===" % size, flush=True)
        Atr, Ytr = extract_multi(bb, os.path.join(PD, "train"), size, layers)
        Ava, Yva = extract_multi(bb, os.path.join(PD, "val"), size, layers)
        Ate, Yte = extract_multi(bb, os.path.join(PD, "test"), size, layers)
        for key in list(Atr.keys()):   # 必须先取快照：循环体里要 del Atr[key]
            va, te = fit_probe(Atr[key], Ytr, Ava[key], Yva, Ate[key], Yte)
            tag = "s%d_%s" % (size, key)
            rep["sizes"][tag] = {"val": round(va, 4), "test": round(te, 4),
                                 "dim": int(Atr[key].shape[1])}
            print("  %-10s dim=%-4d val=%.4f test=%.4f"
                  % (key, Atr[key].shape[1], va, te), flush=True)
            if best is None or va > best[1]:
                best = (tag, va, te)
            # 省显存
            del Atr[key], Ava[key], Ate[key]

    rep["best"] = {"tag": best[0], "val": round(best[1], 4), "test": round(best[2], 4)}
    print("\nBEST:", rep["best"], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
