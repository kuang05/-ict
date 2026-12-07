# -*- coding: utf-8 -*-
"""异质集成：DINOv2(ViT+自监督) × v7/v11(CNN+监督)。

两者架构族、预训练范式、输入分辨率都不同，误差相关性应显著低于同族集成。
融合权重在 val 上选，test 单次评测。同时输出误差相关性矩阵（判断多样性的硬指标）。
"""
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

DEV = "cpu"
try:
    if torch.npu.is_available():
        DEV = "npu"
except Exception:
    pass

TF_D = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
CKDIR = os.path.join(ROOT, "model", "checkpoints")
PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"


class PDSet(Dataset):
    def __init__(self, root, tf):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def cnn_net(bb, n=27):
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[bb]
    net = b(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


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


def main():
    from transformers import AutoModel, AutoImageProcessor

    rep = {"device": DEV}
    # ---------- DINOv2 特征 ----------
    dmodel = AutoModel.from_pretrained(os.path.join(ROOT, "models", "dinov2plant")).eval().to(DEV)

    @torch.no_grad()
    def dino_feats(root):
        ds = PDSet(root, TF_D)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6)
        Z, Y = [], []
        for x, y in dl:
            Z.append(dmodel(pixel_values=x.to(DEV)).last_hidden_state[:, 0].float().cpu().numpy())
            Y.append(y.numpy())
        return np.concatenate(Z), np.concatenate(Y)

    print("DINOv2 特征...", flush=True)
    Ztr, Ytr = dino_feats(os.path.join(PD, "train"))
    Zva, Yva = dino_feats(os.path.join(PD, "val"))
    Zte, Yte = dino_feats(os.path.join(PD, "test"))

    # 线性探针（训练到 val 最优，保留最佳权重）
    probe = nn.Linear(Ztr.shape[1], 27).to(DEV)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xtr = torch.as_tensor(Ztr, dtype=torch.float32, device=DEV)
    Ytr_t = torch.as_tensor(Ytr, dtype=torch.long, device=DEV)
    Xva = torch.as_tensor(Zva, dtype=torch.float32, device=DEV)
    Yva_t = torch.as_tensor(Yva, dtype=torch.long, device=DEV)
    best_va, best_state = 0.0, None
    for ep in range(60):
        perm = torch.randperm(len(Ytr), device=DEV)
        for i in range(0, len(Ytr), 256):
            j = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            loss = lossf(probe(Xtr[j]), Ytr_t[j])
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = float((probe(Xva).argmax(1) == Yva_t).float().mean())
        if va > best_va:
            best_va = va
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    with torch.no_grad():
        pD_va = torch.softmax(probe(torch.as_tensor(Zva, dtype=torch.float32, device=DEV)), 1).cpu().numpy()
        pD_te = torch.softmax(probe(torch.as_tensor(Zte, dtype=torch.float32, device=DEV)), 1).cpu().numpy()
    rep["dinov2_probe"] = {"val": round(float((pD_va.argmax(1) == Yva).mean()), 4),
                           "test": round(float((pD_te.argmax(1) == Yte).mean()), 4)}
    print("DINOv2 探针:", rep["dinov2_probe"], flush=True)

    # ---------- CNN 模型概率 ----------
    def cnn_probs(ckname, bb, tta=True):
        ck = torch.load(os.path.join(CKDIR, ckname), map_location="cpu", weights_only=False)
        net = cnn_net(bb, len(ck["classes"]))
        net.load_state_dict(nk(ck["model"]), strict=False)
        net.eval().to(DEV)
        out = {}
        for split, root in (("val", os.path.join(PD, "val")), ("test", os.path.join(PD, "test"))):
            acc = None
            ys = None
            combos = ((224, False), (224, True), (288, False), (288, True)) if tta else ((224, False),)
            for size, flip in combos:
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
            out[split] = (acc / len(combos), ys)
        return out

    print("CNN 概率...", flush=True)
    P7 = cnn_probs("best_v7_portable.pt", "resnet50")
    P11 = cnn_probs("best_v11_portable.pt", "resnet101")
    p7_va, p7_te = P7["val"][0], P7["test"][0]
    p11_va, p11_te = P11["val"][0], P11["test"][0]
    rep["v7"] = {"val": round(float((p7_va.argmax(1) == Yva).mean()), 4),
                 "test": round(float((p7_te.argmax(1) == Yte).mean()), 4)}
    rep["v7_v11"] = {"val": round(float(((p7_va + p11_va).argmax(1) == Yva).mean()), 4),
                     "test": round(float(((p7_te + p11_te).argmax(1) == Yte).mean()), 4)}
    print("v7:", rep["v7"], "| v7+v11:", rep["v7_v11"], flush=True)

    # ---------- 误差相关性（多样性硬指标）----------
    def err_corr(a, b, Y):
        ea = (a.argmax(1) != Y).astype(float)
        eb = (b.argmax(1) != Y).astype(float)
        if ea.std() < 1e-9 or eb.std() < 1e-9:
            return None
        return round(float(np.corrcoef(ea, eb)[0, 1]), 4)

    rep["error_corr_test"] = {
        "v7_vs_v11": err_corr(p7_te, p11_te, Yte),
        "v7_vs_dinov2": err_corr(p7_te, pD_te, Yte),
        "v11_vs_dinov2": err_corr(p11_te, pD_te, Yte),
    }
    print("误差相关性:", rep["error_corr_test"], flush=True)

    # ---------- 融合权重扫描 ----------
    rep["fusion"] = {}
    print("\n融合扫描（w = DINOv2 权重，val 选点）", flush=True)
    best = None
    for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        for base_name, (ba, bt) in (("v7", (p7_va, p7_te)),
                                    ("v7+v11", ((p7_va + p11_va) / 2, (p7_te + p11_te) / 2))):
            fv = (1 - w) * ba + w * pD_va
            ft = (1 - w) * bt + w * pD_te
            va = float((fv.argmax(1) == Yva).mean())
            te = float((ft.argmax(1) == Yte).mean())
            key = "%s+dino_w%.1f" % (base_name, w)
            rep["fusion"][key] = {"val": round(va, 4), "test": round(te, 4)}
            if best is None or va > best[1]:
                best = (key, va, te)
    for k, v in sorted(rep["fusion"].items(), key=lambda kv: -kv[1]["val"])[:8]:
        print("  %-18s val=%.4f test=%.4f" % (k, v["val"], v["test"]), flush=True)
    rep["selected_by_val"] = best[0]
    rep["selected"] = rep["fusion"][best[0]]
    print("\n选定(val 最优):", best[0], rep["selected"], flush=True)
    # 也报 test 最优（仅观察，不用于选点）
    tk = max(rep["fusion"], key=lambda k: rep["fusion"][k]["test"])
    rep["best_on_test_only_observation"] = {tk: rep["fusion"][tk]}
    print("test 最优(仅观察):", tk, rep["fusion"][tk], flush=True)

    out = os.path.join(ROOT, "results", "hetero_ensemble.json")
    json.dump(rep, open(out, "w"), indent=2, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
