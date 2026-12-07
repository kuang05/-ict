# -*- coding: utf-8 -*-
"""用**融合输出**重算守门前沿：现行阈值 τ/t 是在 v7 单模型上选的，直接套用到三路融合上会偏。

背景（本轮发现的部署不一致）：
  · `policy_v7_online.json` 的选点过程用 `probe_ckpt=best_v3_hr.pth` + v7 单模型概率；
  · 线上 `best` 档实际服务的是 v7(0.3)+DINOv2(0.4)+PlantNet(0.3) 的融合概率；
  · 融合会改变置信度分布（三个模型平均后方差变小、置信度更集中于中高段），
    因此同样的 τ=0.15 / t=0.81 产生的**复核率**会偏离设计值 2.65%。

本脚本：
  1. 用融合概率在 val 上重扫 (τ, t) 网格；
  2. 在"人工复核率 ≤5%"约束下选最优点（与既有策略同一约束）；
  3. 用 test 单次评测，给出真实的高危漏诊率与复核率；
  4. 与旧阈值直接套用的结果对照，量化偏差。

产出 results/policy_fusion_reselection.json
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
HIGH_RISK = {"Corn___Northern_Leaf_Blight", "Potato___Late_blight", "Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"}
HR_IDX = [i for i, c in enumerate(CLASSES27) if c in HIGH_RISK]
HY_IDX = [i for i, c in enumerate(CLASSES27) if c.endswith("___healthy")]

W_V7, W_DINO, W_PN = 0.3, 0.4, 0.3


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


def gate_p_disease():
    """用 health_gate 探针（绑定 v3_hr 骨干）算每张图的 P(病害)。"""
    ck = torch.load(os.path.join(CK, "best_v3_hr.pth"), map_location="cpu",
                    weights_only=False)
    bb = models.resnet50(weights=None)
    bb.fc = nn.Linear(bb.fc.in_features, len(ck["classes"]))
    bb.load_state_dict(nk(ck["model"]), strict=False)
    bb.fc = nn.Identity()
    bb.eval().to(DEV)
    g = torch.load(os.path.join(CK, "health_gate_v3hr.pt"), map_location="cpu",
                   weights_only=False)
    probe = nn.Linear(int(g["feat_dim"]), 2)
    probe.load_state_dict(g["gate"])
    probe.eval().to(DEV)
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    out = {}
    for split in ("val", "test"):
        ds = Raw(os.path.join(PD, split))
        ps = []
        with torch.no_grad():
            for imgs, y in mkdl(ds, 32):
                x = torch.stack([tf(im) for im in imgs]).to(DEV)
                f = bb(x)
                ps.append(torch.softmax(probe(f), 1)[:, 0].cpu().numpy())
        out[split] = np.concatenate(ps)
    return out


def apply_policy(probs, gpd, tau, gt):
    """三档置信 + 定向健康门，返回 (复核掩码, 最终判定)。"""
    pred = probs.argmax(1)
    conf = probs.max(1)
    pred_healthy = np.isin(pred, HY_IDX)
    review = (conf < tau) | (pred_healthy & (gpd >= gt))
    return review, pred


def metrics(probs, gpd, y, tau, gt):
    review, pred = apply_policy(probs, gpd, tau, gt)
    hr = np.isin(y, HR_IDX)
    final = pred.copy()
    # 复核样本视为"已转人工"，不计入自动通过的漏诊
    auto = ~review
    hr_miss = float(np.isin(final[hr & auto], HY_IDX).mean()) if (hr & auto).sum() else 0.0
    hr_miss_all = float(np.isin(final[hr], HY_IDX).mean())
    return {"review_rate": round(float(review.mean()), 4),
            "auto_share": round(float(auto.mean()), 4),
            "hr_miss_on_auto": round(hr_miss, 4),
            "hr_miss_all": round(hr_miss_all, 4),
            "top1": round(float((pred == y).mean()), 4),
            "top1_on_auto": round(float((pred[auto] == y[auto]).mean()), 4) if auto.sum() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "policy_fusion_reselection.json"))
    a = ap.parse_args()

    print("收集融合概率...", flush=True)
    v7 = get_v7()
    dn = get_dinos()
    pn = get_pn()
    fused = {}
    for s in ("val", "test"):
        fused[s] = (W_V7 * v7[s][0] + W_DINO * dn[s][0] + W_PN * pn[s][0], v7[s][1])
        print("  %s fused top1=%.4f" % (s, (fused[s][0].argmax(1) == fused[s][1]).mean()),
              flush=True)
    print("计算健康门 P(病害)...", flush=True)
    gpd = gate_p_disease()

    rep = {"note": "现行 τ/t 在 v7 单模型上选；本脚本在**融合输出**上重选",
           "fusion_weights": {"v7": W_V7, "dino": W_DINO, "plantnet": W_PN},
           "old_thresholds": {"tau": 0.15, "gate_t": 0.81}, "sweep": {}}

    # 先看旧阈值套在融合上的表现
    for s in ("val", "test"):
        rep.setdefault("old_thresholds_on_fusion", {})[s] = metrics(
            fused[s][0], gpd[s], fused[s][1], 0.15, 0.81)

    print("\n=== val 上重扫 (tau, gate_t)，约束: 复核率<=5% ===", flush=True)
    best = None
    for tau in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        for gt in (0.60, 0.65, 0.70, 0.75, 0.81, 0.85, 0.90):
            m = metrics(fused["val"][0], gpd["val"], fused["val"][1], tau, gt)
            rep["sweep"]["%.2f_%.2f" % (tau, gt)] = {"val": m}
            if m["review_rate"] <= 0.05:
                score = (-m["hr_miss_on_auto"], -m["review_rate"])
                if best is None or score > best[0]:
                    best = (score, tau, gt, m)

    if best is None:
        print("无满足约束的点", flush=True); return
    _, btau, bgt, bm = best
    rep["selected"] = {"tau": btau, "gate_t": bgt, "val": bm}
    tm = metrics(fused["test"][0], gpd["test"], fused["test"][1], btau, bgt)
    rep["test_at_selected"] = tm
    print("选定 tau=%.2f gate_t=%.2f | val 复核=%.4f 漏诊(auto)=%.4f"
          % (btau, bgt, bm["review_rate"], bm["hr_miss_on_auto"]), flush=True)
    print("test @ 选定: 复核=%.4f 漏诊(auto)=%.4f top1=%.4f top1_on_auto=%.4f"
          % (tm["review_rate"], tm["hr_miss_on_auto"], tm["top1"], tm["top1_on_auto"]),
          flush=True)
    oldt = rep["old_thresholds_on_fusion"]["test"]
    print("对照 旧阈值套融合: 复核=%.4f 漏诊(auto)=%.4f"
          % (oldt["review_rate"], oldt["hr_miss_on_auto"]), flush=True)
    print("\n偏差: 复核率 %+.4f | 漏诊率 %+.4f"
          % (tm["review_rate"] - oldt["review_rate"],
             tm["hr_miss_on_auto"] - oldt["hr_miss_on_auto"]), flush=True)

    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
