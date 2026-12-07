# -*- coding: utf-8 -*-
"""OOD 阈值在真实田间数据上重扫：找检测率 vs 已知类误拒的可用工作点。

背景（results/ood_field_banana_cauliflower.json）：
  0.40 阈值下，真实田间未知作物（香蕉/花椰菜）只检出 26.5%；
  而 PlantVillage 同域未知类在同样阈值下检出 89.5% —— 说明**同域 OOD 严重高估真实能力**。
  根因：真实田间未知类的相似度分布（mean 0.438）与已知类 p5（0.450）几乎重叠，
  而 PV 未知类是 0.152，分离度完全不同。

本脚本重扫阈值，给出"检测率 vs 已知类误拒率"的完整权衡表，
让阈值选择有据可依（此前 0.40 是在 PV 同域数据上选的，不适用于真实田间）。
"""
import argparse
import glob
import io
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
from eval_v3 import CropSet, make_tf  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

CK = os.path.join(ROOT, "model", "checkpoints")
HOME = os.path.expanduser("~")
PD = os.environ.get("PD_DATA", os.path.join(HOME, "work", "data")) + "/pd_v3"


def build_net(bb, n):
    from torchvision import models
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[bb]
    net = b(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


def norm_keys(sd):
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


@torch.no_grad()
def sims_of_bytes(net, C, blobs, bs=32):
    TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(blobs), bs):
        xs = []
        for b in blobs[i:i + bs]:
            try:
                img = Image.open(io.BytesIO(b)).convert("RGB")
                xs.append(TF(img))
            except Exception:
                continue
        if not xs:
            continue
        x = torch.stack(xs).to(DEV)
        z = net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(
            net.maxpool(net.relu(net.bn1(net.conv1(x))))))))).flatten(1)
        z = z.float().cpu().numpy()
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        out.append((C @ z.T).max(0))
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def sims_of_dir(net, C, root):
    dl = DataLoader(CropSet(root, make_tf(224)), batch_size=64, shuffle=False, num_workers=6)
    out = []
    for x, y in dl:
        x = x.to(DEV)
        z = net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(
            net.maxpool(net.relu(net.bn1(net.conv1(x))))))))).flatten(1)
        z = z.float().cpu().numpy()
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        out.append((C @ z.T).max(0))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ood_threshold_field_sweep.json"))
    a = ap.parse_args()

    ck = torch.load(os.path.join(CK, "best_v7_portable.pt"), map_location="cpu",
                    weights_only=False)
    net = build_net("resnet50", len(ck["classes"]))
    net.load_state_dict(norm_keys(ck["model"]), strict=False)
    net.eval().to(DEV)
    d = np.load(os.path.join(CK, "class_centers_v7.npz"), allow_pickle=True)
    C = d["centers"].astype(np.float32)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)

    # 已知类：pd_v3 test
    id_sims = sims_of_dir(net, C, os.path.join(PD, "test"))
    print("已知 test n=%d mean_sim=%.4f" % (len(id_sims), id_sims.mean()), flush=True)

    # 未知类：真实田间（香蕉/花椰菜）
    fs = sorted(glob.glob(os.path.join(HOME, "work", "data", "hf_field", "train-*.parquet")))
    from collections import Counter
    quota, blobs = Counter(), []
    for f in fs:
        t = pq.read_table(f, columns=["image", "label_name"])
        for img, nm in zip(t.column("image").to_pylist(), t.column("label_name").to_pylist()):
            if quota[nm] >= a.per_class:
                continue
            blobs.append(img["bytes"] if isinstance(img, dict) else img)
            quota[nm] += 1
        if sum(quota.values()) >= a.per_class * len(quota) and len(quota) >= 13:
            if len(blobs) >= a.per_class * 13:
                break
    ood_sims = sims_of_bytes(net, C, blobs)
    print("真实田间未知 n=%d mean_sim=%.4f" % (len(ood_sims), ood_sims.mean()), flush=True)

    rep = {"known_test": {"n": int(len(id_sims)), "mean": round(float(id_sims.mean()), 4),
                          "p5": round(float(np.percentile(id_sims, 5)), 4),
                          "p1": round(float(np.percentile(id_sims, 1)), 4)},
           "ood_field": {"n": int(len(ood_sims)), "mean": round(float(ood_sims.mean()), 4),
                         "p50": round(float(np.percentile(ood_sims, 50)), 4),
                         "p95": round(float(np.percentile(ood_sims, 95)), 4)},
           "sweep": {}}
    print("\nthr   | OOD检出 已知误拒", flush=True)
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        det = float((ood_sims < thr).mean())
        rej = float((id_sims < thr).mean())
        rep["sweep"][f"{thr:.2f}"] = {"ood_detect": round(det, 4), "id_reject": round(rej, 4)}
        print("%.2f  | %.3f    %.3f" % (thr, det, rej), flush=True)

    # 选点：在已知误拒 <= 10% 的约束下最大化检测率
    best = None
    for k, v in rep["sweep"].items():
        if v["id_reject"] <= 0.10 and (best is None or v["ood_detect"] > best[1]):
            best = (k, v["ood_detect"], v["id_reject"])
    rep["selected_under_10pct_reject"] = {"thr": best[0], "ood_detect": best[1],
                                          "id_reject": best[2]} if best else None
    print("\n在已知误拒≤10% 约束下: thr=%s, OOD检出=%.3f, 已知误拒=%.3f" %
          (best[0], best[1], best[2]) if best else "无可行点", flush=True)
    json.dump(rep, open(a.out, "w"), encoding="utf-8", indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
