# -*- coding: utf-8 -*-
"""真实田间 OOD 独立验证：用香蕉/花椰菜（13 类，完全不在 27/33 类范围内）测 OOD 拒识。

为什么这个验证重要：
  · 项目此前只用 PlantVillage 中"不在 27 类"的类做 OOD 验证（同域风格，89.5% 检出）；
  · 这套 hf_field（Saon110/bd-crop-vegetable）是**真实田间拍摄**的香蕉与花椰菜病害，
    作物完全不在模型支持范围 —— 这才是线上真实会遇到的"拍了别的作物"场景；
  · 86,472 张从未进入过训练或任何评测。

同时做两件事：
  A. OOD 拒识率：这些图应被判为 "unknown"（max_center_sim < 0.40）
  B. 若被强行分类，看它错到什么程度（论证"强行作答会造成多大危害"）

产出：results/ood_field_banana_cauliflower.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
from eval_v3 import CLASSES27  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

CK = os.path.join(ROOT, "model", "checkpoints")
HOME = os.path.expanduser("~")
FIELDS = [os.path.join(HOME, "work", "data", "hf_field"),
          os.path.join(HOME, "data", "hf_field")]


def find_parquets():
    for d in FIELDS:
        fs = sorted(glob.glob(os.path.join(d, "train-*.parquet")))
        if fs:
            return fs
    return []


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60, help="每类抽多少张")
    ap.add_argument("--max-classes", type=int, default=13)
    ap.add_argument("--out", default=os.path.join(ROOT, "results",
                                                  "ood_field_banana_cauliflower.json"))
    a = ap.parse_args()

    files = find_parquets()
    if not files:
        print("未找到 hf_field parquet"); return
    print("parquets:", len(files), flush=True)

    # 收集样本（流式，每类配额）
    from collections import Counter
    quota = Counter()
    samples = []
    for f in files:
        t = pq.read_table(f, columns=["image", "label_name"])
        imgs = t.column("image").to_pylist()
        names = t.column("label_name").to_pylist()
        for img, nm in zip(imgs, names):
            if quota[nm] >= a.per_class:
                continue
            if len(quota) >= a.max_classes and quota[nm] == 0:
                continue
            b = img["bytes"] if isinstance(img, dict) else img
            samples.append((b, nm))
            quota[nm] += 1
        if len(samples) >= a.per_class * a.max_classes:
            break
    print("采样:", len(samples), "| 类别:", len(quota), flush=True)

    # 加载 v7 + 类中心（OOD 判据）
    ck = torch.load(os.path.join(CK, "best_v7_portable.pt"), map_location="cpu",
                    weights_only=False)
    net = build_net("resnet50", len(ck["classes"]))
    net.load_state_dict(norm_keys(ck["model"]), strict=False)
    net.eval().to(DEV)

    d = np.load(os.path.join(CK, "class_centers_v7.npz"), allow_pickle=True)
    C = d["centers"].astype(np.float32)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)

    from torchvision import transforms
    TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406],
                                                  [0.229, 0.224, 0.225])])
    THR = 0.40

    rows = []
    per_cls = {}
    for b, nm in samples:
        try:
            img = Image.open(__import__("io").BytesIO(b)).convert("RGB")
        except Exception:
            continue
        x = TF(img).unsqueeze(0).to(DEV)
        with torch.no_grad():
            probs = torch.softmax(net(x)[0], dim=0)
            z = net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(
                net.maxpool(net.relu(net.bn1(net.conv1(x))))))))).flatten(1)
            z = z.float().cpu().numpy()[0]
        z = z / (np.linalg.norm(z) + 1e-9)
        sim = float((C @ z).max())
        top_i = int(probs.argmax())
        rec = {"label": nm, "pred": ck["classes"][top_i],
               "conf": round(float(probs[top_i]), 4),
               "max_center_sim": round(sim, 4),
               "unknown": bool(sim < THR)}
        rows.append(rec)
        pc = per_cls.setdefault(nm, {"n": 0, "unknown": 0, "confs": []})
        pc["n"] += 1
        pc["unknown"] += int(rec["unknown"])
        pc["confs"].append(rec["conf"])

    n = len(rows)
    unk = sum(r["unknown"] for r in rows)
    high_conf = [r for r in rows if r["conf"] >= 0.78]
    rep = {
        "dataset": "Saon110/bd-crop-vegetable-plant-disease-dataset (train shards)",
        "note": "香蕉/花椰菜 13 类，完全不在 27 类支持范围；真实田间拍摄；从未参与训练或评测",
        "n": n, "threshold": THR,
        "ood_detected": unk, "ood_rate": round(unk / max(n, 1), 4),
        "wrongly_classified": n - unk,
        "high_conf_wrong": len(high_conf),
        "high_conf_wrong_rate": round(len(high_conf) / max(n, 1), 4),
        "per_class": {k: {"n": v["n"], "unknown": v["unknown"],
                          "unknown_rate": round(v["unknown"] / max(v["n"], 1), 4),
                          "mean_conf": round(float(np.mean(v["confs"])), 4)}
                      for k, v in per_cls.items()},
        "examples": rows[:40]}
    print("\n=== 真实田间 OOD 验证（香蕉/花椰菜）===", flush=True)
    print("样本:", n, "| OOD 检出:", unk, "(%.1f%%)" % (100 * unk / max(n, 1)), flush=True)
    print("被强行分类:", n - unk, "| 其中高置信错判(>=0.78):", len(high_conf), flush=True)
    for k, v in sorted(rep["per_class"].items(), key=lambda kv: -kv[1]["n"]):
        print("  %-42s n=%-3d OOD=%.2f conf=%.2f" %
              (k[:42], v["n"], v["unknown_rate"], v["mean_conf"]), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
