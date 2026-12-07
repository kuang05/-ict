# -*- coding: utf-8 -*-
"""DINOv2-small 植物模型在 PlantDoc 跨域上的零样本评测。

这是"换模型"的第一手数据：一个用自监督基础模型（DINOv2）+ PlantVillage 微调的
专用模型，在真实田间图（PlantDoc 452 张）上能到多少？

对比基准：ResNet50 v7（ImageNet 监督预训练 + 混合训练）= 67.92%（单尺度）/ 69.03%（TTA）

用法：python model/eval_dinov2.py
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# PlantDoc 27 类 → DINOv2 38 类 的名称映射（PV 命名差异需归一）
DINOV2_38 = None

ALIAS = {
    "Cherry_(including_sour)___Powdery_mildew": "Cherry___Powdery_mildew",
    "Cherry_(including_sour)___healthy": "Cherry___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_": "Corn___Common_rust",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn___Northern_Leaf_Blight",
    "Corn_(maize)___healthy": "Corn___healthy",
    "Pepper,_bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy": "Pepper,_bell___healthy",
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___healthy",
    "Squash___Powdery_mildew": "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch": "Strawberry___Leaf_scorch",
    "Strawberry___healthy": "Strawberry___healthy",
    "Tomato___Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato___Early_blight": "Tomato___Early_blight",
    "Tomato___Late_blight": "Tomato___Late_blight",
    "Tomato___Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot": "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy": "Tomato___healthy",
    "Apple___Apple_scab": "Apple___Apple_scab",
    "Apple___Black_rot": "Apple___Black_rot",
    "Apple___Cedar_apple_rust": "Apple___Cedar_apple_rust",
    "Apple___healthy": "Apple___healthy",
    "Blueberry___healthy": "Blueberry___healthy",
    "Grape___Black_rot": "Grape___Black_rot",
    "Grape___healthy": "Grape___healthy",
    "Peach___Bacterial_spot": "Peach___Bacterial_spot",
    "Peach___healthy": "Peach___healthy",
    "Raspberry___healthy": "Raspberry___healthy",
    "Soybean___healthy": "Soybean___healthy",
}


class PLSet(Dataset):
    def __init__(self, root, proc):
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), c))
        self.proc = proc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, c = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.proc(img, return_tensors="pt")["pixel_values"][0], c


def main():
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    data = os.environ.get("PD_DATA", r"C:/Users/27740/Desktop/华为ICT/new/data")
    splits = {}
    for s in ("val", "test"):
        d = os.path.join(data, "pd_v3", s)
        if not os.path.isdir(d):
            d = os.path.join(data, s)
        splits[s] = d
    print("data:", splits, flush=True)

    proc = AutoImageProcessor.from_pretrained(os.path.join(ROOT, "models", "dinov2plant"))
    model = AutoModelForImageClassification.from_pretrained(
        os.path.join(ROOT, "models", "dinov2plant")).eval()
    dev = "cpu"
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            dev = "npu"
    except Exception:
        pass
    model = model.to(dev)
    print("device:", dev, flush=True)

    labs = [model.config.id2label[i] for i in range(model.config.num_labels)]
    # DINOv2 类名 → PlantDoc 27 类名（经 ALIAS）
    to_pd = {}
    for i, l in enumerate(labs):
        pd_name = ALIAS.get(l, l)
        to_pd[i] = pd_name
    pd_names = sorted(set(to_pd.values()))
    print("DINOv2 %d 类 → 归一化 %d 名; 其中 PD27 覆盖率: %d/27"
          % (len(labs), len(pd_names), len([c for c in pd_names if c in ALIAS.values()])), flush=True)

    rep = {"model": "dinov2-small-plantdisease-38cls", "params_M": 22.1,
           "protocol": "单尺度 256/224 center-crop，无 TTA，无额外训练"}

    for split, root in splits.items():
        if not os.path.isdir(root):
            continue
        ds = PLSet(root, proc)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=6)
        preds, gts, confs = [], [], []
        with torch.no_grad():
            for x, c in dl:
                logits = model(pixel_values=x.to(dev)).logits.float().cpu()
                pr = torch.softmax(logits, 1)
                idx = pr.argmax(1).tolist()
                preds += [to_pd[i] for i in idx]
                gts += list(c)
                confs += pr.max(1).values.tolist()
        n = len(gts)
        acc = sum(p == g for p, g in zip(preds, gts)) / n
        in27 = sum(1 for p in preds if p in ALIAS.values()) / n
        rep[split] = {"n": n, "top1": round(acc, 4),
                      "pred_in_pd27_rate": round(in27, 4),
                      "mean_conf": round(float(np.mean(confs)), 4)}
        print("%s: n=%d top1=%.4f  预测落在PD27内的比例=%.4f  conf=%.3f"
              % (split, n, acc, in27, float(np.mean(confs))), flush=True)
        # 逐类
        pc = {}
        for g in sorted(set(gts)):
            m = [i for i, gg in enumerate(gts) if gg == g]
            pc[g] = {"n": len(m),
                     "acc": round(sum(preds[i] == g for i in m) / len(m), 4)}
        rep[split]["per_class"] = pc

    out = os.path.join(ROOT, "results", "eval_dinov2_plantdoc.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rep, open(out, "w"), indent=2, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
