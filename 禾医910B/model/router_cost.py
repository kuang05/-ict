# -*- coding: utf-8 -*-
"""端到端评测：完整路由链路（router → rice专家 / v7+v11）在 PlantDoc test 452 上，
与纯 v7+v11 对比，量化路由带来的精度代价。

这就是回答"扩类到底有没有伤害主指标"的关键实验。
同时扫 router 的 Rice 置信度阈值，找"零误路由"的点。
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402


def build_net(backbone, n):
    """按 ckpt 的 backbone 建网。

    ⚠️ 2026-10-27 修正：此前硬编码 resnet50，拿 R101 权重（v11）去填 R50 网络时
    state_dict 键名恰好兼容、strict=False 静默接受，指标掉到 28.98%（真值 67.48%）。
    这类"键名兼容但层数不符"的错误不会报错，只能靠按 ckpt 声明的 backbone 建网来避免。
    """
    builder = {"resnet50": models.resnet50, "resnet101": models.resnet101,
               "resnet18": models.resnet18}[backbone]
    net = builder(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


def norm_keys(sd):
    out = {}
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
        out[k] = v
    return out


def load(path, dev, key="classes"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cls = ck.get("classes") or ck.get("crops")
    net = build_net(ck.get("backbone", "resnet50"), len(cls))
    missing, _ = net.load_state_dict(norm_keys(ck["model"]), strict=False)
    real = [k for k in missing if "mix" not in k]
    if real:
        raise RuntimeError("%s 权重缺失 %d 键（backbone 不匹配？）" % (path, len(real)))
    return net.eval().to(dev), cls


@torch.no_grad()
def probs_of(net, loader, dev, n_cls=None):
    ps = []
    for x, _ in loader:
        out = net(x.to(dev))
        if n_cls:
            out = out[:, :n_cls]
        ps.append(torch.softmax(out.float(), dim=1).cpu().numpy())
    return np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/router_cost_on_benchmark.json")
    a = ap.parse_args()
    dev = "npu" if torch.npu.is_available() else "cpu"

    ckdir = "/home/ma-user/work/new/model/checkpoints"
    v7, cls27 = load(os.path.join(ckdir, "best_v7.pth"), dev)
    v11p = os.path.join(ckdir, "best_v11_portable.pt")
    use_ens = os.path.exists(v11p)
    v11 = load(v11p, dev)[0] if use_ens else None
    router, crops = load(os.path.join(ckdir, "crop_router_portable.pt"), dev)
    rice, rice_cls = load(os.path.join(ckdir, "best_rice6_portable.pt"), dev)
    rice_i = crops.index("Rice")
    print("v11 ensemble:", use_ens, "| crops:", len(crops), "| rice:", len(rice_cls), flush=True)

    results = {"meta": {"n_crops": len(crops), "rice_classes": len(rice_cls),
                        "ensemble": use_ens, "device": dev}, "thresholds": {}}
    va = os.path.join(a.data, "val")
    te = os.path.join(a.data, "test")

    for split, root in (("val", va), ("test", te)):
        dl = DataLoader(CropSet(root, make_tf(224)), batch_size=64, shuffle=False, num_workers=8)
        ys = np.concatenate([y.numpy() for _, y in dl])
        p_v7 = probs_of(v7, dl, dev)
        p_all = p_v7
        if use_ens:
            p_all = (p_v7 + probs_of(v11, dl, dev)) / 2.0
        p_router = probs_of(router, dl, dev)
        p_rice = probs_of(rice, dl, dev)

        base = float((p_all.argmax(1) == ys).mean())
        p_v7_only = float((p_v7.argmax(1) == ys).mean())
        print("  %s  sanity: v7 单尺度=%.4f (期望 ~0.68), 集成=%.4f" % (split, p_v7_only, base),
              flush=True)
        if split == "test" and p_v7_only < 0.63:
            raise RuntimeError("v7 单尺度精度异常 (%.4f)，疑似权重/骨干不匹配，中止" % p_v7_only)
        row = {"baseline_no_router": round(base, 4)}
        for thr in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01):
            # 路由：router 判 Rice 且置信度 >= thr 才切走
            mask = (p_router.argmax(1) == rice_i) & (p_router[:, rice_i] >= thr)
            pred = p_all.argmax(1).copy()
            if mask.any():
                # 被切到水稻专家的样本：在 27 类里必然算错（类空间不交）
                # 所以这些样本一律判错（除非原 27 类里真有同名类，实际没有）
                pred[mask] = -1
            acc = float((pred == ys).mean())
            row["thr_%.2f" % thr] = {"routed_to_rice": int(mask.sum()),
                                     "acc": round(acc, 4),
                                     "delta_pp": round((acc - base) * 100, 3)}
        results["thresholds"][split] = row
        print(split, json.dumps(row, ensure_ascii=False), flush=True)

    json.dump(results, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
