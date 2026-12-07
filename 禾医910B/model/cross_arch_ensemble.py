# -*- coding: utf-8 -*-
"""跨架构集成实验：R50(v7) + R101(fold0..4, v11) 组合。

此前集成只有 +1.1pp（8 模型 R101），原因是成员同构、误差高度相关。
这里测**跨架构**组合（R50 + R101）是否带来真正的多样性增益。
协议：成员选择与权重只在 val 上定，test 单次评测。

预处理注意：各 ckpt 训练分辨率不同（v7=224），统一用 224 + TTA(224/288)×翻转。
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf  # noqa: E402


def build_net(backbone, n):
    from torchvision import models
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[backbone]
    net = b(weights=None)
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


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_net(ck.get("backbone", "resnet50"), len(ck["classes"]))
    miss, _ = net.load_state_dict(norm_keys(ck["model"]), strict=False)
    real = [k for k in miss if "mix" not in k]
    tag = os.path.basename(path)
    if real:
        print("  SKIP %s: missing=%d (%s)" % (tag, len(real), real[:2]), flush=True)
        return None
    net.eval().to(dev)
    print("  loaded %s backbone=%s" % (tag, ck.get("backbone")), flush=True)
    return net


@torch.no_grad()
def probs_of(net, root, dev, sizes=(224, 288), flips=(False, True)):
    acc = None
    y_all = None
    for s in sizes:
        for fl in flips:
            ds = CropSet(root, make_tf(s, fl))
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
            ps = []
            ys = []
            for x, yy in dl:
                ps.append(torch.softmax(net(x.to(dev)).float(), dim=1).cpu().numpy())
                ys.append(yy.numpy())
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            y_all = np.concatenate(ys)      # 每视图覆盖全集，取最后一次
    return acc / (len(sizes) * len(flips)), y_all


def acc_of(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/home/ma-user/work/new/model/checkpoints")
    ap.add_argument("--heyi-dir", default="/home/ma-user/work/he-yi/model/checkpoints")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/cross_arch_ensemble.json")
    a = ap.parse_args()

    dev = "npu" if torch.npu.is_available() else "cpu"
    cands = {
        "v7_r50": os.path.join(a.ckpt_dir, "best_v7.pth"),
        "v3_r50": os.path.join(a.ckpt_dir, "best_v3.pth"),
        "v11_r101": os.path.join(a.heyi_dir, "best_v11.pth"),
        "fold0_r101": os.path.join(a.heyi_dir, "best_fold0.pth"),
        "fold1_r101": os.path.join(a.heyi_dir, "best_fold1.pth"),
        "fold2_r101": os.path.join(a.heyi_dir, "best_fold2.pth"),
        "fold3_r101": os.path.join(a.heyi_dir, "best_fold3.pth"),
        "fold4_r101": os.path.join(a.heyi_dir, "best_fold4.pth"),
    }
    va_root = os.path.join(a.data, "val")
    te_root = os.path.join(a.data, "test")

    print("=== 收集各成员概率（val + test）===", flush=True)
    PV, PT, YV, YT = {}, {}, None, None
    for name, path in cands.items():
        if not os.path.exists(path):
            print("  missing", name, flush=True)
            continue
        net = load(path, dev)
        if net is None:
            continue
        pv, yv = probs_of(net, va_root, dev)
        pt, yt = probs_of(net, te_root, dev)
        PV[name], PT[name] = pv, pt
        YV, YT = yv, yt
        print("    %s val=%.4f test=%.4f" % (name, acc_of(pv, yv), acc_of(pt, yt)), flush=True)
        del net
        torch.npu.empty_cache() if hasattr(torch, "npu") else None

    res = {"meta": {"protocol": "成员组合在 val 上选, test 单次, TTA 224/288 x flip"},
           "singles": {k: {"val": round(acc_of(PV[k], YV), 4),
                           "test": round(acc_of(PT[k], YT), 4)} for k in PV},
           "combos": {}}
    print("\n=== 组合搜索（val 上选最优）===", flush=True)
    names = list(PV)
    best = None
    for r in range(2, min(6, len(names)) + 1):
        for combo in itertools.combinations(names, r):
            pv = np.mean([PV[n] for n in combo], axis=0)
            v = acc_of(pv, YV)
            key = "+".join(combo)
            res["combos"][key] = {"n": r, "val": round(v, 4)}
            if best is None or v > best[1]:
                best = (combo, v)
    for r in range(2, min(6, len(names)) + 1):
        for combo in itertools.combinations(names, r):
            key = "+".join(combo)
            pt = np.mean([PT[n] for n in combo], axis=0)
            res["combos"][key]["test"] = round(acc_of(pt, YT), 4)

    print("\n=== top-8 by val ===", flush=True)
    top = sorted(((k, v) for k, v in res["combos"].items() if "test" in v),
                 key=lambda kv: -kv[1]["val"])[:8]
    for k, v in top:
        print("  %-46s val=%.4f test=%.4f" % (k, v["val"], v["test"]), flush=True)

    res["selected_by_val"] = "+".join(best[0])
    res["selected"] = {"val": round(best[1], 4),
                       "test": res["combos"]["+".join(best[0])].get("test")}
    # 仅 R50 与仅 R101 的对照
    r50 = [n for n in names if "r50" in n]
    r101 = [n for n in names if "r101" in n]
    if r50 and r101:
        res["cross_arch_best_r50"] = {"val": round(acc_of(np.mean([PV[n] for n in r50], 0), YV), 4),
                                      "test": round(acc_of(np.mean([PT[n] for n in r50], 0), YT), 4)}
        res["cross_arch_best_r101"] = {"val": round(acc_of(np.mean([PV[n] for n in r101], 0), YV), 4),
                                       "test": round(acc_of(np.mean([PT[n] for n in r101], 0), YT), 4)}
    print("\nselected:", res["selected_by_val"], res["selected"], flush=True)
    print("r50-only:", res.get("cross_arch_best_r50"), flush=True)
    print("r101-only:", res.get("cross_arch_best_r101"), flush=True)
    json.dump(res, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
