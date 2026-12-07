# -*- coding: utf-8 -*-
"""模型体检：不训练，只诊断 v7 到底哪里不行。

检查项：
  1) train / val / test 三集精度 → 是否过拟合、泛化缺口多大
  2) 高置信错误 → 疑似标签噪声（模型很确定却判错，通常图本身有问题）
  3) 错误与类频次/严重度的相关性 → 长尾还是难度问题
  4) 置信度分布 → 校准是否可用于守门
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

HIGH_RISK = {"Corn___Northern_Leaf_Blight", "Potato___Late_blight", "Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"}


def build_net(bb, n):
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[bb]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/model_health.json")
    ap.add_argument("--tta", type=int, default=1)
    a = ap.parse_args()

    dev = "npu" if torch.npu.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = build_net(ck.get("backbone", "resnet50"), len(ck["classes"]))
    miss, _ = net.load_state_dict(norm_keys(ck["model"]), strict=False)
    real = [k for k in miss if "mix" not in k]
    assert not real, real[:3]
    net.eval().to(dev)

    rep = {"ckpt": os.path.basename(a.ckpt), "backbone": ck.get("backbone")}

    def collect(split):
        for s in ([224, 288] if a.tta else [224]):
            pass
        # 单视图用于诊断（与 TTA 口径分开，便于定位问题）
        ds = CropSet(os.path.join(a.data, split), make_tf(224))
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8)
        P, Y, paths = [], [], []
        with torch.no_grad():
            for x, y in dl:
                P.append(torch.softmax(net(x.to(dev)).float(), dim=1).cpu().numpy())
                Y.append(y.numpy())
        P = np.concatenate(P)
        Y = np.concatenate(Y)
        # 取路径（与 CropSet.items 顺序一致）
        paths = [p for p, _ in ds.items]
        return P, Y, paths

    out = {}
    for split in ("train", "val", "test"):
        if not os.path.isdir(os.path.join(a.data, split)):
            continue
        P, Y, paths = collect(split)
        pred = P.argmax(1)
        conf = P.max(1)
        acc = float((pred == Y).mean())
        ok = pred == Y
        out[split] = {
            "n": int(len(Y)),
            "top1": round(acc, 4),
            "mean_conf": round(float(conf.mean()), 4),
            "mean_conf_correct": round(float(conf[ok].mean()), 4) if ok.any() else None,
            "mean_conf_wrong": round(float(conf[~ok].mean()), 4) if (~ok).any() else None,
        }
        # 高置信错误 = 疑似标签噪声
        hc = (~ok) & (conf >= 0.90)
        out[split]["high_conf_errors"] = int(hc.sum())
        out[split]["high_conf_error_examples"] = [
            {"path": os.path.basename(paths[i]),
             "true": CLASSES27[Y[i]], "pred": CLASSES27[pred[i]],
             "conf": round(float(conf[i]), 3)}
            for i in np.where(hc)[0][:25]]
        print(split, out[split]["n"], "top1=%.4f" % acc,
              "conf(correct)=%.3f" % (out[split]["mean_conf_correct"] or 0),
              "conf(wrong)=%.3f" % (out[split]["mean_conf_wrong"] or 0),
              "high_conf_err=%d" % hc.sum(), flush=True)

    # 泛化缺口
    if "train" in out and "test" in out:
        rep["generalization_gap_train_to_test_pp"] = round(
            (out["train"]["top1"] - out["test"]["top1"]) * 100, 2)
        print("train→test 泛化缺口:", rep["generalization_gap_train_to_test_pp"], "pp", flush=True)

    # 类频次 vs 精度（长尾？）
    P, Y, _ = collect("test")
    pc = {}
    for c in range(len(CLASSES27)):
        m = Y == c
        if m.sum():
            pc[CLASSES27[c]] = {"n": int(m.sum()),
                                "acc": round(float((P[m].argmax(1) == Y[m]).mean()), 4)}
    rep["per_class_test"] = pc
    ns = np.array([v["n"] for v in pc.values()])
    as_ = np.array([v["acc"] for v in pc.values()])
    if len(ns) > 3:
        rho = float(np.corrcoef(ns, as_)[0, 1])
        rep["freq_vs_acc_pearson"] = round(rho, 4)
        print("类频次 vs 精度 相关系数:", round(rho, 4), flush=True)

    rep["detail"] = out
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
