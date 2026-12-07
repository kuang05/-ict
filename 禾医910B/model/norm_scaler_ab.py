# -*- coding: utf-8 -*-
"""判定"同一 mean_linear 探针，CV 口径 0.7699 / 官方口径 0.7146"这 5.5pp 到底来自哪里。

2026-11-01 的两条实测把旧解释推翻了：
  1) `population_gap.json` 原来写"折内多用了 ~1,371 张 val ⇒ +5.53pp"。
     `refit_probe_trainval.json` 用**同超参、同特征、唯一变量=数据量**直接 A/B，
     结果是 linear +1.33pp、mlp256 **−1.10pp**——数据量解释不了 5.5pp。
  2) 两条路的归一化不一样：`cv_head_capacity.py` 的 `load_all()` 用的是
     **train+val+test 全体 8,886 张**的逐维 mean/std（transductive，统计里含 test），
     而交付的 pn9 探针（`app/vision.py._load_plantnet`）是**原始 patch-mean 特征直接点积，不做任何归一化**。

所以把两个候选解释一次拆开，逐格同协议实测（拟合数据量 × 归一化统计来源）：
  none      = 交付口径（原始特征）
  fitset    = 只用自己的拟合集统计（干净、可部署）
  trainval  = 用 train+val 统计（不含 test，可部署）
  allpool   = 用 train+val+test 全体统计（transductive，**不可部署**：单张田间图看不到评测批次）
  perimg    = 每张图自己逐维标准化（可部署，且不需要任何批次统计）

纪律：test 只算一次；线性头固定 60 epoch、3 粒种子取概率均值（与交付一致）；不 early stop。
融合仍用 uniform 1/3（已证与 0.3/0.4/0.3 同为 330/452），预注册判据 A：Δtest≥+1.5pp 且配对 CI 下界>0。

产出 results/norm_scaler_ab.json（并把每个格的成员概率存 results/_norm_scaler_probs.npz 供融合复用）
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")
NCLS = 27


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def wilson(k, n, z=1.96):
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    hw = z * ((ph * (1 - ph) / n) ** 0.5)
    return [round(max(0.0, (c - hw) / d) * 100, 2), round(min(1.0, (c + hw) / d) * 100, 2)]


def paired_boot(da, db, n=4000, seed=11):
    rng = np.random.default_rng(seed)
    m = len(da)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        d[i] = da[idx].mean() - db[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def mcnemar(ca, cb):
    b = int(((ca == 1) & (cb == 0)).sum())
    c = int(((ca == 0) & (cb == 1)).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, round(p, 6)


def apply_scaler(kind, X, stats):
    """stats 是一个 dict(mean=..., std=...)，perimg/none 不需要。"""
    if kind == "none":
        return X.astype(np.float32)
    if kind == "perimg":
        mu = X.mean(1, keepdims=True)
        sd = np.maximum(X.std(1, keepdims=True), 1e-6)
        return ((X - mu) / sd).astype(np.float32)
    m, sd = stats
    return ((X - m) / sd).astype(np.float32)


def fit_predict(Xtr, ytr, Xte, hidden=0, drop=0.0, epochs=60, lr=1e-3, wd=1e-3, bs=512, seed=0):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr)
    yt = torch.as_tensor(ytr)
    Xe = torch.as_tensor(Xte)
    net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, NCLS)) if hidden else
           nn.Linear(Xtr.shape[1], NCLS))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), bs):
            j = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            lf(net(Xt[j]), yt[j]).backward()
            opt.step()
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xe), 4096):
            outs.append(torch.softmax(net(Xe[i:i + 4096]), 1).numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="linear")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "norm_scaler_ab.json"))
    ap.add_argument("--probs", default=os.path.join(ROOT, "results", "_norm_scaler_probs.npz"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    HEADS = {"linear": (0, 0.0), "mlp256": (256, 0.4)}
    print("[%s] start heads=%s" % (time.strftime("%T"), a.heads), flush=True)

    S = {}
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
        S[s] = (d["mean"].astype(np.float32), d["y"].astype(np.int64))
    Xtr, ytr = S["train"]
    Xva, yva = S["val"]
    Xte, yte = S["test"]
    Xall = np.concatenate([Xtr, Xva])
    yall = np.concatenate([ytr, yva])

    stats = {
        "fitset:train": (Xtr.mean(0), np.maximum(Xtr.std(0), 1e-6)),
        "fitset:trainval": (Xall.mean(0), np.maximum(Xall.std(0), 1e-6)),
        "trainval": (Xall.mean(0), np.maximum(Xall.std(0), 1e-6)),
        "allpool": (np.concatenate([Xall, Xte]).mean(0), np.maximum(np.concatenate([Xall, Xte]).std(0), 1e-6)),
    }

    bm = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    v7t, dinot, pn9t = bm["v7_test"], bm["dino_test"], bm["pn9_test"]
    deliv = (v7t + dinot + pn9t) / 3.0
    ca_deliv = (deliv.argmax(1) == yte).astype(np.int8)
    rep = {"started": time.strftime("%F %T"),
           "protocol": "同一批 layer-9 patch-mean 特征、同一线性头超参(60ep/3seed 概率均值)、test 只算一次；"
                       "唯一变量=拟合数据量 × 归一化统计来源。融合=uniform 1/3(v7+DINOv2+该成员)",
           "reproduce_delivery": {"uniform_fusion_test": round(acc(deliv, yte), 4),
                                  "delivered_pn9_test": round(acc(pn9t, yte), 4)},
           "reference": {"cv_head_capacity_mean_linear_test_segment": 0.7699,
                         "refit_probe_data_effect_pp": {"linear": 1.33, "mlp256": -1.10}},
           "cells": {}}
    assert abs(acc(deliv, yte) - 0.7301) < 0.005, "交付口径未复现"

    probs = {}
    for h in a.heads.split(","):
        hidden, drop = HEADS[h]
        for fit_name, (FX, FY) in (("train", (Xtr, ytr)), ("trainval", (Xall, yall))):
            for sc in ("none", "fitset", "trainval", "allpool", "perimg"):
                if sc == "fitset":
                    key_stats = stats["fitset:" + fit_name]
                elif sc == "none" or sc == "perimg":
                    key_stats = None
                else:
                    key_stats = stats[sc]
                Ztr = apply_scaler(sc, FX, key_stats)
                Zte = apply_scaler(sc, Xte, key_stats)
                ps = [fit_predict(Ztr, FY, Zte, hidden=hidden, drop=drop,
                                  epochs=a.epochs, seed=s) for s in range(a.seeds)]
                p = np.mean(ps, 0)
                probs["%s|%s|%s" % (h, fit_name, sc)] = p.astype(np.float32)
                cm = (p.argmax(1) == yte).astype(np.int8)
                f = (v7t + dinot + p) / 3.0
                cf = (f.argmax(1) == yte).astype(np.int8)
                b1, c1, p1 = mcnemar(cm, (pn9t.argmax(1) == yte).astype(np.int8))
                b2, c2, p2 = mcnemar(cf, ca_deliv)
                dpp = round((cf.mean() - ca_deliv.mean()) * 100, 2)
                ci = paired_boot(cf, ca_deliv)
                name = "%s|%s|%s" % (h, fit_name, sc)
                rep["cells"][name] = {
                    "deployable": sc in ("none", "fitset", "trainval", "perimg"),
                    "scaler_sees_test": sc == "allpool",
                    "member_test_top1": round(acc(p, yte), 4),
                    "member_correct_n": int(cm.sum()),
                    "member_vs_delivered_pn9_pp": round((acc(p, yte) - acc(pn9t, yte)) * 100, 2),
                    "member_mcnemar_b_c_p": [b1, c1, p1],
                    "fusion_test_top1": round(acc(f, yte), 4),
                    "fusion_correct_n": int(cf.sum()),
                    "fusion_delta_vs_delivery_pp": dpp,
                    "fusion_mcnemar_b_c_p": [b2, c2, p2],
                    "fusion_paired_ci_pp": ci,
                    "adopt_A": bool(dpp >= 1.5 and ci[0] > 0),
                }
                print("[%-22s] member=%.4f fusion=%.4f d=%+.2fpp ci=%s deploy=%s adopt=%s" %
                      (name, acc(p, yte), acc(f, yte), dpp, ci,
                       rep["cells"][name]["deployable"], rep["cells"][name]["adopt_A"]), flush=True)

    np.savez_compressed(a.probs, yt=yte, **probs)
    dep = {k: v for k, v in rep["cells"].items() if v["deployable"]}
    trans = {k: v for k, v in rep["cells"].items() if v["scaler_sees_test"]}

    def best(dd):
        if not dd:
            return None
        k = max(dd, key=lambda x: dd[x]["fusion_test_top1"])
        return {"cell": k, **dd[k]}

    rep["best_deployable_fusion"] = best(dep)
    rep["best_transductive_fusion"] = best(trans)
    rep["explanation"] = {
        "question": "CV 的 mean_linear 在同一批 452 张上是 0.7699，交付 pn9 是 0.7146，差的 5.5pp 是谁？",
        "answer_hint": "对比 trainval|fitset 与 trainval|allpool 两格：同拟合集、只差在归一化统计是否含 test",
        "transductive_gain_pp": None,
    }
    k1 = "linear|trainval|fitset"
    k2 = "linear|trainval|allpool"
    if k1 in rep["cells"] and k2 in rep["cells"]:
        g = round((rep["cells"][k2]["member_test_top1"] - rep["cells"][k1]["member_test_top1"]) * 100, 2)
        rep["explanation"]["transductive_gain_pp"] = g
        rep["explanation"]["reading"] = (
            "含 test 统计的归一化在成员上值 %+.2fpp；若这接近 5.5pp，说明 CV 口径的领先主要来自"
            "transductive 归一化而不是'折内多见了 val'，引用 cv_head_capacity 的数字时必须写这一点" % g)
    rep["done"] = True
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
