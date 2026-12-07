# -*- coding: utf-8 -*-
"""复查"8,886 张 5 折 OOF"这个判据本身：折内训练集含 80% 的官方 test 图（带标签），
所以它作为"部署性能估计"是被污染的。这里把 test 从折训练集里彻底拿掉，量化污染有多大。

发现过程（2026-11-01 18:14 实测）：
  `_cv_head_oof.npz` 的 linear 在**同一批 452 张 test** 上 0.7699；
  但把同一路线性探针按官方协议训（只用 train 6,720 或 train+val 8,434，一次都不看 test）
  在 test 上只有 0.7146 / 0.6991（`norm_scaler_ab.json`）。差 5.5~7pp。
  population_gap.json 当时把这段差解释成"折内多用了 ~1,371 张 val"，
  而同数据量的直接 A/B 实测只有 +1.33pp（linear）/ −1.10pp（mlp256）——解释不成立。
  真正的原因：**折是把 train+val+test 8,886 张混在一起分 5 折的**，
  于是每一折的训练集里都含 ~362 张 test 图**及其标签**；留出那 90 张 test 的预测由"见过其它 test 标签"的模型给出。

本脚本做一个干净的对照：**折只在 train+val=8,434 上分**，test 452 永远不进任何训练集。
  - 每折在 4/5（6,747 张）拟合 3 种子头；
  - 对留出折算 OOF（train+val 人群，干净）；
  - 对全部 452 张 test 预测（每个折模型都算一次）→ 报"折模型 test 精度的均值"和"5 个折模型概率平均后的 test 精度"。
若干净口径把 test 段从 0.7699 拉回 ~0.71，就证明了那 5.5pp 是 test 标签污染，不是数据量红利。

纪律：与 cv_head_capacity 完全同一套超参/特征/归一化（全池统计，含 test 的**特征**，不含任何标签），
唯一改变的是"test 标签是否进训练折"。这样两次的差就只能归因到那一个变量。

产出 results/cv_no_test_leak.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")
NCLS = 27


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def predict(net, Xe):
    net.eval()
    outs = []
    with torch.no_grad():
        X = torch.as_tensor(Xe)
        for i in range(0, len(X), 4096):
            outs.append(torch.softmax(net(X[i:i + 4096]), 1).numpy())
    return np.concatenate(outs)


def fit(Xtr, ytr, hidden=0, drop=0.0, epochs=60, lr=1e-3, wd=1e-3, bs=512, seed=0):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr)
    yt = torch.as_tensor(ytr)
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
    return net


def folds(y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            out[j % k].append(i)
    return [np.array(sorted(f)) for f in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="linear,mlp128,mlp256")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cv_no_test_leak.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    HEADS = {"linear": (0, 0.0), "mlp128": (128, 0.3), "mlp256": (256, 0.4)}

    S = {}
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
        S[s] = (d["mean"].astype(np.float32), d["y"].astype(np.int64))
    Xtr, ytr = S["train"]
    Xva, yva = S["val"]
    Xte, yte = S["test"]
    Xall = np.concatenate([Xtr, Xva])
    yall = np.concatenate([ytr, yva])
    # 与 cv_head_capacity 同法：归一化统计取全池（8,886 张的**特征**，不用任何标签）
    Xc = np.concatenate([Xall, Xte])
    m, sd = Xc.mean(0), np.maximum(Xc.std(0), 1e-6)
    Zn = ((Xc - m) / sd).astype(np.float32)
    Ztrval, Zte = Zn[:len(yall)], Zn[len(yall):]
    Ytrval = yall

    rep = {"started": time.strftime("%F %T"),
           "protocol": "折只在 train+val=8,434 上分（test 452 永不进训练集）；超参/特征/归一化与 "
                       "cv_head_capacity 完全一致，唯一变量=test 标签是否进训练折。"
                       "每折拟合 %d 粒种子取概率均值" % a.seeds,
           "k": a.folds, "epochs": a.epochs, "heads": a.heads.split(","),
           "n_trainval": int(len(Ytrval)), "n_test": int(len(yte)),
           "contaminated_reference": {
               "note": "cv_head_capacity 的 OOF 分段读数（折训练集含 ~362 张带标签的 test 图）",
               "linear_test_segment": 0.7699, "mlp128_test_segment": 0.7942, "mlp256_test_segment": 0.7920,
               "official_protocol_single_model": {"pn9_train_only_raw": 0.7146,
                                                 "linear_train_only_norm": 0.7013,
                                                 "linear_trainval_norm": 0.7146,
                                                 "linear_trainval_allpool_norm": 0.6991}},
           "cells": {}}
    fs = folds(Ytrval, a.folds)
    for h in a.heads.split(","):
        hid, dr = HEADS[h]
        oof = np.zeros((len(Ytrval), NCLS), dtype=np.float32)
        per_fold_test = []
        t0 = time.time()
        for j, te in enumerate(fs):
            tr = np.concatenate([fs[i] for i in range(a.folds) if i != j])
            assert int(tr.max()) < len(Ytrval), "训练索引越界，test 可能被卷进训练折"
            pte, pte_test = [], []
            for s in range(a.seeds):
                net = fit(Ztrval[tr], Ytrval[tr], hidden=hid, drop=dr, epochs=a.epochs, seed=s)
                pte.append(predict(net, Ztrval[te]))
                pte_test.append(predict(net, Zte))
            oof[te] = np.mean(pte, 0)
            per_fold_test.append(np.mean(pte_test, 0))
            print("  %s fold%d oof=%.4f test=%.4f（累计 %.0fs）" %
                  (h, j, acc(oof[te], Ytrval[te]), acc(per_fold_test[-1], yte),
                   time.time() - t0), flush=True)
        ens = acc(np.mean(per_fold_test, 0), yte)
        rep["cells"][h] = {
            "oof_trainval_acc": round(acc(oof, Ytrval), 4),
            "test_mean_of_fold_models_pp": round(float(np.mean([acc(p, yte) for p in per_fold_test])) * 100, 2),
            "test_fold_ensemble_acc": round(ens, 4),
            "test_min_fold": round(min(acc(p, yte) for p in per_fold_test), 4),
            "test_max_fold": round(max(acc(p, yte) for p in per_fold_test), 4),
            "sec": round(time.time() - t0, 1),
        }
        print("[clean-CV] %s oof(train+val)=%.4f  test(折均值)=%.4f  test(5折集成)=%.4f" %
              (h, rep["cells"][h]["oof_trainval_acc"],
               rep["cells"][h]["test_mean_of_fold_models_pp"] / 100, ens), flush=True)
        np.savez_compressed(os.path.join(ROOT, "results", "_clean_cv_probs_%s.npz" % h),
                            yte=yte, Ytrval=Ytrval, oof=oof, test=np.stack(per_fold_test))

    ref = rep["contaminated_reference"]
    rep["conclusion"] = {}
    for h in ("linear", "mlp128", "mlp256"):
        if h not in rep["cells"]:
            continue
        cg = ref["%s_test_segment" % h]
        clean = rep["cells"][h]["test_mean_of_fold_models_pp"] / 100
        oofv = rep["cells"][h]["oof_trainval_acc"]
        rep["conclusion"][h] = {
            "contaminated_test_segment": cg, "clean_test_mean": round(clean, 4),
            "label_leak_inflation_pp": round((cg - clean) * 100, 2),
            "clean_oof_trainval": round(oofv, 4),
            "true_population_gap_pp": round((oofv - clean) * 100, 2),
            "population_note": (
                "同一批折模型：train+val 人群 OOF %.4f → 官方 test 人群 %.4f，"
                "真正的跨人群落差是 %.2fpp（不是 population_gap.json 原来写的 4.81pp，"
                "那个读数把被污染的 test 段当成了干净 test）" % (oofv, clean, (oofv - clean) * 100)),
            "reading": ("污染口径比干净口径高 %.2fpp：这段差就是'折内见过 80%% test 标签'的红利，"
                        "不是数据量红利，也不可能在部署时兑现" % ((cg - clean) * 100)) if cg - clean > 0.005
                       else "两口径基本一致，污染红利不显著",
        }
    rep["done"] = True
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
