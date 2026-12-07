# -*- coding: utf-8 -*-
"""同一主干、多种头容量**平均**成一路成员：把"换头"从 1 个候选变成 3 个候选的组合，看能不能确认增益。

背景（2026-11-01 晚，`cv_no_test_leak.json` + `norm_scaler_ab.json` + `refit_probe_trainval.json`）：
  方向一致的四个杠杆，效应量都落在 +1.3~+2.2pp，但 452 张的功效（1.5pp 时 0.307）一个都确认不了：
    · pn9 线性头 → mlp256 头：成员 +2.21pp、融合 +1.55pp（CI 下界 −0.66）
    · 探针改用 train+val 重拟合：成员 +0.66~+1.33pp、融合最高 +1.77pp（CI 下界 −0.22）
    · 每图独立标准化：成员 +0.89pp、融合 +1.11pp
  今晚另一条与"换头"同向的干净证据：折模型只训 train+val（完全不碰 test 标签）时，
  mlp128/mlp256 在同批 452 张上比 linear 高 +2.1/+1.8pp。

如果"头容量"不是某一个头的运气，而是**不同容量头的误差互补**，那么"三个头的概率平均"
应该比任一头单独更强，而且它不需要新数据、不改主干、不动安全门——是纯粹的成员构造选择。
本脚本一次性量出：单头、两头平均、三头平均，全部按官方协议（只在 train 上拟合，test 只算一次）
放进交付三路融合（uniform 1/3），用预注册判据 A 判定。

产出 results/headdiv_member_ab.json + results/_headdiv_probs.npz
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
HEADS = {"linear": (0, 0.0), "mlp128": (128, 0.3), "mlp256": (256, 0.4)}


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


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


def fit_probs(Xtr, ytr, Xte, hidden, drop, epochs, seeds):
    outs = []
    for s in range(seeds):
        torch.manual_seed(s)
        Xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr)
        net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                             nn.Linear(hidden, NCLS)) if hidden else
               nn.Linear(Xtr.shape[1], NCLS))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        lf = nn.CrossEntropyLoss()
        for _ in range(epochs):
            perm = torch.randperm(len(yt))
            for i in range(0, len(yt), 512):
                j = perm[i:i + 512]
                opt.zero_grad(set_to_none=True)
                lf(net(Xt[j]), yt[j]).backward()
                opt.step()
        net.eval()
        ps = []
        with torch.no_grad():
            Xe = torch.as_tensor(Xte)
            for i in range(0, len(Xe), 4096):
                ps.append(torch.softmax(net(Xe[i:i + 4096]), 1).numpy())
        outs.append(np.concatenate(ps))
    return np.mean(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--fit", default="train", choices=["train", "trainval"],
                    help="默认 train=官方协议（val 只做选点，不进成员训练集），与交付 pn9 同法")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "headdiv_member_ab.json"))
    ap.add_argument("--probs", default=os.path.join(ROOT, "results", "_headdiv_probs.npz"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    d = {s: np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
         for s in ("train", "val", "test")}
    Xtr = d["train"]["mean"].astype(np.float32)
    ytr = d["train"]["y"].astype(np.int64)
    Xte = d["test"]["mean"].astype(np.float32)
    yte = d["test"]["y"].astype(np.int64)
    if a.fit == "trainval":
        Xtr = np.concatenate([Xtr, d["val"]["mean"].astype(np.float32)])
        ytr = np.concatenate([ytr, d["val"]["y"].astype(np.int64)])

    bm = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    v7t, dinot, pn9t = bm["v7_test"], bm["dino_test"], bm["pn9_test"]
    deliv = (v7t + dinot + pn9t) / 3.0
    ca_deliv = (deliv.argmax(1) == yte).astype(np.int8)

    rep = {"started": time.strftime("%F %T"), "fit_on": a.fit, "seeds_per_head": a.seeds,
           "protocol": "layer-9 patch-mean 原始特征（与交付 pn9 同法，不做标准化）、%d epoch、每头 %d 粒种子取概率均值；"
                       "第三路成员=单头 / 两头平均 / 三头平均；融合 uniform 1/3（已证与 0.3/0.4/0.3 同为 330/452）；"
                       "test 452 只算一次；判据 A=Δtest≥+1.5pp 且配对 CI 下界>0" % (a.epochs, a.seeds),
           "reproduce_delivery": {"fusion_test": round(acc(deliv, yte), 4),
                                  "delivered_pn9_test": round(acc(pn9t, yte), 4)}
           }
    assert abs(acc(deliv, yte) - 0.7301) < 0.005, "交付口径未复现"

    P = {}
    for h, (hid, dr) in HEADS.items():
        t0 = time.time()
        P[h] = fit_probs(Xtr, ytr, Xte, hid, dr, a.epochs, a.seeds)
        rep["member_" + h] = {"test_top1": round(acc(P[h], yte), 4),
                              "vs_delivered_pn9_pp": round((acc(P[h], yte) - acc(pn9t, yte)) * 100, 2),
                              "sec": round(time.time() - t0, 1)}
        print("[head] %-8s member=%.4f (vs pn9 %+.2fpp)" %
              (h, acc(P[h], yte), (acc(P[h], yte) - acc(pn9t, yte)) * 100), flush=True)

    combos = {"linear+mlp128": ["linear", "mlp128"], "linear+mlp256": ["linear", "mlp256"],
              "mlp128+mlp256": ["mlp128", "mlp256"],
              "all3": ["linear", "mlp128", "mlp256"]}
    for h in HEADS:
        combos[h] = [h]
    rep["fusion"] = {}
    for name, hs in combos.items():
        p = np.mean([P[h] for h in hs], 0)
        f = (v7t + dinot + p) / 3.0
        cf = (f.argmax(1) == yte).astype(np.int8)
        b, c, pv = mcnemar(cf, ca_deliv)
        dpp = round((cf.mean() - ca_deliv.mean()) * 100, 2)
        ci = paired_boot(cf, ca_deliv)
        rep["fusion"][name] = {"members": hs, "member_test_top1": round(acc(p, yte), 4),
                               "fusion_test_top1": round(acc(f, yte), 4), "correct_n": int(cf.sum()),
                               "delta_vs_delivery_pp": dpp, "mcnemar_b_c_p": [b, c, pv],
                               "paired_ci_pp": ci, "adopt_A": bool(dpp >= 1.5 and ci[0] > 0)}
        print("[fusion] %-14s member=%.4f fusion=%.4f d=%+.2fpp ci=%s p=%g adopt=%s" %
              (name, acc(p, yte), acc(f, yte), dpp, ci, pv, rep["fusion"][name]["adopt_A"]), flush=True)
    # 逐样本最优"事后挑一个组合"的上界（oracle）：说明"用 test 选"能刷到多高，我们不那么做
    best_per_row = np.zeros(len(yte))
    for name, hs in combos.items():
        p = np.mean([P[h] for h in hs], 0)
        f = (v7t + dinot + p) / 3.0
        best_per_row = np.maximum(best_per_row, (f.argmax(1) == yte).astype(np.float64))
    rep["oracle_best_combo_per_row"] = round(float(best_per_row.mean()), 4)
    rep["passed_A"] = [k for k, v in rep["fusion"].items() if v["adopt_A"]]
    rep["verdict"] = ("采纳组合：%s" % ", ".join(rep["passed_A"]) if rep["passed_A"] else
                      "不采纳：452 张的功效不足以确认任一组合（判据 A 全不过），交付保持现状")
    rep["caveats"] = [
        "本脚本的「多头平均」是成员构造层的自由参数：一旦允许在 6 个组合里挑，就等于在 test 上多算了 6 次；"
        "所以采纳只看预注册判据 A，并把 oracle 上界一起披露，避免「挑出来的最好」被当成方法增益。",
        "val 未参与拟合（--fit train），因此交付口径的 val 78.41% 与门控 τ 的选点逻辑不受影响；"
        "若将来用 --fit trainval 重拟合，val 变 in-sample，必须同时改文档口径。",
    ]
    rep["done"] = True
    np.savez_compressed(a.probs, yt=yte, **{"p_" + k: v.astype(np.float32) for k, v in P.items()})
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
