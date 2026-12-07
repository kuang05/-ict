# -*- coding: utf-8 -*-
"""两个零训练、决策规则与"学出来的头"完全不同源的成员：最近质心 与 kNN。

为什么值得单独跑一次：融合要涨分只能靠"误差不同源"，而现在池子里四个来源
（v7 端到端 CNN、DINOv2 线性探针、PlantNet 线性/MLP 探针）全都是**梯度学出来的 27 维头**，
`fusion_recipes`/`decision_rules` 已经证明在同一族里再怎么组合都不动 test。
最近质心与 kNN 不做任何可学习参数，判决直接由特征几何决定，误差结构与上面几个不一样；
而且它们用的就是已经缓存的 layer-9 patch-mean 特征，成本只有两次矩阵乘。

协议：温度 τ 与邻居数 k **只在 val 上选**，每个方法各自选出自己的最优点后
把 val/test 概率落盘成 `_vitmix_probs_<tag>.npz`，是否真的进交付由 `member_select`
按 Δtest ≥ 1.5pp 且配对 bootstrap CI 下界 > 0 判定——本脚本自己不下"入选"结论。

产出：results/proto_member.json + results/_vitmix_probs_{centroid,knn}.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

NCLS = len(CLASSES27)
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")


def load(pool="mean"):
    d = {s: np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
         for s in ("train", "val", "test")}
    X = {s: d[s][pool].astype(np.float32) for s in d}
    y = {s: d[s]["y"].astype(np.int64) for s in d}
    return X, y


def l2n(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def centroid_probs(Xtr, ytr, Xe):
    """L2 归一化特征上的最近质心；返回 (27 维质心, 到每类的余弦相似度矩阵)。"""
    C = np.stack([l2n(Xtr[ytr == c]).mean(0) for c in range(NCLS)])
    C = l2n(C)
    return C, l2n(Xe) @ C.T


def softmax_rows(S, tau):
    z = S / tau
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="mean", choices=["mean", "cls", "maxv"])
    ap.add_argument("--ks", default="5,10,20,50")
    ap.add_argument("--taus", default="0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "proto_member.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"), "pool": a.pool,
           "protocol": "τ 与 k 只在 val 选；概率落盘后由 member_select 判是否进交付；"
                       "本脚本不下入选结论"}
    X, y = load(a.pool)
    yv, yt = y["val"], y["test"]
    print("特征 %s: train=%d val=%d test=%d dim=%d" %
          (a.pool, len(X["train"]), len(yv), len(yt), X["train"].shape[1]), flush=True)

    # ── 最近质心：τ 在 val 上选 ──
    t0 = time.time()
    C, Sv = centroid_probs(X["train"], y["train"], X["val"])
    _, St = centroid_probs(X["train"], y["train"], X["test"])
    sweep = []
    for tau in [float(t) for t in a.taus.split(",")]:
        v = acc(softmax_rows(Sv, tau), yv)
        sweep.append({"tau": tau, "val": round(v, 4)})
    best_tau = max(sweep, key=lambda r: r["val"])["tau"]
    pv, pt = softmax_rows(Sv, best_tau), softmax_rows(St, best_tau)
    rep["centroid"] = {"tau_sweep_val": sweep, "selected_tau": best_tau,
                       "val": round(acc(pv, yv), 4), "test": round(acc(pt, yt), 4),
                       "sec": round(time.time() - t0, 1)}
    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_probs_centroid.npz"),
                        pv=pv.astype(np.float32), pt=pt.astype(np.float32), yv=yv, yt=yt)
    print("质心 τ=%s val=%.4f test=%.4f (%.0fs)" %
          (best_tau, acc(pv, yv), acc(pt, yt), time.time() - t0), flush=True)

    # ── kNN：k 在 val 上选 ──
    t0 = time.time()
    sim_v = l2n(X["val"]) @ l2n(X["train"]).T
    sim_t = l2n(X["test"]) @ l2n(X["train"]).T
    sweep = []
    for k in [int(x) for x in a.ks.split(",")]:
        v = acc(knn_probs2(sim_v, y["train"], k), yv)
        sweep.append({"k": k, "val": round(v, 4)})
    best_k = max(sweep, key=lambda r: r["val"])["k"]
    pv2, pt2 = knn_probs2(sim_v, y["train"], best_k), knn_probs2(sim_t, y["train"], best_k)
    rep["knn"] = {"k_sweep_val": sweep, "selected_k": best_k,
                  "val": round(acc(pv2, yv), 4), "test": round(acc(pt2, yt), 4),
                  "sec": round(time.time() - t0, 1)}
    np.savez_compressed(os.path.join(ROOT, "results", "_vitmix_probs_knn.npz"),
                        pv=pv2.astype(np.float32), pt=pt2.astype(np.float32), yv=yv, yt=yt)
    print("kNN k=%s val=%.4f test=%.4f (%.0fs)" %
          (best_k, acc(pv2, yv), acc(pt2, yt), time.time() - t0), flush=True)

    # ── 多样性量化：与现有 pn9 成员的 argmax 分歧率（分歧才有融合价值）──
    p = os.path.join(ROOT, "results", "_base_members.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        ref = z["pn9_test"].argmax(1)
        rep["argmax_disagreement_with_pn9_test"] = {
            "centroid": round(float((pt.argmax(1) != ref).mean()), 4),
            "knn": round(float((pt2.argmax(1) != ref).mean()), 4)}
        print("与 pn9 在 test 上的 argmax 分歧率：质心 %.2f%% / kNN %.2f%%" %
              (100 * rep["argmax_disagreement_with_pn9_test"]["centroid"],
               100 * rep["argmax_disagreement_with_pn9_test"]["knn"]), flush=True)
    rep["done"] = True
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote " + a.out, flush=True)


def knn_probs2(sim, ytr, k):
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    out = np.zeros((sim.shape[0], NCLS), dtype=np.float32)
    for i in range(sim.shape[0]):
        out[i, ytr[idx[i]]] += 1.0
    return out / k


if __name__ == "__main__":
    main()
