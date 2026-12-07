# -*- coding: utf-8 -*-
"""源域:目标域 配比扫描——纯 CPU，用来解释 h_mix(ep01) 为什么反而弱于 pn9 冻结探针。

观察：`vitmix_push.py` h_mix 第 1 轮 val(flip)=0.7427 / test(flip)=0.6969，
比 pn9 探针的 0.7614 / 0.7146 都低。它用的混合是
**PV 14,771 + pv_extra 18,547 + PD-train×3 20,160 → 源域 62% / 目标域 38%**，
而 v7 那份"确实有效"的配方是 **源域 42% / 目标域 58%**（pv_per_class=600、不重复 pv_extra）。
所以第一嫌疑人是**配比**，不是"混合域这件事"。

主干冻结时特征与配比无关 → 有了 `model/extract_src_features.py` 的源域特征缓存，
就可以在这台机器上几十秒扫完一个比例，而不用每次都在 910B 上烧 30 分钟一轮。

纪律（与全仓一致）：
  · 所有配置的**选择只看 val**；test 只在最后对"val 选出的那个"做一次配对比较；
  · 同时报"每个比例各自的 test"作为描述性对照，但**不拿它挑参数**；
  · 判定门：相对 pn9 成员 Δtest ≥1.5pp 且配对 CI 下界 >0 才算改进（452 张 ±4.4pp）。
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

R = os.path.join(ROOT, "results")
SRC = os.path.join(R, "_src_feature_cache")
POOL = "mean"
NCLS = len(CLASSES27)


def load(path):
    z = np.load(path, allow_pickle=True)
    return z[POOL].astype(np.float32), z["y"].astype(int)


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def softmax_reg(X, y, iters=600, l2=1e-4, ls=0.05, seed=0, balanced=False):
    """27 类 softmax 回归（numpy，特征已 L2 归一化）。balanced=按类频次反比加权。"""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = rng.normal(0, 0.01, (d, NCLS))
    b = np.zeros(NCLS)
    oh = np.zeros((n, NCLS), dtype=np.float32) + ls / (NCLS - 1)
    oh[np.arange(n), y] = 1.0 - ls + ls / (NCLS - 1)
    wcls = None
    if balanced:
        cnt = np.bincount(y, minlength=NCLS).astype(np.float64)
        cnt[cnt == 0] = 1.0
        wcls = (cnt.sum() / (NCLS * cnt))[y]
        wcls /= wcls.mean()
    lr = 0.4
    for it in range(iters):
        z = X @ W + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        if wcls is None:
            g = (p - oh) / n
            G = X.T @ g + l2 * W
            gb = g.sum(0)
        else:
            g = (p - oh) * wcls[:, None] / wcls.sum()
            G = X.T @ g + l2 * W
            gb = g.sum(0)
        W -= lr * G
        b -= lr * gb
        lr *= 0.997
    return W, b


def acc(P, y):
    return float((P.argmax(1) == y).mean())


def boot(pa, pb, y, n=4000, seed=17):
    ca = (pa == y).astype(int)
    cb = (pb == y).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="0,0.25,0.5,1.0,2.0")
    ap.add_argument("--target-repeat", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(R, "mix_ratio_probe.json"))
    a = ap.parse_args()

    need = [os.path.join(SRC, t + ".npz") for t in ("pv", "extra", "pdtrain")]
    if not all(os.path.exists(p) for p in need):
        print("缺源域特征缓存，先跑 model/extract_src_features.py（需要 910B，等队列空闲）")
        return
    Xpv, ypv = load(need[0])
    Xex, yex = load(need[1])
    Xpd, ypd = load(need[2])
    Xva, yva = load(os.path.join(R, "_pn_layer9_cache", "val.npz"))
    Xte, yte = load(os.path.join(R, "_pn_layer9_cache", "test.npz"))
    src = (np.concatenate([Xpv, Xex]), np.concatenate([ypv, yex]))
    tgt = (np.tile(Xpd, (a.target_repeat, 1)), np.tile(ypd, a.target_repeat))
    rep = {"protocol": "冻结特征上换混合比例训 27 类 softmax 头；配置只看 val 选；"
                       "test 对选中者做一次配对；判据 Δ≥1.5pp 且 CI 下界>0",
           "pool": POOL, "target_repeat": a.target_repeat,
           "n_source": int(len(src[0])), "n_target": int(len(tgt[0])),
           "pn9_reference": {"val": 0.7614, "test": 0.7146}, "runs": []}
    rng = np.random.default_rng(0)
    Xva, Xte = l2n(Xva), l2n(Xte)
    probs_cache = {}

    for r in [float(x) for x in a.ratios.split(",")]:
        ns = int(round(r * len(tgt[0])))
        if ns > 0:
            idx = rng.integers(0, len(src[0]), ns)
            X = np.concatenate([tgt[0], src[0][idx]])
            y = np.concatenate([tgt[1], src[1][idx]])
        else:
            X, y = tgt[0], tgt[1]
        Xs = l2n(X)
        for balanced in (False, True):
            t0 = time.time()
            W, b = softmax_reg(Xs, y, balanced=balanced)
            pv = np.softmax(Xva @ W + b, 1)
            pt = np.softmax(Xte @ W + b, 1)
            probs_cache[(r, balanced)] = (pv, pt)
            row = {"src_per_target": r, "n_train": int(len(y)), "balanced": balanced,
                   "src_share": round(ns / max(ns + len(tgt[0]), 1), 3),
                   "val": round(acc(pv, yva), 4), "test": round(acc(pt, yte), 4),
                   "sec": int(time.time() - t0)}
            rep["runs"].append(row)
            print("r=%.2f balanced=%-5s src%%=%.0f  val=%.4f test=%.4f (%ds)" %
                  (r, balanced, row["src_share"] * 100, row["val"], row["test"], row["sec"]), flush=True)

    best = max(rep["runs"], key=lambda x: x["val"])
    rep["selected_by_val"] = best
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    pn9_te = z["pn9_test"].astype(np.float64)
    _, pt_best = probs_cache[(best["src_per_target"], best["balanced"])]
    d = round((best["test"] - rep["pn9_reference"]["test"]) * 100, 2)
    ci = boot(pt_best.argmax(1), pn9_te.argmax(1), yte)
    rep["vs_pn9_pp"], rep["vs_pn9_ci95_pp"] = d, ci
    rep["verdict"] = ("val 选中 r=%.2f/balanced=%s（源域占 %.0f%%）→ test %.4f，"
                      "相对 pn9 成员 %+.2fpp、配对 CI [%+.2f, %+.2f]pp；%s" % (
                          best["src_per_target"], best["balanced"], best["src_share"] * 100,
                          best["test"], d, ci[0], ci[1],
                          "配比确实是 h_mix 弱的原因，值得写回训练配方"
                          if (d >= 1.5 and ci[0] > 0) else
                          "CPU 侧换配比也没把头级精度抬过 pn9 → h_mix 的差距不是配比，"
                          "而是「只训头」这条路本身到顶了；要涨必须解冻主干（u4mix 那一档）"))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
