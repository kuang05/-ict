# -*- coding: utf-8 -*-
"""作物内两两专家（crop-pairwise experts）：把 `pairwise_expert.py` 的作用面从 3 张扩到全量。

`pairwise_expert.py`（results/pairwise_expert.json）证明了信号存在（val 上 25 次翻转修对 14 次，
56% 精度 > 抛硬币），但它只敢在"底分前二差距 <δ 且这对恰好在 val 里混过"时出手，
test 上只触发 3 次 → 被噪声吃掉。而错误的最大桶就是**同作物内选错病害**
（test 73/122=16.15%；本次实测 val 错误里 56.5% 是同作物内错）。

于是这一步不做"稀疏复核"，而是**给每个同作物类对都训一个二分类专家**，
把 top-1 与同类目内所有竞争者逐一对决，得票最高且超过门槛 m 才翻转。
只有一个自由参数（m），**m 只在 val 上选**；test 评一次 + 配对 bootstrap + 随机同意空对照。

诚实预设：这本质上是把"作物约束解码 + 类间加权"这两条已证伪的路做成**有监督版**。
所以它要么明显涨（≥1.5pp 且 CI 下界>0），要么就该被记成第 15 次证伪——两条都是有用结论。
"""
import argparse
import json
import os
import sys
import time
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")
R = os.path.join(ROOT, "results")
W0 = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}
MIN_N = 25


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def fit_lr(Xa, Xb, l2=1e-3, iters=300, seed=0):
    X = l2n(np.concatenate([Xa, Xb], 0)).astype(np.float64)
    y = np.concatenate([np.zeros(len(Xa)), np.ones(len(Xb))])
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, X.shape[1])
    b, lr = 0.0, 0.5
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(X) + l2 * w)
        b -= lr * g.mean()
        lr *= 0.99
    return w, b


def crop_of(cls):
    return CLASSES27[cls].split("___")[0]


def decide(P, X, y, by_a, m, rng=None):
    """对每个样本：top1 与同作物竞争者逐一对决，取"专家说对手更像"的最大概率，超 m 就翻。"""
    pred = P.argmax(1)
    out = pred.copy()
    touched = fixed = 0
    for i in range(len(P)):
        a = int(pred[i])
        lst = by_a.get(a)
        if not lst:
            continue
        xi = l2n(X[i][None, :]).astype(np.float64)
        best_b, best_p = None, -1.0
        for (b, w, bb) in lst:
            p_b = float(1.0 / (1.0 + np.exp(-(xi @ w + bb))))
            if p_b > best_p:
                best_b, best_p = b, p_b
        flip = (best_p > m) if rng is None else (rng.random() < 0.5)
        if flip and best_b is not None:
            out[i] = best_b
            touched += 1
            if out[i] == y[i]:
                fixed += 1
    return out, touched, fixed


def boot_ci(pn, pb, y):
    ca = (pn == y).astype(int)
    cb = (pb == y).astype(int)
    rng = np.random.default_rng(5)
    d = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="mean", choices=["mean", "maxv", "cls"])
    ap.add_argument("--out", default=os.path.join(R, "crop_pairwise.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pool": a.pool, "min_n_per_class": MIN_N,
           "protocol": "同作物类对专家；唯一自由参数 m 只在 val 上选；test 评一次 + 配对 bootstrap；"
                       "附随机同意空对照", "base_weights": W0}

    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    bv = sum(w * z[k + "_val"].astype(np.float64) for k, w in W0.items())
    bt = sum(w * z[k + "_test"].astype(np.float64) for k, w in W0.items())
    bv, bt = bv / bv.sum(1, keepdims=True), bt / bt.sum(1, keepdims=True)
    tr = np.load(os.path.join(CACHE, "train.npz"), allow_pickle=True)
    va = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
    te = np.load(os.path.join(CACHE, "test.npz"), allow_pickle=True)
    Xtr, ytr = tr[a.pool].astype(np.float32), tr["y"].astype(int)
    Xva, yva = va[a.pool].astype(np.float32), va["y"].astype(int)
    Xte, yte = te[a.pool].astype(np.float32), te["y"].astype(int)

    pn_acc = float((z["pn9_val"].argmax(1) == yva).mean())
    rep["gate_align_pn9_val_acc"] = round(pn_acc, 4)
    if abs(pn_acc - 0.7614) > 0.002:
        rep["aborted"] = "row_mismatch"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：特征/概率缓存行序对不上（pn9 val=%.4f）" % pn_acc, flush=True)
        return
    base_v, base_t = bv.argmax(1), bt.argmax(1)
    err = base_v != yva
    rep["baseline"] = {"val": round(float((base_v == yva).mean()), 4),
                       "test": round(float((base_t == yte).mean()), 4)}
    rep["val_error_samecrop_share"] = round(float(np.mean(
        [crop_of(p) == crop_of(t) for p, t in zip(base_v[err], yva[err])])), 4)

    # 每个 (a,b) 有序对（同作物）训一个"b 比 a 更像"的专家，只用 train
    experts = {}
    for c in sorted({crop_of(i) for i in range(len(CLASSES27))}):
        cls_in = [i for i in range(len(CLASSES27)) if crop_of(i) == c]
        for x, y_ in combinations(cls_in, 2):
            for (a_cl, b_cl) in ((x, y_), (y_, x)):
                Xa, Xb = Xtr[ytr == a_cl], Xtr[ytr == b_cl]
                if min(len(Xa), len(Xb)) < MIN_N:
                    continue
                experts[(a_cl, b_cl)] = fit_lr(Xa, Xb)
    by_a = {}
    for (a_cl, b_cl), (w_, b_) in experts.items():
        by_a.setdefault(a_cl, []).append((b_cl, w_, b_))
    rep["n_experts"] = len(experts)
    rep["n_classes_with_rival"] = len(by_a)
    if not experts:
        rep["verdict"] = "同作物类对里没有一对满足两端各 %d 张训练图，专家训不出来" % MIN_N
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(rep["verdict"], flush=True)
        return

    grid = []
    for m in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9):
        pv, nt, nf = decide(bv, Xva, yva, by_a, m)
        grid.append({"m": m, "val": round(float((pv == yva).mean()), 4),
                     "n_touched": nt, "n_fixed": nf})
    rep["val_grid"] = grid
    best = max(grid, key=lambda g: (g["val"], g["n_fixed"]))
    rep["selected_m"] = best["m"]
    print("val 选定 m=%s val=%.4f（触达 %d 修对 %d）" % (best["m"], best["val"], best["n_touched"],
                                                        best["n_fixed"]), flush=True)

    pt, nt, nf = decide(bt, Xte, yte, by_a, best["m"])
    d_pp = round((float((pt == yte).mean()) - rep["baseline"]["test"]) * 100, 2)
    rep["test"] = {"acc": round(float((pt == yte).mean()), 4), "n_touched": nt, "n_fixed": nf,
                   "flip_precision": round(nf / max(nt, 1), 3), "delta_pp": d_pp,
                   "ci95_pp": boot_ci(pt, base_t, yte)}
    rng = np.random.default_rng(9)
    pn_, nnt, nnf = decide(bt, Xte, yte, by_a, best["m"], rng=rng)
    rep["null_control"] = {"acc": round(float((pn_ == yte).mean()), 4), "n_touched": nnt,
                           "delta_pp": round((float((pn_ == yte).mean()) - rep["baseline"]["test"]) * 100, 2)}
    ok = d_pp >= 1.5 and rep["test"]["ci95_pp"][0] > 0
    rep["adopted"] = bool(ok)
    rep["verdict"] = ("作物内两两专家有效：Δtest=%+.2fpp CI=%s（空对照 %+.2fpp，翻转精度 %.1f%%）"
                      % (d_pp, rep["test"]["ci95_pp"], rep["null_control"]["delta_pp"],
                         rep["test"]["flip_precision"] * 100)) if ok else \
        ("证伪：Δtest=%+.2fpp CI=%s；触达 %d 张、翻转精度 %.1f%%；空对照 %+.2fpp"
         % (d_pp, rep["test"]["ci95_pp"], nt, rep["test"]["flip_precision"] * 100,
            rep["null_control"]["delta_pp"]))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
