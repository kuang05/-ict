# -*- coding: utf-8 -*-
"""配对专家（pairwise confuser expert）：只针对"作物判对、病害判错"这一桶错误做二选一复核。

为什么这条值得做、且和以前试过的不一样：
  · `results/error_anatomy.json`：test 的 122 个错里 **73 个（16.15%）是作物对、病害错**，
    这是最大的一桶，而且**同作物内的两个病害天然是一个二分类问题**；
  · `decision_rules.json`：漏掉的里面 **36/48 个真实类就排在融合概率的第 2 位** ——
    也就是说错误大多"只差一次排序"，但当时**没有任何信号**能判断第 2 更可信，所以整条被证伪；
  · 之前试过的是**作物级**约束（crop-constrained，已证伪：作物后验裁不动）和
    **类间加权融合**（已证伪：每类 53 个 val 样本搜 3 权重必过拟合）。
    **用缓存特征单独训一个二分类器去复核一对高分易混类**，本仓从没做过。

数据（全 CPU，零 NPU 占用）：特征缓存 `results/_pn_layer9_cache/{train,val,test}.npz`
（PlantNet 第9层 mean/maxv/cls，768 维），底分是交付口径三路融合 0.3/0.4/0.3。

纪律（本仓的血泪教训，违反即作废）：
  1. **选哪些对、门限 (δ,m) 一律只看 val**；pairs 也从 val 错误里取，绝不从 test 取；
  2. test 只在参数定死后评**一次**，并和底分做配对 bootstrap 95% CI；
  3. 另跑一个**空对照**（同一批专家，但翻转规则换成随机同意）——
     如果空对照也能"涨"，说明是自由度在骗人，不是专家有效；
  4. Δtest <1.5pp 或 CI 跨 0 → 记证伪。
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")
R = os.path.join(ROOT, "results")
NCLS = len(CLASSES27)
W0 = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def base_fuse(z):
    v = sum(w * z[k + "_val"].astype(np.float64) for k, w in W0.items())
    t = sum(w * z[k + "_test"].astype(np.float64) for k, w in W0.items())
    return v / v.sum(1, keepdims=True), t / t.sum(1, keepdims=True)


def fit_lr(Xa, Xb, l2=1e-3, iters=400, seed=0):
    """两类的 softmax 回归（numpy，L2）。特征先 L2 归一化到单位球。"""
    X = l2n(np.concatenate([Xa, Xb], 0)).astype(np.float64)
    y = np.concatenate([np.zeros(len(Xa)), np.ones(len(Xb))])
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, d)
    b = 0.0
    lr, wd = 0.5, l2 * len(X)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        gw = X.T @ g / len(X) + l2 * w
        gb = g.mean()
        w -= lr * gw
        b -= lr * gb
        lr *= 0.995
    return w, b


def expert_prob(w, b, X):
    """专家给出"属于真实类 b"的概率。必须与 fit_lr 同口径：先 L2 归一化再打分数。"""
    return 1.0 / (1.0 + np.exp(-(l2n(X).astype(np.float64) @ w + b)))


def boot_ci(pred_new, pred_base, y):
    ca = (pred_new == y).astype(int)
    cb = (pred_base == y).astype(int)
    rng = np.random.default_rng(11)
    n = len(y)
    d = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n, n)
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "pairwise_expert.json"))
    ap.add_argument("--pool", default="mean", choices=["mean", "maxv", "cls"])
    ap.add_argument("--top-pairs", type=int, default=12)
    ap.add_argument("--min-val-count", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "pool": a.pool,
           "protocol": "pairs 与门限 (δ,m) 只由 val 决定；test 评一次 + 配对 bootstrap；"
                       "附随机同意空对照；Δ<1.5pp 或 CI 跨 0 记证伪",
           "base_weights": W0}

    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    bv, bt = base_fuse(z)
    tr = np.load(os.path.join(CACHE, "train.npz"), allow_pickle=True)
    va = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
    te = np.load(os.path.join(CACHE, "test.npz"), allow_pickle=True)
    Xtr, ytr = tr[a.pool].astype(np.float32), tr["y"].astype(int)
    Xva, yva = va[a.pool].astype(np.float32), va["y"].astype(int)
    Xte, yte = te[a.pool].astype(np.float32), te["y"].astype(int)
    # 行序闸门：特征缓存与概率缓存必须同一套枚举顺序，否则就是"拿别人的分数复核自己的图"。
    # pn9 的 val 精度 0.7614 是已知锚点，对不上就说明两份缓存错位，整条实验作废。
    pn_acc = float((z["pn9_val"].argmax(1) == yva).mean())
    rep["gate_align_pn9_val_acc"] = round(pn_acc, 4)
    if abs(pn_acc - 0.7614) > 0.002:
        rep["aborted"] = "feature_prob_row_mismatch"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：特征/概率缓存行序不一致（pn9 val=%.4f，应为 0.7614）" % pn_acc, flush=True)
        return
    base_v, base_t = bv.argmax(1), bt.argmax(1)
    rep["baseline"] = {"val": round(float((base_v == yva).mean()), 4),
                       "test": round(float((base_t == yte).mean()), 4)}
    rep["same_crop_share_val"] = float(np.mean([
        CLASSES27[p].split("___")[0] == CLASSES27[t].split("___")[0]
        for p, t in zip(base_v[base_v != yva], yva[base_v != yva])]))

    # ── 1. 从 val 错误取高分易混对（真实类=第二候选的优先） ──
    rank2 = np.argsort(-bv, 1)[:, 1]
    cand = Counter()
    for p, t, r2 in zip(base_v[base_v != yva], yva[base_v != yva], rank2[base_v != yva]):
        if t == r2:
            cand[(t, p)] += 1
    pairs = [k for k, c in sorted(cand.items(), key=lambda kv: -kv[1])
             if c >= a.min_val_count][: a.top_pairs]
    rep["pairs_from_val"] = [{"true": CLASSES27[t], "pred": CLASSES27[p], "n_val": c}
                             for (t, p), c in ((k, cand[k]) for k in pairs)]
    if not pairs:
        rep["verdict"] = "val 里凑不出满足最小样本数的易混对"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    # ── 2. 每对训一个二分类专家（只用 train） ──
    experts = {}
    for (t, p) in pairs:
        Xa, Xb = Xtr[ytr == p], Xtr[ytr == t]          # a=底分选出的错类, b=真实类
        if min(len(Xa), len(Xb)) < 15:
            continue
        experts[(t, p)] = fit_lr(Xa, Xb)
    rep["n_experts"] = len(experts)
    if not experts:
        rep["verdict"] = "train 里这些对的样本都不足 15，专家训不出来"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    def apply_rule(P, X, y, delta, m, rng=None):
        """底分 top1=a、top1-top2 差距 <δ 且专家说 b 概率 >m → 翻到 b。返回新预测与计数。"""
        pred = P.argmax(1).copy()
        srt = np.argsort(-P, 1)
        top1, top2 = srt[:, 0], srt[:, 1]
        gap = P[np.arange(len(P)), top1] - P[np.arange(len(P)), top2]
        n_flip = n_ok = 0
        for (t, p), (w, b) in experts.items():
            sel = np.where((top1 == p) & (top2 == t) & (gap < delta))[0]
            if not len(sel):
                continue
            pr = expert_prob(w, b, X[sel])
            hit = pr > m if rng is None else rng.random(len(sel)) < 0.5
            for i, s in enumerate(sel):
                if hit[i]:
                    n_flip += 1
                    pred[s] = t
                    if pred[s] == y[s]:
                        n_ok += 1
        return pred, n_flip, n_ok

    # ── 3. 门限只在 val 上选 ──
    grid = []
    for delta in (0.02, 0.05, 0.10, 0.20, 0.35):
        for m in (0.5, 0.6, 0.7, 0.8):
            pv, nf, nok = apply_rule(bv, Xva, yva, delta, m)
            grid.append({"delta": delta, "m": m, "val": round(float((pv == yva).mean()), 4),
                         "n_flip": nf, "n_fixed": nok})
    best = max(grid, key=lambda g: (g["val"], g["n_fixed"]))
    rep["val_grid_top"] = sorted(grid, key=lambda g: -g["val"])[:6]
    rep["selected_gate"] = best
    print(json.dumps(best, ensure_ascii=False), flush=True)

    # ── 4. test 只评一次 ──
    pt, nf, nok = apply_rule(bt, Xte, yte, best["delta"], best["m"])
    d_pp = round((float((pt == yte).mean()) - rep["baseline"]["test"]) * 100, 2)
    rep["test"] = {"acc": round(float((pt == yte).mean()), 4), "n_flip": nf, "n_fixed": nok,
                   "delta_pp": d_pp, "ci95_pp": boot_ci(pt, base_t, yte)}

    # ── 5. 空对照：同一批专家、同样翻转数量，但同意与否随机 ──
    rng = np.random.default_rng(3)
    pnull, nnf, nnok = apply_rule(bt, Xte, yte, best["delta"], best["m"], rng=rng)
    rep["null_control"] = {"acc": round(float((pnull == yte).mean()), 4),
                           "n_flip": nnf, "delta_pp": round(
        (float((pnull == yte).mean()) - rep["baseline"]["test"]) * 100, 2)}

    ok = d_pp >= 1.5 and rep["test"]["ci95_pp"][0] > 0
    rep["adopted"] = bool(ok)
    rep["verdict"] = ("配对专家有效：Δtest=%+.2fpp CI=%s（空对照 %+.2fpp）" %
                      (d_pp, rep["test"]["ci95_pp"], rep["null_control"]["delta_pp"])) if ok else \
        ("证伪：Δtest=%+.2fpp CI=%s；空对照（随机同意）%+.2fpp —— 门限自由度本身就能造出这个量级的假象"
         % (d_pp, rep["test"]["ci95_pp"], rep["null_control"]["delta_pp"]))
    rep["wall_sec"] = int(time.time() - t0)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
