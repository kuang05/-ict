# -*- coding: utf-8 -*-
"""用有功效的 CV 判"成员集合"的高低——把今晚那个 +1.33pp 的候选单独裁决掉。

背景：`member_diversity` 里最强的不是"第 4 路"，而是
**把 pn9（mean 池化 + 线性头）换成 mean_mlp128 + maxv_mlp128 两路 MLP 头**：
官方口径 val .7940（+0.99pp）/** test .7434（+1.33pp）**，两端第一次同向。
但 452 张 test 的配对 CI 是 [−0.44, +3.10]，按"Δ≥1.5pp 且 CI 下界>0"只能记证伪。

我不打算靠降门槛来采纳它，而是换一个**有功效的判据**去问同一件事：
  · `cv_head_capacity.py` 已经把各池化/各头的 **out-of-fold 概率**落在
    `_cv_head_oof*.npz`（8,886 张，CI 约 ±1.1pp）；
  · 这里在这些 OOF 概率上做**再套一层折**的成员集合比较：
    第 j 折的权重只用其它 4 折的 OOF 概率拟合，再回到第 j 折评分——
    被评的那批样本其概率本身没参与过权重拟合（二阶暴露见下面的限制说明）。
  · 集合之间做逐样本配对 bootstrap。

必须写清的限制：OOF 概率全部是"在同分布 8,886 张上训练"的探针，所以这个判据回答的是
**哪种探针/池化组合更能用尽这批特征**，它判方向；跨域主口径仍然是 PlantDoc 官方划分的
73.01%，本脚本不产生任何可对外替代它的数字。若两边给出不同结论，按仓库纪律以官方口径为准，
并把这条差异作为"域差才是瓶颈、探针容量不是"的证据披露出去。

还有一条二阶暴露要说在前面：第 j 折的评分用的是"没见过第 j 折"的 OOF 概率，但拟合权重用的
那些 OOF 概率来自"见过第 j 折标签"的模型。这不是一阶泄漏，但也不是纯净的双层嵌套，
所以这里只用于判**方向与效应量级**（≥2pp 才可信），不用于产出任何对外数字。

产出 results/cv_fuse_sets.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def folds(y, k=5, seed=42):
    """必须与 cv_head_capacity.folds 完全一致（同函数、同 seed、同 y 顺序），
    否则这里的"权重只用其它折拟合"就落不回同一批留出样本。"""
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            out[j % k].append(i)
    return [np.array(sorted(f)) for f in out]


def grid(k, rem, step):
    if k == 1:
        return [[round(rem, 4)]]
    out = []
    n = int(round(rem / step))
    for i in range(n + 1):
        for tail in grid(k - 1, rem - i * step, step):
            out.append([round(i * step, 4)] + tail)
    return out


def fit_weights(P, y, step=0.1):
    best, ties = None, []
    for w in grid(len(P), 1.0, step):
        a = acc((np.asarray(w)[:, None, None] * P).sum(0), y)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    return np.asarray(min(ties, key=lambda t: sum(abs(x - 1.0 / len(P)) for x in t)))


def cv_set(P, y, k=5):
    """P: (m, n, 27) OOF 概率；返回"权重也是 out-of-fold 拟合"的逐样本预测概率。"""
    fs = folds(y, k)
    out = np.zeros_like(P[0])
    wlog = []
    for j in range(k):
        te = fs[j]
        tr = np.concatenate([fs[i] for i in range(k) if i != j])
        w = fit_weights(P[:, tr], y[tr])
        out[te] = (w[:, None, None] * P[:, te]).sum(0)
        wlog.append([round(float(x), 3) for x in w])
    return out, wlog


def boot(pa, pb, y, n=2000, seed=7):
    ca = (pa.argmax(1) == y).astype(np.float64)
    cb = (pb.argmax(1) == y).astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2),
            round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "cv_fuse_sets.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"),
           "protocol": "集合内权重也用再套一层的 OOF 拟合；逐样本配对 bootstrap；"
                       "本判据只判方向（同分布内功效），跨域主口径仍是官方 73.01%"}
    pools, y = {}, None
    for pool, fn in (("mean", "_cv_head_oof.npz"), ("maxv", "_cv_head_oof_maxv.npz"),
                     ("cls", "_cv_head_oof_cls.npz")):
        p = os.path.join(R, fn)
        if not os.path.exists(p):
            print("缺 %s（该池化 CV 还没跑）" % fn, flush=True)
            continue
        z = np.load(p, allow_pickle=True)
        if y is None:
            y = z["y"].astype(np.int64)
        for k in ("linear", "mlp128", "mlp256"):
            if k in z.files:
                pools["%s_%s" % (pool, k)] = z[k].astype(np.float64)
    if not pools or y is None:
        print("没有任何 OOF，先跑 cv_head_capacity.py", flush=True)
        sys.exit(2)
    rep["n"] = int(len(y))
    rep["members_available"] = sorted(pools)
    print("OOF 成员 %d 个，样本 %d 张" % (len(pools), len(y)), flush=True)

    SETS = {
        "两路线性(≈pn9 同族)": ["mean_linear", "maxv_linear"],
        "mean_mlp128 单路": ["mean_mlp128"],
        "mean+maxv 双 MLP128": ["mean_mlp128", "maxv_mlp128"],
        "线性+双 MLP128 三路": ["mean_linear", "mean_mlp128", "maxv_mlp128"],
        "mean+maxv 双 MLP256": ["mean_mlp256", "maxv_mlp256"],
    }
    ref_name = "两路线性(≈pn9 同族)"
    got, res = {}, {}
    for nm, keys in SETS.items():
        have = [k for k in keys if k in pools]
        if len(have) != len(keys):
            print("跳过 %s（缺 %s）" % (nm, set(keys) - set(have)), flush=True)
            continue
        P = np.stack([pools[k] for k in have])
        pr, wl = cv_set(P, y)
        got[nm] = pr
        res[nm] = {"members": have, "cv_acc": round(acc(pr, y), 4),
                   "weights_per_fold": wl, "ci95_pp": [round(x * 100, 2) for x in
                                                       _wilson(acc(pr, y), len(y))]}
        print("集合 %-22s CV=%.4f (n=%d)" % (nm, acc(pr, y), len(y)), flush=True)
    rep["sets"] = res
    if ref_name in got:
        rep["paired_vs_reference"] = {}
        for nm, pr in got.items():
            if nm == ref_name:
                continue
            d = round((acc(pr, y) - acc(got[ref_name], y)) * 100, 2)
            ci = boot(pr, got[ref_name], y)
            rep["paired_vs_reference"][nm] = {
                "delta_pp": d, "ci95_pp": ci, "significant": bool(ci[0] > 0 or ci[1] < 0)}
            print("%s vs 参考：%+.2fpp CI=%s %s" %
                  (nm, d, ci, "显著" if (ci[0] > 0 or ci[1] < 0) else "不显著"), flush=True)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote " + a.out, flush=True)


def _wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [c - hw, c + hw]


if __name__ == "__main__":
    main()
