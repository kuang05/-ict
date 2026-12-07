# -*- coding: utf-8 -*-
"""嵌套交叉验证的组合器判定：把"融合层还能不能再榨"换成**不会泄漏**的问法。

为什么这一步之前所有尝试都不算数（全仓已累计 12 次 val 涨 test 跌）：
  · `fusion_classwise`（按类加权 + shrink 扫参）val .7917 → test .7035（−2.65pp）
  · `fusion_recipes`（温度/几何平均）val .7888 → test .7279
  · `decision_rules`（投票/置信门/分歧取最强）全部 test ≤ 基线
三个都是**在 val 上把参数拟合完，再拿同一个 val 报"选点精度"**，然后 test 单评。
于是 val 数字里混着拟合本身带来的乐观偏差，test 里没有——val/test 反向有一部分
不是模型问题，是**选择过程的偏差**。

本脚本用 out-of-fold 把这个偏差校正掉：
  1. val(1714) 分层 5 折；每种组合器在 4 折拟合、留出 1 折评分，拼出 **OOF val 精度**；
  2. 只有 OOF 严格优于"交付所用的格点权重"的组合器才有资格去碰 test；
  3. test 只评一次，Δtest 做配对 bootstrap 95% CI；Δ<1.5pp 或 CI 跨 0 → 记为证伪。

候选组合器（只用成员概率，零推理成本）：
  A 均匀权重 · B 格点权重（交付现状，被挑战方） · C logistic stacking（L2，特征=3×27
  log-prob ⊕ 每成员 max/熵） · D 按类权重 + 向均匀收缩（λ=0.5，权重只在训练折拟合）
  · E 逐样本置信路由（谁最自信听谁的）

产出 results/stacked_combiner.json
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
from mlp_delivery_cached import acc, boot_ci, grid_fuse  # noqa: E402

KEYS = ["v7", "dino", "pn9"]
NCLS = 27
REF = {"v7": (0.6925, 0.6903), "dino": (0.7497, 0.6681), "pn9": (0.7614, 0.7146)}


def weights_grid_of(k, rem, step):
    """长度 k、和为 rem、步长 step 的全部权重向量（与 grid_fuse 同一套网格）。"""
    if k == 1:
        return [[round(rem, 4)]]
    out = []
    n = int(round(rem / step))
    for i in range(n + 1):
        for tail in weights_grid_of(k - 1, rem - i * step, step):
            out.append([round(i * step, 4)] + tail)
    return out


def strat_folds(y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [np.array(sorted(f)) for f in folds]


def stack_features(P):
    """P:(m,n,27) → (n, m*27 + 2m)：每个成员的 log-prob 展平，再拼 max-prob 与熵。"""
    lp = np.concatenate([np.log(np.clip(p, 1e-9, None)) for p in P], axis=1)
    aux = np.stack([c for p in P for c in (p.max(1),
                                           -(p * np.log(np.clip(p, 1e-9, None))).sum(1))], 1)
    return np.concatenate([lp, aux], 1).astype(np.float64)


def fit_logistic(X, y, C=2.0, iters=300, lr=0.1):
    """手写 L2-logistic（远端 PyTorch-2.1.0 环境不保证有 sklearn，且它也没装 xgboost）。"""
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    Z = (X - mu) / sd
    d = Z.shape[1]
    W = np.zeros((NCLS, d)); b = np.zeros(NCLS)
    Y = np.eye(NCLS)[y]
    for _ in range(iters):
        s = Z @ W.T + b
        s -= s.max(1, keepdims=True)
        e = np.exp(s); p = e / e.sum(1, keepdims=True)
        W -= lr * ((p - Y).T @ Z / len(Z) + W / C)
        b -= lr * (p - Y).mean(0)
    return W, b, mu, sd


def apply_logistic(model, X):
    W, b, mu, sd = model
    s = ((X - mu) / sd) @ W.T + b
    s -= s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def fit_classwise(P, y, lam=0.5, step=0.1):
    """每类单独搜一组成员权重，再向均匀收缩 lam（训练折内拟合，不看留出折）。"""
    m = len(P)
    uni = np.full(m, 1.0 / m)
    W = np.tile(uni, (NCLS, 1))
    grid = weights_grid_of(m, 1.0, step)
    for c in range(NCLS):
        s = y == c
        if s.sum() < 8:
            continue
        best, bw = -1.0, uni
        for cand in grid:
            a = acc((np.asarray(cand)[:, None, None] * P[:, s]).sum(0), y[s])
            if a > best + 1e-12:
                best, bw = a, np.asarray(cand)
        W[c] = lam * bw + (1 - lam) * uni
    return W


def oof(kind, P, y, k=5):
    """返回该组合器的 out-of-fold 预测（n,27）概率，以及逐样本正确位。"""
    folds = strat_folds(y, k)
    proba = np.zeros_like(P[0])
    for j in range(k):
        te = folds[j]
        tr = np.concatenate([folds[i] for i in range(k) if i != j])
        Ptr, ytr = P[:, tr], y[tr]
        if kind == "A_uniform":
            f = P.sum(0) / len(P)
        elif kind == "B_grid":
            w = np.asarray(grid_w(Ptr, ytr))
            f = (w[:, None, None] * P).sum(0)
        elif kind == "C_stack":
            mdl = fit_logistic(stack_features(Ptr), ytr)
            f = apply_logistic(mdl, stack_features(P))
        elif kind == "D_classwise":
            f = np.einsum("cm,mnc->nc", fit_classwise(Ptr, ytr), P)
        elif kind == "E_confmax":
            who = P.max(2).argmax(0)
            f = P[who, np.arange(len(who))]
        proba[te] = f[te]
    return proba, (proba.argmax(1) == y)


def grid_w(P, y, step=0.1):
    best, ties = None, []
    for w in weights_grid_of(len(P), 1.0, step):
        a = acc((np.asarray(w)[:, None, None] * P).sum(0), y)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    return min(ties, key=lambda t: sum(abs(x - 1.0 / len(P)) for x in t))


def fit_full(kind, P, y):
    """在全部 val 上拟合所选组合器，返回作用在任意概率栈上的函数。"""
    if kind == "A_uniform":
        return lambda Q: Q.sum(0) / len(Q)
    if kind == "B_grid":
        w = np.asarray(grid_w(P, y))
        return lambda Q: (w[:, None, None] * Q).sum(0)
    if kind == "C_stack":
        mdl = fit_logistic(stack_features(P), y)
        return lambda Q: apply_logistic(mdl, stack_features(Q))
    if kind == "D_classwise":
        W = fit_classwise(P, y)
        return lambda Q: np.einsum("cm,mnc->nc", W, Q)
    def conf(Q):
        who = Q.max(2).argmax(0)
        return Q[who, np.arange(len(who))]
    return conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stacked_combiner.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"), "members": KEYS,
           "protocol": "5 折 OOF 选组合器；只有 OOF 严格优于格点权重才允许评 test；"
                       "test 单评 + 配对 bootstrap；Δ<1.5pp 或 CI 跨 0 记为证伪"}
    M = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    Pv = np.stack([M[k + "_val"].astype(np.float64) for k in KEYS])
    Pt = np.stack([M[k + "_test"].astype(np.float64) for k in KEYS])
    yv = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "val.npz"),
                 allow_pickle=True)["y"].astype(np.int64)
    yt = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "test.npz"),
                 allow_pickle=True)["y"].astype(np.int64)

    # ── G1 行序闸门（与 mlp_delivery_cached 同一口径，六个数字逐项一致才继续）──
    g1 = {}
    for k, (rv, rt) in REF.items():
        gv, gt = round(acc(M[k + "_val"], yv), 4), round(acc(M[k + "_test"], yt), 4)
        g1[k] = [gv, rv, gt, rt]
        if abs(gv - rv) > 6e-4 or abs(gt - rt) > 6e-4:
            rep["aborted"] = "gate1_alignment"
            rep["gate1"] = g1
            json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print("中止：缓存行序对不上 %s（%s）" % (k, g1[k]), flush=True)
            return
    rep["gate1"] = g1
    print("G1 行序对齐通过（六个数字逐项一致）", flush=True)

    base = grid_fuse({k: {"val": Pv[i], "test": Pt[i]} for i, k in enumerate(KEYS)},
                     KEYS, yv, yt)
    rep["delivery_baseline"] = {k: v for k, v in base.items() if not k.startswith("_")}
    print("交付三路 val=%.4f test=%.4f w=%s" % (base["val"], base["test"], base["weights"]),
          flush=True)

    kinds = ["A_uniform", "B_grid", "C_stack", "D_classwise", "E_confmax"]
    oof_acc, oof_hit = {}, {}
    for kind in kinds:
        t0 = time.time()
        _, hit = oof(kind, Pv, yv)
        oof_acc[kind] = {"oof_val": round(float(hit.mean()), 4),
                         "n_correct": int(hit.sum()), "sec": round(time.time() - t0, 1)}
        oof_hit[kind] = hit
        print("OOF %-11s = %.4f (%d/1714, %.0fs)" %
              (kind, hit.mean(), hit.sum(), time.time() - t0), flush=True)
    rep["oof"] = oof_acc
    win = max(kinds, key=lambda k: (oof_acc[k]["oof_val"], -oof_acc[k]["sec"]))
    rep["best_by_oof"] = win
    if oof_acc[win]["oof_val"] <= oof_acc["B_grid"]["oof_val"]:
        rep["verdict"] = ("OOF 判据结束：最好的组合器 %s OOF=%.4f 并不优于交付所用的格点权重 "
                          "OOF=%.4f → 融合层在跨折意义上确实榨不出东西，交付保持三路 73.01%%" %
                          (win, oof_acc[win]["oof_val"], oof_acc["B_grid"]["oof_val"]))
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(rep["verdict"], flush=True)
        return

    fn = fit_full(win, Pv, yv)
    ft = fn(Pt)
    d = round((acc(ft, yt) - base["test"]) * 100, 2)
    ci = boot_ci(ft, base["_ft"], yt)
    rep["test_once"] = {"combiner": win, "test": round(acc(ft, yt), 4), "delta_pp": d,
                        "ci95_pp": ci, "adopted": bool(d >= 1.5 and ci[0] > 0)}
    rep["verdict"] = ("入选：%s 的 OOF(%.4f) 与 test(Δ%+.2fpp, CI 下界 %+.2f) 同向通过 → "
                      "交付组合器应改用它" % (win, oof_acc[win]["oof_val"], d, ci[0])) \
        if rep["test_once"]["adopted"] else \
        ("证伪：%s 的 OOF 更高（%.4f > 格点 %.4f）但 test Δ=%+.2fpp CI=%s 未过 1.5pp/CI 门槛 → "
         "OOF 已把 val 的乐观偏差校正掉，剩下的差异是真没有；交付仍是三路 73.01%%" %
         (win, oof_acc[win]["oof_val"], oof_acc["B_grid"]["oof_val"], d, ci))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
