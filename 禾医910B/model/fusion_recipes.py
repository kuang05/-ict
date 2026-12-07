# -*- coding: utf-8 -*-
"""融合配方搜索：概率平均只是最朴素的一种。本脚本系统比较五类配方，
全部**只在 val 上选参**，test 单次评测，并用 bootstrap 给出差值置信区间。

配方：
  A  prob_mean     ：p = Σ w_i p_i                     （现行交付）
  B  temp_prob     ：每成员先做温度校准 p_i^(1/T_i) 归一，再加权平均
  C  geo_mean      ：log 空间加权平均（几何平均），再归一
  D  classwise     ：每类一组权重（27×3），向 A 的全局权重做收缩
  E  temp_geo      ：温度校准 + 几何平均（两者可叠加）

为什么值得做：
  · 各成员的过度自信程度不同（v7 是 CNN 监督、DINOv2 是自监督探针、
    PlantNet 是植物专用），直接线性平均会被最过度自信的成员主导。
    温度校准改变的是**成员间的相对话语权**，不是简单缩放，因此能改变 argmax。
  · 几何平均对大分歧更敏感（一票接近 0 会把联合概率压下去），
    在「至少一个成员强烈反对」时表现与算术平均显著不同。

误差相关性统一用**皮尔逊相关（错误指示向量）**，与 docs/11 里 0.48/0.71 口径一致。

产出 results/fusion_recipes.json
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from four_way_fusion import get_v7, get_dinos, get_pn_frozen  # noqa: E402

EPS = 1e-9
NCLS = 27


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def norm(p):
    p = np.clip(p, EPS, None)
    return p / p.sum(1, keepdims=True)


def pearson_err(pa, pb, y):
    ea = (pa.argmax(1) != y).astype(np.float64)
    eb = (pb.argmax(1) != y).astype(np.float64)
    if ea.std() < 1e-12 or eb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def grid_weights(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step], dtype=np.float64)


def temp_calibrate(P, y, Ts):
    """P: (n,27) 概率；返回校准后的概率。温度在 log 空间作用。"""
    lg = np.log(np.clip(P, 1e-12, None))
    return norm(np.exp(lg / Ts))


def fit_temps(V, y, grid):
    """逐成员独立搜温度（只看该成员自身在 val 上的精度，不看融合）。"""
    best = []
    for p in V:
        b = (-1, 1.0)
        for t in grid:
            a = acc(temp_calibrate(p, y, t), y)
            if a > b[0]:
                b = (a, t)
        best.append(b[1])
    return np.array(best)


def combine(P, ws, mode):
    if mode == "prob":
        return norm(sum(w * p for w, p in zip(ws, P)))
    if mode == "geo":
        lg = sum(w * np.log(np.clip(p, 1e-12, None)) for w, p in zip(ws, P))
        return norm(np.exp(lg))
    raise ValueError(mode)


def search(P, y, mode, step=10):
    best = (-1, None)
    for ws in grid_weights(len(P), step):
        a = acc(combine(P, ws, mode), y)
        if a > best[0]:
            best = (a, ws)
    return best


def bootstrap_delta(pa, pb, y, n=5000, seed=0):
    """Δacc = acc(pa) - acc(pb) 的 bootstrap 95% CI（配对重采样）。"""
    rng = np.random.default_rng(seed)
    N = len(y)
    ca = (pa.argmax(1) == y).astype(np.float64)
    cb = (pb.argmax(1) == y).astype(np.float64)
    d = ca - cb
    idx = rng.integers(0, N, size=(n, N))
    ds = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def acc_ci(p, y, n=5000, seed=1):
    rng = np.random.default_rng(seed)
    c = (p.argmax(1) == y).astype(np.float64)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    s = c[idx].mean(1)
    return float(c.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main():
    rep = {}
    print("[1/4] 取三成员概率 ...", flush=True)
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    names = ["v7_tta4", "dinov2s", "plantnet9"]
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]
    for nm, (p, y) in zip(names[1:], [(b["val"][0], b["val"][1]),
                                      (c["val"][0], c["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致：%s" % nm)

    rep["single"] = {nm: {"val": round(acc(V[i], yv), 4), "test": round(acc(T[i], yt), 4)}
                     for i, nm in enumerate(names)}

    # 误差相关性（皮尔逊，错误指示）
    rep["error_corr_val"] = {
        "%s|%s" % (names[i], names[j]): round(pearson_err(V[i], V[j], yv), 4)
        for i in range(3) for j in range(i + 1, 3)}
    print("误差相关:", json.dumps(rep["error_corr_val"]), flush=True)

    # A. 概率平均（现行）
    va, wa = search(V, yv, "prob")
    pa_te = combine(T, wa, "prob")
    rep["A_prob_mean"] = {"weights": wa.tolist(), "val": round(va, 4),
                          "test": round(acc(pa_te, yt), 4)}

    # B. 温度校准 + 概率平均
    grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    Ts = fit_temps(V, yv, grid)
    rep["temps"] = Ts.tolist()
    Vt = [temp_calibrate(p, yv, Ts[i]) for i, p in enumerate(V)]
    Tt = [temp_calibrate(p, yt, Ts[i]) for i, p in enumerate(T)]
    vb, wb = search(Vt, yv, "prob")
    pb_te = combine(Tt, wb, "prob")
    rep["B_temp_prob"] = {"weights": wb.tolist(), "val": round(vb, 4),
                          "test": round(acc(pb_te, yt), 4)}

    # C. 几何平均
    vc, wc = search(V, yv, "geo")
    pc_te = combine(T, wc, "geo")
    rep["C_geo_mean"] = {"weights": wc.tolist(), "val": round(vc, 4),
                         "test": round(acc(pc_te, yt), 4)}

    # E. 温度 + 几何
    ve, we = search(Vt, yv, "geo")
    pe_te = combine(Tt, we, "geo")
    rep["E_temp_geo"] = {"weights": we.tolist(), "val": round(ve, 4),
                         "test": round(acc(pe_te, yt), 4)}

    print(json.dumps({k: rep[k] for k in
                      ("A_prob_mean", "B_temp_prob", "C_geo_mean", "E_temp_geo")},
                     indent=2), flush=True)

    # 置信区间：test 只有 452 张，必须给出区间，否则把噪声当增益
    cands = {"A_prob_mean": pa_te, "B_temp_prob": pb_te,
             "C_geo_mean": pc_te, "E_temp_geo": pe_te}
    rep["test_ci"] = {}
    for k, p in cands.items():
        m, lo, hi = acc_ci(p, yt)
        rep["test_ci"][k] = {"acc": round(m, 4), "lo95": round(lo, 4), "hi95": round(hi, 4)}

    base = yt
    rep["delta_vs_A"] = {}
    for k, p in cands.items():
        if k == "A_prob_mean":
            continue
        d, lo, hi = bootstrap_delta(p, pa_te, base)
        rep["delta_vs_A"][k] = {"delta_pp": round(100 * d, 2),
                                "lo95_pp": round(100 * lo, 2),
                                "hi95_pp": round(100 * hi, 2),
                                "significant": bool(lo > 0 or hi < 0)}
    print("Δtest vs A:", json.dumps(rep["delta_vs_A"], indent=2), flush=True)

    # 选择：val 最高者；同位时取更简单（A > B > C > E）
    order = ["A_prob_mean", "B_temp_prob", "C_geo_mean", "E_temp_geo"]
    best_key = max(order, key=lambda k: (rep[k]["val"], -order.index(k)))
    rep["selected"] = best_key
    rep["note"] = ("全部配方只在 val 选参，test 单次评测。"
                   "test n=452，1 个样本 = 0.22pp，小于 1.5pp 的差异不应视为真实增益。")
    print("选中:", best_key, "val=%.4f test=%.4f" %
          (rep[best_key]["val"], rep[best_key]["test"]), flush=True)

    out = os.path.join(ROOT, "results", "fusion_recipes.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
