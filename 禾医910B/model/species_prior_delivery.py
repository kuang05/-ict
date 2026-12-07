# -*- coding: utf-8 -*-
"""物种先验能否改善**交付级**三路融合。

species_prior.py 只证明了 β 混合能让 PlantNet 这一路从 71.46% → 72.12%
（Δ+0.66pp，CI 跨 0，单独看不显著）。但交付是三路融合（73.01%），
单路提升不等于整体提升：若该路原本在融合中贡献的正是它的错误部分，替换后可能更差。

本脚本做交付级验证：
  · 基线：v7 0.3 + DINOv2-s 0.4 + PlantNet-probe 0.3  → test 73.01%
  · 候选：v7 0.3 + DINOv2-s 0.4 + PlantNet-species(β=0.6) 0.3
  · 并对两个变体都重新在 val 上搜最优权重（不能只换成员却不重调权重）

判据：候选在 test 上显著优于基线（配对 bootstrap CI 不跨 0）才入选。

产出 results/species_prior_delivery.json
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

NCLS = 27


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def grid(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step])


def search(P, y, step=10):
    best = (-1, None)
    for w in grid(len(P), step):
        v = acc(norm(sum(wi * p for wi, p in zip(w, P))), y)
        if v > best[0]:
            best = (v, w)
    return best


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def main():
    rep = {}
    a = get_v7()
    b = get_dinos()
    c = get_pn_frozen()
    sp = np.load(os.path.join(ROOT, "results", "_plantnet_species.npz"),
                 allow_pickle=True)

    yv, yt = a["val"][1], a["test"][1]
    if not (int((sp["yv"] != yv).sum()) == 0 and int((sp["yt"] != yt).sum()) == 0):
        raise RuntimeError("物种先验概率与其余成员标签顺序不一致")

    # 基线三路
    Vb = [a["val"][0], b["val"][0], c["val"][0]]
    Tb = [a["test"][0], b["test"][0], c["test"][0]]
    vb, wb = search(Vb, yv)
    pb_te = norm(sum(w * p for w, p in zip(wb, Tb)))
    rep["baseline"] = {"weights": wb.tolist(), "val": round(vb, 4),
                       "test": round(acc(pb_te, yt), 4)}

    # 候选三路（PlantNet 换成物种先验版本）
    Vc = [a["val"][0], b["val"][0], sp["pv"]]
    Tc = [a["test"][0], b["test"][0], sp["pt"]]
    vc, wc = search(Vc, yv)
    pc_te = norm(sum(w * p for w, p in zip(wc, Tc)))
    rep["candidate_species"] = {"weights": wc.tolist(), "val": round(vc, 4),
                                "test": round(acc(pc_te, yt), 4)}

    # 固定同权重对比（隔离"权重变化"与"成员变化"两个因素）
    p_fix_b = norm(sum(w * p for w, p in zip(wb, Tb)))
    p_fix_c = norm(sum(w * p for w, p in zip(wb, Tc)))
    rep["fixed_weights_0.3_0.4_0.3"] = {
        "baseline_test": round(acc(p_fix_b, yt), 4),
        "candidate_test": round(acc(p_fix_c, yt), 4),
        "delta_pp": round(100 * (acc(p_fix_c, yt) - acc(p_fix_b, yt)), 2)}

    d_fix = (p_fix_c.argmax(1) == yt).astype(np.float64) - \
            (p_fix_b.argmax(1) == yt).astype(np.float64)
    d_opt = (pc_te.argmax(1) == yt).astype(np.float64) - \
            (pb_te.argmax(1) == yt).astype(np.float64)
    rep["fixed_delta_ci95_pp"] = boot(d_fix)
    rep["optimized_delta_pp"] = round(100 * float(d_opt.mean()), 2)
    rep["optimized_delta_ci95_pp"] = boot(d_opt)
    rep["optimized_delta_significant"] = bool(
        rep["optimized_delta_ci95_pp"][0] > 0 or rep["optimized_delta_ci95_pp"][1] < 0)

    print(json.dumps({k: rep[k] for k in
                      ("baseline", "candidate_species", "fixed_weights_0.3_0.4_0.3",
                       "fixed_delta_ci95_pp", "optimized_delta_pp",
                       "optimized_delta_ci95_pp")}, indent=2), flush=True)

    ok = (rep["optimized_delta_pp"] > 0 and rep["optimized_delta_significant"]
          and rep["candidate_species"]["val"] > rep["baseline"]["val"])
    if ok:
        rep["verdict"] = "入选：物种先验在交付级三路融合中带来显著增益"
    elif rep["optimized_delta_pp"] > 0:
        rep["verdict"] = ("不入选：方向为正（%+.2fpp）但不显著，test n=452 无法支撑，"
                          "保留现行交付以免过拟合" % rep["optimized_delta_pp"])
    else:
        rep["verdict"] = "不入选：物种先验在交付级融合中无增益"
    print("裁定:", rep["verdict"], flush=True)

    with open(os.path.join(ROOT, "results", "species_prior_delivery.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/species_prior_delivery.json", flush=True)


if __name__ == "__main__":
    main()
