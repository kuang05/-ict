# -*- coding: utf-8 -*-
"""SigLIP 作为第四成员的接入评估。

问题：SigLIP 线性探针只有 47.12%，远弱于现有三成员（v7 67.5 / DINOv2-s / PlantNet）。
唯一可能的价值来源是**误差互补**——若其错误与三成员低相关，融合仍可能增益。

本脚本：
  1. 复用 four_way_fusion 的成员产出函数，得到 v7(TTA4) / DINOv2-s / PlantNet9 的 val/test 概率
  2. 读入 SigLIP 探针概率（results/_siglip_probs.npz，顺序与 Raw 一致）
  3. 输出成对误差相关性矩阵（硬指标：低相关才有融合价值）
  4. 在 val 上网格搜索 3 路（部署配置）与 4 路权重，test 只评一次
  5. 给出结论：SigLIP 是否入选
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


def pair_err_corr(pa, pb, y):
    """成对误差相关性：在「至少一个错」的样本上，两个模型错误指示向量的 Phi 系数。
    值越低说明犯错样本越不重叠，融合潜力越大。"""
    ea = (pa.argmax(1) != y).astype(np.float64)
    eb = (pb.argmax(1) != y).astype(np.float64)
    mask = (ea + eb) > 0
    if mask.sum() == 0:
        return 0.0
    a, b = ea[mask], eb[mask]
    p11 = float((a * b).mean())
    pa1 = float(a.mean())
    pb1 = float(b.mean())
    den = np.sqrt(pa1 * (1 - pa1) * pb1 * (1 - pb1))
    if den < 1e-12:
        return 0.0
    return float((p11 - pa1 * pb1) / den)


def grid_weights(n, step=10):
    """n 个非负权重，步长 1/step，和为 1。"""
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield [c / step for c in cs] + [last / step]


def fuse(probs, ws):
    out = np.zeros_like(probs[0])
    for p, w in zip(probs, ws):
        out = out + w * p
    return out


def main():
    rep = {"protocol": "权重仅在 val 上搜；test 单次评测；开方后归一融合"}

    print("[1/4] 取 v7 (TTA4) ...", flush=True)
    a = get_v7()
    print("[2/4] 取 DINOv2-s 探针 ...", flush=True)
    b = get_dinos()
    print("[3/4] 取 PlantNet9 冻结探针 ...", flush=True)
    c = get_pn_frozen()
    d = np.load(os.path.join(ROOT, "results", "_siglip_probs.npz"), allow_pickle=True)

    names = ["v7_tta4", "dinov2s", "plantnet9", "siglip"]
    V = [a["val"][0], b["val"][0], c["val"][0], d["pv"].astype(np.float64)]
    T = [a["test"][0], b["test"][0], c["test"][0], d["pt"].astype(np.float64)]
    yv = a["val"][1]
    yt = a["test"][1]

    # 对齐校验：四个成员的标签向量必须完全一致，否则融合是错的
    for nm, (p, y) in zip(names[:3], [(b["val"][0], b["val"][1]),
                                      (c["val"][0], c["val"][1]),
                                      (a["val"][0], a["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致：%s" % nm)
    if not (int((d["yv"] != yv).sum()) == 0 and int((d["yt"] != yt).sum()) == 0):
        raise RuntimeError("SigLIP 概率与其余成员的标签顺序不一致，融合无意义")

    # 单成员精度（复核）
    rep["single"] = {nm: {"val": round(acc(V[i], yv), 4), "test": round(acc(T[i], yt), 4)}
                     for i, nm in enumerate(names)}
    print("单成员:", json.dumps(rep["single"], ensure_ascii=False), flush=True)

    # 误差相关性矩阵（val 上算，样本更多统计更稳）
    corr = {}
    for i in range(4):
        for j in range(i + 1, 4):
            corr["%s|%s" % (names[i], names[j])] = round(
                pair_err_corr(V[i], V[j], yv), 4)
    rep["error_corr_val"] = corr
    print("误差相关性:", json.dumps(corr, ensure_ascii=False), flush=True)

    # 三路基线（部署配置）：网格搜索最优
    best3 = (-1, None)
    for ws in grid_weights(3):
        v = acc(fuse(V[:3], ws), yv)
        if v > best3[0]:
            best3 = (v, ws)
    rep["three_way"] = {
        "weights": {names[i]: best3[1][i] for i in range(3)},
        "val": round(best3[0], 4),
        "test": round(acc(fuse(T[:3], best3[1]), yt), 4),
    }
    print("三路最优: val=%.4f test=%.4f ws=%s" %
          (best3[0], rep["three_way"]["test"], best3[1]), flush=True)

    # 四路
    best4 = (-1, None)
    for ws in grid_weights(4):
        v = acc(fuse(V, ws), yv)
        if v > best4[0]:
            best4 = (v, ws)
    rep["four_way"] = {
        "weights": {names[i]: best4[1][i] for i in range(4)},
        "val": round(best4[0], 4),
        "test": round(acc(fuse(T, best4[1]), yt), 4),
    }
    print("四路最优: val=%.4f test=%.4f ws=%s" %
          (best4[0], rep["four_way"]["test"], best4[1]), flush=True)

    rep["delta_test_pp"] = round(
        100 * (rep["four_way"]["test"] - rep["three_way"]["test"]), 2)
    rep["delta_val_pp"] = round(100 * (rep["four_way"]["val"] - rep["three_way"]["val"]), 2)

    # 判据：val 与 test 同时为正增益，且 val 增益 > 0.5pp 才认为稳定
    ok = rep["delta_val_pp"] > 0.5 and rep["delta_test_pp"] > 0
    rep["verdict"] = "入选" if ok else "不入选：增益不稳定或为负"
    print("Δval=%+.2fpp Δtest=%+.2fpp → %s" %
          (rep["delta_val_pp"], rep["delta_test_pp"], rep["verdict"]), flush=True)

    out = os.path.join(ROOT, "results", "siglip_fusion.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
