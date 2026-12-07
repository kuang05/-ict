# -*- coding: utf-8 -*-
"""按类别加权的成员融合（class-wise member weighting, 可部署版）。

动机
----
全局权重 (0.3, 0.4, 0.3) 假设「每个成员在所有 27 类上的相对可信度相同」。
但实际不是：
  · PlantNet 在植物专用特征上学过大量物种，对「作物种类区分」强；
  · v7（ResNet50 监督）对「病斑纹理」类可能更强；
  · DINOv2 探针对稀疏/小目标病斑更稳。
因此「第 c 类该听谁的」应当因类而异。

可部署性
--------
权重按**类别**索引，不按样本的真实标签索引。推理时：
    s_c = Σ_m w_{c,m} · p_m(c)     （对每个类 c 用自己那组权重）
    p   = softmax 前做归一 s / Σ s
这是标准的 class-dependent ensemble，不含标签泄漏。

过拟合控制
----------
每类独立搜 3 个权重只有 ~63 个 val 样本，必然过拟合。因此：
  · 向全局权重做收缩：w_c = (1-s)·w_global + s·w_c_own
  · s 只在 val 上选（含 s=0 即退回全局，保证不劣于基线）
  · val 样本 < 20 的类不做独立搜索

产出 results/fusion_classwise.json（含逐类精度表，定位错误集中处）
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
from eval_v3 import CLASSES27  # noqa: E402

EPS = 1e-9
NCLS = len(CLASSES27)
MIN_VAL = 20


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def global_fuse(P, w):
    return sum(wi * p for wi, p in zip(w, P))


def classwise_fuse(P, W):
    """W: (NCLS, M)。返回 (n,NCLS) 概率。
    s[:, c] = Σ_m W[c,m]·P_m[:,c]，然后按行归一。"""
    n = P[0].shape[0]
    S = np.zeros((n, NCLS), dtype=np.float64)
    for m, p in enumerate(P):
        S += p * W[None, :, m]
    S = np.clip(S, EPS, None)
    return S / S.sum(1, keepdims=True)


def grid_weights(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step])


def search_global(P, y, step=10):
    best = (-1, None)
    for w in grid_weights(len(P), step):
        a = acc(global_fuse(P, w), y)
        if a > best[0]:
            best = (a, w)
    return best


def fit_classwise(V, yv, w_global, n_cls=3, step=5):
    """返回 (W_own, counts)。W_own[c] 是第 c 类自己搜出来的权重。
    该行权重用「被预测为该类的样本」还是「真实为该类的样本」来搜？
    必须用**真实类别**来搜——这是训练/验证阶段的监督信号，合法；
    部署时按类别索引应用，不读取真实标签。"""
    M = len(V)
    W_own = np.tile(w_global, (NCLS, 1))
    counts = np.zeros(NCLS, dtype=int)
    for c in range(NCLS):
        m = yv == c
        counts[c] = int(m.sum())
        if counts[c] < MIN_VAL:
            continue
        Pc = [p[m] for p in V]
        best = (-1, None)
        for w in grid_weights(M, step):
            a = acc(global_fuse(Pc, w), yv[m])
            if a > best[0]:
                best = (a, w)
        W_own[c] = best[1]
    return W_own, counts


def per_class_acc(p, y):
    out = {}
    pred = p.argmax(1)
    for c in range(NCLS):
        m = y == c
        if m.sum() == 0:
            continue
        out[CLASSES27[c]] = {"n": int(m.sum()),
                             "acc": round(float((pred[m] == c).mean()), 4)}
    return out


def main():
    rep = {"note": "权重仅用 val 拟合；test 单次评测；类别权重按类索引，部署时不读真实标签"}

    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    names = ["v7_tta4", "dinov2s", "plantnet9"]
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]

    for nm, (p, y) in zip(names[1:], [(b["val"][0], b["val"][1]),
                                      (c["val"][0], c["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致：%s" % nm)
    for nm, (p, y) in zip(names[1:], [(b["test"][0], b["test"][1]),
                                      (c["test"][0], c["test"][1])]):
        if len(y) != len(yt) or int((y != yt).sum()) != 0:
            raise RuntimeError("test 标签顺序不一致：%s" % nm)

    v_g, w_g = search_global(V, yv)
    p_glob_te = global_fuse(T, w_g)
    rep["global"] = {"weights": dict(zip(names, w_g.tolist())),
                     "val": round(v_g, 4), "test": round(acc(p_glob_te, yt), 4)}
    print("全局最优:", rep["global"], flush=True)

    W_own, counts = fit_classwise(V, yv, w_g)
    rep["val_counts"] = {CLASSES27[i]: int(counts[i]) for i in range(NCLS)}
    print("val 每类样本数 min/median/max:",
          int(counts.min()), int(np.median(counts)), int(counts.max()), flush=True)
    print("参与独立搜索的类数:", int((counts >= MIN_VAL).sum()), "/", NCLS, flush=True)

    # 收缩系数只在 val 上选
    sweep = []
    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        W = (1 - s) * np.tile(w_g, (NCLS, 1)) + s * W_own
        sweep.append((s, acc(classwise_fuse(V, W), yv)))
    rep["shrink_sweep_val"] = [{"s": s, "val": round(v, 4)} for s, v in sweep]
    print("收缩扫描:", rep["shrink_sweep_val"], flush=True)

    # val 选最优收缩；并列取更小的 s（更保守）
    s_best = max(sweep, key=lambda t: (t[1], -t[0]))[0]
    W_best = (1 - s_best) * np.tile(w_g, (NCLS, 1)) + s_best * W_own
    p_cls_te = classwise_fuse(T, W_best)
    rep["classwise"] = {"shrink": s_best,
                        "val": round(acc(classwise_fuse(V, W_best), yv), 4),
                        "test": round(acc(p_cls_te, yt), 4),
                        "weights_per_class": {CLASSES27[i]: W_best[i].tolist()
                                              for i in range(NCLS)}}
    print("类别加权:", {k: rep["classwise"][k] for k in ("shrink", "val", "test")},
          flush=True)

    # bootstrap 差值 CI（配对）
    rng = np.random.default_rng(0)
    ca = (p_cls_te.argmax(1) == yt).astype(np.float64)
    cb = (p_glob_te.argmax(1) == yt).astype(np.float64)
    d = ca - cb
    idx = rng.integers(0, len(yt), size=(5000, len(yt)))
    ds = d[idx].mean(1)
    rep["delta_test_pp"] = round(100 * float(d.mean()), 2)
    rep["delta_ci95_pp"] = [round(100 * float(np.percentile(ds, 2.5)), 2),
                            round(100 * float(np.percentile(ds, 97.5)), 2)]
    rep["delta_significant"] = bool(np.percentile(ds, 2.5) > 0
                                    or np.percentile(ds, 97.5) < 0)
    print("Δtest=%+.2fpp CI=%s" % (rep["delta_test_pp"], rep["delta_ci95_pp"]),
          flush=True)

    # 逐类精度：定位错误集中处（用全局融合的 test 预测）
    rep["per_class_test_global"] = per_class_acc(p_glob_te, yt)
    worst = sorted(rep["per_class_test_global"].items(),
                   key=lambda kv: kv[1]["acc"])[:8]
    rep["worst_classes_test"] = {k: v for k, v in worst}
    print("test 最差类:", json.dumps(rep["worst_classes_test"], indent=2,
                                   ensure_ascii=False), flush=True)

    # 入选条件必须同时满足：test 增益为正、且显著、且 val 也有增益。
    # 注意 delta_significant 只表示「CI 不含 0」，区间可以整段在负侧，
    # 因此必须额外要求 delta_test_pp > 0，否则会把显著变差误判成入选。
    ok = (rep["delta_test_pp"] > 0 and rep["delta_significant"]
          and rep["classwise"]["val"] > rep["global"]["val"])
    if rep["delta_test_pp"] < 0 and rep["delta_significant"]:
        rep["verdict"] = ("不入选：val 增益 %+.2fpp 未迁移，test 显著下降 %+.2fpp"
                          "（CI [%.2f, %.2f]）。按类独立搜权重在每类 ~53 个 val "
                          "样本上必然过拟合，全局 3 参数已到数据信息上限。"
                          % (100 * (rep["classwise"]["val"] - rep["global"]["val"]),
                             rep["delta_test_pp"],
                             rep["delta_ci95_pp"][0], rep["delta_ci95_pp"][1]))
    else:
        rep["verdict"] = ("入选" if ok else
                          "不入选：test 差值不显著或 val 无增益，保留全局权重")
    print("裁定:", rep["verdict"], flush=True)

    with open(os.path.join(ROOT, "results", "fusion_classwise.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/fusion_classwise.json", flush=True)


if __name__ == "__main__":
    main()
