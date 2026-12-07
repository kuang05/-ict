# -*- coding: utf-8 -*-
"""决策规则分析：融合「漏掉」的 48 个样本还能不能救。

error_anatomy 给出：至少一路答对的有 377 个样本，融合只拿对 329 个，
**漏掉 48 个（10.6pp）**。这是唯一还有空间的池子——其余 75 个三路全错，
换任何决策规则都救不了。

本脚本只测**无参数或极低参数**的决策规则（避免重复 §22.4 的过拟合）：

  1. 排名分析：被漏掉的样本里，真实类在融合概率中排第几？
     若大量排第 2，说明只差一点，不同的平票/仲裁规则可能有效。
  2. 等权多数投票（多数票法）：对「三路有 2 路一致」的样本按多数决，
     其余按加权。这是零参数规则。
  3. 置信度门控：融合最大概率 < τ 时，改判为「至少 2 路一致的那个类」。
     τ 只在 val 上选。
  4. 分歧裁决：三路各不相同 → 取单路最强者的答案（而非加权和）。

全部在 val 上选超参，test 单评，配对 bootstrap CI。

产出 results/decision_rules.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from four_way_fusion import get_v7, get_dinos, get_pn_frozen  # noqa: E402
from eval_v3 import CLASSES27  # noqa: E402

W = np.array([0.3, 0.4, 0.3])


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def fused(P):
    return norm(sum(w * p for w, p in zip(W, P)))


def majority(P):
    """2/3 一致 → 该答案；三路全不同 → 退回加权融合。"""
    M = np.stack([p.argmax(1) for p in P], 1)     # (n,3)
    out = fused(P).argmax(1).copy()
    for i in range(len(out)):
        a, b, c = M[i]
        if a == b or a == c:
            out[i] = a
        elif b == c:
            out[i] = b
    return out


def two_of_three_class(P):
    """返回 (n,) 的「至少两票的类」，无共识处为 -1。"""
    M = np.stack([p.argmax(1) for p in P], 1)
    out = np.full(len(M), -1, dtype=int)
    for i in range(len(M)):
        a, b, c = M[i]
        if a == b or a == c:
            out[i] = a
        elif b == c:
            out[i] = b
    return out


def gated(P, tau):
    """融合置信度 < tau 且存在 2/3 共识 → 用共识类；否则用加权融合。"""
    pf = fused(P)
    pred = pf.argmax(1)
    conf = pf.max(1)
    cons = two_of_three_class(P)
    use = (conf < tau) & (cons >= 0)
    pred = pred.copy()
    pred[use] = cons[use]
    return pred, int(use.sum())


def strongest_single(P):
    """三路分歧时，取「自身最大概率最高」的那一路的答案。"""
    pf = fused(P)
    pred = pf.argmax(1).copy()
    cons = two_of_three_class(P)
    confs = np.stack([p.max(1) for p in P], 1)
    best = confs.argmax(1)
    argm = np.stack([p.argmax(1) for p in P], 1)
    need = cons < 0
    pred[need] = argm[need, best[need]]
    return pred


def main():
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]
    rep = {}

    pf_va, pf_te = fused(V), fused(T)
    base_va, base_te = pf_va.argmax(1), pf_te.argmax(1)
    rep["baseline"] = {"val": round(acc(pf_va, yv), 4),
                       "test": round(acc(pf_te, yt), 4)}

    # ---------- 1. 漏掉样本的排名分布（test） ----------
    Pt = [p.argmax(1) for p in T]          # 必须用 test 的成员预测，不能用 val
    any_right = np.zeros(len(yt), dtype=bool)
    for pt_m in Pt:
        any_right |= (pt_m == yt)
    missed = any_right & (base_te != yt)
    ranks = []
    for i in np.where(missed)[0]:
        order = np.argsort(-pf_te[i])
        r = int(np.where(order == yt[i])[0][0]) + 1
        ranks.append(r)
    rc = {str(k): int(sum(1 for r in ranks if r == k)) for k in (1, 2, 3, 4, 5)}
    rep["missed_analysis"] = {
        "n_missed": int(missed.sum()),
        "true_class_rank_in_fused": rc,
        "rank_1": int(sum(1 for r in ranks if r == 1)),  # 理论上 0：这些是预测错的
        "rank_gt5": int(sum(1 for r in ranks if r > 5)),
        "note": "rank 越小说明只差一点；rank 1 不可能出现（已判错）",
    }

    # ---------- 2. 等权多数投票（零参数） ----------
    pred = majority(T)
    predv = majority(V)
    d = (pred == yt).astype(np.float64) - (base_te == yt).astype(np.float64)
    rep["majority_vote"] = {"val": round(float((predv == yv).mean()), 4),
                            "test": round(float((pred == yt).mean()), 4),
                            "delta_pp": round(100 * float(d.mean()), 2),
                            "ci95_pp": boot(d)}

    # ---------- 3. 置信度门控（τ 在 val 上选） ----------
    sweep = []
    for tau in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01):
        pv_, n_use = gated(V, tau)
        sweep.append({"tau": tau, "val": round(float((pv_ == yv).mean()), 4),
                      "n_applied": n_use})
    rep["gate_sweep_val"] = sweep
    best = max(sweep, key=lambda t: (t["val"], -t["tau"]))
    pt_, n_use_t = gated(T, best["tau"])
    d = (pt_ == yt).astype(np.float64) - (base_te == yt).astype(np.float64)
    rep["confidence_gate"] = {"tau": best["tau"], "val": best["val"],
                              "test": round(float((pt_ == yt).mean()), 4),
                              "n_applied_test": n_use_t,
                              "delta_pp": round(100 * float(d.mean()), 2),
                              "ci95_pp": boot(d)}

    # ---------- 4. 分歧时取最自信单路 ----------
    ps, psv = strongest_single(T), strongest_single(V)
    d = (ps == yt).astype(np.float64) - (base_te == yt).astype(np.float64)
    rep["strongest_on_disagreement"] = {
        "val": round(float((psv == yv).mean()), 4),
        "test": round(float((ps == yt).mean()), 4),
        "delta_pp": round(100 * float(d.mean()), 2),
        "ci95_pp": boot(d)}

    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)

    # 判据：val 不降 且 test 的 CI 下界 > 0
    cands = {k: rep[k] for k in ("majority_vote", "confidence_gate",
                                 "strongest_on_disagreement")}
    ok = [k for k, v in cands.items()
          if v["val"] >= rep["baseline"]["val"] - 1e-9 and v["ci95_pp"][0] > 0]
    rep["adopted"] = ok[0] if ok else None
    rep["verdict"] = ("入选：%s" % ok[0] if ok else
                      "不入选：三种零/低参数决策规则均未显著优于加权融合；"
                      "漏掉的 %.0f 个样本不是靠决策规则能救的" % missed.sum())
    print("裁定:", rep["verdict"], flush=True)

    with open(os.path.join(ROOT, "results", "decision_rules.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/decision_rules.json", flush=True)


if __name__ == "__main__":
    main()
