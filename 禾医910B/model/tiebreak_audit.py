# -*- coding: utf-8 -*-
"""搜索函数的 tie-break 一致性审计。

## 起因

同一个三路融合、同一份 val 标签，两个脚本报出了不同的最优权重：
  · weight_tiebreak_and_crop_expert.py → [0.3, 0.4, 0.3]（test 73.01%）
  · crop_constrained2.py              → [0.4, 0.3, 0.3]（test 73.67%）
两组的 **val 精度完全相同**（78.41%）。这不是 bug，而是"并列时取哪个"的规则不同。

问题在于：**如果并列组的 test 相差 0.66pp，而选择依赖遍历顺序，
那对外数字就带了一个隐性的、不可复现的自由度。** 这是必须消除的不确定性。

## 本脚本

1. 精确枚举所有在 val 上达到最优的权重（用 1e-12 容差，并打印真实差值）；
2. 报告这些并列组的 test 分布（跨度多大）；
3. 给出一个**确定性、可复现**的 tie-break 规则，并推荐落地：
   · 规则 A：并列时取**最接近均匀**的一组（最小化 |w - 1/n| 的 L2 距离）
     —— 理由：没有先验依据时，均匀是最不主观的选择；
   · 规则 B：并列时取**平均权重**（weight soup 的权重层面版本）
   · 规则 C：并列时按**字典序最小**（纯确定性，无统计含义）
4. 对每条规则报告对应的 test，判断"选择规则"本身值多少 pp。

产出 results/tiebreak_audit.json
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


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


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def main():
    from four_way_fusion import get_v7, get_dinos, get_pn_frozen
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]

    rows = []
    for w in grid(3, 10):
        pv = norm(sum(wi * p for wi, p in zip(w, V)))
        pt = norm(sum(wi * p for wi, p in zip(w, T)))
        correct_v = int((pv.argmax(1) == yv).sum())
        rows.append({"w": [round(float(x), 2) for x in w],
                     "val_correct": correct_v,
                     "val": round(correct_v / len(yv), 4),
                     "test": round(acc(pt, yt), 4)})

    best_n = max(r["val_correct"] for r in rows)
    ties = [r for r in rows if r["val_correct"] == best_n]
    rep = {
        "n_configs": len(rows),
        "best_val_correct": best_n,
        "best_val": round(best_n / len(yv), 4),
        "n_ties": len(ties),
        "tie_keys": [r["w"] for r in ties],
        "tie_test_values": [r["test"] for r in ties],
        "tie_test_range_pp": round(100 * (max(r["test"] for r in ties)
                                          - min(r["test"] for r in ties)), 2),
        "note": "并列按**正确样本数**判定（整数），因此不存在浮点误差导致的假并列。",
    }
    print("val 最优正确数 %d（%.4f），并列 %d 组"
          % (best_n, rep["best_val"], len(ties)), flush=True)
    for r in ties:
        print("  w=%s val=%.4f test=%.4f" % (r["w"], r["val"], r["test"]), flush=True)

    # 三条确定性 tie-break 规则
    target = np.ones(3) / 3.0
    A = min(ties, key=lambda r: float(np.linalg.norm(np.array(r["w"]) - target)))
    rep["rule_A_closest_to_uniform"] = A
    rep["rule_B_avg_weights"] = {
        "w": [round(float(x), 4) for x in
              np.mean([np.array(r["w"]) for r in ties], 0)]}
    C = min(ties, key=lambda r: tuple(r["w"]))
    rep["rule_C_lexicographic"] = C

    # rule B 的权重是平均权重，需要重算 test
    wB = np.array(rep["rule_B_avg_weights"]["w"])
    pvB = norm(sum(wi * p for wi, p in zip(wB, V)))
    ptB = norm(sum(wi * p for wi, p in zip(wB, T)))
    rep["rule_B_avg_weights"]["val"] = round(acc(pvB, yv), 4)
    rep["rule_B_avg_weights"]["test"] = round(acc(ptB, yt), 4)
    rep["rule_B_avg_weights"]["note"] = (
        "平均权重**不一定**仍在并列最优集里（这里是概率单纯形上的线性平均，"
        "val 可能略高或略低），故需实测。")

    # 推荐规则：A（最接近均匀且确定）
    wA = np.array(A["w"])
    pvA = norm(sum(wi * p for wi, p in zip(wA, V)))
    ptA = norm(sum(wi * p for wi, p in zip(wA, T)))
    # 与所有并列组的逐样本差异，量化"选择规则"的影响
    dmax = 0.0
    for r in ties:
        w = np.array(r["w"])
        pt = norm(sum(wi * p for wi, p in zip(w, T)))
        d = (ptA.argmax(1) == yt).astype(float) - (pt.argmax(1) == yt).astype(float)
        dmax = max(dmax, abs(float(d.mean())) * 100)

    rep["recommended"] = "A"
    rep["selection_rule_impact_pp"] = round(dmax, 2)
    rep["recommendation"] = (
        "并列时统一采用**规则 A（最接近均匀）**。理由：均匀权重无先验偏好、"
        "完全确定、可复现。当前并列组的 test 跨度 %.2fpp，"
        "说明'选哪个'本身就值这个量级——因此任何报告都必须声明所用规则。"
        % rep["tie_test_range_pp"])

    rep["errors_detected"] = []
    if rep["tie_test_range_pp"] > 0.5:
        rep["errors_detected"].append(
            "并列组 test 跨度达 %.2fpp，超过 2 个样本（0.44pp）。"
            "此前 crop_constrained2.py 与 weight_tiebreak 脚本分别取到两端，"
            "导致基线在 73.01%%/73.67%% 之间漂移——这就是未声明 tie-break 的后果。"
            % rep["tie_test_range_pp"])

    print("\n规则 A（最接近均匀）: w=%s val=%.4f test=%.4f"
          % (A["w"], acc(pvA, yv), acc(ptA, yt)), flush=True)
    print("规则 B（平均权重）: w=%s val=%.4f test=%.4f"
          % (rep["rule_B_avg_weights"]["w"], rep["rule_B_avg_weights"]["val"],
             rep["rule_B_avg_weights"]["test"]), flush=True)
    print("规则 C（字典序）: w=%s val=%.4f test=%.4f"
          % (C["w"], C["val"], C["test"]), flush=True)
    print("选择规则本身影响 %.2fpp" % dmax, flush=True)
    for e in rep["errors_detected"]:
        print("  ⚠", e, flush=True)

    with open(os.path.join(ROOT, "results", "tiebreak_audit.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/tiebreak_audit.json", flush=True)


if __name__ == "__main__":
    main()
