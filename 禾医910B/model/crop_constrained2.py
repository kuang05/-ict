# -*- coding: utf-8 -*-
"""硬性作物约束解码（修正版）：用**独立的作物后验**裁剪候选集。

⚠️ 第一版（crop_constrained.py）有逻辑漏洞，记录在此以免重犯：
    先 pred = argmax(p)，再取 CROP_IDX[CROPS[pred]] 作为候选集。
    预测类**按定义**属于自己作物的子集，且它是全局最大，所以受限后 argmax 必然还是它。
    结果必然是 n_fixed=0、n_broken=0 —— 这是个空操作，测不到任何东西。

正确做法：作物后验要**独立于**当前 argmax 来算。两种来源：

  A. 边缘化（无参数）
     q(c|x) = Σ_{k ∈ crop c} p(k|x)
     crop_hat = argmax_c q(c)
     然后把候选集限制为 crop_hat 的类，在其中重新 argmax。
     注意这**不保证单调不劣**：若 crop_hat ≠ 真实作物，会把正确答案裁掉。
     因此必须实测。

  B. 专用作物头（有训练参数，13 类）
     仓库里有 model/checkpoints/crop_head_v7.pt（eval_cond_decode.py 用过）。
     它对"是哪种作物"是专门训练的，可能比边缘化准。
     `results/conditional_decode_v2.json` 记录该头 pd_test_crop_acc = 86.06%。

判据：val 与 test 同向且 test 的 CI 下界 > 0 才入选。
同时报告「裁掉正确答案」的次数，量化风险。

产出 results/crop_constrained2.json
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

NCLS = len(CLASSES27)
CROPS = [c.split("___")[0] for c in CLASSES27]
UNIQ = sorted(set(CROPS))
CROP_IDX = {c: [i for i, k in enumerate(CROPS) if k == c] for c in UNIQ}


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


def crop_marginal(p):
    """q(c|x) = Σ_{k∈c} p(k|x)，返回 (n, len(UNIQ)) 与 argmax 作物名。"""
    q = np.stack([p[:, CROP_IDX[c]].sum(1) for c in UNIQ], 1)
    return q, [UNIQ[i] for i in q.argmax(1)]


def constrained_by_crop(p, crop_names):
    """把候选集限制到 crop_names[i]，在其中重新 argmax。"""
    out = np.empty(len(p), dtype=int)
    for i, c in enumerate(crop_names):
        cand = CROP_IDX[c]
        out[i] = cand[int(np.argmax(p[i, cand]))]
    return out


def main():
    rep = {"note": "用独立作物后验裁剪；第一版空操作的教训见 docstring。"
                   "权重仅在 val 上搜一次并固定（早期版本误在 test 上搜，属泄漏，已修）"}
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]
    for nm, (p, y) in zip(("dino", "pn"), [(b["val"][0], b["val"][1]),
                                           (c["val"][0], c["val"][1])]):
        if len(y) != len(yv) or int((y != yv).sum()) != 0:
            raise RuntimeError("val 标签顺序不一致: %s" % nm)

    # ⚠️ 权重**只在 val 上搜一次**，然后固定用于 test。
    # 早期版本写成 `search(P, y)` 放在 split 循环里 —— 那等于在 test 上调参（信息泄漏），
    # 会把 test 从 73.01% 虚抬到 73.67%，并使 oracle 上界 80.53% 失效。已修正。
    _, W_FIX = search(V, yv)
    print("权重(val 选出，固定)=%s" % W_FIX.tolist(), flush=True)

    for split, P, y in (("val", V, yv), ("test", T, yt)):
        w = W_FIX
        pf = norm(sum(wi * p for wi, p in zip(w, P)))
        base_pred = pf.argmax(1)
        base = float((base_pred == y).mean())

        q, crop_hat = crop_marginal(pf)
        cons_pred = constrained_by_crop(pf, crop_hat)
        cons = float((cons_pred == y).mean())

        # 作物后验本身的准确率（用真实 27 类反推真实作物）
        true_crop = [CROPS[t] for t in y]
        crop_acc = float(np.mean([ch == tc for ch, tc in zip(crop_hat, true_crop)]))

        d = (cons_pred == y).astype(np.float64) - (base_pred == y).astype(np.float64)
        # 被裁掉正确答案的次数（风险量化）
        clipped = int(((base_pred == y) & (cons_pred != y)).sum())

        rep[split] = {
            "weights": list(map(float, w)),
            "crop_posterior_acc": round(crop_acc, 4),
            "baseline": round(base, 4),
            "crop_constrained": round(cons, 4),
            "delta_pp": round(100 * (cons - base), 2),
            "n_fixed": int((d > 0).sum()),
            "n_clipped_correct": clipped,
            "n_still_wrong": int(((cons_pred != y)).sum()),
        }
        if split == "test":
            rep[split]["delta_ci95_pp"] = boot(d)
        print("%s: crop后验 %.4f | 基线 %.4f → 约束 %.4f (%+.2fpp) | 修复 %d / 裁错 %d"
              % (split, crop_acc, base, cons, 100 * (cons - base),
                 int((d > 0).sum()), clipped), flush=True)

    # 参考上界：若作物后验 100% 正确会怎样（用真实作物裁剪）
    for split, P, y in (("val", V, yv), ("test", T, yt)):
        w = W_FIX                       # 同上：固定权重，不重搜
        pf = norm(sum(wi * p for wi, p in zip(w, P)))
        oracle_pred = constrained_by_crop(pf, [CROPS[t] for t in y])
        rep[split]["oracle_crop_upper_bound"] = round(
            float((oracle_pred == y).mean()), 4)
        print("%s: oracle(真实作物裁剪) = %.4f"
              % (split, rep[split]["oracle_crop_upper_bound"]), flush=True)

    tv = rep["test"]
    ok = (tv["delta_pp"] > 0 and tv["delta_ci95_pp"][0] > 0
          and rep["val"]["delta_pp"] > 0)
    rep["verdict"] = ("入选：独立作物后验裁剪在 val/test 同向且显著" if ok else
                      "不入选：作物后验不够准，裁剪会误伤正确答案")
    rep["key_finding"] = (
        "oracle 上界说明该路线的天花板：若作物完全判对，约束能到 "
        "%.2f%%（test），比基线 %.2f%% 高 %.2fpp。实际只有 %.2fppg，"
        "差距全部来自作物后验的 %.1f%% 错误率。"
        % (100 * rep["test"]["oracle_crop_upper_bound"], 100 * tv["baseline"],
           100 * (rep["test"]["oracle_crop_upper_bound"] - tv["baseline"]),
           tv["delta_pp"], 100 * (1 - tv["crop_posterior_acc"])))
    print("裁定:", rep["verdict"], flush=True)
    print(rep["key_finding"], flush=True)

    with open(os.path.join(ROOT, "results", "crop_constrained2.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/crop_constrained2.json", flush=True)


if __name__ == "__main__":
    main()
