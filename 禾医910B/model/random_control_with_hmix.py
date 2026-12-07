# -*- coding: utf-8 -*-
"""把"随机选择对照"重算一遍，**这次把 h_mix 也放进池子**。

为什么要单独算：`member_replacement.py` 的随机对照池里没有 h_mix（它只读
`_base_members` + `_member_diversity`），而正式选择跑出的 6 成员组合是
val .8022 / **test .7456（Δ+1.55pp，CI 跨 0，不入选）**。
要判断这 +1.55pp 到底是"val 选出来的"还是"随便挑也挑得到"，
对照必须来自**同一个池子、同一套权重分布**，否则两条数字不可比。

判读口径（事先说好，不看完结果再定）：
  · 若 val 选出的 .7456 **高于**随机对照的 p95 → 选择确实带了信息，只是 452 张功效不足；
  · 若落在随机对照的常规区间内（比如中位~p90 之间）→ 这点差不能归因于 val 选择，
    "不入选"就不只是功效问题，而是效应本身可疑。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

R = os.path.join(ROOT, "results")
SELECTED_TEST = 0.7456


def applyw(P_stack, w):
    s = (np.asarray(w)[:, None, None] * P_stack).sum(0)
    return s / s.sum(1, keepdims=True)


def main():
    zb = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    zd = np.load(os.path.join(R, "_member_diversity_probs.npz"), allow_pickle=True)
    yv = zd["yv"].astype(int)
    yt = zd["yt"].astype(int)
    pool = {}
    for k in ("v7", "dino", "pn9"):
        pool[k] = (zb[k + "_val"].astype(np.float64), zb[k + "_test"].astype(np.float64))
    for f in zd.files:
        if f.endswith("_val"):
            n = f[:-4]
            pool[n] = (zd[f].astype(np.float64), zd[n + "_test"].astype(np.float64))
    import glob
    for f in sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))):
        tag = os.path.basename(f)[len("_vitmix_probs_"):-4]
        z = np.load(f, allow_pickle=True)
        if "yv" not in z.files or "pv" not in z.files or "pt" not in z.files:
            continue
        if not np.array_equal(z["yv"].astype(int), yv):
            continue          # 行序对不上的缓存直接不进池（与 member_select 同规矩）
        pool[tag] = (z["pv"].astype(np.float64), z["pt"].astype(np.float64))

    names = sorted(pool)
    rng = np.random.default_rng(101)
    draws = []
    for _ in range(600):
        ks = list(rng.choice(names, size=6, replace=False))
        w = rng.dirichlet(np.ones(6))
        Pv = np.stack([pool[k][0] for k in ks])
        Pt = np.stack([pool[k][1] for k in ks])
        a_v = float((applyw(Pv, w).argmax(1) == yv).mean())
        a_t = float((applyw(Pt, w).argmax(1) == yt).mean())
        draws.append((a_v, a_t))
    dv = np.array([d[0] for d in draws])
    dt = np.array([d[1] for d in draws])
    q = lambda x, p: round(float(np.percentile(x, p)), 4)
    rep = {"pool_size": len(names), "pool": names, "n_draws": len(draws),
           "selected": {"val": 0.8022, "test": SELECTED_TEST},
           "random_6member_control": {"test_median": q(dt, 50), "test_p75": q(dt, 75),
                                      "test_p90": q(dt, 90), "test_p95": q(dt, 95),
                                      "test_max": round(float(dt.max()), 4),
                                      "val_median": q(dv, 50),
                                      "test_percentile_of_selected":
                                          round(float((dt <= SELECTED_TEST + 1e-12).mean()) * 100, 2)},
           "note": "同一池子、同为 6 成员、Dirichlet 随机权重；与正式选择的唯一差别是权重与成员不是 val 选的"}
    pc = rep["random_6member_control"]["test_percentile_of_selected"]
    rep["verdict"] = ("val 选出的 .7456 落在随机 6 成员对照的第 %.1f 百分位；%s" % (
        pc,
        "高于 p95 → 选择带信息，Δ+1.55pp 主要是 452 张功效不足"
        if pc > 95 else
        "未高于 p95 → 这点差不能归因于 val 选择本身，'不入选'不仅是功效问题"))
    json.dump(rep, open(os.path.join(R, "random_control_with_hmix.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:1100], flush=True)


if __name__ == "__main__":
    main()
