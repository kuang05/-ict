# -*- coding: utf-8 -*-
"""贪子前向选择只会"加成员"，从没测过**把 pn9 换成更强的头**。这里补上这个空缺。

背景：`_member_diversity_probs.npz` 里 mean_mlp256 单路 val .7765 / test .7257，
比在交付三路里占 0.3 权重的 pn9（.7614/.7146）**单路就高 1.11pp**。
而 `member_select.py` 的贪子只做加法——新成员加不进去就再没有机会顶替旧成员，
所以"换掉 pn9 会不会更好"这个问题在 18 成员池那次选择里**根本没被测到**。

**事先登记采纳判据**（跑之前写死，跑之后不改）：
  1. 权重只在 val 上格点搜（步长 0.1，与交付口径一致，避免用更细的网格偷自由度）；
  2. 与交付三路（73.01%）做配对 bootstrap 95% CI；
  3. **随机选择对照**：同一批成员，权重不从 val 选、而是从单纯形上随机抽 200 次，
     看 test 的分布——只有当 val 选点显著好于随机对照的中位数，才说明"选择"本身有效；
  4. 采纳条件：Δtest ≥ +1.5pp **且** CI 下界 > 0 **且** 优于随机对照中位数；三条缺一律记证伪。
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

R = os.path.join(ROOT, "results")
DELIVERED = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}


def acc(p, y):
    return float((p.argmax(1) == np.asarray(y)).mean())


def grid_search(mv, keys, yv, step=0.1):
    def combos(k, rem):
        if k == 1:
            return [[round(rem, 4)]]
        out, x = [], 0.0
        while x <= rem + 1e-9:
            for tail in combos(k - 1, rem - x):
                out.append([round(x, 4)] + tail)
            x += step
        return out

    Pv = np.stack([mv[k][0] for k in keys])
    best, ties = None, []
    for w in combos(len(keys), 1.0):
        a = acc((np.asarray(w)[:, None, None] * Pv).sum(0), yv)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    w = min(ties, key=lambda t: sum(abs(x - 1.0 / len(keys)) for x in t))
    return w, best, len(ties)


def applyw(mv, keys, w, which=1):
    P = (np.asarray(w)[:, None, None] * np.stack([mv[k][which] for k in keys])).sum(0)
    return P / P.sum(1, keepdims=True)


def boot(pa, pb, y, n=4000, seed=23):
    ca = (pa.argmax(1) == y).astype(int)
    cb = (pb.argmax(1) == y).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "member_replacement.json"))
    ap.add_argument("--rand-draws", type=int, default=200)
    a = ap.parse_args()

    zb = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    zd = np.load(os.path.join(R, "_member_diversity_probs.npz"), allow_pickle=True)
    yv, yt = zd["yv"].astype(int), zd["yt"].astype(int)
    mv = {k: (zb[k + "_val"].astype(np.float64), zb[k + "_test"].astype(np.float64))
          for k in ("v7", "dino", "pn9")}
    for k in zd.files:
        if k.endswith("_val"):
            n = k[:-4]
            mv[n] = (zd[k].astype(np.float64), zd[n + "_test"].astype(np.float64))

    rep = {"pre_registered_rule": "val 格点搜(0.1) → test 一次；采纳需 Δ≥+1.5pp 且 CI 下界>0 且优于随机选择对照中位数",
           "delivered": {"keys": ["v7", "dino", "pn9"], "weights": [0.3, 0.4, 0.3]},
           "gate_row_order": {"pn9_val_acc": round(acc(mv["pn9"][0], yv), 4),
                              "pn9_test_acc": round(acc(mv["pn9"][1], yt), 4)}}
    base_p = applyw(mv, ["v7", "dino", "pn9"], [0.3, 0.4, 0.3], 1)
    base_acc = acc(base_p, yt)
    rep["baseline"] = {"val": round(acc(applyw(mv, ["v7", "dino", "pn9"], [0.3, 0.4, 0.3], 0), yv), 4),
                       "test": round(base_acc, 4)}

    # 随机选择对照：权重不从 val 选
    rng = np.random.default_rng(3)
    cands = ["v7", "dino", "pn9"] + [k for k in mv if k not in ("v7", "dino", "pn9")]
    rand_tests = []
    for _ in range(a.rand_draws):
        keys = list(rng.choice(cands, size=3, replace=False))
        w = rng.dirichlet(np.ones(3))
        rand_tests.append(acc(applyw(mv, keys, list(w), 1), yt))
    rep["random_selection_control"] = {
        "n_draws": a.rand_draws, "median_test": round(float(np.median(rand_tests)), 4),
        "p90_test": round(float(np.percentile(rand_tests, 90)), 4),
        "max_test": round(float(np.max(rand_tests)), 4),
        "note": "不靠 val、纯随机挑 3 个成员+随机权重的 test 分布；任何 val 选出的组合必须先赢它的中位数"}

    rows = []
    for cand in [k for k in mv if k not in ("v7", "dino")]:
        keys = ["v7", "dino", cand]
        w, v, ties = grid_search(mv, keys, yv)
        pt = applyw(mv, keys, w, 1)
        t = acc(pt, yt)
        d = round((t - base_acc) * 100, 2)
        rows.append({"replaces_pn9_with": cand, "weights": dict(zip(keys, w)),
                     "val": round(v, 4), "val_ties": ties, "test": round(t, 4),
                     "delta_vs_delivered_pp": d,
                     "beats_random_median": bool(t > np.median(rand_tests)),
                     "single_path_test": round(acc(mv[cand][1], yt), 4)})
    rows.sort(key=lambda r: -r["test"])
    rep["replacement_trials"] = rows[:10]
    rep["n_trials"] = len(rows)

    # 按登记判据：只看 Δ≥1.5pp 且 CI 下界>0 且赢随机中位数
    adopt = []
    for r in rows:
        if r["delta_vs_delivered_pp"] >= 1.5 and r["beats_random_median"]:
            ks = ["v7", "dino", r["replaces_pn9_with"]]
            ci = boot(applyw(mv, ks, [r["weights"][k] for k in ks], 1), base_p, yt)
            r["ci95_pp"] = ci
            if ci[0] > 0:
                adopt.append(r["replaces_pn9_with"])
    rep["adopted"] = adopt
    top = rows[0]
    rep["verdict"] = ("替换 pn9 的最好一组是 %s：val %.4f → test %.4f（Δ=%+.2fpp vs 交付 73.01%%），"
                      "随机选择对照中位 %.4f；采纳名单=%s" % (
                          top["replaces_pn9_with"], top["val"], top["test"],
                          top["delta_vs_delivered_pp"], rep["random_selection_control"]["median_test"],
                          adopt or "空（未过登记判据）"))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    print(json.dumps(rep["replacement_trials"][:4], ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
