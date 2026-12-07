# -*- coding: utf-8 -*-
"""用 McNemar 精确检验重新裁今晚所有对比——比"bootstrap CI 跨不跨 0"更正确也更有力。

为什么要换统计工具：比较**同一批测试样本上的两个分类器**，标准做法是看不一致对
（A 对 B 错 = c，A 错 B 对 = b），做 McNemar 精确二项检验；而不是对"准确率差"做 bootstrap。
bootstrap 的 CI 在 452 张上必然宽（±4.4pp），于是所有候选都被同一句话杀掉，
看起来像"结论"，其实是**检验方法没有针对性**——不一致对的数量才是这件事的信息量所在。

本脚本对所有已落盘的对比各算一遍：
  · 官方 452 张：交付三路 vs 每个候选（成员替换、加第 4/5 路、全池贪子组合）；
  · 8,886 张 CV：两路线性 vs 双 MLP128 / 双 MLP256（有功效的那一层）。
同时给出 b/c、Δ、McNemar 精确 p（双侧）、以及 10000 次配对的 bootstrap CI 做对照。
不改变任何采纳规则（A/B/C 三层判据仍按 OVERNIGHT 里预先登记的走），
这一层只是把"我们到底有没有看出差别"这件事说准确。

产出 results/mcnemar_report.json
"""
import argparse
import glob
import json
import os
import sys
import time
from math import comb, log

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlp_delivery_cached import grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")


def mcnemar_exact(b, c):
    """双侧精确检验：在原假设 p=0.5 下，min(b,c) 的尾概率 ×2（常用 mid-p 之外的保守版）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * p)


def paired(prob_a, prob_b, y, nboot=10000, seed=11):
    ca = (np.asarray(prob_a).argmax(1) == y).astype(np.int8)
    cb = (np.asarray(prob_b).argmax(1) == y).astype(np.int8)
    b = int(((ca == 0) & (cb == 1)).sum())   # 候选独对
    c = int(((ca == 1) & (cb == 0)).sum())   # 交付独对
    d = round(float(cb.mean() - ca.mean()) * 100, 2)
    rng = np.random.default_rng(seed)
    diffs = np.empty(nboot)
    M = np.stack([ca, cb])
    for i in range(nboot):
        idx = rng.integers(0, len(y), len(y))
        s = M[:, idx]
        diffs[i] = s[1].mean() - s[0].mean()
    ci = [round(float(np.percentile(diffs, 2.5)) * 100, 2),
          round(float(np.percentile(diffs, 97.5)) * 100, 2)]
    return {"delta_pp": d, "candidate_only_right_b": b, "delivery_only_right_c": c,
            "mcnemar_exact_p": round(mcnemar_exact(b, c), 4),
            "significant_at_0.05": bool(mcnemar_exact(b, c) < 0.05),
            "bootstrap_ci95_pp": ci}


def load_pool():
    mem, yv, yt = {}, None, None
    p = os.path.join(R, "_base_members.npz")
    z = np.load(p, allow_pickle=True)
    for k in ("v7", "dino", "pn9"):
        mem[k] = {"val": z[k + "_val"].astype(np.float64),
                  "test": z[k + "_test"].astype(np.float64)}
    for f in sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))) + \
            [os.path.join(R, "_member_diversity_probs.npz")]:
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if "yv" in z.files:
            yv, yt = z["yv"], z["yt"]
        base = os.path.basename(f)
        if base == "_member_diversity_probs.npz":
            for k in z.files:
                if k.endswith("_val") and k not in ("yv", "yt"):
                    n = k[:-4]
                    mem.setdefault(n, {"val": z[k].astype(np.float64),
                                       "test": z[n + "_test"].astype(np.float64)})
        else:
            n = base[len("_vitmix_probs_"):-4]
            if "pv" in z.files:
                mem.setdefault(n, {"val": z["pv"].astype(np.float64),
                                   "test": z["pt"].astype(np.float64)})
    return mem, yv, yt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "mcnemar_report.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"),
           "note": "McNemar 精确检验是同一批样本上比较两个分类器的标准做法；本表不替代 A/B/C 采纳判据，只把“到底有没有看出差别”说准确"}
    mem, yv, yt = load_pool()
    if yv is None:
        print("缺标签：先跑 mlp_delivery_cached.py", flush=True)
        sys.exit(2)
    base = grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    rep["delivery_baseline"] = {k: v for k, v in base.items() if not k.startswith("_")}
    print("交付三路 val=%.4f test=%.4f" % (base["val"], base["test"]), flush=True)

    CANDS = {
        "替换pn9:mean_mlp128": ["v7", "dino", "mean_mlp128"],
        "替换pn9:mean_mlp256": ["v7", "dino", "mean_mlp256"],
        "替换pn9:maxv_mlp128": ["v7", "dino", "maxv_mlp128"],
        "加一路:mean_mlp256": ["v7", "dino", "pn9", "mean_mlp256"],
        "加两路:mean_mlp128+maxv_mlp128": ["v7", "dino", "mean_mlp128", "maxv_mlp128"],
        "加两路+pn9": ["v7", "dino", "pn9", "mean_mlp128", "maxv_mlp128"],
        "加质心": ["v7", "dino", "pn9", "centroid"],
        "加kNN": ["v7", "dino", "pn9", "knn"],
    }
    out = {}
    for nm, keys in CANDS.items():
        miss = [k for k in keys if k not in mem]
        if miss:
            out[nm] = {"skipped": "缺成员 %s" % miss}
            continue
        f = grid_fuse(mem, keys, yv, yt)
        pr = paired(base["_ft"], f["_ft"], yt)
        pr.update({"members": keys, "val": f["val"], "test": f["test"],
                   "weights": f["weights"]})
        out[nm] = pr
        print("%-34s val=%.4f test=%.4f Δ=%+.2fpp b=%d c=%d McNemar p=%.4f %s" %
              (nm, f["val"], f["test"], pr["delta_pp"], pr["candidate_only_right_b"],
               pr["delivery_only_right_c"], pr["mcnemar_exact_p"],
               "显著" if pr["significant_at_0.05"] else "不显著"), flush=True)
    rep["official_452"] = out

    # ── CV 层：8,886 张上的同一件事（有功效） ──
    p = os.path.join(R, "_cv_head_oof.npz")
    q = os.path.join(R, "_cv_head_oof_maxv.npz")
    if os.path.exists(p) and os.path.exists(q):
        zm, zx = np.load(p, allow_pickle=True), np.load(q, allow_pickle=True)
        y = zm["y"]
        ref = np.stack([zm["linear"], zx["linear"]])
        sets = {"双 MLP128": np.stack([zm["mlp128"], zx["mlp128"]]),
                "双 MLP256": np.stack([zm["mlp256"], zx["mlp256"]])}
        cvout = {}
        for nm, P in sets.items():
            w = np.asarray([0.5, 0.5])
            pa = (w[:, None, None] * ref).sum(0)
            pb = (w[:, None, None] * P).sum(0)
            cvout[nm] = paired(pa, pb, y)
            print("CV %-10s Δ=%+.2fpp b=%d c=%d McNemar p=%.4g %s" %
                  (nm, cvout[nm]["delta_pp"], cvout[nm]["candidate_only_right_b"],
                   cvout[nm]["delivery_only_right_c"], cvout[nm]["mcnemar_exact_p"],
                   "显著" if cvout[nm]["significant_at_0.05"] else "不显著"), flush=True)
        rep["cv_8886"] = cvout
    else:
        rep["cv_8886"] = {"skipped": "缺 _cv_head_oof*.npz"}

    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote " + a.out, flush=True)


if __name__ == "__main__":
    main()
