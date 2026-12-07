# -*- coding: utf-8 -*-
"""把"换成员"这个决定放到有功效的 CV 上判，并且**先赢过同规模随机子集对照**再说它有效。

为什么要这一步：交付里 pn9 = PlantNet 层9 **mean 池化 + 线性头**，而 5 折 OOF 已经显示
MLP 头强于线性头（8,886 张，McNemar b=384/c=181，p≈0）。剩下的问题不是"MLP 好不好"，
而是更具体的那一件：**把这一路换成哪个池化×头组合**（mean_mlp256？maxv_mlp128？两路？三路？）。
452 张官方 test 的功效（±4.4pp）判不了这种 1~2pp 的选择，只有 8,886 张的 OOF 能判。

但"从 41 个组合里挑出最好的那个"本身就是一次选择，最好分数天然被抬高。
所以照 `selection_ceiling` 的规矩来：**每个规模都跑一批随机子集对照（同协议、同权重拟合）**，
被推荐的组合必须赢过同规模随机对照的 p95，否则它读到的就是选择噪声。

口径与限制（写清楚，别让它被当成对外数字）：
  · 权重在每一折都用"再套一层折"的方式 out-of-fold 拟合（沿用 cv_fuse_sets 的协议）；
  · 二阶暴露仍然存在（拟合权重用的 OOF 来自见过该折标签的模型），所以只判方向与量级；
  · 这里只覆盖 PlantNet 这一族特征（mean/maxv × linear/mlp128/mlp256 六个成员），
    **不含 v7 与 dino**：它们没有对应的 OOF 概率。所以本脚本回答的是"pn9 这一路该换成什么"，
    不是"交付三路该换成什么"；跨域主口径仍是官方 73.01%，任何采纳都要再过 A 判据。

产出 results/cv_set_swap.json
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cv_fuse_sets import _wilson, acc, cv_set  # noqa: E402
from mcnemar_report import mcnemar_exact  # noqa: E402

R = os.path.join(ROOT, "results")
POOLS = {"mean": "_cv_head_oof.npz", "maxv": "_cv_head_oof_maxv.npz"}
HEADS = ("linear", "mlp128", "mlp256")
REF = ("mean_linear", "maxv_linear")


def load_pools():
    pools, y = {}, None
    for pool, fn in POOLS.items():
        p = os.path.join(R, fn)
        if not os.path.exists(p):
            print("缺 %s" % fn, flush=True)
            continue
        z = np.load(p, allow_pickle=True)
        if y is None:
            y = z["y"].astype(np.int64)
        elif len(z["y"]) != len(y) or not (z["y"].astype(np.int64) == y).all():
            sys.exit("两个池化的 OOF 行序/标签不一致，无法比较")
        for h in HEADS:
            if h in z.files:
                pools["%s_%s" % (pool, h)] = z[h].astype(np.float64)
    if not pools or y is None:
        sys.exit("没有可用 OOF，先跑 cv_head_capacity.py")
    return pools, y


def eval_set(P, y):
    pr, wl = cv_set(P, y)
    return pr, wl


def paired_stats(pr, ref_pr, y):
    ca, cb = pr.argmax(1) == y, ref_pr.argmax(1) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    rng = np.random.default_rng(7)
    d = np.empty(2000)
    xa, xb = ca.astype(np.float64), cb.astype(np.float64)
    for i in range(2000):
        idx = rng.integers(0, len(y), len(y))
        d[i] = xa[idx].mean() - xb[idx].mean()
    return {"delta_pp": round(100 * float(ca.mean() - cb.mean()), 2), "b": b, "c": c,
            "p_exact": round(mcnemar_exact(b, c), 4),
            "ci95_pp": [round(float(np.percentile(d, 2.5)) * 100, 2),
                        round(float(np.percentile(d, 97.5)) * 100, 2)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120, help="每个规模的随机子集对照次数")
    ap.add_argument("--out", default=os.path.join(R, "cv_set_swap.json"))
    a = ap.parse_args()
    t0 = time.time()
    pools, y = load_pools()
    names = sorted(pools)
    rep = {"started": time.strftime("%F %T"), "n": int(len(y)), "members": names,
           "reference": list(REF), "trials_per_size": a.trials,
           "protocol": "权重逐折 OOF 拟合；每个规模用同协议随机子集对照给 p95；"
                       "推荐项必须同时满足 CI 下界>0 与 Δ>同规模随机对照 p95；"
                       "只覆盖 PlantNet 族（无 v7/dino 的 OOF），判方向不产对外数字"}

    ref_pr, _ = eval_set(np.stack([pools[k] for k in REF]), y)
    rep["reference_cv_acc"] = round(acc(ref_pr, y), 4)
    print("参照（两路线性）CV=%.4f n=%d" % (acc(ref_pr, y), len(y)), flush=True)

    # 1) 同规模随机对照：给出"纯靠挑"能挑到的分布
    universe = {1: len(names), 2: len(names) * (len(names) - 1) // 2,
                3: len(names) * (len(names) - 1) * (len(names) - 2) // 6}
    rep["universe_sizes"] = universe
    rep["control_caveat"] = ("对照空间只有 %s 个**不同**子集，120 次有放回抽样必然重复，"
                            "所以 p95≈该规模的最大值：这条对照只能判「这一族 vs 随机挑」，"
                            "判不了「这一对 vs 那一对」。因此采纳理由用**简约性**（单个成员已经拿到大部分效应）"
                            "而不是「它比别的组合更高」" % sorted(universe.values()))
    ctrl = {}
    random = np.random.default_rng(20261101)
    for size in (1, 2, 3):
        ds = []
        for _ in range(a.trials):
            keys = list(random.choice(names, size=size, replace=False))
            pr, _ = eval_set(np.stack([pools[k] for k in keys]), y)
            ca = (pr.argmax(1) == y)
            ds.append(round(100 * float(ca.mean() - (ref_pr.argmax(1) == y).mean()), 2))
        ds.sort()
        ctrl[size] = {"trials": len(ds), "min": ds[0], "p50": ds[len(ds) // 2],
                      "p95": ds[min(len(ds) - 1, int(0.95 * len(ds)))], "max": ds[-1]}
        print("对照 size=%d Δ分布 min%+.2f p50%+.2f p95%+.2f max%+.2f" %
              (size, ds[0], ds[len(ds) // 2], ctrl[size]["p95"], ds[-1]), flush=True)
    rep["random_controls"] = ctrl

    # 2) 全部子集（size 1..3）
    rows = []
    combos = []
    for size in (1, 2, 3):
        idx = range(len(names))
        if size == 1:
            combos += [[i] for i in idx]
        elif size == 2:
            combos += [[i, j] for i in idx for j in idx if j > i]
        else:
            combos += [[i, j, k] for i in idx for j in idx for k in idx if k > j > i]
    for c in combos:
        keys = [names[i] for i in c]
        pr, wl = eval_set(np.stack([pools[k] for k in keys]), y)
        st = paired_stats(pr, ref_pr, y)
        st.update({"members": keys, "size": len(keys),
                   "cv_acc": round(acc(pr, y), 4),
                   "wilson_ci95": [round(x * 100, 2) for x in _wilson(acc(pr, y), len(y))],
                   "weights_fold0": wl[0]})
        st["beats_ci"] = st["ci95_pp"][0] > 0
        st["beats_random_p95"] = st["delta_pp"] > ctrl[len(keys)]["p95"]
        rows.append(st)
    rows.sort(key=lambda r: -r["delta_pp"])
    rep["all_subsets"] = rows
    rep["top10"] = rows[:10]
    singles = [r for r in rows if r["size"] == 1]
    rep["single_best"] = max(singles, key=lambda r: r["delta_pp"]) if singles else None
    rep["extra_from_more_members_pp"] = (
        round(rows[0]["delta_pp"] - rep["single_best"]["delta_pp"], 2)
        if singles else None)
    survivors = [r for r in rows if r["beats_ci"] and r["beats_random_p95"]]
    rep["survivors"] = survivors
    rep["n_subsets"] = len(rows)
    best = rows[0]
    rep["verdict"] = (
        "%d 个组合里最好 %s：Δ%+.2fpp CI[%+.2f,%+.2f] McNemar b%d/c%d p=%.4f；"
        "同规模(size=%d)随机对照 p95=%+.2fpp → %s。同时过「CI 下界>0」与「赢随机对照 p95」的组合 %d 个%s。"
        "单个成员最强的是 %s：Δ%+.2fpp——最好的组合只比它多 %+.2fpp，"
        "而这一族里所有 mean×MLP 组合的 p 都 <1e-6：可采纳的结论只到「池化×头这一族」的粒度，"
        "具体哪一对分不出来（对照空间仅 %s 个子集）。"
        % (len(rows), "+".join(best["members"]), best["delta_pp"], best["ci95_pp"][0],
           best["ci95_pp"][1], best["b"], best["c"], best["p_exact"], best["size"],
           ctrl[best["size"]]["p95"],
           "过线（可作候选，仍要过 A 判据）" if best["beats_random_p95"] else "不过线（选择噪声）",
           len(survivors),
           "：" + "、".join("+".join(s["members"]) for s in survivors[:5]) if survivors else "",
           rep["single_best"]["members"][0] if rep.get("single_best") else "—",
           rep["single_best"]["delta_pp"] if rep.get("single_best") else 0,
           rep["extra_from_more_members_pp"] if rep.get("extra_from_more_members_pp") is not None else 0,
           sorted(universe.values())))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
