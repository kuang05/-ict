# -*- coding: utf-8 -*-
"""把 B 层（8,886 张 CV）选出来的组合，拿回 A 层（官方 452 张跨域）裁一次。

今晚的顺序反过一次：先在 452 张上看到 +1.33pp，再去 CV 上找支撑。这样很容易把
"小样本的运气"当成结论。现在按登记的判据正着走一遍：
  · `cv_set_swap.py` 在有功效的 CV 上判出"pn9 这一路该换成哪个池化×头组合"，并给了随机对照 p95；
  · 本脚本只做一件事：把 CV 选出的那几个组合**替换掉 pn9**，其余照交付（v7+dino，权重仍在 val 上
    用同一套 0.1 格点搜、并列取最接近均匀），test 评一次，报 Δtest 与 McNemar b/c/p 与配对 CI；
  · 采纳只看 A 判据：Δtest ≥ 1.5pp 且 CI 下界 > 0。

要说清的两句：
  · 这些候选是**由 B 层预先指定的**，不是又在 452 张上挑出来的，所以不存在"在 test 上选模型"；
    但 452 张上同时看多个候选本身仍会放大最好值，所以表里把**每一个**候选的数字都留下，不只留最好的。
  · CV 与官方不同分布（CV 是同分布内的探针容量比较，官方是跨域）：两边不同向本身就是信息，
    按仓库纪律以官方为准，并把差异披露成"域差才是瓶颈"。

产出 results/swap_a_layer.json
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
from mcnemar_report import paired  # noqa: E402
from mlp_delivery_cached import grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")
BASE3 = ["v7", "dino", "pn9"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-cv", default=os.path.join(R, "cv_set_swap.json"))
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(R, "swap_a_layer.json"))
    a = ap.parse_args()
    mem, yv, yt = {}, None, None
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    for k in BASE3:
        mem[k] = {"val": z[k + "_val"].astype(np.float64), "test": z[k + "_test"].astype(np.float64)}
    d = np.load(os.path.join(R, "_member_diversity_probs.npz"), allow_pickle=True)
    yv = np.asarray(d["yv"], dtype=np.int64); yt = np.asarray(d["yt"], dtype=np.int64)
    for k in d.files:
        if k.endswith("_val") and k not in ("yv", "yt"):
            n = k[:-4]
            mem[n] = {"val": d[k].astype(np.float64), "test": d[n + "_test"].astype(np.float64)}
    for k in ("v7", "dino", "pn9"):
        if len(mem[k]["val"]) != len(yv) or len(mem[k]["test"]) != len(yt):
            print("闸门中止：%s 的行数与 _member_diversity_probs 的标签对不上" % k)
            return 2

    base = grid_fuse(mem, BASE3, yv, yt)
    if abs(base["val"] - 0.7841) > 0.0005 or abs(base["test"] - 0.7301) > 0.0005:
        print("闸门中止：交付三路没复现 0.7841/0.7301（得 %s/%s）" % (base["val"], base["test"]))
        return 2
    rep = {"started": time.strftime("%F %T"),
           "delivery_baseline": {k: base[k] for k in ("members", "weights", "val", "test")},
           "protocol": "候选由 B 层 cv_set_swap 预先指定；pn9 换成该组合，v7/dino 保留；"
                       "权重照旧只在 val 用 0.1 格点搜（并列取最接近均匀）；test 评一次；"
                       "采纳只看 A 判据 Δtest≥1.5pp 且 CI 下界>0",
           "candidates": []}
    print("交付基线 val=%.4f test=%.4f" % (base["val"], base["test"]), flush=True)

    cv = json.load(io.open(a.from_cv, encoding="utf-8"))
    rows = cv.get("all_subsets") or cv.get("top10")
    picked = []
    for r in rows:
        if any(m not in mem for m in r["members"]):
            continue
        picked.append(r)
        if len(picked) >= a.top:
            break
    rep["cv_reference_acc"] = cv.get("reference_cv_acc")
    for r in picked:
        keys = ["v7", "dino"] + list(r["members"])
        f = grid_fuse(mem, keys, yv, yt)
        pr = paired(base["_ft"], f["_ft"], yt)
        row = {"cv_members": r["members"], "cv_delta_pp": r["delta_pp"],
               "cv_ci95_pp": r["ci95_pp"], "cv_p_exact": r["p_exact"],
               "official_members": keys, "weights": f["weights"],
               "val": f["val"], "test": f["test"],
               "delta_test_pp": pr["delta_pp"], "b": pr["candidate_only_right_b"],
               "c": pr["delivery_only_right_c"], "p_exact": pr["mcnemar_exact_p"],
               "ci95_pp": pr["bootstrap_ci95_pp"],
               "passes_A": bool(pr["delta_pp"] >= 1.5 and pr["bootstrap_ci95_pp"][0] > 0),
               "val_gain_pp": round(100 * (f["val"] - base["val"]), 2)}
        rep["candidates"].append(row)
        print("CV %-30s(+%.2fpp) → 官方 val %.4f test %.4f Δtest %+.2fpp b%d/c%d p=%.3f CI[%s] A:%s" % (
            "+".join(r["members"]), r["delta_pp"], f["val"], f["test"], pr["delta_pp"],
            pr["candidate_only_right_b"], pr["delivery_only_right_c"], pr["mcnemar_exact_p"],
            ",".join("%.2f" % x for x in pr["bootstrap_ci95_pp"]),
            "过" if row["passes_A"] else "不过"), flush=True)

    ok = [c for c in rep["candidates"] if c["passes_A"]]
    same_dir = [c for c in rep["candidates"] if c["delta_test_pp"] > 0]
    rep["verdict"] = (
        "B 层选出的 %d 个组合回到官方 452 张：过 A 判据 %d 个；Δtest 为正的 %d 个（最好 %+.2fpp）。"
        "%s" % (len(rep["candidates"]), len(ok), len(same_dir),
               max([c["delta_test_pp"] for c in rep["candidates"]] or [0.0]),
               "结论：CV 上 +2~3pp 的效应回到跨域口径后掉到噪声带（±4.4pp）以内——"
               "这说明限制交付的不是探针容量，而是域差；换头的收益在跨域上不兑现，"
               "交付口径保持 73.01% 不动。" if not ok else
               "结论：有候选过 A 判据，按判据应当采纳并改口径，见上表。"))
    with io.open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
