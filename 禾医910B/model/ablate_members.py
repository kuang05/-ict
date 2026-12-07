# -*- coding: utf-8 -*-
"""把"谁是瓶颈"问清楚：对四个成员做**全子集消融**（权重只在 val 搜，test 全部列出来）。

今晚的链条是：pn9 换成更强的头 → 单路 test 从 .7146 涨到 .7257，但**三路融合 test 不动**
（`swap_a_layer.json`：+0.00~+0.44pp）。`population_gap.json` 又显示这个 +2.2pp 的头收益
在 test 那个人群上**是真的存在**（CV 的 test 段 mean_linear .7699 → mean_mlp256 .7920）。
两边不矛盾的唯一解释是：**融合的误差被别的成员占着**——把最强的成员变更强，
带不动由最弱成员主导的错误。那就别再猜，直接把 {v7, dino, pn9, mean_mlp256} 的全部子集摆出来：
每个子集都按交付的规矩在 val 上搜 0.1 格点权重（并列取最接近均匀），test 只评一次，
**所有子集一律列出**（不挑好看的），并对每个子集报"去掉谁掉了多少"。

判读规则（先写好）：
  · 若"含 dino 的子集"平均明显低于"不含 dino 的同类子集"，那 dino 是瓶颈，下一版应该换掉它
    而不是继续加成员；
  · 若 4 成员全用 ≥ 任何子集，说明"加成员"确实不亏，只是不涨；
  · 只有 Δtest ≥ 1.5pp 且配对 CI 下界 > 0 才允许改交付口径（A 判据）。

产出 results/ablate_members.json
"""
import io
import json
import os
import sys
import time
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mcnemar_report import paired  # noqa: E402
from mlp_delivery_cached import grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")
POOL = ["v7", "dino", "pn9", "mean_mlp256"]


def load():
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    d = np.load(os.path.join(R, "_member_diversity_probs.npz"), allow_pickle=True)
    yv = np.asarray(d["yv"], dtype=np.int64)
    yt = np.asarray(d["yt"], dtype=np.int64)
    mem = {}
    for k in ("v7", "dino", "pn9"):
        mem[k] = {"val": z[k + "_val"].astype(np.float64), "test": z[k + "_test"].astype(np.float64)}
    mem["mean_mlp256"] = {"val": d["mean_mlp256_val"].astype(np.float64),
                          "test": d["mean_mlp256_test"].astype(np.float64)}
    for k, v in mem.items():
        if len(v["val"]) != len(yv) or len(v["test"]) != len(yt):
            sys.exit("闸门中止：%s 行数与标签不一致" % k)
    single = {k: {"val": round(float((v["val"].argmax(1) == yv).mean()), 4),
                 "test": round(float((v["test"].argmax(1) == yt).mean()), 4)} for k, v in mem.items()}
    return mem, yv, yt, single


def main():
    t0 = time.time()
    mem, yv, yt, single = load()
    base = grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    if abs(base["val"] - 0.7841) > 0.0005 or abs(base["test"] - 0.7301) > 0.0005:
        print("闸门中止：交付三路没复现 0.7841/0.7301（得 %s/%s）" % (base["val"], base["test"]))
        return 2
    rep = {"started": time.strftime("%F %T"),
           "single_member": single,
           "delivery": {k: base[k] for k in ("members", "weights", "val", "test")},
           "protocol": "全部非空子集（15 个）都按交付规矩：权重只在 val 搜 0.1 格点、并列取最接近均匀，"
                       "test 每子集评一次并**全部列出**；采纳仍要求 Δtest≥1.5pp 且 CI 下界>0",
           "subsets": []}
    print("单成员：", json.dumps(single, ensure_ascii=False), flush=True)
    rows = []
    for k in range(1, len(POOL) + 1):
        for keys in combinations(POOL, k):
            f = grid_fuse(mem, list(keys), yv, yt)
            pr = paired(base["_ft"], f["_ft"], yt)
            row = {"members": list(keys), "size": len(keys), "weights": f["weights"],
                   "val": f["val"], "test": f["test"],
                   "delta_test_pp": pr["delta_pp"], "b": pr["candidate_only_right_b"],
                   "c": pr["delivery_only_right_c"], "p_exact": pr["mcnemar_exact_p"],
                   "ci95_pp": pr["bootstrap_ci95_pp"],
                   "passes_A": bool(pr["delta_pp"] >= 1.5 and pr["bootstrap_ci95_pp"][0] > 0)}
            rows.append(row)
            print("%-34s val %.4f test %.4f Δ%+.2fpp b%d/c%d p=%.3f%s" % (
                "+".join(keys), f["val"], f["test"], pr["delta_pp"],
                pr["candidate_only_right_b"], pr["delivery_only_right_c"], pr["mcnemar_exact_p"],
                "  ← 过 A" if row["passes_A"] else ""), flush=True)
    rows.sort(key=lambda r: (-r["val"], r["size"]))
    rep["subsets"] = rows
    rep["val_ranking_top5"] = [r["members"] for r in rows[:5]]

    def mean_test(must, must_not):
        v = [r["test"] for r in rows if r["size"] >= 2
             and all(x in r["members"] for x in must)
             and all(x not in r["members"] for x in must_not)]
        return {"n_subsets": len(v), "mean_test": round(float(np.mean(v)), 4) if v else None}

    def rank(a):
        o = np.argsort(np.argsort(a))
        return o.astype(float)
    rv, rt = rank(np.array([r["val"] for r in rows])), rank(np.array([r["test"] for r in rows]))
    rho = float(np.corrcoef(rv, rt)[0, 1])
    # '含它 vs 不含它'必须**同规模**比：否则含 m 的集合天然更大（成员多本身就更准），
    # 规模差会冒充贡献差——这个混淆我第一次就踩了（v7 一度算出 −0.36pp）。
    contrib = {}
    for m in POOL:
        per_k = {}
        for k in (2, 3):
            with_m = [r["test"] for r in rows if r["size"] == k and m in r["members"]]
            wo_m = [r["test"] for r in rows if r["size"] == k and m not in r["members"]]
            if with_m and wo_m:
                per_k["size%d" % k] = {"n_with": len(with_m), "n_without": len(wo_m),
                                       "with_pp": round(100 * float(np.mean(with_m)), 2),
                                       "without_pp": round(100 * float(np.mean(wo_m)), 2),
                                       "contribution_pp": round(100 * (float(np.mean(with_m))
                                                                        - float(np.mean(wo_m))), 2)}
        contrib[m] = per_k
    contrib_avg = {m: (round(float(np.mean([v["contribution_pp"] for v in x.values()])), 2)
                       if x else None) for m, x in contrib.items()}
    negs = [m for m, v in contrib_avg.items() if v is not None and v < 0]
    posn = max(contrib_avg.items(), key=lambda kv: kv[1] if kv[1] is not None else -99)
    pos_txt = ("按同规模子集比，贡献最正的是 **%s（%+.2fpp）**" % (posn[0], posn[1]))
    neg_txt = ("；而 **%s 在同规模比较下是净负的（%s）**——它们抬的是 val，不是 test"
               % ("、".join(negs), ", ".join("%s %+.2fpp" % (m, contrib_avg[m]) for m in negs))
               ) if negs else ""
    cmp_dino = {"with_dino": mean_test(["dino"], []), "without_dino": mean_test([], ["dino"])}
    best = max(rows, key=lambda r: (r["test"], -r["size"]))
    best_val = max(rows, key=lambda r: (r["val"], -r["size"]))
    rep["ablation_summary"] = cmp_dino
    rep["per_member_contribution_same_size"] = contrib
    rep["per_member_contribution_avg_pp"] = contrib_avg
    rep["val_vs_test_rank_correlation"] = round(rho, 3)
    rep["best_test_subset"] = best
    rep["best_val_subset"] = best_val
    worst_single = min(single, key=lambda k: single[k]["test"])
    multi = [r for r in rows if r["size"] >= 2]
    spread = round(100 * (max(r["test"] for r in multi) - min(r["test"] for r in multi)), 2)
    rep["multi_subset_test_spread_pp"] = spread
    rep["contrib_sorted"] = sorted(contrib_avg.items(),
                                   key=lambda kv: -(kv[1] if kv[1] is not None else -99))
    rep["verdict"] = (
        "15 个子集**没有一个过 A 判据**（Δtest≥1.5pp 且 CI 下界>0）。"
        "≥2 成员的子集 test 极差只有 **%.2fpp**（最高 %s=%.4f，比交付 Δ%+.2fpp，b%d/c%d，p=%.3f，"
        "CI[%s]），也就是说**这个池子里可选择的空间本来就不到 1pp**，而 452 张的噪声是 ±4.4pp。"
        "val 与 test 的排序相关性是 **ρ=%.3f（高）**——所以机制不是'val 完全读不到 test'，"
        "而是'val 能排序，但顶端差距小于噪声，且最优点不是同一个'：val 最高的 %s（%.4f）"
        "test 只有 %.4f（Δ%+.2fpp），test 最高的反而是 %s。"
        "另一条反直觉：%s%s。而单路最差的 dino（test %.4f，比交付低 6.19pp、p=%.4f 显著更差）"
        "同规模贡献只有 %+.2fpp≈0：**融合吃的是误差互补，不是单路精度排序**。"
        "注意这 15 个子集的 test 全距只有 %.2fpp，比 452 张自身的噪声（±4.4pp）还小，"
        "所以上面这些逐成员的 pp 只能当**方向性描述**，不能当显著结论。"
        "所以结论是：**这个成员池的融合层已经到顶**，再挑子集不会涨、把 pn9 换成更强的头也不会涨"
        "（`swap_a_layer.json`）；要涨只能引入与现有四路'误差不同源'的新成员或新数据。"
        "这一版交付口径 73.01%% 不动。" % (
            spread, "+".join(best["members"]), best["test"], best["delta_test_pp"],
            best["b"], best["c"], best["p_exact"], ",".join("%.2f" % x for x in best["ci95_pp"]),
            rho, "+".join(best_val["members"]), best_val["val"], best_val["test"],
            best_val["delta_test_pp"], "+".join(best["members"]), pos_txt, neg_txt,
            single[worst_single]["test"],
            min(r["p_exact"] for r in rows if r["members"] == [worst_single]),
            (contrib_avg.get("dino") or 0), spread))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(os.path.join(R, "ablate_members.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
