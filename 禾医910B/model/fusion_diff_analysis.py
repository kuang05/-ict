# -*- coding: utf-8 -*-
"""把"不显著的 +1.33pp"拆到混淆对级别：候选到底修好了哪些错、又弄坏了哪些。

为什么需要这一步：官方 452 张上聚合检验注定没有功效（McNemar b=11/c=5, p=0.21），
只会得到"不能确认"这一句话。但**改对了哪几类错**是可以逐样本看出来的，
而且它决定下一步该往哪投算力：如果候选修好的正是 `error_anatomy` 里那几对高频混淆
（Potato 早/晚疫病、Tomato 细菌性斑 vs  septoria、玉米两种叶斑），
那就是机制层面的支持证据；如果修好与弄坏的类别随机分布，
就说明那 +1.33pp 只是抽样噪声，不该再追。

纪律（写在报告里，也写在这里）：
  · 分组是**事后**看的，只能作为描述性证据，不能拿来当显著性主张；
  · 聚合层的正式判据仍是 A/B/C 三层（官方 Δ+CI / 8,886 张 CV / 同向性）；
  · 全部概率都取自已落盘缓存，不重新推理，保证与当晚其他结论同一批数据。

产出 results/fusion_diff.json + results/FUSION_DIFF.md
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlp_delivery_cached import grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")
BASE3 = ["v7", "dino", "pn9"]


def load_members():
    import glob
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    mem = {k: {"val": z[k + "_val"].astype(np.float64),
               "test": z[k + "_test"].astype(np.float64)} for k in BASE3}
    yv = np.load(os.path.join(R, "_pn_layer9_cache", "val.npz"), allow_pickle=True)["y"]
    yt = np.load(os.path.join(R, "_pn_layer9_cache", "test.npz"), allow_pickle=True)["y"]
    for f in sorted(glob.glob(os.path.join(R, "_member_diversity_probs.npz"))) + \
            sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))):
        b = os.path.basename(f)
        q = np.load(f, allow_pickle=True)
        if b == "_member_diversity_probs.npz":
            for k in q.files:
                if k.endswith("_val") and k not in ("yv", "yt"):
                    n = k[:-4]
                    mem.setdefault(n, {"val": q[k].astype(np.float64),
                                       "test": q[n + "_test"].astype(np.float64)})
        elif b.startswith("_vitmix_probs_"):
            n = b[len("_vitmix_probs_"):-4]
            if "pv" in q.files:
                mem.setdefault(n, {"val": q["pv"].astype(np.float64),
                                   "test": q["pt"].astype(np.float64)})
    return mem, yv, yt


def crop_of(cls):
    return str(cls).split("___")[0]


def healthy_of(cls):
    return "healthy" in str(cls).lower()


def classify(mem, keys, y, names, base_pred, cand_pred, split):
    """逐样本比较：修好 / 弄坏，并按混淆对、真实作物、高危方向聚合。

    修好 = 基线错、候选对（所以"原预测"是 base_pred[i]，新预测就是真类）；
    弄坏 = 基线对、候选错（原预测就是真类，新预测是 cand_pred[i]）。
    """
    fixed, broke = [], []
    for i in range(len(y)):
        t = int(y[i])
        if base_pred[i] != t and cand_pred[i] == t:
            fixed.append(i)
        elif base_pred[i] == t and cand_pred[i] != t:
            broke.append(i)

    def agg(idx, direction):
        pairs, crops = {}, {}
        hr_new_miss = hr_recovered = 0
        for i in idx:
            t = int(y[i])
            # 两种情况下都有意义的是"错的那一次预测"：修好=改掉了哪个错判，弄坏=新引入了哪个错判
            wrong = int(base_pred[i]) if direction == "fix" else int(cand_pred[i])
            if direction == "fix" and not healthy_of(names[t]) and healthy_of(names[wrong]):
                hr_recovered += 1              # 原本被判成健康（漏诊），现在改回病害
            if direction == "break" and not healthy_of(names[t]) and healthy_of(names[wrong]):
                hr_new_miss += 1               # 原本诊断正确，现在把病害说成健康 = 新增高危漏诊
            k = "%s → %s" % (names[t], names[wrong])
            pairs[k] = pairs.get(k, 0) + 1
            crops[crop_of(names[t])] = crops.get(crop_of(names[t]), 0) + 1
        return pairs, crops, hr_new_miss, hr_recovered
    pf, cf, _, hr_fix = agg(fixed, "fix")
    pb, cb, hr_new, _ = agg(broke, "break")
    return {"split": split, "members": keys, "n_fixed": len(fixed), "n_broke": len(broke),
            "net": len(fixed) - len(broke),
            "fixed_by_true_crop": dict(sorted(cf.items(), key=lambda kv: -kv[1])),
            "broke_by_true_crop": dict(sorted(cb.items(), key=lambda kv: -kv[1])),
            "fixed_pairs_top": dict(sorted(pf.items(), key=lambda kv: -kv[1])[:12]),
            "broke_pairs_top": dict(sorted(pb.items(), key=lambda kv: -kv[1])[:12]),
            "highrisk_disease_called_healthy_added": int(hr_new),
            "highrisk_disease_recovered": int(hr_fix),
            "fixed_idx": fixed[:40], "broke_idx": broke[:40]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "fusion_diff.json"))
    a = ap.parse_args()
    mem, yv, yt = load_members()
    names = json.load(open(os.path.join(ROOT, "model", "classes27.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(ROOT, "model", "classes27.json")) else None
    if names is None:
        sys.path.insert(0, os.path.join(ROOT, "model"))
        from eval_v3 import CLASSES27 as names
    rep = {"members_available": sorted(mem),
           "note": "分组是事后描述，不构成显著性主张；正式判据见 STATS_APPENDIX 的 A/B/C 三层",
           "cases": []}
    CASES = [("双 MLP128 替 pn9（今晚最强候选）", ["v7", "dino", "mean_mlp128", "maxv_mlp128"]),
             ("MLP256 替 pn9", ["v7", "dino", "mean_mlp256"]),
             ("加 h_mix@ep1（混合域微调第一版）", BASE3 + ["h_mix"]),
             ("加质心（零参数、误差不同源）", BASE3 + ["centroid"])]
    base = grid_fuse(mem, BASE3, yv, yt)
    bp_t = base["_ft"].argmax(1)
    bp_v = (np.asarray([base["weights"][k] for k in BASE3])[:, None, None] *
            np.stack([mem[k]["val"] for k in BASE3])).sum(0).argmax(1)
    rep["baseline"] = {k: base[k] for k in ("members", "weights", "val", "test")}
    for nm, keys in CASES:
        miss = [k for k in keys if k not in mem]
        if miss:
            rep["cases"].append({"case": nm, "skipped": "缺成员 %s" % miss})
            continue
        f = grid_fuse(mem, keys, yv, yt)
        cp_t = f["_ft"].argmax(1)
        row = {"case": nm, "val": f["val"], "test": f["test"],
               "delta_pp": round((f["test"] - base["test"]) * 100, 2),
               "weights": f["weights"]}
        row["test_diff"] = classify(mem, keys, yt, names, bp_t, cp_t, "test")
        # val 上同样的拆解，用来判断"修好的类别"在两个划分上是否一致
        cp_v = (np.asarray([f["weights"][k] for k in keys])[:, None, None] *
                np.stack([mem[k]["val"] for k in keys])).sum(0).argmax(1)
        row["val_diff"] = classify(mem, keys, yv, names, bp_v, cp_v, "val")
        rep["cases"].append(row)
        t = row["test_diff"]
        print("%-34s val=%.4f test=%.4f Δ=%+.2fpp  修好%d/弄坏%d 净%+d  高危新漏诊%d" %
              (nm, f["val"], f["test"], row["delta_pp"], t["n_fixed"], t["n_broke"],
               t["net"], t["highrisk_disease_called_healthy_added"]), flush=True)
        for k, v in list(t["fixed_pairs_top"].items())[:4]:
            print("    修好 %-58s ×%d" % (k, v), flush=True)
        for k, v in list(t["broke_pairs_top"].items())[:4]:
            print("    弄坏 %-58s ×%d" % (k, v), flush=True)

    # 一致性判据：候选在 test 与 val 上"修好的作物类别"重合度
    inter = {}
    for row in rep["cases"]:
        d = row.get("test_diff")
        v = row.get("val_diff")
        if not d or not v:
            continue
        sa = set(d["fixed_by_true_crop"])   # 别用 a/b：a 是 argparse 命名空间，覆盖后 json.dump 就炸
        sb = set(v["fixed_by_true_crop"])
        inter[row["case"]] = {"jaccard_crops": round(len(sa & sb) / max(len(sa | sb), 1), 3),
                              "test_only": sorted(sa - sb), "val_only": sorted(sb - sa)}
    rep["crop_level_consistency_val_vs_test"] = inter
    rep["verdict"] = ("各候选“修好了哪些作物类别”在 val 与 test 上的重合度见 "
                      "crop_level_consistency_val_vs_test：Jaccard 接近 0 就说明“改对了哪些类”"
                      "本身不跨划分稳定，那 +1.33pp 属抽样噪声而不是机制性改进。")
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(a.out, encoding="utf-8") as fh:
        d = json.load(fh)
    L = ["# 融合改动的逐混淆对拆解（描述性，不作显著性主张）", ""]
    for row in d["cases"]:
        if "test_diff" not in row:
            continue
        t = row["test_diff"]
        L += ["## %s" % row["case"],
              "", "- val %.4f / test %.4f（Δ %+.2fpp）；权重 %s" %
              (row["val"], row["test"], row["delta_pp"], row["weights"]),
              "- test 上 修好 **%d** 个、弄坏 **%d** 个（净 %+d）；新增高危漏诊（病→健康）%d 个" %
              (t["n_fixed"], t["n_broke"], t["net"],
               t["highrisk_disease_called_healthy_added"]),
              "- 修好的混淆对（前 5）：%s" % list(t["fixed_pairs_top"].items())[:5],
              "- 弄坏的混淆对（前 5）：%s" % list(t["broke_pairs_top"].items())[:5],
              "- 修好样本的真实作物分布：%s ｜ 弄坏样本的：%s" %
              (t["fixed_by_true_crop"], t["broke_by_true_crop"]), ""]
    L += ["## val 与 test 的一致性（Jaccard，越高越像真机制）", ""]
    for k, v in d["crop_level_consistency_val_vs_test"].items():
        L.append("- %s：Jaccard %.2f；只在 test 修好的作物 %s；只在 val 修好的 %s" %
                 (k, v["jaccard_crops"], v["test_only"], v["val_only"]))
    with open(os.path.join(R, "FUSION_DIFF.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(d["verdict"], flush=True)
    print("wrote results/FUSION_DIFF.md", flush=True)


if __name__ == "__main__":
    main()
