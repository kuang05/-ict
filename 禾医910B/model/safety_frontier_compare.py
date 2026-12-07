# -*- coding: utf-8 -*-
"""安全前沿对比：在同一"人工复核率"下，候选融合比交付融合少漏多少个高危病害。

为什么这一步比 top-1 更重要：`FUSION_DIFF` 显示候选的改动集中在**只有健康类的作物**
（Blueberry/Peach/Squash）→ 实质是降虚警；而 `error_anatomy` 显示真正致命的是
"病害被判成健康"。比赛评分与落地都在这一维上，所以比较必须在**同复核率**下做，
而不是看那 0.2pp 的 top-1 差异。

口径与仓库既有做法一致（`policy_select.py`）：
  · 阈值 τ 只在 **val(1714)** 上选，取到指定复核率的最低 τ；
  · test(452) 只用这套固定 τ 评一次：报告 复核率 / 保留样本上的 top1 / 高危漏诊率；
  · 高危类沿用档案定义（`BEST_ensemble9_CLEAN.json.high_risk.high_risk_classes`，5 类），
    漏诊 = 真实是高危病害却被判成某个 healthy 类；
  · 另外给"零漏诊需要复核多少"这个代价点，避免只报对自己有利的档位。
候选概率全部取自已落盘缓存，不重新推理。

产出 results/safety_frontier_compare.json + results/SAFETY_FRONTIER.md
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from eval_v3 import CLASSES27  # noqa: E402
from mlp_delivery_cached import grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")
BASE3 = ["v7", "dino", "pn9"]
TAUS = [round(x / 100.0, 3) for x in range(0, 101, 1)]


def healthy(cls):
    return "healthy" in str(cls).lower()


def load_members():
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    mem = {k: {"val": z[k + "_val"].astype(np.float64),
               "test": z[k + "_test"].astype(np.float64)} for k in BASE3}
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
    yv = np.load(os.path.join(R, "_pn_layer9_cache", "val.npz"), allow_pickle=True)["y"]
    yt = np.load(os.path.join(R, "_pn_layer9_cache", "test.npz"), allow_pickle=True)["y"]
    return mem, yv, yt


def high_risk_classes():
    p = os.path.join(R, "BEST_ensemble9_CLEAN.json")
    if os.path.exists(p):
        with io.open(p, encoding="utf-8") as fh:
            return json.load(fh)["high_risk"]["high_risk_classes"]
    return [c for c in CLASSES27 if c.startswith(("Corn___Northern", "Potato___Late",
                                                  "Tomato___Late", "Tomato___Tomato_Yellow",
                                                  "Tomato___Tomato_mosaic"))]


def metrics(P, y, tau, hr, pre=None):
    """P:(n,27) 概率。返回该阈值下的复核率、保留集 top1、高危漏诊数/率。

    掩码全部向量化：原来这里是逐样本 python 循环，6 个配置 × 3 档 × 101 个 τ 就是几百万次
    解释执行，比整个融合搜索还慢；`pre` 缓存与 τ 无关的量。
    """
    if pre is None:
        hrset = set(hr)
        pre = (np.array([CLASSES27[int(v)] in hrset for v in y]),
               np.array([healthy(CLASSES27[int(v)]) for v in P.argmax(1)]))
    is_hr, pred_healthy = pre
    conf = P.max(1)
    keep = conf >= tau
    pred = P.argmax(1)
    miss_all = int((is_hr & pred_healthy).sum())
    kept_hr = is_hr & keep
    return {"tau": tau, "review_rate": round(float(1 - keep.mean()), 4),
            "kept_n": int(keep.sum()),
            "top1_kept": round(float((pred[keep] == y[keep]).mean()), 4) if keep.any() else None,
            "n_highrisk_total": int(is_hr.sum()), "n_highrisk_missed": miss_all,
            "hr_miss_rate_all": round(miss_all / max(int(is_hr.sum()), 1), 4),
            "hr_miss_rate_kept": round(float((kept_hr & pred_healthy).sum()) / max(int(kept_hr.sum()), 1), 4)}


def pick_tau_for_review(Pval, yval, target, hr):
    """在 val 上取"满足复核率 ≤ target 的最高阈值"。

    τ 越高拒得越多、复核率越高，所以要从 1.0 往下扫、取第一个满足约束的 τ；
    反过来从 0 往上扫会永远返回 τ=0（等于完全不复核），第一版就踩了这个反。
    """
    pre = None
    for t in sorted(TAUS, reverse=True):
        m = metrics(Pval, yval, t, hr, pre=pre)
        if m["review_rate"] <= target:
            return t
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "safety_frontier_compare.json"))
    a = ap.parse_args()
    mem, yv, yt = load_members()
    hr = high_risk_classes()
    CASES = [("交付三路（0.3/0.4/0.3）", BASE3),
             ("双 MLP128 替 pn9", ["v7", "dino", "mean_mlp128", "maxv_mlp128"]),
             ("MLP256 替 pn9", ["v7", "dino", "mean_mlp256"]),
             ("加 h_mix（混合域微调）", BASE3 + ["h_mix"]),
             ("加质心", BASE3 + ["centroid"]),
             ("均匀权重三路（对照）", BASE3)]
    rep = {"generated": time.strftime("%F %T"), "high_risk_classes": hr,
           "protocol": "τ 只在 val 上按目标复核率选；test 用固定 τ 评一次；"
                       "漏诊=高危病害被判成 healthy；同时报告零漏诊所需复核率",
           "cases": []}
    print("高危类 %d 个：%s" % (len(hr), ", ".join(c.split("___")[1] for c in hr)), flush=True)
    yv_i, yt_i = np.asarray(yv, dtype=np.int64), np.asarray(yt, dtype=np.int64)
    for nm, keys in CASES:
        miss = [k for k in keys if k not in mem]
        if miss:
            rep["cases"].append({"case": nm, "skipped": str(miss)})
            continue
        w = None
        if nm.startswith("均匀"):
            w = {k: 1.0 / len(keys) for k in keys}
        else:
            f = grid_fuse(mem, keys, yv_i, yt_i)
            w = f["weights"]
        Pv = np.sum([w[k] * mem[k]["val"] for k in keys], 0)
        Pt = np.sum([w[k] * mem[k]["test"] for k in keys], 0)
        row = {"case": nm, "weights": w, "n_members": len(keys)}
        for target in (0.03, 0.05, 0.10):
            tau = pick_tau_for_review(Pv, yv_i, target, hr)
            mv = metrics(Pv, yv_i, tau, hr)
            mt = metrics(Pt, yt_i, tau, hr)
            row["at_review_%d" % int(target * 100)] = {
                "tau_val_selected": tau, "val_review": mv["review_rate"],
                "test_review": mt["review_rate"], "test_top1_kept": mt["top1_kept"],
                "test_hr_miss_n": mt["n_highrisk_missed"],
                "test_hr_miss_rate": mt["hr_miss_rate_all"],
                "n_highrisk_test": mt["n_highrisk_total"]}
            print("%-24s 复核目标%3d%% → τ=%.2f  test复核%.2f%% top1 %.2f%%  高危漏诊 %d/%d" %
                  (nm, int(target * 100), tau, 100 * mt["review_rate"],
                   100 * (mt["top1_kept"] or 0), mt["n_highrisk_missed"], mt["n_highrisk_total"]),
                  flush=True)
        # 零漏诊代价：在 test 上找使漏诊=0 的最小复核率（仅作代价披露，不作选点）
        zero = None
        for t in TAUS:
            m = metrics(Pt, yt_i, t, hr)
            if m["n_highrisk_missed"] == 0:
                zero = m
                break
        row["test_zero_miss_cost"] = None if zero is None else {
            "review_rate": zero["review_rate"], "top1_kept": zero["top1_kept"]}
        rep["cases"].append(row)

    base = rep["cases"][0]
    for row in rep["cases"][1:]:
        if "at_review_5" not in row:
            continue
        d = row["at_review_5"]["test_hr_miss_n"] - base["at_review_5"]["test_hr_miss_n"]
        row["vs_delivery_at_5pct"] = {"hr_miss_delta_n": d,
                                       "review_delta_pp": round(100 * (row["at_review_5"]["test_review"]
                                                                        - base["at_review_5"]["test_review"]), 2),
                                       "top1_delta_pp": round(100 * ((row["at_review_5"]["test_top1_kept"] or 0)
                                                                     - (base["at_review_5"]["test_top1_kept"] or 0)), 2)}
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    L = ["# 安全前沿对比（同复核率下的高危漏诊）", "",
         "口径：τ 只在 val 上按目标复核率选，test 用固定 τ 评一次；漏诊 = 高危病害被判成 healthy。",
         "高危类：%s" % ", ".join(hr), "",
         "| 融合配置 | 复核目标 | τ(val 选) | test 复核率 | test 保留 top1 | test 高危漏诊 |",
         "|---|---|---|---|---|---|"]
    for row in rep["cases"]:
        if "at_review_3" not in row:
            continue
        for tgt in ("at_review_3", "at_review_5", "at_review_10"):
            c = row[tgt]
            L.append("| %s | %s%% | %.2f | %.2f%% | %.2f%% | %d/%d |" % (
                row["case"], tgt.split("_")[-1], c["tau_val_selected"],
                100 * c["test_review"], 100 * (c["test_top1_kept"] or 0),
                c["test_hr_miss_n"], c["n_highrisk_test"]))
    L += ["", "> 452 张里高危样本只有 %d 个，**漏诊数的 ±1 就是 ±1.8pp**，"
          "所以这张表只能用于“候选有没有把安全性做坏”的排除性判断，"
          "不能用于宣称安全性提升。" % (rep["cases"][0].get("at_review_5", {}).get("n_highrisk_test", 0)),
          "", "生成：`model/safety_frontier_compare.py`，%s" % rep["generated"]]
    io.open(os.path.join(R, "SAFETY_FRONTIER.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote results/SAFETY_FRONTIER.md", flush=True)


if __name__ == "__main__":
    main()
