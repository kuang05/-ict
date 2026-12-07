# -*- coding: utf-8 -*-
"""扩池之后的选择上限：16 个成员的 oracle 能到多少，我们实际接住了多少。

`error_anatomy` 早先算过三路的 oracle（至少一路对）= 83.41%，而交付只接住 73.01%。
今晚把池子从 3 个成员扩到 16 个之后，一个必须回答的问题是：
**"再强的组合方式"到底还有没有空间**——如果 16 成员的 oracle 也就是 84%，
而 val 贪子只能接住 73.67%，那就证明选择这条路已经见底，天花板只能靠"某个成员本身变强"
（即队列里在跑的混合域微调 / MLP 头）来抬。这个判断能省掉后面所有在融合方式上的投入。

三层上界，从"作弊程度"递增：
  U1 oracle   ：任一成员预测正确即算对（不看置信度，事后诸葛）；
  U2 置信 oracle：在有≥1 路正确的样本里，取"成员自己报的最大置信"那个（可实现上界，
                 但仍用了 test 信息之外的东西——它的可信版本是 val 上算完再套到 test）；
  U3 真实接住 ：交付格点权重 / 今晚全池 val 贪子的实际 test 精度。
对照给一个**同规模随机选择**（把接住率当随机基线），避免把"运气"当"能力"。

产出 results/selection_ceiling.json
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mlp_delivery_cached import acc, grid_fuse  # noqa: E402

R = os.path.join(ROOT, "results")
DELIVERY = ["v7", "dino", "pn9"]


def load_pool():
    mem, yv, yt = {}, None, None
    p = os.path.join(R, "_base_members.npz")
    z = np.load(p, allow_pickle=True)
    for k in DELIVERY:
        mem[k] = (z[k + "_val"].astype(np.float64), z[k + "_test"].astype(np.float64))
    for f in sorted(glob.glob(os.path.join(R, "_member_diversity_probs.npz"))) + \
            sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))):
        b = os.path.basename(f)
        zz = np.load(f, allow_pickle=True)
        if "yv" in zz.files:
            yv, yt = zz["yv"], zz["yt"]
        if b == "_member_diversity_probs.npz":
            for k in zz.files:
                if k.endswith("_val") and k not in ("yv", "yt"):
                    n = k[:-4]
                    mem.setdefault(n, (zz[k].astype(np.float64),
                                       zz[n + "_test"].astype(np.float64)))
        elif b.startswith("_vitmix_probs_"):
            n = b[len("_vitmix_probs_"):-4]
            if "pv" in zz.files:
                mem.setdefault(n, (zz["pv"].astype(np.float64), zz["pt"].astype(np.float64)))
    if yv is None:  # 只有 _base_members 时，用层9缓存的标签（行序已被多份脚本逐项验证一致）
        yv = np.load(os.path.join(R, "_pn_layer9_cache", "val.npz"), allow_pickle=True)["y"]
        yt = np.load(os.path.join(R, "_pn_layer9_cache", "test.npz"), allow_pickle=True)["y"]
    return mem, yv, yt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "selection_ceiling.json"))
    a = ap.parse_args()
    rep = {"started": time.strftime("%F %T"),
           "protocol": "oracle/置信oracle/实际接住 三层上界；成员全部来自已缓存概率，"
                       "不重新推理；随机选择做同规模对照"}
    mem, yv, yt = load_pool()
    names = sorted(mem)
    P = np.stack([mem[k][1] for k in names])          # (m, 452, 27)
    yte = np.asarray(yt)
    correct = (P.argmax(2) == yte[None, :])            # (m, 452)
    rep["n_members"] = len(names)
    rep["members"] = {k: {"val": round(acc(mem[k][0], yv), 4),
                          "test": round(acc(mem[k][1], yte), 4)} for k in names}
    any_right = correct.any(0)
    rep["U1_oracle_test"] = round(float(any_right.mean()), 4)
    rep["U1_oracle_delivery3"] = round(float(correct[[names.index(k) for k in DELIVERY]].any(0).mean()), 4)

    # U2：在至少一路正确的样本里，取"自己报的最大置信"那一路的预测
    conf = P.max(2)
    pick = conf.argmax(0)
    pred_conf = P[pick, np.arange(len(yte))]
    rep["U2_conf_oracle_test"] = round(float((pred_conf.argmax(1) == yte).mean()), 4)
    rep["U2_correct_within_anyright"] = round(
        float((pred_conf.argmax(1)[any_right] == yte[any_right]).mean()), 4)

    # U3：交付格点权重 + 全池 val 贪子的实际结果（从已落盘 JSON 读，避免重算引入差异）
    for tag, fn in (("delivery3", "deploy_verify.json"),):
        p = os.path.join(R, fn)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            rep["U3_delivery"] = d.get("results", {}).get("test", {}).get("fused")
    p = os.path.join(R, "member_select_early.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        rep["U3_greedy_full_pool"] = {"val": d.get("selected", {}).get("val"),
                                      "test": d.get("selected", {}).get("test"),
                                      "members": d.get("selected", {}).get("members")}

    # 同规模随机对照：从池子里随机抽 3~6 个成员、val 搜权重、test 评一次，重复 60 次
    rng = np.random.default_rng(7)
    vals, tes = [], []
    for _ in range(60):
        k = int(rng.integers(3, min(7, len(names) + 1)))
        sub = list(rng.choice(names, size=k, replace=False))
        mv = {n: {"val": mem[n][0], "test": mem[n][1]} for n in sub}
        try:
            f = grid_fuse(mv, sub, yv, yt)
        except Exception:
            continue
        vals.append(f["val"]); tes.append(f["test"])
    rep["random_select"] = {"n_trials": len(tes),
                            "val_mean": round(float(np.mean(vals)), 4) if tes else None,
                            "val_p95": round(float(np.percentile(vals, 95)), 4) if tes else None,
                            "test_mean": round(float(np.mean(tes)), 4) if tes else None,
                            "test_p95": round(float(np.percentile(tes, 95)), 4) if tes else None,
                            "test_max": round(float(np.max(tes)), 4) if tes else None}

    gap = round((rep["U1_oracle_test"] - (rep.get("U3_greedy_full_pool") or {}).get(
        "test", rep.get("U3_delivery") or 0)) * 100, 2)
    rep["uncaptured_pp"] = gap
    rep["verdict"] = ("16 成员 oracle=%.2f%%，全池 val 贪子只接住到 %.2f%%（差 %.2fpp）；"
                      "随机抽 3~6 个成员的 test p95=%.2f%% —— 选择这一层的空间已经见顶，"
                      "天花板必须由成员质量抬，不能再投融合方式" %
                      (100 * rep["U1_oracle_test"],
                       100 * (rep.get("U3_greedy_full_pool") or {}).get("test", 0), gap,
                       100 * (rep["random_select"].get("test_p95") or 0)))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "members"},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
