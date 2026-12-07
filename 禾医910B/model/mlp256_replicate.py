# -*- coding: utf-8 -*-
"""对 19:12 那个**第一次过预注册判据 A** 的读数做独立复现：把 pn9 的线性头换成 mlp256 头。

读数（`results/headdiv_member_ab.json`）：第三路成员 = layer-9 patch-mean + mlp256 头
（只训官方 train 6,720、原始特征不标准化、seed 0/1/2 概率均值）时
  融合 test = **0.7500**（339/452）vs 交付 0.7301（330/452），Δ=**+1.99pp**，
  配对 bootstrap CI=[+0.44, +3.76]（下界>0），McNemar p=0.035 → 判据 A 通过。

但 452 张的功效天生只有 0.307（1.5pp），而这次同一脚本里跑了 7 个组合（多重比较），
裸 p=0.035 经 Holm/Bonferroni 都撑不住。所以现在**不据一次读数改交付**，
先要两件互相独立的事：
  1) **换种子复现**：seed 0/1/2 已经用过了，改用 3/4/5、6/7/8 以及 9 粒单种子，
     看 Δ 的分布与"多少个种子集仍 ≥ +1.5pp 且 CI 下界>0"——这排除"运气种子"这一种解释。
  2) **同时报 val**：本脚本成员只用 train 拟合，val 仍是干净留出集，
     所以新融合可以同时给出 val（官方口径对外要用），不必牺牲 val 的可披露性。
另外做一次历史对照：为什么 `swap_a_layer.json` 当时测同一个"换头"只有 +0.0~+0.44pp？
  那里的成员概率来自 CV 口径（全池标准化 + 折内含 test 标签），本脚本是官方协议（原始特征、只用 train）。
  两者的差本身就是"CV 判据把 test 标签带进折"的又一处后果，见 docs/22。

判定规则（现在就写死，跑完不改）：
  ADOPT = 3 个种子集（0/1/2 由 headdiv 已测、3/4/5、6/7/8）里**至少 2 个**同时满足 Δ≥+1.5pp 且 CI 下界>0，
          且 9 粒单种子中 ≥5 粒 Δ>0。
  否则不采纳，交付保持 73.01%，把这条记录为"功效不足、方向一致但不可确认"。

产出 results/mlp256_replicate.json + results/_mlp256_probs.npz（含 val/test 概率，供交付与文档复用）
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")
NCLS = 27


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def paired_boot(da, db, n=4000, seed=11):
    rng = np.random.default_rng(seed)
    m = len(da)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        d[i] = da[idx].mean() - db[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def mcnemar(ca, cb):
    b = int(((ca == 1) & (cb == 0)).sum())
    c = int(((ca == 0) & (cb == 1)).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, round(p, 6)


def fit_probs(Xtr, ytr, Xev_list, hidden, drop, epochs, seed):
    torch.manual_seed(seed)
    Xt, yt = torch.as_tensor(Xtr), torch.as_tensor(ytr)
    net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, NCLS)) if hidden else
           nn.Linear(Xtr.shape[1], NCLS))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    lf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 512):
            j = perm[i:i + 512]
            opt.zero_grad(set_to_none=True)
            lf(net(Xt[j]), yt[j]).backward()
            opt.step()
    net.eval()
    out = []
    with torch.no_grad():
        for X in Xev_list:
            Xe = torch.as_tensor(X)
            ps = [torch.softmax(net(Xe[i:i + 4096]), 1).numpy() for i in range(0, len(Xe), 4096)]
            out.append(np.concatenate(ps))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nseeds", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "mlp256_replicate.json"))
    ap.add_argument("--probs", default=os.path.join(ROOT, "results", "_mlp256_probs.npz"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    d = {s: np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
         for s in ("train", "val", "test")}
    Xtr = d["train"]["mean"].astype(np.float32)
    ytr = d["train"]["y"].astype(np.int64)
    Xva, yva = d["val"]["mean"].astype(np.float32), d["val"]["y"].astype(np.int64)
    Xte, yte = d["test"]["mean"].astype(np.float32), d["test"]["y"].astype(np.int64)

    bm = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    v7t, v7v, dinot, dinov, pn9t = (bm["v7_test"], bm["v7_val"], bm["dino_test"],
                                    bm["dino_val"], bm["pn9_test"])
    deliv_t = (v7t + dinot + pn9t) / 3.0
    ca_deliv = (deliv_t.argmax(1) == yte).astype(np.int8)
    rep = {"started": time.strftime("%F %T"),
           "protocol": "成员只用官方 train 拟合（val 保持干净留出）、原始 patch-mean 特征不标准化、"
                       "60 epoch、AdamW lr1e-3 wd1e-3；每粒种子单独成一路，另做 3 粒种子的概率均值；"
                       "融合 uniform 1/3；test 452 只算一次",
           "nseeds": a.nseeds, "epochs": a.epochs,
           "delivery_reference": {"fusion_test": round(acc(deliv_t, yte), 4),
                                  "correct_n": int(ca_deliv.sum()),
                                  "delivered_pn9_member_test": round(acc(pn9t, yte), 4)},
           "adoption_rule": "3 个种子集(0-1-2 / 3-4-5 / 6-7-8)里≥2 个同时 Δ≥+1.5pp 且 CI 下界>0，"
                            "且 9 粒单种子中≥5 粒 Δ>0 → 采纳；否则不采纳"}
    assert abs(acc(deliv_t, yte) - 0.7301) < 0.005, "交付口径未复现"

    per_seed = {"linear": {}, "mlp256": {}}
    for h, (hid, dr) in (("linear", (0, 0.0)), ("mlp256", (256, 0.4))):
        t0 = time.time()
        for s in range(a.nseeds):
            pv, pt = fit_probs(Xtr, ytr, [Xva, Xte], hid, dr, a.epochs, s)
            per_seed[h][s] = {"val": pv, "test": pt}
        print("[%s] 9 粒单种子拟合完成 %.0fs" % (h, time.time() - t0), flush=True)

    def fuse(h, sel):
        pt = np.mean([per_seed[h][s]["test"] for s in sel], 0)
        pv = np.mean([per_seed[h][s]["val"] for s in sel], 0)
        return (v7t + dinot + pt) / 3.0, (v7v + dinov + pv) / 3.0, pt, pv

    rep["single_seed_delta_pp"] = {}
    for h in ("linear", "mlp256"):
        ds = []
        for s in range(a.nseeds):
            f, _, _, _ = fuse(h, [s])
            cf = (f.argmax(1) == yte).astype(np.int8)
            ds.append(round(float(cf.mean() - ca_deliv.mean()) * 100, 2))
        rep["single_seed_delta_pp"][h] = ds
        print("[single] %s Δ=%s 中位=%+.2f 正号数=%d/9" %
              (h, ds, float(np.median(ds)), sum(1 for x in ds if x > 0)), flush=True)

    rep["seed_sets"] = {}
    sets = {"0-1-2": [0, 1, 2], "3-4-5": [3, 4, 5], "6-7-8": [6, 7, 8]}
    npass = 0
    for nm, sel in sets.items():
        f, fv, pt, pv = fuse("mlp256", sel)
        cf = (f.argmax(1) == yte).astype(np.int8)
        dpp = round(float(cf.mean() - ca_deliv.mean()) * 100, 2)
        ci = paired_boot(cf, ca_deliv)
        b, c, p = mcnemar(cf, ca_deliv)
        ok = bool(dpp >= 1.5 and ci[0] > 0)
        npass += ok
        rep["seed_sets"][nm] = {"seeds": sel, "member_test": round(acc(pt, yte), 4),
                                "member_val": round(acc(pv, yva), 4),
                                "fusion_test": round(acc(f, yte), 4), "fusion_val": round(acc(fv, yva), 4),
                                "correct_n": int(cf.sum()), "delta_vs_delivery_pp": dpp,
                                "paired_ci_pp": ci, "mcnemar_b_c_p": [b, c, p], "pass_A": ok}
        print("[set %s] member=%.4f fusion test=%.4f val=%.4f d=%+.2fpp ci=%s p=%g pass_A=%s" %
              (nm, acc(pt, yte), acc(f, yte), acc(fv, yva), dpp, ci, p, ok), flush=True)

    npos = sum(1 for x in rep["single_seed_delta_pp"]["mlp256"] if x > 0)
    adopt = bool(npass >= 2 and npos >= 5)
    rep["counts"] = {"seed_sets_passing_A": npass, "single_seeds_positive": npos, "ADOPT": adopt}
    rep["verdict"] = ("采纳：把交付第三路的探针头从 linear 换成 mlp256（%d/3 种子集过判据 A、%d/9 单种子为正）"
                      % (npass, npos)) if adopt else \
                     ("不采纳：判据 A 只在 %d/3 个种子集成立（单种子 %d/9 为正），"
                      "不足以排除种子运气，交付保持 73.01%%" % (npass, npos))
    np.savez_compressed(a.probs, yte=yte, yva=yva,
                        **{("t_%s_%d" % (h, s)): per_seed[h][s]["test"].astype(np.float32)
                           for h in per_seed for s in per_seed[h]},
                        **{("v_%s_%d" % (h, s)): per_seed[h][s]["val"].astype(np.float32)
                           for h in per_seed for s in per_seed[h]})
    rep["done"] = True
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("WROTE", a.out, "ADOPT=", adopt, flush=True)


if __name__ == "__main__":
    main()
