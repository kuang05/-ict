# -*- coding: utf-8 -*-
"""交付级探针/成员多样化实验（纯 CPU，用已有缓存，不抢 NPU、不重推 2,166 张）。

补的是仓库里一个没跑完的口子：`plantnet_mlp_delivery.py` 要把 PlantNet 线性探针换成
MLP128 再评融合级，但它自己提特征（CPU 上过 8,886 张 ViT-B/14@518，几小时），
所以一直没跑；`probe_capacity.json` 只给过"近似 v7"口径的融合级结果（Δ+1.11pp，CI 跨 0）。
本脚本改用已经存在的两份云端缓存：
  · `results/_pn_layer9_cache/{train,val,test}.npz` → layer9 的 mean / cls / max 三种池化特征
  · `results/_base_members.npz` → 交付三成员（v7 / dino / pn9）在 val+test 上的概率
于是可以在真实交付口径下，把"新增一个头/一种池化的弱成员"这类候选一次性评完。

闸门（先于任何结论）：
  G1 行序对齐：用特征自带的 y 去评缓存成员概率，六个数字必须与 `deploy_verify.json`
     逐项一致（v7 .6925/.6903、dino .7497/.6681、pn9 .7614/.7146），否则两份缓存不是同一个顺序，
     后面所有融合比较都无意义 → 直接中止。
  G2 基线复现：grid_fuse(交付三成员) 必须回到 val .7841 / test .7301。
判定口径（不许松动）：权重只在 val 上格点搜（并列取最接近均匀），test 单次；
Δtest < 1.5pp 或配对 bootstrap 95% CI 跨 0 → 记为证伪。

用法: python model/mlp_delivery_cached.py [--out results/member_diversity.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

DEV = "cpu"
NCLS = len(CLASSES27)
REF = {"v7": (0.6925, 0.6903), "dino": (0.7497, 0.6681), "pn9": (0.7614, 0.7146)}
BASE_VAL, BASE_TEST = 0.7841, 0.7301
REPS = {}


def log(m):
    print("%s | %s" % (time.strftime("%m-%d %H:%M:%S"), m), flush=True)


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def boot_ci(pa, pb, y, n=2000, seed=7):
    ca = (np.asarray(pa).argmax(1) == np.asarray(y)).astype(int)
    cb = (np.asarray(pb).argmax(1) == np.asarray(y)).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2),
            round(float(np.percentile(d, 97.5)) * 100, 2)]


def grid_fuse(mem, keys, yv, yt, step=0.1):
    """与 vitmix_push / fusion_rules 同一套：权重只在 val 搜，并列取最接近均匀，test 单次。"""
    def combos(k, rem):
        if k == 1:
            return [[round(rem, 4)]]
        o, x = [], 0.0
        while x <= rem + 1e-9:
            for tail in combos(k - 1, rem - x):
                o.append([round(x, 4)] + tail)
            x += step
        return o

    Pv = np.stack([mem[k]["val"] for k in keys])
    Pt = np.stack([mem[k]["test"] for k in keys])
    best, ties = None, []
    for w in combos(len(keys), 1.0):
        a = acc((np.asarray(w)[:, None, None] * Pv).sum(0), yv)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    w = min(ties, key=lambda t: sum(abs(x - 1.0 / len(keys)) for x in t))
    ft = (np.asarray(w)[:, None, None] * Pt).sum(0)
    fv = (np.asarray(w)[:, None, None] * Pv).sum(0)
    return {"members": keys, "weights": dict(zip(keys, w)), "n_ties": len(ties),
            "val": round(acc(fv, yv), 4), "test": round(acc(ft, yt), 4), "_ft": ft}


def load_caches():
    F = {}
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(ROOT, "results", "_pn_layer9_cache", "%s.npz" % s),
                    allow_pickle=True)
        F[s] = {k: d[k].astype(np.float32) for k in ("mean", "cls", "maxv")}
        F[s]["y"] = d["y"].astype(np.int64)
    M = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    mem = {k: {"val": M[k + "_val"].astype(np.float64),
               "test": M[k + "_test"].astype(np.float64)} for k in ("v7", "dino", "pn9")}
    return F, mem


def fit_head(Xtr, ytr, Xva, yva, Xte, hidden=0, drop=0.0, seeds=(0, 1, 2),
             epochs=100, lr=1e-3, wd=1e-3, bs=512):
    """线性或两层 MLP 探针；每个种子独立 val 早停存 best，再平均概率（与 pn9 三探针同法）。

    batch 取 512 而不是 256 是实测决定的：这台机器上每步的固定开销约 0.3s（被同租户抢占），
    bs=256 时 27 步/epoch 要 8.2s，一个探针 3 种子 × 100 轮就是 41 分钟；bs=512 起每步成本
    不变但步数减半，bs=1024 只要 0.3s/epoch。700 次更新足够这个 768→27 的头收敛。
    """
    Xt = torch.as_tensor(Xtr); Xv = torch.as_tensor(Xva); Xe = torch.as_tensor(Xte)
    yt_ = torch.as_tensor(ytr); yv_ = torch.as_tensor(yva)
    pvs, pts, vbest = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        if hidden:
            net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(hidden, NCLS))
        else:
            net = nn.Linear(Xtr.shape[1], NCLS)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lf = nn.CrossEntropyLoss()
        bv, bst = -1.0, None
        for _ in range(epochs):
            perm = torch.randperm(len(yt_))
            for i in range(0, len(yt_), bs):
                j = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lf(net(Xt[j]), yt_[j]).backward()
                opt.step()
            with torch.no_grad():
                v = float((net(Xv).argmax(1) == yv_).float().mean())
            if v > bv:
                bv, bst = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
        net.load_state_dict(bst); net.eval()
        with torch.no_grad():
            pvs.append(torch.softmax(net(Xv), 1).numpy())
            pts.append(torch.softmax(net(Xe), 1).numpy())
        vbest.append(bv)
    return np.mean(pvs, 0), np.mean(pts, 0), float(np.mean(vbest)), [round(v, 4) for v in vbest]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "member_diversity.json"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rep = {"started": time.strftime("%F %T"),
           "protocol": "缓存成员概率+缓存特征；权重只在 val 格点搜（并列取最接近均匀）；"
                       "test 单次；Δtest<1.5pp 或配对 bootstrap CI 跨 0 记为证伪"}
    F, mem = load_caches()
    yv, yt = F["val"]["y"], F["test"]["y"]

    # ── G1 行序对齐：两份缓存必须是同一个枚举顺序 ──
    g1 = {}
    for k, (rv, rt) in REF.items():
        gv, gt = round(acc(mem[k]["val"], yv), 4), round(acc(mem[k]["test"], yt), 4)
        g1[k] = {"val": gv, "ref_val": rv, "test": gt, "ref_test": rt}
        log("G1 %s: 缓存特征 y 下 val=%.4f(参考%.4f) test=%.4f(参考%.4f)" % (k, gv, rv, gt, rt))
    bad = [k for k in g1 if abs(g1[k]["val"] - g1[k]["ref_val"]) > 0.0006
           or abs(g1[k]["test"] - g1[k]["ref_test"]) > 0.0006]
    rep["gate1_alignment"] = g1
    if bad:
        rep["aborted"] = "gate1:" + ",".join(bad)
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：缓存行序对不上，先查是谁改了枚举顺序")
        return

    # ── G2 基线复现 ──
    base = grid_fuse(mem, ["v7", "dino", "pn9"], yv, yt)
    rep["baseline"] = {k: v for k, v in base.items() if not k.startswith("_")}
    log("G2 基线三路: val=%.4f test=%.4f（期望 %.4f/%.4f）" %
        (base["val"], base["test"], BASE_VAL, BASE_TEST))
    if abs(base["val"] - BASE_VAL) > 0.0006 or abs(base["test"] - BASE_TEST) > 0.0006:
        rep["aborted"] = "gate2_baseline"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        log("中止：交付基线没复现，别在坏地基上涨分")
        return

    # ── 候选头：三种池化 × 线性/MLP128/MLP256（特征都用 train 的逐维均值方差标准化） ──
    heads = []
    for pool in ("mean", "cls", "maxv"):
        m, sd = F["train"][pool].mean(0), F["train"][pool].std(0)
        sd = np.maximum(sd, 1e-6)
        Xtr = ((F["train"][pool] - m) / sd).astype(np.float32)
        Xva = ((F["val"][pool] - m) / sd).astype(np.float32)
        Xte = ((F["test"][pool] - m) / sd).astype(np.float32)
        for nm, hid, dr in (("linear", 0, 0.0), ("mlp128", 128, 0.3), ("mlp256", 256, 0.4)):
            tag = pool + "_" + nm
            t0 = time.time()
            pv, pt, bv, sv = fit_head(Xtr, F["train"]["y"], Xva, yv, Xte, hidden=hid, drop=dr)
            mem[tag] = {"val": pv, "test": pt}
            heads.append(tag)
            rep.setdefault("single", {})[tag] = {
                "val": round(acc(pv, yv), 4), "test": round(acc(pt, yt), 4),
                "best_val_mean": round(bv, 4), "seeds_val": sv,
                "sec": round(time.time() - t0, 1)}
            log("头 %-16s val=%.4f test=%.4f (%.0fs)" %
                (tag, acc(pv, yv), acc(pt, yt), time.time() - t0))

    # ── 融合候选：替换 pn9，或作为第 4 成员加入，以及两个新成员一起加 ──
    cands = [("替换pn9:" + t, ["v7", "dino", t]) for t in heads] + \
            [("加一路:" + t, ["v7", "dino", "pn9", t]) for t in heads]
    star = "mean_mlp128" if "mean_mlp128" in heads else heads[0]
    for t in heads:
        if t != star:
            cands.append(("加两路:%s+%s" % (star, t), ["v7", "dino", "pn9", star, t]))
    log("候选组合 %d 组" % len(cands))
    res = {}
    for name, keys in cands:
        f = grid_fuse(mem, keys, yv, yt)
        d = round((f["test"] - base["test"]) * 100, 2)
        ci = boot_ci(f["_ft"], base["_ft"], yt)
        ok = d >= 1.5 and ci[0] > 0 and f["val"] >= base["val"]
        res[name] = {"members": keys, "weights": f["weights"], "n_ties": f["n_ties"],
                     "val": f["val"], "test": f["test"], "delta_pp": d, "ci95_pp": ci,
                     "adopted": bool(ok)}
        log("融合 %-26s val=%.4f test=%.4f Δ=%+.2fpp CI=%s %s" %
            (name, f["val"], f["test"], d, ci, "入选" if ok else "证伪"))
    rep["fusion"] = res
    win = [k for k, v in res.items() if v["adopted"]]
    rep["verdict"] = ("有入选候选: " + " / ".join(win)) if win else \
        "全部证伪：新增头/池化都没有触及三路的共同错误（沿用交付三路）"
    best_delta = max(res.items(), key=lambda kv: kv[1]["delta_pp"])
    rep["best_observed"] = {"name": best_delta[0], **{k: v for k, v in best_delta[1].items()}}
    log("裁定：" + rep["verdict"])
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(ROOT, "results", "_member_diversity_probs.npz"),
                        yv=yv, yt=yt, **{("%s_%s" % (k, s)): mem[k][s]
                                          for k in heads for s in ("val", "test")})
    log("wrote " + a.out)


if __name__ == "__main__":
    main()
