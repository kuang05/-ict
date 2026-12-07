# -*- coding: utf-8 -*-
"""5 折交叉验证来判定"头容量"到底有没有用——把统计功效从 ±4.4pp 提到 ±1.1pp。

为什么必须换评法：2026-11-01 一晚又添 9 条证伪，模式完全一致——
  加任何一个第 4 路，val 从 .7841 涨到 .7865~.7964（+0.2~+1.2pp），
  而 test 只在 −0.22 ~ +0.66pp 之间抖，配对 CI 全部跨 0。
这不是想法不行，是**判据没功效**：test 只有 452 张，95% CI 天生 ±4.4pp，
任何 <1.5pp 的真增益在这里都测不出来；而 val(1714) 又被源域近重复污染了 1.1%
（`extra_leakage_audit.json`：对 val 近似 19 个），所以 val 涨也不代表什么。

改办法（不改对外口径，只改"要不要采纳"的判据）：
  用已经缓存的 layer-9 特征把 train+val+test **合起来 8,886 张**做分层 5 折 CV，
  每折在 4/5 上拟合、在留出的 1/5 上评分，拼出 CV 精度——CI 约 ±1.1pp，
  足够分辨 linear / mlp128 / mlp256 的真实排序。
  关键纪律：CV 里**不做任何 early stop 或看留出折选超参**（ epochs 固定，
  留出折只在最后算一次），否则又变成在 test 上调参。
  对差值做逐样本配对 bootstrap；报告同时给出"官方口径 val 选点 → test"的对照，
  让"两套判据给出不同结论"这件事本身成为可披露的证据。

对外主口径仍然是 PlantDoc 官方划分上的 73.01%（本脚本不改它），
本脚本只回答一个问题：**MLP 头到底该不该进交付**。

产出 results/cv_head_capacity.json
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

NCLS = len(CLASSES27)
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def load_all(pool="mean"):
    Xs, ys = [], []
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
        Xs.append(d[pool].astype(np.float32))
        ys.append(d["y"].astype(np.int64))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    m, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    return ((X - m) / sd).astype(np.float32), y


def folds(y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            out[j % k].append(i)
    return [np.array(sorted(f)) for f in out]


def fit_predict(Xtr, ytr, Xte, hidden=0, drop=0.0, epochs=60, lr=1e-3, wd=1e-3,
                bs=512, seed=0):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr); yt = torch.as_tensor(ytr); Xe = torch.as_tensor(Xte)
    net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, NCLS)) if hidden else
           nn.Linear(Xtr.shape[1], NCLS))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), bs):
            j = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            lf(net(Xt[j]), yt[j]).backward()
            opt.step()
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xe), 4096):
            outs.append(torch.softmax(net(Xe[i:i + 4096]), 1).numpy())
    return np.concatenate(outs)


def boot_paired(pa, pb, y, n=2000, seed=7):
    ca = (pa.argmax(1) == y).astype(np.float64)
    cb = (pb.argmax(1) == y).astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2),
            round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="mean")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=1,
                    help="CV 只判三种头的排序，种子只影响初始化；交付三种子的实测种子间极差"
                         "≤0.5pp（pn9: .7550/.7579/.7596），所以 1 粒种子够判排序，"
                         "要复核就 --seeds 3")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cv_head_capacity.json"))
    ap.add_argument("--oof-out", default="_cv_head_oof.npz",
                    help="OOF 概率文件名；换池化时必须给不同名字，否则会把上一轮的 OOF 覆盖掉")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rep = {"started": time.strftime("%F %T"), "pool": a.pool, "k": a.folds,
           "epochs": a.epochs, "seeds": a.seeds, "n_all": None,
           "protocol": "分层 5 折 CV over train+val+test=8,886；折内固定轮数不 early stop；"
                       "留出折只在最后算一次；差值做配对 bootstrap。对外主口径不变"}
    X, y = load_all(a.pool)
    rep["n_all"] = int(len(y))
    fs = folds(y, a.folds)
    print("CV 样本=%d 折=%d 维度=%d" % (len(y), a.folds, X.shape[1]), flush=True)

    cfgs = [("linear", 0, 0.0), ("mlp128", 128, 0.3), ("mlp256", 256, 0.4)]
    oof = {}
    for nm, hid, dr in cfgs:
        t0 = time.time()
        proba = np.zeros((len(y), NCLS), dtype=np.float32)
        for j, te in enumerate(fs):
            tr = np.concatenate([fs[i] for i in range(a.folds) if i != j])
            # 三种子平均，与交付探针同法；种子只影响初始化，不看留出折
            ps = [fit_predict(X[tr], y[tr], X[te], hidden=hid, drop=dr,
                              epochs=a.epochs, seed=s) for s in range(a.seeds)]
            p = np.mean(ps, 0)
            proba[te] = p
            print("  %s fold%d acc=%.4f（累计 %.0fs）" %
                  (nm, j, acc(p, y[te]), time.time() - t0), flush=True)
        oof[nm] = proba
        rep.setdefault("cv", {})[nm] = {"acc": round(acc(proba, y), 4),
                                        "n": int(len(y)), "sec": round(time.time() - t0, 1)}
        print("CV %-8s = %.4f (%.0fs)" % (nm, acc(proba, y), time.time() - t0), flush=True)

    # 配对比较：头容量的真实差值与 CI（±1.1pp 量级的功效）
    pairs = [("mlp128", "linear"), ("mlp256", "linear"), ("mlp256", "mlp128")]
    rep["paired"] = {}
    for x, ref in pairs:
        d = round((acc(oof[x], y) - acc(oof[ref], y)) * 100, 2)
        ci = boot_paired(oof[x], oof[ref], y)
        rep["paired"]["%s_vs_%s" % (x, ref)] = {"delta_pp": d, "ci95_pp": ci,
                                                "significant": bool(ci[0] > 0 or ci[1] < 0)}
        print("%s vs %s：Δ=%+.2fpp CI=%s %s" % (x, ref, d, ci,
              "显著" if (ci[0] > 0 or ci[1] < 0) else "不显著"), flush=True)

    np.savez_compressed(os.path.join(ROOT, "results", a.oof_out), y=y, pool=a.pool,
                        **{k: v for k, v in oof.items()})
    best = max(rep["cv"], key=lambda k: rep["cv"][k]["acc"])
    rep["best_by_cv"] = best
    rep["verdict"] = ("CV 排序：%s；与官方口径（val .7765 / test .7257 也是 mlp256 最好）%s" %
                      (best, "一致 → 头容量的增益是真信号，可以进交付评估"
                       if best == "mlp256" else
                       "不一致 → 452 张 test 的 ±4.4pp 结论不可靠，按 CV 走"))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
