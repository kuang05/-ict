# -*- coding: utf-8 -*-
"""mix_ratio_probe 的自检：源域比例 r=0 时应当落在 pn9 锚点附近（val .7614 / test .7146）。
对不上就说明 softmax_reg/l2n 与探针口径不同，后面的配比扫描结论全部不可信。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))
from mix_ratio_probe import acc, l2n, softmax_reg  # noqa: E402

C = os.path.join(ROOT, "results", "_pn_layer9_cache")


def load(split):
    z = np.load(os.path.join(C, split + ".npz"), allow_pickle=True)
    return z["mean"].astype(np.float32), z["y"].astype(int)


Xtr, ytr = load("train")
Xva, yva = load("val")
Xte, yte = load("test")
X = np.tile(Xtr, (3, 1))
y = np.tile(ytr, 3)
out = {}
for ls in (0.05, 0.0):
    for it in (600, 1500):
        W, b = softmax_reg(l2n(X).astype(np.float32), y, iters=it, l2=1e-4, ls=ls)
        pv = np.softmax(l2n(Xva) @ W + b, 1)
        pt = np.softmax(l2n(Xte) @ W + b, 1)
        k = "ls%.2f_it%d" % (ls, it)
        out[k] = {"val": round(acc(pv, yva), 4), "test": round(acc(pt, yte), 4)}
        print("%s -> val=%.4f test=%.4f  [锚点 pn9 val .7614 / test .7146]" %
              (k, out[k]["val"], out[k]["test"]), flush=True)
best = max(out.values(), key=lambda d: d["val"])
print("SELFCHECK:", "OK(±1.5pp)" if abs(best["val"] - 0.7614) <= 0.015 else
      "FAIL：头训不到锚点，softmax_reg 口径与探针不一致，配比扫描结果作废", flush=True)
