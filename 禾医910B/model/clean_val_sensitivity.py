# -*- coding: utf-8 -*-
"""剔除"源域里与 val 近似重复"的图之后，交付口径的选点还会不会选到同一组权重。

动机（2026-11-01 的 `extra_leakage_audit.json` 实测）：pv_extra 有 19 张与 pd_v3/val 近似重复
（dHash 距离 ≤12/256），而 pv_extra 在训练混合集里 → **这 19 张 val 图等于被看过**。
test 不受影响（精确 0、近似 0），但 val 是我们唯一的选点依据，所以必须回答：
选点是不是被这 1.1% 的污染撑起来的？

做法（纯 numpy，不碰 910B）：
  1. 先用全量 val 复现交付口径（0.3/0.4/0.3 → val 78.41% / test 73.01%），证明行序对齐；
  2. 再只用"干净 val"（剔除 19 张）重搜一遍格点权重；
  3. 报告：权重是否改变、干净 val 上的分数、以及**同一组权重在 test 上的变化**。
判据：若 test 变化 <1.5pp 且选点仍是同一组权重 → 污染不影响交付结论；否则必须改口径。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

DATA = os.environ.get("PD_DATA", "/home/ma-user/work/data")
PD = os.path.join(DATA, "pd_v3")
C2I = {c: i for i, c in enumerate(CLASSES27)}
STEP = 0.1


def scan_val():
    out = []
    root = os.path.join(PD, "val")
    for c in sorted(os.listdir(root)):
        d = os.path.join(root, c)
        if not os.path.isdir(d) or c not in C2I:
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append((os.path.join(d, f), C2I[c]))
    return out


def acc(p, y):
    return float((p.argmax(1) == np.asarray(y)).mean())


def grid(members, keys, y, step=STEP):
    def combos(k, rem):
        if k == 1:
            return [[round(rem, 4)]]
        o, x = [], 0.0
        while x <= rem + 1e-9:
            for tail in combos(k - 1, rem - x):
                o.append([round(x, 4)] + tail)
            x += step
        return o

    Pv = np.stack([members[k] for k in keys])
    best, ties = None, []
    for w in combos(len(keys), 1.0):
        a = acc((np.asarray(w)[:, None, None] * Pv).sum(0), y)
        if best is None or a > best + 1e-12:
            best, ties = a, [w]
        elif abs(a - best) < 1e-12:
            ties.append(w)
    w = min(ties, key=lambda t: sum(abs(x - 1.0 / len(keys)) for x in t))
    return w, best, len(ties)


def main():
    z = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    mem = {k: z[k + "_val"].astype(np.float64) for k in ("v7", "dino", "pn9")}
    memt = {k: z[k + "_test"].astype(np.float64) for k in ("v7", "dino", "pn9")}
    items = scan_val()
    yv = np.array([y for _, y in items])

    # 1) 行序与交付概率是否一致（用 v7 的 JSON 标签交叉核对）
    d7 = json.load(open(os.path.join(ROOT, "results", "probs_v7_tta4.json")))
    align = [int(x) for x in d7["val"]["labels"]] == [int(x) for x in yv]
    keys = ["v7", "dino", "pn9"]
    W0 = [0.3, 0.4, 0.3]
    f0 = sum(w * mem[k] for w, k in zip(W0, keys))
    t0 = sum(w * memt[k] for w, k in zip(W0, keys))
    yte0 = np.array(d7["test"]["labels"])
    rep = {"row_alignment_with_v7_probs": bool(align),
           "delivered": {"weights": W0, "val": round(acc(f0, yv), 4),
                         "test": round(acc(t0, yte0), 4)}}

    # 2) 找近似重复的 val 下标
    au = json.load(open(os.path.join(ROOT, "results", "extra_leakage_audit.json")))
    ex = au["sources"]["pv_extra"]["near"]["val"]["examples"]
    bypath = {p: i for i, (p, _) in enumerate(items)}
    drop = []
    for e in ex:
        tgt = os.path.join(DATA, e["target"])
        i = bypath.get(tgt)
        if i is not None:
            drop.append(i)
    keep = np.array([i for i in range(len(items)) if i not in set(drop)])
    rep["polluted_val"] = {"n_listed": len(ex), "n_matched_by_path": len(drop),
                           "files": [os.path.basename(items[i][0]) for i in drop][:25]}

    # 3) 干净 val 重搜 + 同一组权重评 test
    yk = yv[keep]
    memk = {k: v[keep] for k, v in mem.items()}
    w_all, a_all, ties_all = grid(mem, keys, yv)
    w_clean, a_clean, ties_clean = grid(memk, keys, yk)
    t_clean_w = sum(w * memt[k] for w, k in zip(w_clean, keys))
    t_all_w = sum(w * memt[k] for w, k in zip(w_all, keys))
    yte = np.array(d7["test"]["labels"])
    rep["resel"] = {
        "by_full_val": {"weights": dict(zip(keys, w_all)), "val": round(a_all, 4),
                        "ties": ties_all, "test": round(acc(t_all_w, yte), 4)},
        "by_clean_val": {"weights": dict(zip(keys, w_clean)),
                         "val_full_subset": round(a_clean, 4),
                         "val_all": round(acc(sum(w * mem[k] for w, k in zip(w_clean, keys)), yv), 4),
                         "ties": ties_clean,
                         "test": round(acc(t_clean_w, yte), 4)},
    }
    dtest = round((acc(t_clean_w, yte) - acc(t_all_w, yte)) * 100, 2)
    rep["verdict"] = {
        "weights_changed": w_all != w_clean,
        "delta_test_pp": dtest,
        "conclusion": ("选点被污染影响（需披露/复核）" if (w_all != w_clean or abs(dtest) >= 1.5)
                       else "同一组权重、test 变化 <1.5pp → 19 张近似重复不改变交付结论"),
        "note": "干净 val 上 val 分数天然更低（少 19 张被看过的题），这不是退步"}
    json.dump(rep, open(os.path.join(ROOT, "results", "clean_val_sensitivity.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
