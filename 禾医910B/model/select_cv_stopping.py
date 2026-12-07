# -*- coding: utf-8 -*-
"""用**只在 val 内部做的交叉验证**决定"贪子该在第几步停下"，然后 test 只评一次。

问题不是猜出来的，是三次独立运行摆出来的同一形状：
  val  .7841 → .7964 → .7975 → .8005 → .8028（单调涨）
  test .7301 → .7279 → .7544 → .7323 → .7301（来回抖）
`member_select.py` 的规则是"只要 val 涨就继续加"，于是**它永远不会停**——
第 4 步那个 test=.7544 不是运气，是这条停止规则的必然产物：成员越加越多，
val 一直被抬高，test 却在噪声里走。要修的是**停止规则**，不是结果。

做法（全程不看 test，test 只在最后被评一次）：
  1. 把 val(1,714) 切 10 折；每折用 9/10 跑同一套贪子（选成员 + 在 val' 上格点搜权重），
     得到一条"路径"，再在剩下的 1/10 上量第 k 步的精度 → 得到 **CV 精度-步数曲线**；
  2. 取 CV 最优的步数 k*（平局取更小的 k，天然偏好简单模型）；
  3. 在**全量 val** 上重跑贪子，取前 k* 个成员与对应权重；
  4. test 评一次，与交付三路做配对 bootstrap 95% CI。

**事先登记的采纳判据（跑之前写死，跑后不改）**：
  Δtest ≥ +1.5pp **且** 配对 CI 下界 > 0 **且** k* 由 CV 而不是 test 决定 —— 三条缺一不入选。
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

R = os.path.join(ROOT, "results")
KEYS0 = ["v7", "dino", "pn9"]
W0 = [0.3, 0.4, 0.3]
STEP, KMAX = 0.1, 5   # 最终路径最多 5 步；CV 内层只看 1~4 步


def l2pool():
    zb = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    pool = {k: (zb[k + "_val"].astype(np.float64), zb[k + "_test"].astype(np.float64))
            for k in KEYS0}
    zp = os.path.join(R, "_member_diversity_probs.npz")
    yv = yt = None
    if os.path.exists(zp):
        z = np.load(zp, allow_pickle=True)
        yv, yt = z["yv"].astype(int), z["yt"].astype(int)
        for f in z.files:
            if f.endswith("_val"):
                n = f[:-4]
                pool[n] = (z[f].astype(np.float64), z[n + "_test"].astype(np.float64))
    import glob
    for f in sorted(glob.glob(os.path.join(R, "_vitmix_probs_*.npz"))):
        tag = os.path.basename(f)[len("_vitmix_probs_"):-4]
        z = np.load(f, allow_pickle=True)
        if "pv" not in z.files or "yv" not in z.files:
            continue
        if yv is not None and not np.array_equal(z["yv"].astype(int), yv):
            continue                      # 行序对不齐的不进池（与 member_select 同规矩）
        pool[tag] = (z["pv"].astype(np.float64), z["pt"].astype(np.float64))
    return pool, yv, yt


def combos(k, rem, step=STEP):
    if k == 1:
        return [[round(rem, 4)]]
    out, x = [], 0.0
    while x <= rem + 1e-9:
        for tail in combos(k - 1, rem - x, step):
            out.append([round(x, 4)] + tail)
        x += step
    return out


def fuse(P_stack, w):
    s = (np.asarray(w)[:, None, None] * P_stack).sum(0)
    return s / s.sum(1, keepdims=True)


def acc(P, y):
    return float((P.argmax(1) == y).mean())


def greedy(X, y, names, pool, kmax=KMAX, step=STEP, cand_cap=None):
    """在给定 (X,y) 子集上跑贪子：每步选使 val 最优的(新成员 + 单纯形权重)。
    cand_cap: 只考虑 solo val 精度前 N 的成员（CV 内层用来把复杂度压到可跑完）。"""
    if cand_cap is not None and len(names) > cand_cap:
        solo = sorted(names, key=lambda n: -acc(pool[n][0][X], y))[:cand_cap]
        names = solo
    cur, path = [], []
    best_prev = 0.0
    for _ in range(min(kmax, len(names))):
        cand, cand_w, cand_a = None, None, best_prev
        for n in names:
            if n in cur:
                continue
            ks = cur + [n]
            Pv = np.stack([pool[k][0][X] for k in ks])
            for w in combos(len(ks), 1.0, step):
                a = acc(fuse(Pv, w), y)
                if a > cand_a + 1e-12:
                    cand, cand_w, cand_a = n, w, a
        if cand is None:
            break
        cur.append(cand)
        path.append({"members": list(cur), "weights": list(cand_w), "val": round(cand_a, 4)})
        best_prev = cand_a
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(R, "select_cv_stopping.json"))
    a = ap.parse_args()
    t0 = time.time()
    pool, yv, yt = l2pool()
    d7 = json.load(open(os.path.join(R, "probs_v7_tta4.json")))
    yv = np.array(d7["val"]["labels"])
    yt = np.array(d7["test"]["labels"])
    names = sorted(pool)
    rep = {"pre_registered_rule": "采纳需 Δtest≥+1.5pp 且配对CI下界>0 且 k* 只由 val 内部 CV 决定",
           "pool_size": len(names), "n_val": int(len(yv)), "folds": a.folds,
           "delivered": {"members": KEYS0, "weights": W0,
                         "val": round(acc(fuse(np.stack([pool[k][0] for k in KEYS0]), W0), yv), 4),
                         "test": round(acc(fuse(np.stack([pool[k][1] for k in KEYS0]), W0), yt), 4)}}

    # ── 1. 交叉验证选步数：全程只用 val ──
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(yv))
    folds = np.array_split(order, a.folds)
    cv = defaultdict(list)
    for i, hold in enumerate(folds):
        mask = np.ones(len(yv), bool)
        mask[hold] = False
        idx = {"tr": np.where(mask)[0], "ho": hold}
        pool_sub = {k: (v[0], v[1]) for k, v in pool.items()}
        # 贪子在"折内 val"上跑：临时把 pool 的 val 矩阵限制到训练下标
        pool_tr = {k: (v[0][idx["tr"]], v[1]) for k, v in pool.items()}
        ytr = yv[idx["tr"]]
        # 内层用粗网格 + 候选上限，只为了比较"停在第几步"，不追求路径本身最优
        path = greedy(np.arange(len(ytr)), ytr, names, pool_tr,
                      kmax=4, step=0.2, cand_cap=8)
        for k, step in enumerate(path, start=1):
            Pv_full = np.stack([pool[m][0][idx["ho"]] for m in step["members"]])
            a_ho = acc(fuse(Pv_full, step["weights"]), yv[idx["ho"]])
            cv[k].append(a_ho)
        print("fold %d 路径长 %d" % (i, len(path)), flush=True)
    curve = {int(k): round(float(np.mean(v)), 4) for k, v in sorted(cv.items())}
    rep["cv_curve_by_steps"] = curve
    if not curve:
        rep["aborted"] = "empty_cv"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    bestv = max(curve.values())
    kstar = min([k for k, v in curve.items() if abs(v - bestv) < 1e-12])
    rep["k_star"] = int(kstar)
    rep["k_star_note"] = "平局取更小 k（偏好简单模型）；k* 完全由 val 的 10 折 CV 决定，没看过 test"

    # ── 2. 全量 val 上重跑贪子，截到 k*，test 评一次 ──
    path_full = greedy(np.arange(len(yv)), yv, names, pool)
    rep["greedy_path_full_val"] = path_full[:KMAX]
    if len(path_full) < kstar:
        rep["aborted"] = "path_shorter_than_kstar"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    pick = path_full[kstar - 1]
    Pf_test = np.stack([pool[m][1] for m in pick["members"]])
    Pf_val = np.stack([pool[m][0] for m in pick["members"]])
    pft = fuse(Pf_test, pick["weights"])
    base_t = fuse(np.stack([pool[k][1] for k in KEYS0]), W0)
    d_pp = round((acc(pft, yt) - rep["delivered"]["test"]) * 100, 2)
    ci = None
    ca = (pft.argmax(1) == yt).astype(int)
    cb = (base_t.argmax(1) == yt).astype(int)
    rr = np.random.default_rng(31)
    ds = np.empty(4000)
    for i in range(4000):
        j = rr.integers(0, len(yt), len(yt))
        ds[i] = ca[j].mean() - cb[j].mean()
    ci = [round(float(np.percentile(ds, 2.5)) * 100, 2), round(float(np.percentile(ds, 97.5)) * 100, 2)]
    adopt = bool(d_pp >= 1.5 and ci[0] > 0)
    rep["chosen"] = {"members": pick["members"], "weights": dict(zip(pick["members"], pick["weights"])),
                     "val": round(acc(fuse(Pf_val, pick["weights"]), yv), 4),
                     "test": round(acc(pft, yt), 4), "delta_vs_delivered_pp": d_pp,
                     "ci95_pp": ci, "adopted": adopt}
    rep["verdict"] = ("CV 停在第 %d 步 → %s：val %.4f / test %.4f，Δ=%+.2fpp，CI [%+.2f,%+.2f] → %s" % (
        kstar, "+".join(pick["members"]), rep["chosen"]["val"], rep["chosen"]["test"], d_pp,
        ci[0], ci[1], "**满足预登记判据，建议改交付口径**" if adopt else "不入选（判据未满足）"))
    rep["wall_sec"] = int(time.time() - t0)
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    print("cv_curve:", json.dumps(curve), flush=True)


if __name__ == "__main__":
    main()
