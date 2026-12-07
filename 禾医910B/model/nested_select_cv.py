# -*- coding: utf-8 -*-
"""给"选组合"这个**过程本身**做一次有功效的 CV——不再用 452 张去猜它有没有用。

今晚已经三次看到同一个画面：val 涨 1~2pp，官方 test 动 0.00pp。之前我用随机子集对照
判过"选出来的那个组合"（`selection_ceiling.json`：val 贪子 73.01% < 随机 p95 73.90%），
但那个判据仍建立在 452 张上，功效只有 ±4.4pp——**它杀不死"选择其实有一点点用"这个说法**。

这里换成有功效的做法：把整个选择流程放进 5 折嵌套 CV，
  · 每一折只用"非测试折"的 OOF 概率跑交付那套流程（0.1 格点搜权重 + 贪心前向加成员，
    权重和成员都只在内部的 sel 半边上看，绝不碰外折标签）；
  · 选出来的（成员集合, 权重）拿到**外折**上评一次；5 折拼成 8,886 张的 out-of-fold 预测；
  · 同期比较：全部成员均匀、两路线性(≈交付同族)、随机子集+同一流程（20 次给分布）、
    以及"直接在外折标签上贪心"的作弊上界（说明还剩多少在桌上）。

判读规则（先写好）：**如果嵌套 CV 的 out-of-fold 增益 ≤ 0，或赢不过同流程随机子集的 p95，
"选组合"这层就永久关闭**；如果它给出正的、且 CI 下界>0 的增益，那才值得回到官方口径去要 A 判据。
产出 results/nested_select_cv.json
"""
import argparse
import io
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cv_head_capacity import folds  # noqa: E402
from mcnemar_report import mcnemar_exact  # noqa: E402

R = os.path.join(ROOT, "results")
POOLS = {"mean": "_cv_head_oof.npz", "maxv": "_cv_head_oof_maxv.npz"}
HEADS = ("linear", "mlp128", "mlp256")
STEP = 0.1
KMAX = 4


def grid(m, rem=1.0, step=STEP):
    if m == 1:
        return [[round(rem, 4)]]
    out, x = [], 0.0
    while x <= rem + 1e-9:
        for tail in grid(m - 1, rem - x, step):
            out.append([round(x, 4)] + tail)
        x += step
    return out


GRIDS = {m: np.asarray(grid(m), dtype=np.float32) for m in range(1, KMAX + 1)}


def best_on(P, y):
    """在给定概率 P:(m,n,C) 上跑交付的格点规则，返回 (acc, 权重)。并列取最接近均匀。"""
    g = GRIDS[P.shape[0]]
    logits = np.tensordot(g, P, axes=(1, 0))          # (n_combo, n, C)
    ok = (logits.argmax(2) == y[None, :])
    sc = ok.mean(1)
    top = np.isclose(sc, sc.max(), atol=1e-12)
    idx = np.where(top)[0]
    uni = 1.0 / P.shape[0]
    pick = idx[int(np.argmin(np.abs(g[idx] - uni).sum(1)))]
    return float(sc[pick]), [float(v) for v in g[pick]]


def greedy(M, y, kmax=KMAX):
    """贪心前向加成员，评分=在 y 那一侧上的格点最优 acc（与 member_select 同规则）。"""
    chosen, cur = [], -1.0
    while len(chosen) < kmax:
        best, bs = None, cur
        for i in range(M.shape[0]):
            if i in chosen:
                continue
            s, _ = best_on(M[chosen + [i]], y)
            if s > bs + 1e-12:
                best, bs = i, s
        if best is None:
            break
        chosen.append(best)
        cur = bs
    return chosen


def apply_w(M, w):
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 1 and w.shape[0] == M.shape[0], (w.shape, M.shape)
    return np.tensordot(w, M, axes=(0, 0))


def load():
    pools, y = {}, None
    for pool, fn in POOLS.items():
        z = np.load(os.path.join(R, fn), allow_pickle=True)
        yy = z["y"].astype(np.int64)
        if y is None:
            y = yy
        elif not (yy == y).all():
            sys.exit("两个池化 OOF 行序不一致")
        for h in HEADS:
            if h in z.files:
                pools["%s_%s" % (pool, h)] = z[h].astype(np.float32)
    names = sorted(pools)
    M = np.stack([pools[n] for n in names])            # (m, n, C)
    return M, y, names


def boot_bool(ca, cb, n=2000, seed=7):
    """配对 bootstrap：ca/cb 是**布尔正确向量**（嵌套 CV 里存的是预测类别，不是概率）。"""
    ca = ca.astype(np.float64); cb = cb.astype(np.float64)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(ca), len(ca))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2),
            round(float(np.percentile(d, 97.5)) * 100, 2)]


def acc_of(pred, y):
    return float((pred == y).mean())


def strat_split(idx, y, frac=0.5, seed=0):
    """把内部样本对半分成 fit / sel（按标签分层，保证每类两边都有）。"""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for c in np.unique(y[idx]):
        p = idx[y[idx] == c]
        p = rng.permutation(p)
        k = max(1, int(round(len(p) * frac)))
        a.extend(p[:k]); b.extend(p[k:])
    return np.array(sorted(a)), np.array(sorted(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20, help="随机子集对照次数（同一流程）")
    ap.add_argument("--out", default=os.path.join(R, "nested_select_cv.json"))
    a = ap.parse_args()
    t0 = time.time()
    M, y, names = load()
    m = len(names)
    rep = {"started": time.strftime("%F %T"), "n": int(len(y)), "members": names,
           "k_max": KMAX, "protocol": "嵌套 5 折：外折只评一次；成员与格点权重都只在内部 sel 半边选；"
                                      "对照用同一流程随机抽子集 %d 次给分布" % a.repeats,
           "random_controls": a.repeats}
    fs = folds(y, a.k)
    FIXED = ["mean_mlp128", "mean_mlp256"]   # 由 cv_set_swap 的 CV 结论事先定死
    fx = [names.index(n) for n in FIXED]
    oof = {k: np.zeros(len(y), dtype=np.int64) for k in
           ("select", "uniform_all", "two_linear", "rand_mean", "oracle_outer",
            "fixed_pair")}
    rand_accs, sel_sets = [], []
    rng = np.random.default_rng(20261101)
    lin_idx = [names.index("maxv_linear"), names.index("mean_linear")]
    for j, te in enumerate(fs):
        inner = np.concatenate([fs[i] for i in range(a.k) if i != j])
        fit, sel = strat_split(inner, y, seed=100 + j)
        # 1) 交付那套流程：成员+权重都从 fit/sel 内部来（sel 半边评分，与交付只在 val 选一致）
        chosen = greedy(M[:, sel], y[sel])
        s, w = best_on(M[np.ix_(chosen, sel)], y[sel])
        pred = apply_w(M[np.ix_(chosen, te)], w).argmax(1)
        oof["select"][te] = pred
        sel_sets.append({"fold": j, "members": [names[i] for i in chosen],
                         "weights": [round(v, 3) for v in w], "sel_acc": round(s, 4)})
        # 2) 全部成员均匀
        oof["uniform_all"][te] = apply_w(M[:, te], [1.0 / m] * m).argmax(1)
        # 3) 两路线性（交付同族）
        s2, w2 = best_on(M[np.ix_(lin_idx, sel)], y[sel])
        oof["two_linear"][te] = apply_w(M[np.ix_(lin_idx, te)], w2).argmax(1)
        # 3b) 成员定死成 FIXED，只用内部 sel 拟合权重（与 select 的唯一差别是"有没有再选一次"）
        _, wf = best_on(M[np.ix_(fx, sel)], y[sel])
        oof["fixed_pair"][te] = apply_w(M[np.ix_(fx, te)], wf).argmax(1)
        # 4) 同一流程、随机抽同样多的成员
        d1, d2 = [], []
        for _ in range(a.repeats):
            pick = list(rng.choice(m, size=len(chosen), replace=False))
            _, wr = best_on(M[np.ix_(pick, sel)], y[sel])
            pr = apply_w(M[np.ix_(pick, te)], wr).argmax(1)
            d1.append(float((pr == y[te]).mean()))
            d2.append(pr)
        rand_accs.append({"fold": j, "k": len(chosen),
                         "select_fold_acc": round(float((oof["select"][te] == y[te]).mean()), 4),
                         "rand_mean": round(float(np.mean(d1)), 4),
                         "rand_p95": round(float(np.percentile(d1, 95)), 4),
                         "above_own_p95": bool(float((oof["select"][te] == y[te]).mean())
                                               > float(np.percentile(d1, 95)))})
        oof["rand_mean"][te] = np.apply_along_axis(
            lambda c: np.bincount(c, minlength=M.shape[2]).argmax(), 0,
            np.stack(d2))
        # 5) 作弊上界：直接在外折标签上贪心
        oc = greedy(M[:, te], y[te])
        _, wo = best_on(M[np.ix_(oc, te)], y[te])
        oof["oracle_outer"][te] = apply_w(M[np.ix_(oc, te)], wo).argmax(1)
        print("fold%d 选出 %s w=%s → 外折 %.4f（均匀 %.4f / 两路线性 %.4f / 随机流程 %.4f / 上界 %.4f）" %
              (j, "+".join(names[i] for i in chosen), ["%.2f" % v for v in w],
               float((oof["select"][te] == y[te]).mean()),
               float((oof["uniform_all"][te] == y[te]).mean()),
               float((oof["two_linear"][te] == y[te]).mean()),
               float(np.mean(d1)), float((oof["oracle_outer"][te] == y[te]).mean())), flush=True)

    def sc(v):
        return acc_of(v, y)
    base = sc(oof["uniform_all"])
    res = {}
    for k, v in oof.items():
        ca, cb = v == y, oof["uniform_all"] == y
        b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
        res[k] = {"oof_acc": round(sc(v), 4),
                  "delta_vs_uniform_all_pp": round(100 * (sc(v) - base), 2),
                  "mcnemar_vs_uniform": "b%d/c%d" % (b, c),
                  "p_exact": round(mcnemar_exact(b, c), 4),
                  "ci95_pp": boot_bool(ca, cb)}
    rep["folds_detail"] = sel_sets
    rep["scores"] = res
    rep["random_same_procedure"] = {
        "trials": a.repeats, "per_fold": rand_accs,
        "n_folds_above_own_p95": int(sum(1 for r in rand_accs if r["above_own_p95"])),
        "note": "对照与选出项**逐折比较**（各折难度不同，把 20 次的分布跨折合并再比是错的）"}
    d = res["select"]["delta_vs_uniform_all_pp"]
    lo = res["select"]["ci95_pp"][0]
    fx_acc = res["fixed_pair"]["oof_acc"]
    sel_acc = res["select"]["oof_acc"]
    fx_better = fx_acc >= sel_acc
    nf = rep["random_same_procedure"]["n_folds_above_own_p95"]
    if lo <= 0:
        tail = ("选择过程本身**没有**稳定的 out-of-fold 价值（CI 下界 ≤0）→ 这层永久关闭，"
                "以后不许再用「再选一次组合」作为涨分手段")
    elif fx_better:
        tail = ("选择过程在域内确实有正价值（CI 下界>0），但它**不比把成员一次性定死更好**"
                "（%s 定死 %.4f ≥ 每轮重选 %.4f）→ 值钱的是「用哪一族」这个一次性判断，"
                "不是每轮重选；而且这条增益回到官方 452 张只剩 +0.00~+0.44pp"
                "（`swap_a_layer.json`）→ 域内为真、跨域不兑现" % ("+".join(FIXED), fx_acc, sel_acc))
    else:
        tail = ("每轮重选**优于**定死集合（%.4f > %.4f）且 CI 下界>0 → 值得回到官方 452 张要 A 判据，"
                "但 452 张功效只有 ±4.4pp，别指望它单独确认" % (sel_acc, fx_acc))
    rep["fixed_vs_select_pp"] = round(100 * (fx_acc - sel_acc), 2)
    rep["verdict"] = (
        "把整个选择流程放进嵌套 CV：out-of-fold 选出的集合相对**全部成员均匀**是 %+.2fpp "
        "（CI[%s]，McNemar %s p=%.4f），相对两路线性 %+.2fpp；"
        "把成员**一次性定死**成 %s（不再每轮重选）是 %.4f（差 %+.2fpp）；"
        "同流程随机子集逐折超过**自己那一折** p95 的折数 %d/%d；"
        "作弊上界 %.4f（还差 %.2fpp 在桌上）。判读：%s" % (
            d, ",".join("%.2f" % x for x in res["select"]["ci95_pp"]),
            res["select"]["mcnemar_vs_uniform"], res["select"]["p_exact"],
            res["select"]["delta_vs_uniform_all_pp"] - res["two_linear"]["delta_vs_uniform_all_pp"],
            "+".join(FIXED), fx_acc, 100 * (fx_acc - sel_acc), nf, a.k,
            res["oracle_outer"]["oof_acc"],
            100 * (res["oracle_outer"]["oof_acc"] - sel_acc), tail))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
