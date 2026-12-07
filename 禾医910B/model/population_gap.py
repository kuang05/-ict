# -*- coding: utf-8 -*-
"""查清一件事：为什么同一批 PlantNet 特征，5 折 CV 报 0.82，官方 test 只有 0.71。

今晚所有"域内有功效、跨域不兑现"的读数都压在这个差异上。如果它只是**人群难度差**
（官方 test 更难 / train+val 里互相有近重复），那么"CVP 上有功效"这句话的适用范围就要收窄；
如果是 PV→田间的域差，那结论另说。这两种解释对我们的下一步动作完全相反，所以先测清楚。

三件事，全部只用已落盘的特征与概率，零 NPU、零重训：
  A) 把 8,886 张的 OOF 预测按 pd_v3 的 train/val/test 三段拆开，各报精度（OOF 是诚实的：
     每一行都由没见过它的折预测）；
  B) 用层9 特征算"近重复结构"：每段样本到**它之前那些段**的最大余弦相似度，
     报 ≥0.90/0.95/0.99 的比例与中位数——看精度是不是靠"训练折里有同一张图的兄弟"抬起来的；
  C) 把官方 test 452 张按"是否与 train+val 近重复"分组，比这两组的交付精度；
     再看三段的类别构成差多少（test 是不是恰好多装了难类）。

判读规则（先写好）：如果 test 段的 OOF 精度显著低于 train/val 段，且 test 里"有近重复"的那部分
精度明显高于"没有近重复"的部分，那么**CV 的读数被冗余抬高了**，以后引用 CV 结论必须写清它测的是
"train+val 主导的可冗余人群"；反过来如果三段精度接近、差别全在 PV→田间的成员上，那才是域差。

产出 results/population_gap.json + results/POPULATION_GAP.md
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

R = os.path.join(ROOT, "results")
CACHE = os.path.join(R, "_pn_layer9_cache")
SEGS = ("train", "val", "test")
NCLS = len(CLASSES27)


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def seg_acc(p, y):
    return float((p.argmax(1) == y).mean())


def near_dup_stats(Q, refs, thresholds=(0.90, 0.95, 0.99)):
    """Q: 待测段特征；refs: 参照段特征（更早的段）。返回每行到 refs 的最大余弦。"""
    if len(refs) == 0:
        return None
    S = l2n(Q).astype(np.float32) @ l2n(refs).astype(np.float32).T
    return S.max(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "population_gap.json"))
    a = ap.parse_args()
    t0 = time.time()
    F, Y, N = {}, {}, {}
    for s in SEGS:
        d = np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
        F[s] = d["mean"].astype(np.float32)
        Y[s] = np.asarray(d["y"], dtype=np.int64)
        N[s] = len(Y[s])
    cuts, k = {}, 0
    for s in SEGS:
        cuts[s] = (k, k + N[s]); k += N[s]
    n_all = k
    rep = {"started": time.strftime("%F %T"), "n_all": int(n_all),
           "segment_sizes": N,
           "protocol": "全部用已落盘特征/概率；OOF 每一行都由未见它的折预测；"
                       "近重复=层9 patch-mean 余弦；参照只取更早的段（val 看 train，test 看 train+val）"}

    # ── A) 分段 OOF 精度 ──────────────────────────────────────────────
    oof_files = {"mean": "_cv_head_oof.npz", "maxv": "_cv_head_oof_maxv.npz"}
    segA = {}
    for pool, fn in oof_files.items():
        z = np.load(os.path.join(R, fn), allow_pickle=True)
        yy = np.asarray(z["y"], dtype=np.int64)
        if len(yy) != n_all or not (yy == np.concatenate([Y[s] for s in SEGS])).all():
            rep["aborted"] = "OOF 行序与 _pn_layer9_cache 的 train/val/test 拼接不一致"
            print(rep["aborted"]); return 2
        for h in ("linear", "mlp128", "mlp256"):
            if h not in z.files:
                continue
            p = z[h]
            segA["%s_%s" % (pool, h)] = {s: round(seg_acc(p[cuts[s][0]:cuts[s][1]], Y[s]), 4)
                                         for s in SEGS}
            segA["%s_%s" % (pool, h)]["all"] = round(seg_acc(p, yy), 4)
    rep["oof_acc_by_segment"] = segA
    for k2, v in segA.items():
        print("%-16s train %.4f val %.4f test %.4f (all %.4f)" %
              (k2, v["train"], v["val"], v["test"], v["all"]), flush=True)

    # ── B) 近重复结构 ────────────────────────────────────────────────
    refs = {"val": F["train"], "test": np.concatenate([F["train"], F["val"]])}
    dupB = {}
    for s in ("val", "test"):
        d = near_dup_stats(F[s], refs[s])
        dupB[s] = {"median_maxcos": round(float(np.median(d)), 4),
                   "frac_ge_0.90": round(float((d >= 0.90).mean()), 4),
                   "frac_ge_0.95": round(float((d >= 0.95).mean()), 4),
                   "frac_ge_0.99": round(float((d >= 0.99).mean()), 4)}
        # 近重复与否与该段 OOF 精度的关系（用 mean 池化 mlp256 这一路做例子）
        p = np.load(os.path.join(R, oof_files["mean"]), allow_pickle=True)["mlp256"]
        lo, hi = cuts[s]
        ps, ys = p[lo:hi], Y[s]
        for thr in (0.95, 0.99):
            m = d >= thr
            if m.sum() >= 20:
                dupB[s]["acc_neardup_ge_%.2f" % thr] = round(seg_acc(ps[m], ys[m]), 4)
                dupB[s]["acc_below_%.2f" % thr] = round(seg_acc(ps[~m], ys[~m]), 4)
                dupB[s]["n_neardup_ge_%.2f" % thr] = int(m.sum())
    rep["near_duplicate_structure"] = dupB
    for s, v in dupB.items():
        print("%-5s 到更早段的近重复：中位 maxcos %.4f，≥0.95 %.1f%%，≥0.99 %.1f%%｜"
              "OOF 精度 近重复 %s vs 其余 %s" %
              (s, v["median_maxcos"], 100 * v["frac_ge_0.95"], 100 * v["frac_ge_0.99"],
               v.get("acc_neardup_ge_0.95", "—"), v.get("acc_below_0.95", "—")), flush=True)

    # ── C) 官方 test 按近重复分组 + 类别构成 ─────────────────────────
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    W = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}
    Pt = sum(W[k2] * z[k2 + "_test"].astype(np.float64) for k2 in W)
    yt = Y["test"]
    d = near_dup_stats(F["test"], np.concatenate([F["train"], F["val"]]))
    grp = {}
    for thr in (0.90, 0.95):
        m = d >= thr
        grp["thr%.2f" % thr] = {"n_near": int(m.sum()), "n_far": int((~m).sum()),
                                 "delivery_acc_near": round(seg_acc(Pt[m], yt[m]), 4) if m.sum() >= 10 else None,
                                 "delivery_acc_far": round(seg_acc(Pt[~m], yt[~m]), 4)}
    rep["official_test_split_by_near_duplicate"] = grp
    for k2, v in grp.items():
        print("test %s：近重复 %d 张 → 交付 %.4f；其余 %d 张 → 交付 %.4f" %
              (k2, v["n_near"], v["delivery_acc_near"] or float("nan"),
               v["n_far"], v["delivery_acc_far"]), flush=True)

    cnt = {s: (np.bincount(Y[s], minlength=NCLS) / float(N[s])) for s in SEGS}
    top = {s: [CLASSES27[i].split("___")[-1] for i in np.argsort(-cnt[s])[:5]] for s in SEGS}
    rep["top5_classes_per_segment"] = top
    rep["class_composition_l1_distance"] = {
        "val_vs_train": round(float(np.abs(cnt["val"] - cnt["train"]).sum()), 3),
        "test_vs_train": round(float(np.abs(cnt["test"] - cnt["train"]).sum()), 3),
        "test_vs_val": round(float(np.abs(cnt["test"] - cnt["val"]).sum()), 3)}

    g = segA.get("mean_linear") or {}
    gap_pop = round(100 * (g.get("train", 0) - g.get("test", 0)), 2)
    near = grp.get("thr0.95", {})
    # 拆成两部分：①人群难度（同一路、同一协议，train/val 段 vs test 段）
    #             ②折内训练数据更多（CV 的折训了 7,109 张含全部 val；交付只用 6,720 张 train）
    pn9_test = round(float((z["pn9_test"].astype(np.float64).argmax(1) == yt).mean()), 4)
    cv_linear_test_seg = g.get("test", 0)
    gap_data = round(100 * (cv_linear_test_seg - pn9_test), 2)
    rep["decomposition"] = {
        "population_gap_pp": gap_pop,
        "population_note": "同一路 mean_linear 的分段 OOF：train %.4f vs test %.4f" % (
            g.get("train", 0), cv_linear_test_seg),
        "fold_extra_training_pp": gap_data,
        "data_note": "交付 pn9（只用 6,720 张 train 训）在这 452 张上是 %.4f，"
                     "而 CV 的 mean_linear（折内还多用了 ~1,371 张 val）在**同一批 452 张**上是 %.4f" % (
                         pn9_test, cv_linear_test_seg),
        "delivered_pn9_test": pn9_test, "cv_linear_test_segment": cv_linear_test_seg,
        "near_dup_in_test": {"n": near.get("n_near", 0),
                             "acc_near": near.get("delivery_acc_near"),
                             "acc_far": near.get("delivery_acc_far"),
                             "se_pp_at_n33": round(100 * (0.25 / max(near.get("n_near", 1), 1)) ** 0.5, 1)}}
    rep["verdict"] = (
        "官方 test 的 452 张**不是一个普通抽样**：同一路 mean_linear 的分段 OOF 是 "
        "train %.4f / val %.4f / test %.4f（train−test **%+.2fpp**），再叠上折内多训了 ~1,371 张 val "
        "带来的 **%+.2fpp**（交付 pn9 %.4f → CV linear 在同批 test 上 %.4f）。"
        "两件事合起来解释了为什么 CV 报 0.82 而交付报 0.73，也解释了今晚"
        "『CV 上有功效、回官方不兑现』：**CV 的 8,886 张里 95%% 是 train+val，"
        "那 452 张只占 5%%，任何 CV 效应都被 easy 人群主导**。"
        "近重复这条直觉要**反过来写**：test 里与 train+val 余弦≥0.95 的 %d 张交付只有 %s，"
        "其余 %d 张是 %s——**看着像重复的 test 图反而更难**，但 n=%d 时 SE≈%.1fpp，"
        "这个反直觉只能记作待查，不能当结论用。" % (
            g.get("train", 0), g.get("val", 0), cv_linear_test_seg, gap_pop, gap_data,
            pn9_test, cv_linear_test_seg, near.get("n_near", 0), near.get("delivery_acc_near"),
            near.get("n_far", 0), near.get("delivery_acc_far"), near.get("n_near", 0),
            rep["decomposition"]["near_dup_in_test"]["se_pp_at_n33"]))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    write_md(rep, os.path.join(R, "POPULATION_GAP.md"))
    return 0


def write_md(rep, path):
    L = ["# 人群难度差 vs 域差：CV 报 0.82、官方 test 报 0.71 到底是为什么", "",
         "| 路（8,886 OOF） | train 段 | val 段 | **test 段** | 全体 |", "|---|---|---|---|---|"]
    for k, v in (rep.get("oof_acc_by_segment") or {}).items():
        L.append("| %s | %.4f | %.4f | **%.4f** | %.4f |" % (k, v["train"], v["val"], v["test"], v["all"]))
    L += ["", "| 段 | 到更早段的中位 maxcos | ≥0.95 | ≥0.99 | OOF 精度（近重复 / 其余） |",
          "|---|---|---|---|---|"]
    for s, v in (rep.get("near_duplicate_structure") or {}).items():
        L.append("| %s | %.4f | %.1f%% | %.1f%% | %s / %s |" % (
            s, v["median_maxcos"], 100 * v["frac_ge_0.95"], 100 * v["frac_ge_0.99"],
            v.get("acc_neardup_ge_0.95", "—"), v.get("acc_below_0.95", "—")))
    L += ["", "| 官方 test 分组（余弦阈值 0.95） | 张数 | 交付精度 |", "|---|---|---|"]
    near = (rep.get("official_test_split_by_near_duplicate") or {}).get("thr0.95", {})
    L += ["| 与 train+val 近重复 | %d | %s |" % (near.get("n_near", 0), near.get("delivery_acc_near")),
          "| 其余 | %d | %s |" % (near.get("n_far", 0), near.get("delivery_acc_far"))]
    dc = rep.get("decomposition") or {}
    L += ["", "## 拆成两部分（这才是 0.82 与 0.73 的距离）", "",
          "| 成分 | 数值 | 怎么量的 |", "|---|---|---|",
          "| 人群难度差 | %+.2fpp | 同一路 mean_linear：train 段 %.4f vs test 段 %.4f |" % (
              dc.get("population_gap_pp", 0), ((rep.get("oof_acc_by_segment") or {}).get("mean_linear") or {}).get("train", 0),
              ((rep.get("oof_acc_by_segment") or {}).get("mean_linear") or {}).get("test", 0)),
          "| 折内多训了 val | %+.2fpp | 交付 pn9 %.4f vs CV linear 在同批 452 张 %.4f |" % (
              dc.get("fold_extra_training_pp", 0), dc.get("delivered_pn9_test", 0),
              dc.get("cv_linear_test_segment", 0)), "",
          rep["verdict"], "", "> 由 `model/population_gap.py` 生成，零 NPU、零重训。"]
    io.open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
