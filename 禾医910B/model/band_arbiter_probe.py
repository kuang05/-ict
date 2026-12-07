# -*- coding: utf-8 -*-
"""窄带仲裁器探路：不花一分钱外部推理，先看手上已有的信号能不能跨过带内那条盈亏线。

`second_opinion_headroom.json` 把"二义复核"变成了可判定问题：融合 top1−top2 < δ 的那批样本里，
融合自己只有 36~40% 对。**带内把 top1 换成任何仲裁器，收益 = 带内精度差 × 带占比**，
所以门槛就是融合自己在带内的精度（不是"1−它"）——低于这条线加仲裁器只带来延迟和成本。
在考虑花钱调 VLM 之前，先用已经落盘的概率/特征把这条线试一遍：
过线 → 那是免费的一半收益，并且给外部仲裁器一个可比较的基线；
全线不过 → "换个更强的仲裁器"在免费信号上没有落点，外部投入的先验就该按高风险算。

候选仲裁器只用 train 标签或预测本身，不读 val/test 标签：
  P0 融合 top1（参照）              P1 成员多数票（成员 argmax 落在 {top1,top2} 里计数）
  P2 单成员最大置信（两类里谁被某个成员给出更高概率）
  P3 层9 patch-mean 两类最近质心    P4 v7 2048 维两类最近质心（质心只由 pd_v3/train 算）
  P5 训练集类先验                  P6 成员概率和（均匀权重，检验"是不是加权吃亏"）
  P7 最强单成员 pn9 自己的 top1（不限两类）

纪律：δ 与"用哪个仲裁器"只在 val 上定；test 用这套固定配置评一次，只作描述性对照。
同时报告该仲裁器在带内**新增的高危漏诊**（真实是高危病害却被判成 healthy）。
产出 results/band_arbiter.json + results/BAND_ARBITER.md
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
from mcnemar_report import mcnemar_exact  # noqa: E402
from mlp_delivery_cached import grid_fuse  # noqa: E402
from safety_frontier_compare import high_risk_classes  # noqa: E402

R = os.path.join(ROOT, "results")
CA = os.path.join(ROOT, "cache")
BASE3 = ["v7", "dino", "pn9"]
DELTAS = [0.05, 0.10, 0.15, 0.20]
NCLS = len(CLASSES27)
HEALTHY = np.array([i for i, c in enumerate(CLASSES27) if c.endswith("___healthy")])
HR_IDX = [CLASSES27.index(c) for c in high_risk_classes() if c in CLASSES27]


def acc(p, y):
    return float((p.argmax(1) == np.asarray(y)).mean())


def load_everything():
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    mem = {k: {"val": z[k + "_val"].astype(np.float64),
               "test": z[k + "_test"].astype(np.float64)} for k in BASE3}
    pn, y = {}, {}
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(R, "_pn_layer9_cache", "%s.npz" % s), allow_pickle=True)
        pn[s] = d["mean"].astype(np.float32)
        y[s] = np.asarray(d["y"], dtype=np.int64)
    f7 = np.load(os.path.join(CA, "featlevel_v7.npz"), allow_pickle=True)
    X7, y7 = {}, {}
    for s in ("train", "val", "test"):
        X7[s] = f7[s].astype(np.float32)
        y7[s] = np.asarray(f7[s + "_y"], dtype=np.int64)
    return mem, pn, y, X7, y7


def centroids(X, ytr):
    """train 标准化 → 每类均值方向（L2 归一）。只用 train 标签。"""
    mu = X["train"].mean(0)
    sd = np.maximum(X["train"].std(0), 1e-6)
    S = {s: ((X[s] - mu) / sd) for s in X}
    T = S["train"] / np.maximum(np.linalg.norm(S["train"], axis=1, keepdims=True), 1e-9)
    C = np.stack([T[ytr == c].mean(0) if (ytr == c).any() else np.zeros(T.shape[1])
                  for c in range(NCLS)])
    C = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    return {"val": S["val"], "test": S["test"], "C": C}


def centroid_pick(Fb, C, a1, a2):
    """Fb 必须是**已经按带内行号取好**的特征（行数与 a1/a2 一致）。"""
    Z = Fb / np.maximum(np.linalg.norm(Fb, axis=1, keepdims=True), 1e-9)
    d1 = np.einsum("ij,ij->i", Z, C[a1])
    d2 = np.einsum("ij,ij->i", Z, C[a2])
    return np.where(d1 >= d2, a1, a2)


def run_split(P, y, M, cen, prior, kind):
    """kind ∈ {val,test}：P=(n,27) 融合概率，M=(m,n,27) 成员概率，cen={pn,v7}。"""
    order = np.argsort(-P, axis=1)
    rows = np.arange(len(y))
    top1, top2 = order[:, 0], order[:, 1]
    gap = P[rows, top1] - P[rows, top2]
    out = {"split": kind, "n": int(len(y)), "acc_fusion_full": round(acc(P, y), 4)}
    for d in DELTAS:
        band = gap < d
        nb = int(band.sum())
        if nb < 30:
            out["d%.2f" % d] = {"band_n": nb, "note": "带内样本 <30，不评"}
            continue
        yb, a1, a2 = y[band], top1[band], top2[band]
        acc_f = float((a1 == yb).mean())          # 盈亏线 = 融合自己在带内的精度
        Mb = M[:, band]                            # (m, nb, 27)
        ar = np.arange(nb)
        am = Mb.argmax(-1)
        p1 = np.where((am == a1).sum(0) >= (am == a2).sum(0), a1, a2)
        s1, s2 = Mb[:, ar, a1], Mb[:, ar, a2]
        p2 = np.where(s1.max(0) >= s2.max(0), a1, a2)
        p6 = np.where(s1.sum(0) >= s2.sum(0), a1, a2)
        p3 = centroid_pick(cen["pn"][kind][band], cen["pn"]["C"], a1, a2)
        p4 = centroid_pick(cen["v7"][kind][band], cen["v7"]["C"], a1, a2)
        p5 = np.where(prior[a1] >= prior[a2], a1, a2)
        p7 = M[BASE3.index("pn9")][band].argmax(1)
        res = {"band_n": nb, "band_frac": round(nb / float(len(y)), 4),
               "fusion_acc_in_band": round(acc_f, 4),
               "arbiter_break_even": round(acc_f, 4),
               "arbiter_acc_needed_for_1p5pp": round(acc_f + 0.015 / (nb / float(len(y))), 4),
               "oracle_headroom_pp": round(100.0 * (1.0 - acc_f) * nb / len(y), 2),
               "arbiters": {}}
        for nm, p in (("P0_融合top1", a1), ("P1_成员多数票", p1), ("P2_单成员最大置信", p2),
                      ("P3_层9质心", p3), ("P4_v7特征质心", p4), ("P5_训练先验", p5),
                      ("P6_成员概率和", p6), ("P7_pn9单成员", p7)):
            acc_p = float((p == yb).mean())
            new_pred = top1.copy()
            new_pred[band] = p
            full = float((new_pred == y).mean())
            # 带内配对：b = 融合对/仲裁器错，c = 融合错/仲裁器对（McNemar 精确检验）
            b_ = int(((a1 == yb) & (p != yb)).sum())
            c_ = int(((a1 != yb) & (p == yb)).sum())
            # 带内新增高危漏诊：真实是高危病害，融合没判成 healthy，仲裁器判成了 healthy
            yh = np.isin(yb, HEALTHY)
            truth_hr = np.isin(yb, HR_IDX)
            new_miss = int((truth_hr & ~np.isin(a1, HEALTHY) & np.isin(p, HEALTHY)).sum())
            fixed_miss = int((truth_hr & np.isin(a1, HEALTHY) & ~np.isin(p, HEALTHY)).sum())
            res["arbiters"][nm] = {
                "acc_in_band": round(acc_p, 4),
                "beats_break_even": bool(acc_p > acc_f),
                "margin_pp": round(100.0 * (acc_p - acc_f), 2),
                "mcnemar": "b%d/c%d" % (b_, c_),
                "p_exact": round(mcnemar_exact(b_, c_), 4),
                "full_split_acc": round(full, 4),
                "delta_pp_vs_fusion": round(100.0 * (full - acc(P, y)), 2),
                "new_high_risk_miss": new_miss, "recovered_high_risk_miss": fixed_miss,
                "band_is_healthy_n": int(yh.sum())}
        best = max(res["arbiters"].items(),
                   key=lambda kv: (kv[1]["acc_in_band"] > acc_f, kv[1]["acc_in_band"]))
        res["best_over_line"] = None if best[1]["acc_in_band"] <= acc_f else best[0]
        out["d%.2f" % d] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "band_arbiter.json"))
    ap.add_argument("--skip-gate", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    mem, pn, y, X7, y7 = load_everything()

    gates = {}
    for s in ("train", "val", "test"):
        gates["label_order_%s" % s] = bool(len(y[s]) == len(y7[s]) and (y[s] == y7[s]).all())
    gates["member_rows_match"] = bool(len(mem["v7"]["val"]) == len(y["val"])
                                      and len(mem["v7"]["test"]) == len(y["test"]))
    base = grid_fuse(mem, BASE3, y["val"], y["test"])
    w = np.array([base["weights"][k] for k in BASE3])
    gates["fusion_reproduced"] = {"val": base["val"], "test": base["test"],
                                  "weights": {k: float(x) for k, x in zip(BASE3, w)}}
    if not a.skip_gate:
        bad = [k for k, v in gates.items() if k != "fusion_reproduced" and v is False]
        if bad:
            print(json.dumps({"aborted": bad, "gates": gates}, ensure_ascii=False))
            return 2
        if abs(base["val"] - 0.7841) > 0.0005 or abs(base["test"] - 0.7301) > 0.0005:
            print("闸门：融合没复现 0.7841/0.7301（得 %s/%s），中止" % (base["val"], base["test"]))
            return 2

    Pv = (w[:, None, None] * np.stack([mem[k]["val"] for k in BASE3])).sum(0)
    Pt = (w[:, None, None] * np.stack([mem[k]["test"] for k in BASE3])).sum(0)
    M = {s: np.stack([mem[s2][s] for s2 in BASE3]) for s in ("val", "test")}
    cen = {"pn": centroids(pn, y["train"]), "v7": centroids(X7, y7["train"])}
    cnt = np.bincount(y7["train"], minlength=NCLS).astype(np.float64)
    prior = cnt / cnt.sum()

    rep = {"started": time.strftime("%F %T"), "secs": None, "gates": gates,
           "delivery": {"val": base["val"], "test": base["test"],
                        "weights": {k: float(x) for k, x in zip(BASE3, w)}},
           "high_risk_classes_n": len(HR_IDX), "healthy_classes_n": int(len(HEALTHY)),
           "protocol": "盈亏线 = 融合在带内的精度（不是 1−它）；δ 与选哪个仲裁器只看 val，"
                       "test 用同一配置评一次作描述性对照；质心/先验只用 pd_v3/train"}
    for kind in ("val", "test"):
        rep[kind] = run_split(Pv if kind == "val" else Pt,
                              y[kind], M[kind], cen, prior, kind)
        for d in DELTAS:
            r = rep[kind]["d%.2f" % d]
            if "arbiters" not in r:
                continue
            over = sorted([(nm, v) for nm, v in r["arbiters"].items()
                           if v["beats_break_even"] and nm != "P0_融合top1"],
                          key=lambda t: -t[1]["acc_in_band"])
            print("%-4s δ=%.2f 带内 %d 张(%.1f%%) 融合 %.3f 需≥%.3f 才够 1.5pp｜过线 %s" %
                  (kind, d, r["band_n"], 100 * r["band_frac"], r["fusion_acc_in_band"],
                   r["arbiter_acc_needed_for_1p5pp"],
                   ", ".join("%s %.3f(%+.2fpp p=%.2f)" % (nm, v["acc_in_band"],
                                                          v["margin_pp"], v["p_exact"])
                             for nm, v in over[:3]) or "无"),
                  flush=True)

    # 决策层：val 上每个 δ 选"过线且带内最高"的仲裁器（平手取不新增高危漏诊的那个），test 只评一次
    picks = {}
    for d in DELTAS:
        rv = rep["val"].get("d%.2f" % d, {})
        if "arbiters" not in rv:
            continue
        cand = [(nm, v["acc_in_band"], v["delta_pp_vs_fusion"], v["new_high_risk_miss"], v["p_exact"])
                for nm, v in rv["arbiters"].items() if v["beats_break_even"] and nm != "P0_融合top1"]
        if not cand:
            picks[str(d)] = {"arbiter": None, "reason": "val 上无内部仲裁器过线"}
            continue
        cand.sort(key=lambda t: (-t[1], t[3]))
        nm = cand[0][0]
        rt = rep["test"].get("d%.2f" % d, {}).get("arbiters", {}).get(nm)
        picks[str(d)] = {"arbiter": nm, "val_acc_in_band": cand[0][1],
                         "val_delta_pp_on_val": cand[0][2], "val_p_exact": cand[0][4],
                         "need_for_1p5pp": rv["arbiter_acc_needed_for_1p5pp"],
                         "test_acc_in_band": None if rt is None else rt["acc_in_band"],
                         "test_delta_pp": None if rt is None else rt["delta_pp_vs_fusion"],
                         "test_p_exact": None if rt is None else rt["p_exact"],
                         "test_new_high_risk_miss": None if rt is None else rt["new_high_risk_miss"]}
    rep["val_selected"] = picks
    flat = [(d, nm, v) for d in DELTAS
            for nm, v in (rep["val"].get("d%.2f" % d, {}).get("arbiters") or {}).items()
            if nm != "P0_融合top1"]
    best = max(flat, key=lambda t: t[2]["delta_pp_vs_fusion"]) if flat else None
    need = [rep["val"]["d%.2f" % d]["arbiter_acc_needed_for_1p5pp"] for d in DELTAS
            if "arbiters" in rep["val"].get("d%.2f" % d, {})]
    t_flat = [(d, nm, v) for d in DELTAS
              for nm, v in (rep["test"].get("d%.2f" % d, {}).get("arbiters") or {}).items()
              if nm != "P0_融合top1"]
    t_best = max(t_flat, key=lambda t: t[2]["delta_pp_vs_fusion"]) if t_flat else None
    n_sig = sum(1 for t in flat if t[2]["beats_break_even"] and t[2]["p_exact"] < 0.05)
    rep["best_val_arbiter"] = None if best is None else {
        "delta": best[0], "arbiter": best[1], "acc_in_band": best[2]["acc_in_band"],
        "margin_pp": best[2]["margin_pp"], "delta_pp": best[2]["delta_pp_vs_fusion"],
        "p_exact": best[2]["p_exact"]}
    rep["best_test_arbiter"] = None if t_best is None else {
        "delta": t_best[0], "arbiter": t_best[1], "acc_in_band": t_best[2]["acc_in_band"],
        "margin_pp": t_best[2]["margin_pp"], "delta_pp": t_best[2]["delta_pp_vs_fusion"],
        "p_exact": t_best[2]["p_exact"]}
    rep["bar_for_external_arbiter"] = {
        "fusion_in_band_val": [rep["val"]["d%.2f" % d]["fusion_acc_in_band"] for d in DELTAS
                               if "arbiters" in rep["val"].get("d%.2f" % d, {})],
        "need_acc_in_band_for_1p5pp": [round(x, 4) for x in need],
        "best_internal_reached": None if best is None else best[2]["acc_in_band"]}
    ref = rep["val"].get("d0.15", {})
    d15 = [(nm, v) for nm, v in (ref.get("arbiters") or {}).items() if nm != "P0_融合top1"]
    b15 = max(d15, key=lambda t: t[1]["acc_in_band"]) if d15 else None
    rep["bar_for_external_arbiter"]["best_internal_at_d015"] = None if b15 is None else {
        "arbiter": b15[0], "acc_in_band": b15[1]["acc_in_band"], "p_exact": b15[1]["p_exact"]}
    n_names = len(set(nm for _, nm, _ in flat))
    sig_txt = "无一例 p<0.05" if n_sig == 0 else "其中 %d 例 p<0.05" % n_sig
    t_txt = ("test 上没有一个仲裁器带内为正（最好的 %+.2fpp：%s@δ=%.2f）"
             if t_best is None or t_best[2]["margin_pp"] <= 0 else
             "test 上最好的带内差 %+.2fpp（%s@δ=%.2f）")
    rep["verdict"] = (
        "免费信号没有落点：%d 个内部仲裁器在 val 上最好的只比融合带内多 %+.2fpp（%s@δ=%.2f，"
        "带内 %.1f%%，McNemar %s p=%.2f，%s），%s。"
        "在 δ=0.15 这个与线上触发率同量级的工作点上，带内融合 %.1f%% 是盈亏线，"
        "而满足 A 判据（Δtest≥1.5pp）要求仲裁器带内 ≥%.1f%%——同一 δ 上内部最好只到 %.1f%%（%s）。"
        "所以外部 VLM 仲裁要过的不是'融合带内精度'这条软线，而是'带内 ≥%.1f%%'这条硬线；"
        "拿不出这个水平的实测证据就不该花钱。"
        % (n_names, best[2]["margin_pp"] if best else 0, best[1] if best else "—",
           best[0] if best else 0, 100 * best[2]["acc_in_band"] if best else 0,
           best[2]["mcnemar"] if best else "b0/c0", best[2]["p_exact"] if best else 1, sig_txt,
           t_txt % (t_best[2]["margin_pp"] if t_best else 0, t_best[1] if t_best else "—",
                    t_best[0] if t_best else 0),
           100 * ref.get("fusion_acc_in_band", 0), 100 * ref.get("arbiter_acc_needed_for_1p5pp", 0),
           100 * b15[1]["acc_in_band"] if b15 else 0, b15[0] if b15 else "—",
           100 * ref.get("arbiter_acc_needed_for_1p5pp", 0)))
    rep["n_sig_on_val"] = n_sig
    rep["secs"] = round(time.time() - t0, 1)
    io.open(a.out, "w", encoding="utf-8").write(json.dumps(rep, ensure_ascii=False, indent=1))
    print(rep["verdict"], flush=True)
    write_md(rep, os.path.join(R, "BAND_ARBITER.md"))
    return 0


def write_md(rep, path):
    L = ["# 窄带仲裁器探路（免费信号能不能跨过盈亏线）", "",
         "口径：**盈亏线 = 融合自己在带内的精度**。带内把 top1 换成仲裁器，"
         "全片收益 = (带内精度_仲裁器 − 带内精度_融合) × 带占比；低于这条线加仲裁器只加延迟和成本。",
         "", "δ 与「用哪个仲裁器」只在 val 上定，test 用同一配置评一次作描述性对照；"
         "质心/先验只用 pd_v3/train 的标签。", "",
         "| 划分 | δ | 带内 n | 带占比 | 融合带内(=盈亏线) | 需≥(拿1.5pp) | oracle 上限 | 过线的内部仲裁器 |",
         "|---|---|---|---|---|---|---|---|"]
    for kind in ("val", "test"):
        for d in DELTAS:
            r = rep[kind].get("d%.2f" % d, {})
            if "arbiters" not in r:
                continue
            over = sorted([(nm, v) for nm, v in r["arbiters"].items()
                           if v["beats_break_even"] and nm != "P0_融合top1"],
                          key=lambda t: -t[1]["acc_in_band"])
            L.append("| %s | %.2f | %d | %.1f%% | %.3f | %.3f | +%s pp | %s |" % (
                kind, d, r["band_n"], 100 * r["band_frac"], r["fusion_acc_in_band"],
                r["arbiter_acc_needed_for_1p5pp"], r["oracle_headroom_pp"],
                ", ".join("%s %.3f(%+.2fpp p=%.2f)" % (nm, v["acc_in_band"], v["margin_pp"],
                                                       v["p_exact"]) for nm, v in over) or "—"))
    L += ["", "## δ=0.15 工作点：8 个候选逐个看（Δ 是带内百分点差，全片收益 = Δ × 带占比）", "",
          "| 仲裁器 | val 带内精度 | val 带内Δ(pp) | val 不一致对·p | test 带内精度 | test 带内Δ(pp) | test 不一致对·p | val 新增高危漏诊 |",
          "|---|---|---|---|---|---|---|---|"]
    rv = rep["val"].get("d0.15", {}).get("arbiters", {})
    rt = rep["test"].get("d0.15", {}).get("arbiters", {})
    for nm in sorted(rv):
        a, b = rv[nm], rt.get(nm, {})
        L.append("| %s | %.3f | %+.2f | %s·p=%.2f | %s | %s | %s·p=%s | %d |" % (
            nm, a["acc_in_band"], a["margin_pp"], a["mcnemar"], a["p_exact"],
            "—" if not b else "%.3f" % b["acc_in_band"],
            "—" if not b else "%+.2f" % b["margin_pp"],
            "—" if not b else b["mcnemar"], "—" if not b else b["p_exact"],
            a["new_high_risk_miss"]))
    L += ["", "## val 选出的仲裁器在 test 上的对照", "",
          "| δ | val 选中 | val 带内精度 | 需≥(拿1.5pp) | test 带内精度 | test Δ全片(pp) | test p | test 新增高危漏诊 |",
          "|---|---|---|---|---|---|---|---|"]
    for d in DELTAS:
        v = rep["val_selected"].get(str(d)) or {}
        L.append("| %.2f | %s | %s | %s | %s | %s | %s | %s |" % (
            d, v.get("arbiter") or "无（不过线）", v.get("val_acc_in_band", "—"),
            v.get("need_for_1p5pp", "—"),
            v.get("test_acc_in_band", "—"), v.get("test_delta_pp", "—"),
            v.get("test_p_exact", "—"), v.get("test_new_high_risk_miss", "—")))
    L += ["", rep["verdict"], "",
          "> 全表由 `model/band_arbiter_probe.py` 生成（`results/band_arbiter.json`），"
          "零 NPU、零外部推理成本。"]
    io.open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
