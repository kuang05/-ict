# -*- coding: utf-8 -*-
"""查一件对外部度的事：交付里"漏诊 3.51% @ 人工复核 2.65%"这个工作点，**换个人群还成不成立**。

τ 是在 val(1,714) 上按"满足目标复核率的最高阈值"选的，test(452) 只用固定 τ 评一次——协议没问题。
但今晚 `population_gap.json` 刚测出**官方 test 是个更难的人群**（同协议下比 train/val 段低 4.81pp），
那么同一个 τ 落到 test 上，复核率和漏诊率都会漂移。答辩里如果只报 val 上那个点，
被问"这批数字到新数据上还在吗"就没有答案。所以这里把**迁移量本身**测出来：

  ① 在 val 上按目标复核率选 τ，然后把**同一个 τ** 打到 test 上，报复核率/保留 top1/高危漏诊的迁移差；
  ② 反向算"要在 test 上也做到同样复核率，τ 得是多少"，以及那个 τ 在 val 上会把复核率推到多少；
  ③ 用 8,886 张的 OOF（pn 族，有功效但人群更简单）把**曲线形状**再测一遍：
     门控带来的漏诊下降是不是单调、真实的，而不是 452 张上 1~2 个样本的抖动；
  ④ 给出把"保留集高危漏诊率"钉到 ±5pp 以内需要多少张高危样本（当前只有 114 个）。

产出 results/policy_transfer.json + results/POLICY_TRANSFER.md
"""
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402
from safety_frontier_compare import (TAUS, high_risk_classes, load_members,  # noqa: E402
                                     metrics, pick_tau_for_review)

R = os.path.join(ROOT, "results")
W = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}
TARGETS = [0.02, 0.0265, 0.05, 0.10, 0.20]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def fuse(mem, keys, n):
    return sum(W[k] * mem[k][n] for k in keys) if len(keys) == 3 else \
        sum(mem[k][n] for k in keys) / len(keys)


def tau_for_review_on(P, y, target, hr):
    return pick_tau_for_review(P, y, target, hr)


def main():
    t0 = time.time()
    mem, yv, yt = load_members()
    hr = high_risk_classes()
    Pv, Pt = fuse(mem, ["v7", "dino", "pn9"], "val"), fuse(mem, ["v7", "dino", "pn9"], "test")
    rep = {"started": time.strftime("%F %T"),
           "protocol": "τ 只在 val 上按目标复核率选；test 用同一个固定 τ 评一次；"
                       "另给反向迁移（在 test 上凑同样复核率需要多大 τ）与 8,886 张 OOF 的曲线形状",
           "scope_note": ("本节测的是**交付三路融合 + 只用 max-prob 置信门**这一种策略；"
                          "docs/20 与答辩里的 6.14%→3.51% 是**另一套两旋钮策略**"
                          "（v7 单模型 + τ=0.15 置信门 + t=0.81 健康门 health_gate_v3hr.pt，"
                          "分母是全部 114 个高危 test 样本）。两个口径的分母与策略都不同，"
                          "不能互相否证；本节的目的是量出**同一个人工复核预算换人群会漂多少**。"
                          "为便于对照，每行同时给 hr_miss_rate_all（÷全部高危）与 "
                          "hr_miss_rate_kept（÷保留集内高危）。"),
           "delivered": {"val": round(float((Pv.argmax(1) == yv).mean()), 4),
                         "test": round(float((Pt.argmax(1) == yt).mean()), 4)},
           "transfer": []}
    print("交付融合 val %.4f test %.4f" % (rep["delivered"]["val"], rep["delivered"]["test"]), flush=True)
    for tgt in TARGETS:
        tau = tau_for_review_on(Pv, yv, tgt, hr)
        mv = metrics(Pv, yv, tau, hr)
        mt = metrics(Pt, yt, tau, hr)
        # 反向：在 test 上要满足同样复核率，需要多大 τ；该 τ 回到 val 的复核率
        tau2 = tau_for_review_on(Pt, yt, tgt, hr)
        mv2 = metrics(Pv, yv, tau2, hr)
        row = {"target_review_on_val": tgt, "tau_val": tau,
               "val": {k: mv[k] for k in ("review_rate", "top1_kept", "hr_miss_rate_kept",
                                          "hr_miss_rate_all", "n_highrisk_total",
                                          "n_highrisk_missed")},
               "test_same_tau": {k: mt[k] for k in ("review_rate", "top1_kept",
                                                    "hr_miss_rate_kept", "hr_miss_rate_all",
                                                    "n_highrisk_total", "n_highrisk_missed")},
               "drift": {"review_rate_pp": round(100 * (mt["review_rate"] - mv["review_rate"]), 2),
                         "top1_kept_pp": round(100 * ((mt["top1_kept"] or 0) - (mv["top1_kept"] or 0)), 2),
                         "hr_miss_kept_pp": round(100 * ((mt["hr_miss_rate_kept"] or 0)
                                                          - (mv["hr_miss_rate_kept"] or 0)), 2)},
               "tau_needed_on_test": tau2,
               "val_review_at_that_tau": mv2["review_rate"],
               "test_kept_hr_n": int(round((1 - mt["review_rate"]) * mt["n_highrisk_total"])),
               "test_hr_miss_ci": wilson(mt["n_highrisk_missed"], mt["n_highrisk_total"])}
        rep["transfer"].append(row)
        print("目标复核 %.2f%% → τ=%.2f｜val 实际 %.2f%% test 同 τ %.2f%%（漂移 %+.2fpp）"
              "｜保留 top1 val %.3f test %.3f（%+.2fpp）｜保留集高危漏诊 val %.3f test %.3f" % (
                  100 * tgt, tau, 100 * mv["review_rate"], 100 * mt["review_rate"],
                  100 * (mt["review_rate"] - mv["review_rate"]),
                  mv["top1_kept"] or 0, mt["top1_kept"] or 0,
                  100 * ((mt["top1_kept"] or 0) - (mv["top1_kept"] or 0)),
                  mv["hr_miss_rate_kept"], mt["hr_miss_rate_kept"]), flush=True)

    # ③ 有功效的形状：pn 族两路（OOF 8,886）在同一 τ 网格上的复核-漏诊曲线
    try:
        zm = np.load(os.path.join(R, "_cv_head_oof.npz"), allow_pickle=True)
        y_all = np.asarray(zm["y"], dtype=np.int64)
        P2 = (zm["mlp128"].astype(np.float64) + zm["mlp256"].astype(np.float64)) / 2.0
        hrset = set(hr)
        is_hr = np.array([CLASSES27[int(v)] in hrset for v in y_all])
        healthy_idx = [i for i, c in enumerate(CLASSES27) if c.endswith("___healthy")]
        pred = P2.argmax(1)
        pred_healthy = np.isin(pred, healthy_idx)
        conf = P2.max(1)
        curve = []
        for tgt in TARGETS:
            # 复核率随 τ 单调上升 → 取"满足复核率 ≤ target 的**最大** τ"，与
            # safety_frontier_compare.pick_tau_for_review 同向（二分反了会退化成 τ=1.0）
            ok = [t for t in TAUS if (1 - (conf >= t).mean()) <= tgt]
            tau = max(ok) if ok else 0.0
            keep = conf >= tau
            kh = is_hr & keep
            rate = float((kh & pred_healthy).sum()) / max(int(kh.sum()), 1)
            curve.append({"target_review": tgt, "tau": round(float(tau), 3),
                          "review_rate": round(float(1 - keep.mean()), 4),
                          "top1_kept": round(float((pred[keep] == y_all[keep]).mean()), 4),
                          "kept_hr_n": int(kh.sum()), "hr_miss_rate_kept": round(rate, 4),
                          "ci95": wilson(int((kh & pred_healthy).sum()), int(kh.sum()))})
        rep["powered_shape_cv8886"] = curve
        print("8,886 OOF 形状（两路 MLP）：复核 2.65%% 档 τ=%.3f → 保留 top1 %.4f，"
              "保留集高危漏诊 %.4f（n=%d，CI %s）" % (
                  curve[1]["tau"], curve[1]["top1_kept"], curve[1]["hr_miss_rate_kept"],
                  curve[1]["kept_hr_n"], curve[1]["ci95"]), flush=True)
    except Exception as e:
        rep["powered_shape_cv8886"] = {"skipped": str(e)}

    # ④ 要多少张高危样本才钉得住
    base = rep["transfer"][1]
    n_hr = base["test_kept_hr_n"]
    need = {}
    for half in (0.05, 0.03):
        p = max(base["test_same_tau"]["hr_miss_rate_kept"], 0.01)
        need["±%.0fpp" % (100 * half)] = int(math.ceil((1.96 ** 2) * p * (1 - p) / (half ** 2)))
    rep["high_risk_sample_need"] = {"current_kept_hr_n_on_test": n_hr, "need_n": need}
    dr = [r["drift"]["review_rate_pp"] for r in rep["transfer"]]
    dm = [r["drift"]["hr_miss_kept_pp"] for r in rep["transfer"]]
    rep["verdict"] = (
        "工作点会随人群漂移：val 上按目标复核率选出的 τ 打到官方 test 上，复核率漂移 "
        "%+.2f ~ %+.2fpp，保留集高危漏诊漂移 %+.2f ~ %+.2fpp，保留 top1 漂移 "
        "%+.2f ~ %+.2fpp（各档见 transfer 表）。反向看，要在 test 上凑回 2.65%% 复核，"
        "τ 得从 %.2f 调到 %.2f，而那个 τ 在 val 上会把复核率推到 %.2f%%。"
        "所以对外**不能只报一个点**，要报「同一 τ 在两个人群上的这对数 + 曲线」。"
        "功效上更硬：test 保留集里高危只有 %d 个，要把漏诊率钉到 ±5pp 需要约 %d 张、"
        "±3pp 需要约 %d 张高危样本——这与 power_required.json 给的 ~1.2k 张总需求是同一件事。" % (
            min(dr), max(dr), min(dm), max(dm),
            min(r["drift"]["top1_kept_pp"] for r in rep["transfer"]),
            max(r["drift"]["top1_kept_pp"] for r in rep["transfer"]),
            rep["transfer"][1]["tau_val"], rep["transfer"][1]["tau_needed_on_test"],
            100 * rep["transfer"][1]["val_review_at_that_tau"], n_hr,
            need.get("±5pp", 0), need.get("±3pp", 0)))
    rep["secs"] = round(time.time() - t0, 1)
    with io.open(os.path.join(R, "policy_transfer.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)
    write_md(rep, os.path.join(R, "POLICY_TRANSFER.md"))
    return 0


def write_md(rep, path):
    L = ["# 门控工作点的迁移（τ 在 val 上选，到新人群上还成立吗）", "",
         "| 目标复核率(val) | τ(val 选) | val 复核 | test 复核(同 τ) | 复核漂移 | "
         "保留 top1 val→test | 保留集高危漏诊 val→test |", "|---|---|---|---|---|---|---|"]
    for r in rep["transfer"]:
        v, t, d = r["val"], r["test_same_tau"], r["drift"]
        L.append("| %.2f%% | %.2f | %.2f%% | %.2f%% | %+.2fpp | %.3f → %.3f (%+.2fpp) | "
                 "%.3f → %.3f (%+.2fpp) |" % (
                     100 * r["target_review_on_val"], r["tau_val"], 100 * v["review_rate"],
                     100 * t["review_rate"], d["review_rate_pp"], v["top1_kept"] or 0,
                     t["top1_kept"] or 0, d["top1_kept_pp"], v["hr_miss_rate_kept"],
                     t["hr_miss_rate_kept"], d["hr_miss_kept_pp"]))
    ph = rep.get("powered_shape_cv8886")
    if isinstance(ph, list):
        L += ["", "## 有功效的形状（8,886 张 OOF，两路 MLP 头；人群比官方 test 简单，只判形状）", "",
              "| 目标复核 | τ | 实际复核 | 保留 top1 | 保留集高危 n | 高危漏诊 | 95% CI |",
              "|---|---|---|---|---|---|---|"]
        for c in ph:
            L.append("| %.2f%% | %.3f | %.2f%% | %.4f | %d | %.4f | [%s, %s] |" % (
                100 * c["target_review"], c["tau"], 100 * c["review_rate"], c["top1_kept"],
                c["kept_hr_n"], c["hr_miss_rate_kept"], c["ci95"][0], c["ci95"][1]))
    L += ["", rep["verdict"], "", "> 由 `model/policy_transfer.py` 生成，零 NPU。"]
    io.open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
