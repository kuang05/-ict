# -*- coding: utf-8 -*-
"""给"二义复核 / VLM 仲裁"这个创新点算出**上限与盈亏线**，而不是停留在"我们接了个大模型"。

现状：`results/app_pipeline_452.json` 说发布路径的二义触发率是 14.16%，
但没人回答两个评委一定会问的问题：
  1. 这些被送去复核的样本里，融合自己答错的比例是多少？→ 复核**最多**能捞回几个点；
  2. 复核器要有多强才**不亏**？（如果它还不如融合，加它就只是加延迟和成本）

口径（只用缓存概率，不推理、不占 910B；纯描述，不拿 test 选参数）：
  · 二义带 = 融合 top1 与 top2 的概率差 < δ 的样本；
  · 带内融合精度 = 1−q（q = 带内答错比例）；
  · **上限**（oracle 仲裁）= 带外保留融合、带内一律答对 → acc_oracle；
  · **盈亏线**：带内替换成仲裁器，只有当仲裁器带内精度 α > 带内融合精度 (1−q) 才是正收益，
    所以 α*=1−q 就是要跨过的门槛（比它低就别接）；
  · 同时给"按 App 现有 14.16% 触发率对应的 δ"，好和线上口径对齐。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

R = os.path.join(ROOT, "results")
KEYS = ["v7", "dino", "pn9"]
W0 = [0.3, 0.4, 0.3]
APP_TRIGGER = 0.1416


def acc(p, y):
    return float((p.argmax(1) == np.asarray(y)).mean())


def main():
    z = np.load(os.path.join(R, "_base_members.npz"), allow_pickle=True)
    d7 = json.load(open(os.path.join(R, "probs_v7_tta4.json")))
    yv = np.asarray(d7["val"]["labels"])
    yt = np.asarray(d7["test"]["labels"])
    # 交付口径的三路加权
    wv = np.asarray(W0)[:, None, None]
    Pv = (wv * np.stack([z[k + "_val"].astype(np.float64) for k in KEYS])).sum(0)
    Pt = (wv * np.stack([z[k + "_test"].astype(np.float64) for k in KEYS])).sum(0)
    Pv, Pt = Pv / Pv.sum(1, keepdims=True), Pt / Pt.sum(1, keepdims=True)

    rep = {"protocol": "只用缓存概率；带=融合 top1−top2<δ；给上限(oracle)与盈亏线 α*=1−q；"
                       "参数一律 val 视角报告，test 只作描述性对照",
           "delivered": {"val": round(acc(Pv, yv), 4), "test": round(acc(Pt, yt), 4),
                         "app_trigger_rate": APP_TRIGGER},
           "rows": []}

    def band_table(P, y, tag):
        srt = np.sort(P, 1)
        gap = srt[:, -1] - srt[:, -2]
        rows = []
        for d in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
            m = gap < d
            f = float(m.mean())
            if f == 0:
                continue
            q = float((P[m].argmax(1) != y[m]).mean())
            outside = float((P[~m].argmax(1) == y[~m]).mean()) if (~m).any() else 0.0
            oracle = outside * (1 - f) + 1.0 * f
            rows.append({"delta": d, "band_frac": round(f, 4),
                         "band_acc_fusion": round(1 - q, 4), "band_wrong_share": round(q, 4),
                         "need_arbiter_acc_above": round(1 - q, 4),
                         "acc_if_oracle_arbiter": round(oracle, 4),
                         "headroom_pp": round((oracle - acc(P, y)) * 100, 2)})
        return tag, rows

    for P, y, tag in ((Pv, yv, "val"), (Pt, yt, "test")):
        t, rows = band_table(P, y, tag)
        rep["rows"].append({t: rows})

    # 与线上触发率对齐的工作点
    srtv = np.sort(Pv, 1)
    gv = srtv[:, -1] - srtv[:, -2]
    order = np.sort(gv)
    d_at_trigger = float(order[int(APP_TRIGGER * len(order))])
    srtt = np.sort(Pt, 1)
    gt = srtt[:, -1] - srtt[:, -2]
    mt = gt < d_at_trigger
    q = float((Pt[mt].argmax(1) != yt[mt]).mean())
    outside = float((Pt[~mt].argmax(1) == yt[~mt]).mean())
    rep["operating_point_matching_app_trigger"] = {
        "delta_on_val": round(d_at_trigger, 4),
        "test_band_frac": round(float(mt.mean()), 4),
        "test_band_fusion_acc": round(1 - q, 4),
        "test_outside_band_acc": round(outside, 4),
        "test_acc_if_arbiter_perfect": round(outside * (1 - float(mt.mean())) + float(mt.mean()), 4),
        "test_headroom_pp": round((outside * (1 - float(mt.mean())) + float(mt.mean())
                                   - rep["delivered"]["test"]) * 100, 2),
        "arbiter_must_beat": round(1 - q, 4)}
    op = rep["operating_point_matching_app_trigger"]
    rep["verdict"] = ("线上 14.16%% 触发率对应 δ=%.3f：带内融合只有 %.1f%% 正确率，"
                      "仲裁器必须强于这个数才不亏；带外 %.1f%% 已接近天花板，"
                      "所以**复核的全部上限约 %+.2fpp**（仲裁器 100%% 正确时）——"
                      "这就是该创新点能兑现的最大价值，对外别说超过它"
                      % (op["delta_on_val"], op["test_band_fusion_acc"] * 100,
                         op["test_outside_band_acc"] * 100, op["test_headroom_pp"]))
    json.dump(rep, open(os.path.join(R, "second_opinion_headroom.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
