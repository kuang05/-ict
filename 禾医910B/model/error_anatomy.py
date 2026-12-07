# -*- coding: utf-8 -*-
"""错误解剖：27% 的错误到底由什么构成，还有没有可用杠杆。

§24.5 的结论是「融合精度由三路共同错误决定」。本脚本把这句话量化：

  1. 错误分层
     a) 作物对、病害错     —— 若占比高，作物条件化解码有空间
     b) 作物错             —— 需要更强的主体识别
     c) healthy↔disease 互判 —— 风险最高，单独统计
  2. 共同错误 vs 分歧
     a) 三路全部错且答案相同 → 共同错误，融合无法挽救
     b) 三路全部错但答案不同 → 融合有机会但没抓住
     c) 至少一路对          → 理论上融合可救；看实际救没救
  3. 逐混淆对（真实类→预测类）Top 15，带样本数

只做诊断，不改交付。

产出 results/error_anatomy.json
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from four_way_fusion import get_v7, get_dinos, get_pn_frozen  # noqa: E402
from eval_v3 import CLASSES27  # noqa: E402


def crop_of(c):
    return c.split("___")[0]


def is_healthy(c):
    return c.split("___")[-1].lower() == "healthy"


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    names = ["v7_tta4", "dinov2s", "plantnet9"]
    P = [a["test"][0], b["test"][0], c["test"][0]]
    y = a["test"][1]
    for nm, (p, yy) in zip(names[1:], [(b["test"][0], b["test"][1]),
                                       (c["test"][0], c["test"][1])]):
        if len(yy) != len(y) or int((yy != y).sum()) != 0:
            raise RuntimeError("test 标签顺序不一致：%s" % nm)

    # 交付配置
    W = [0.3, 0.4, 0.3]
    pf = norm(sum(w * p for w, p in zip(W, P)))
    pred = pf.argmax(1)
    N = len(y)
    correct = pred == y
    rep = {"n_test": N, "acc": round(float(correct.mean()), 4),
           "members": {nm: round(acc(P[i], y), 4) for i, nm in enumerate(names)},
           "member_correct": {nm: int((P[i].argmax(1) == y).sum())
                              for i, nm in enumerate(names)}}

    # ---------- 1. 错误分层 ----------
    err = ~correct
    n_err = int(err.sum())
    crop_ok = np.array([crop_of(CLASSES27[pred[i]]) == crop_of(CLASSES27[y[i]])
                        for i in range(N)])
    healthy_true = np.array([is_healthy(CLASSES27[v]) for v in y])
    healthy_pred = np.array([is_healthy(CLASSES27[pred[i]]) for i in range(N)])
    hd_flip = (healthy_true != healthy_pred) & err

    rep["error_breakdown"] = {
        "n_error": n_err,
        "crop_correct_disease_wrong": int((err & crop_ok).sum()),
        "crop_correct_disease_wrong_pct_of_all": round(
            100 * float((err & crop_ok).mean()), 2),
        "crop_wrong": int((err & ~crop_ok).sum()),
        "crop_wrong_pct_of_all": round(100 * float((err & ~crop_ok).mean()), 2),
        "healthy_disease_flip": int(hd_flip.sum()),
        "healthy_disease_flip_pct": round(100 * float(hd_flip.mean()), 2),
        "false_alarm_disease_when_healthy": int(
            (healthy_true & ~healthy_pred).sum()),
        "missed_disease_when_healthy_true": int(
            (healthy_true & ~healthy_pred).sum()),
        "healthy_missed_when_diseased": int(
            (~healthy_true & healthy_pred).sum()),
    }

    # ---------- 2. 共同错误 vs 分歧 ----------
    mem_pred = [p.argmax(1) for p in P]
    all_wrong = np.ones(N, dtype=bool)
    for mp in mem_pred:
        all_wrong &= (mp != y)
    all_right = np.ones(N, dtype=bool)
    for mp in mem_pred:
        all_right &= (mp == y)
    same_wrong = np.ones(N, dtype=bool)
    if all_wrong.any():
        same_wrong = all_wrong & (mem_pred[0] == mem_pred[1]) & (mem_pred[1] == mem_pred[2])
    else:
        same_wrong = np.zeros(N, dtype=bool)
    any_right = ~all_wrong

    rep["agreement"] = {
        "all_three_correct": int(all_right.sum()),
        "all_three_wrong_same_answer": int(same_wrong.sum()),
        "all_three_wrong_different": int((all_wrong & ~same_wrong).sum()),
        "at_least_one_correct": int(any_right.sum()),
        "fusion_correct_where_at_least_one_correct": int((correct & any_right).sum()),
        "fusion_missed_where_at_least_one_correct": int((~correct & any_right).sum()),
    }
    # 关键比率：有成员答对时，融合抓住的比例
    if any_right.sum():
        rep["agreement"]["fusion_capture_rate_when_any_right"] = round(
            float((correct & any_right).sum()) / float(any_right.sum()), 4)

    # 共同错误占全部错误的比例 —— 这部分是「融合层无法挽救」的硬底
    rep["hard_floor"] = {
        "common_errors": int((all_wrong & ~same_wrong).sum() + same_wrong.sum()),
        "common_errors_pct_of_errors": round(
            100 * float(all_wrong.sum()) / max(n_err, 1), 2),
        "note": "三路全错的样本；融合层无论怎么调权重都无法全救，只能靠更强成员或更多数据",
    }

    # ---------- 3. 混淆对 Top 15 ----------
    pair = collections.Counter()
    for i in np.where(err)[0]:
        pair[(CLASSES27[y[i]], CLASSES27[pred[i]])] += 1
    top = [{"true": t, "pred": p, "n": n,
            "crop_ok": crop_of(t) == crop_of(p),
            "members_all_wrong": bool(all_wrong[
                np.where((y == CLASSES27.index(t)) &
                         (pred == CLASSES27.index(p)))[0][0]])
            if len(np.where((y == CLASSES27.index(t)) &
                            (pred == CLASSES27.index(p)))[0]) else None}
           for (t, p), n in pair.most_common(15)]
    rep["top_confusions"] = top

    # ---------- 4. 每类召回（按 n 排序） ----------
    rec = []
    for ci, cn in enumerate(CLASSES27):
        m = y == ci
        if m.sum() == 0:
            continue
        rec.append({"class": cn, "n": int(m.sum()),
                    "recall": round(float(correct[m].mean()), 4)})
    rec.sort(key=lambda r: (r["recall"], -r["n"]))
    rep["lowest_recall"] = rec[:12]

    print(json.dumps({k: rep[k] for k in
                      ("acc", "members", "error_breakdown", "agreement",
                       "hard_floor")}, indent=2), flush=True)
    print("\nTop 混淆对:", flush=True)
    for t in top[:10]:
        print("  %-42s -> %-42s n=%d crop_ok=%s"
              % (t["true"], t["pred"], t["n"], t["crop_ok"]), flush=True)

    with open(os.path.join(ROOT, "results", "error_anatomy.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("\nwrote results/error_anatomy.json", flush=True)


if __name__ == "__main__":
    main()
