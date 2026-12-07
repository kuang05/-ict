# -*- coding: utf-8 -*-
"""把主口径对"最强同协议基线"的优势做成统计结论，而不是一个点估计。

现状（`results/same_protocol_baselines.json`）：基线 MobileNetV2 test_tta **67.48%**、
禾医三路融合 **73.01%**、对外写的是 **+5.53pp**。但这只是一个点差，而 test 只有 452 张
（单独一个比例的 95% CI 就有 ±4.4pp），且基线自己两次运行差 3.32pp ——
评委只要问一句"这 5.53pp 显著吗"，点估计是答不住的。

本脚本做三件事（全 CPU，**零 NPU 占用**，不跟训练抢卡）：
  1. 用**完全相同的评测函数** `same_protocol_baselines.eval_tta`（TTA 224/288×翻转）
     重新跑基线权重，逐样本判定；跑前先复现 67.48%（对不上就中止，不然后面的配对是假的）；
  2. 与交付融合口径（`_base_members.npz`，0.3/0.4/0.3，须复现 73.01%）在**同一批 452 张**上配对：
     McNemar 精确二项检验（只用不一致的对子，不需要正态近似）+ 配对 bootstrap 95% CI；
  3. 顺带给每个成员单路 vs 基线，回答"到底是混合训练在赢还是融合在赢"。

诚实要求：CI 下界 ≤0 就必须在对外材料里写"提升未达显著"，不许只报点差。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import same_protocol_baselines as spb  # noqa: E402
from eval_v3 import CLASSES27  # noqa: E402

CK = os.path.join(ROOT, "model", "checkpoints")
PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
W0 = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}
EXP_BASE, EXP_FUSE = 0.6748, 0.7301


def mcnemar_exact(b, c):
    """双侧精确 McNemar：H0 下不一致对子数 ~ Binomial(b+c, 0.5)。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired_boot(pa, pb, y, n=4000, seed=13):
    ca = (pa == y).astype(int)
    cb = (pb == y).astype(int)
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        d[i] = ca[idx].mean() - cb[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2),
            round(float(np.percentile(d, 97.5)) * 100, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baseline_significance.json"))
    ap.add_argument("--device", default="cpu", help="默认 CPU：训练正在占 910B，不抢卡")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    spb.DEV = a.device
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "device": a.device,
           "protocol": "同一 eval_tta(TTA 224/288×翻转) 逐样本判定；先复现两端点估计再配对；"
                       "McNemar 精确二项 + 配对 bootstrap 4000 次",
           "expected": {"baseline_mobilenet_v2": EXP_BASE, "fusion": EXP_FUSE}}

    # ── 1. 基线：MobileNetV2（同协议最强） ──
    # 不联网取 ImageNet 预训练权重（该节点到 download.pytorch.org 会挂住），
    # 结构与 same_protocol_baselines.build 一致，且马上被训练好的 ckpt 覆盖 —— 预训练与否不影响本实验。
    from torchvision import models as _m
    net = _m.mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, len(CLASSES27))
    ck = torch.load(os.path.join(CK, "baseline_mobilenet_v2.pth"), map_location="cpu",
                    weights_only=False)
    net.load_state_dict(ck["model"])
    net.eval().to(a.device)
    ab, pb, ysb = spb.eval_tta(net, os.path.join(PD, "test"))
    rep["baseline"] = {"acc": round(float(ab), 4), "recorded": EXP_BASE,
                       "ckpt_val": ck.get("val"), "ckpt_ep": ck.get("ep")}
    print("基线复现：test_tta=%.4f（档案 %.4f，ckpt val=%s ep=%s）" %
          (ab, EXP_BASE, ck.get("val"), ck.get("ep")), flush=True)
    del net
    if abs(ab - EXP_BASE) > 0.005:
        rep["aborted"] = "baseline_repro_mismatch"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：基线权重没复现 67.48%，配对无意义", flush=True)
        return

    # ── 2. 交付融合口径 ──
    z = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    fuse = sum(w * z[k + "_test"].astype(np.float64) for k, w in W0.items())
    fu = (fuse / fuse.sum(1, keepdims=True)).argmax(1)
    base_pred = pb.argmax(1)
    yte = np.asarray(ysb).astype(int)
    # 配对闸门：基线的逐样本顺序必须与概率缓存同一套枚举，否则 McNemar 比的是两批不同的图。
    d7 = json.load(open(os.path.join(ROOT, "results", "probs_v7_tta4.json")))
    if list(map(int, d7["test"]["labels"])) != list(map(int, yte)):
        rep["aborted"] = "row_order_mismatch"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：基线逐样本顺序与概率缓存 labels 不一致，不能配对", flush=True)
        return
    af = float((fu == yte).mean())
    rep["fusion"] = {"acc": round(af, 4), "recorded": EXP_FUSE}
    if abs(af - EXP_FUSE) > 0.005:
        rep["aborted"] = "fusion_repro_mismatch"
        json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：融合口径没复现 73.01%%（实测 %.4f）" % af, flush=True)
        return

    ours = (fu == yte)
    theirs = (base_pred == yte)
    b = int(np.sum(ours & ~theirs))    # 我们对、基线错
    c = int(np.sum(~ours & theirs))    # 我们错、基线对
    pval = mcnemar_exact(b, c)
    d_pp = round((af - float(ab)) * 100, 2)
    ci = paired_boot(fu, base_pred, yte)
    sig = bool(pval < 0.05 and ci[0] > 0)
    rep["vs_baseline"] = {"delta_pp": d_pp,
                          "mcnemar_b_ours_right_theirs_wrong": b,
                          "mcnemar_c_ours_wrong_theirs_right": c,
                          "mcnemar_exact_p": float("%.4g" % pval),
                          "boot_ci95_pp": ci, "significant": sig}

    # ── 3. 每个成员单路 vs 基线（回答"混合训练在赢还是融合在赢"） ──
    per = {}
    for k in W0:
        pk = z[k + "_test"].argmax(1)
        bk = int(np.sum((pk == yte) & ~theirs))
        ck2 = int(np.sum((pk != yte) & theirs))
        per[k] = {"acc": round(float((pk == yte).mean()), 4),
                  "delta_vs_baseline_pp": round(float((pk == yte).mean()) * 100 - ab * 100, 2),
                  "b": bk, "c": ck2, "mcnemar_exact_p": float("%.4g" % mcnemar_exact(bk, ck2))}
    rep["members_vs_baseline"] = per

    rep["headline_pair"] = {"ours_acc": round(af, 4), "baseline_acc": round(float(ab), 4),
                            "n_test": int(len(yte))}
    rep["claim"] = ("对最强同协议基线 %+.2fpp；McNemar 精确 p=%s；配对 95%% CI [%+.2f, %+.2f]pp；%s" % (
        d_pp, "%.4g" % pval, ci[0], ci[1],
        "显著：可以写\"稳定高于最强同协议基线\"" if sig else
        "未达显著：对外只能写点差 +%.2fpp，不许写\"稳定高于\"" % d_pp))
    json.dump(rep, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["claim"], flush=True)
    print("b=%d c=%d p=%s delta=%+.2fpp ci=%s" % (b, c, "%.4g" % pval, d_pp, ci), flush=True)


if __name__ == "__main__":
    main()
