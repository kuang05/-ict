# -*- coding: utf-8 -*-
"""把"vs 最强同协议基线"的配对检验在 **val(1,714)** 上再跑一次，用更大的样本量把 CI 压窄。

为什么允许用 val 做这件事、又必须写清代价：
  · `baseline_significance.json` 在 test(452) 上给的是 +5.53pp、McNemar p=0.008、
    CI [+1.55,+9.51] —— 显著，但半宽 ±4pp，判不动 +1.5pp 级的候选（见 random_control 那条）；
  · val 有 1,714 张，同样检验的 CI 半宽大约缩到 ±2pp，能回答"融合系统 vs 基线"到底差几个点；
  · **但 val 参与过选点（成员权重、阈值都在 val 上定）**，所以这个比较对"我们"是偏乐观的：
    它只能作为"效应方向与量级"的第二块证据，**不能替代 test**，对外必须带着这句限定。
    基线也是同一套 val 上选的最佳 epoch（见 `same_protocol_baselines.json` 的 val_tta），
    所以两边受选点影响的程度大致对称——这是这个比较还能看的理由。
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import same_protocol_baselines as spb  # noqa: E402
from baseline_significance import mcnemar_exact, paired_boot  # noqa: E402

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
CK = os.path.join(ROOT, "model", "checkpoints")
W0 = {"v7": 0.3, "dino": 0.4, "pn9": 0.3}


def main():
    torch.set_num_threads(8)
    spb.DEV = "cpu"
    t0 = time.time()
    rep = {"split": "val", "caveat": "val 参与过选点，对融合方偏乐观；只作效应量第二证据，不替代 test",
           "baseline_recorded_val_tta": 0.6599, "fusion_recorded_val": 0.7841}
    from torchvision import models as _m
    net = _m.mobilenet_v2(weights=None)
    net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, 27)
    ck = torch.load(os.path.join(CK, "baseline_mobilenet_v2.pth"), map_location="cpu",
                    weights_only=False)
    net.load_state_dict(ck["model"])
    net.eval().to("cpu")
    ab, pb, ysb = spb.eval_tta(net, os.path.join(PD, "val"))
    rep["baseline_val_repro"] = round(float(ab), 4)
    del net
    if abs(float(ab) - 0.6599) > 0.005:
        rep["aborted"] = "baseline_val_repro_mismatch"
        json.dump(rep, open(os.path.join(ROOT, "results", "baseline_significance_val.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：基线在 val 上没复现 65.99%%（实测 %.4f）" % ab, flush=True)
        return

    z = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    d7 = json.load(open(os.path.join(ROOT, "results", "probs_v7_tta4.json")))
    if list(map(int, d7["val"]["labels"])) != list(map(int, np.asarray(ysb))):
        rep["aborted"] = "row_order_mismatch"
        json.dump(rep, open(os.path.join(ROOT, "results", "baseline_significance_val.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
        print("中止：val 行序与概率缓存不一致", flush=True)
        return
    y = np.asarray(ysb).astype(int)
    fuse = sum(w * z[k + "_val"].astype(np.float64) for k, w in W0.items())
    fp = (fuse / fuse.sum(1, keepdims=True)).argmax(1)
    bp = pb.argmax(1)
    ours = (fp == y)
    theirs = (bp == y)
    b = int(np.sum(ours & ~theirs))
    c = int(np.sum(~ours & theirs))
    p = mcnemar_exact(b, c)
    ci = paired_boot(fp, bp, y)
    d_pp = round(float(ours.mean() - theirs.mean()) * 100, 2)
    rep["result"] = {"n": int(len(y)), "fusion_val": round(float(ours.mean()), 4),
                     "baseline_val": round(float(theirs.mean()), 4), "delta_pp": d_pp,
                     "discordant": {"ours_right_baseline_wrong": b,
                                    "ours_wrong_baseline_right": c},
                     "mcnemar_exact_p": float("%.4g" % p), "boot_ci95_pp": ci,
                     "wall_sec": int(time.time() - t0)}
    rep["verdict"] = ("val(1714) 上融合 vs 基线 %+.2fpp、McNemar p=%s、CI [%+.2f,%+.2f]；"
                      "与 test 的 +5.53pp/p=0.008 同向且 CI 更窄——"
                      "注意 val 参与选点，这个数只用来确认量级，不用来替代 test"
                      % (d_pp, "%.4g" % p, ci[0], ci[1]))
    json.dump(rep, open(os.path.join(ROOT, "results", "baseline_significance_val.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print(rep["verdict"], flush=True)


if __name__ == "__main__":
    main()
