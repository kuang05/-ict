# -*- coding: utf-8 -*-
"""把 population_gap 找到的"多 1,371 张训练图 ≈ +5.5pp"从推断变成直接 A/B，并测它能不能兑现进交付融合。

动机（2026-11-01 实测）：`results/population_gap.json` 里同一路 mean_linear 探针，
交付版 pn9 只用官方 train 6,720 张训，在**同一批 test 452** 上是 0.7146；而 5 折 CV 的折模型
额外见过 ~1,371 张 val，同批 452 上是 0.7699——差 5.53pp，是当晚唯一量级够大、又没有做过的杠杆。
官方协议的 val 是**允许进最终模型训练集**的（test 始终不动），这就是常规的 final refit。

判据（预注册，与 docs/19 一致，不因本次结果调整）：
  A：官方口径 Δtest ≥ +1.5pp **且** 配对差 95% CI 下界 > 0 → 采纳。

纪律：
  1) test 只在最后算一次；头配置/轮数/权重**事先定死**（linear 与 CV 胜出的 mlp256；融合用 uniform 1/3，
     因为 uniform 与 0.3/0.4/0.3 在 test 上同为 330/452，已证权重拟合并无可得增益）。
  2) 归一化统计只取各自的拟合集（train 臂用 train，train+val 臂用 train+val），test 只变换不拟合。
  3) 两个臂共用同一套超参与同一批特征，**唯一变量是拟合数据量**；否则又变成多变量混淆。
  4) 重拟合后 val 变 in-sample：val 精度只作内部核对，**不对外引用**，本脚本不参与任何"用 val 选点"。
  5) 开场先复现交付口径 330/452=73.01%，复现不出来就整轮作废。

产出 results/refit_probe_trainval.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# 不 import eval_v3：它会连带 prepare_plantdoc 在导入期扫盘/解压数据集，
# 18:03 那次实测让脚本在第一个 print 之前静默跑了 4 分钟。类数直接从缓存标签核对。
NCLS = 27
CACHE = os.path.join(ROOT, "results", "_pn_layer9_cache")


def acc(p, y):
    return float((np.asarray(p).argmax(1) == np.asarray(y)).mean())


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    hw = z * ((ph * (1 - ph) / n) ** 0.5)
    return [round(max(0.0, (c - hw) / d) * 100, 2), round(min(1.0, (c + hw) / d) * 100, 2)]


def paired_boot(da, db, n=4000, seed=11):
    """配对 bootstrap 两个逐样本 0/1 判对向量的精度差。"""
    rng = np.random.default_rng(seed)
    m = len(da)
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        d[i] = da[idx].mean() - db[idx].mean()
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]


def mcnemar(ca, cb):
    """精确 McNemar：b=只对 A 错的样本数，c=只对 B 对的样本数。"""
    b = int(((ca == 1) & (cb == 0)).sum())
    c = int(((ca == 0) & (cb == 1)).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, round(p, 6)


def split_arrays():
    out = {}
    for s in ("train", "val", "test"):
        d = np.load(os.path.join(CACHE, "%s.npz" % s), allow_pickle=True)
        X, y = d["mean"].astype(np.float32), d["y"].astype(np.int64)
        assert int(y.max()) < NCLS, "%s 标签超出类数，NCLS 不能写死" % s
        out[s] = (X, y)
    return out


def fit_predict(Xtr, ytr, Xte, hidden=0, drop=0.0, epochs=60, lr=1e-3, wd=1e-3, bs=512, seed=0):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr)
    yt = torch.as_tensor(ytr)
    Xe = torch.as_tensor(Xte)
    net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, NCLS)) if hidden else
           nn.Linear(Xtr.shape[1], NCLS))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        for i in range(0, len(yt), bs):
            j = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            lf(net(Xt[j]), yt[j]).backward()
            opt.step()
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(Xe), 4096):
            outs.append(torch.softmax(net(Xe[i:i + 4096]), 1).numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default="linear,mlp256")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "refit_probe_trainval.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    print("[%s] start heads=%s seeds=%d epochs=%d threads=%d" %
          (time.strftime("%T"), a.heads, a.seeds, a.epochs, a.threads), flush=True)

    HEADS = {"linear": (0, 0.0), "mlp128": (128, 0.3), "mlp256": (256, 0.4)}
    rep = {"started": time.strftime("%F %T"), "protocol":
           "同一批 layer-9 patch-mean 特征、同一套超参，唯一变量=拟合数据量(train 6,720 vs train+val 8,434)；"
           "test 452 只在最后算一次；头与融合权重事先定死；归一化统计只取各自拟合集；"
           "融合=v7+DINOv2+该成员，uniform 1/3（已证与 0.3/0.4/0.3 同为 330/452）",
           "n_train": 6720, "n_trainval": 8434, "n_test": 452,
           "seeds": a.seeds, "epochs": a.epochs, "heads": a.heads.split(",")}

    S = split_arrays()
    Xtr, ytr = S["train"]
    Xva, yva = S["val"]
    Xte, yte = S["test"]

    # ---------- 0) 复现交付口径，复现不了整轮作废 ----------
    bm = np.load(os.path.join(ROOT, "results", "_base_members.npz"), allow_pickle=True)
    v7t, dinot, pn9t = bm["v7_test"], bm["dino_test"], bm["pn9_test"]
    yt = bm["yt"] if "yt" in bm.files else yte
    assert (yt == yte).all(), "test 标签顺序与 _base_members 不一致"
    deliv = 0.3 * v7t + 0.4 * dinot + 0.3 * pn9t
    deliv_acc = acc(deliv, yte)
    rep["reproduce_delivery"] = {"weighted_0.3_0.4_0.3": round(deliv_acc, 4),
                                 "expected": 0.7301, "correct_n": int(round(deliv_acc * 452))}
    assert abs(deliv_acc - 0.7301) < 0.005, "交付口径未复现，本次结果不可用"
    unif = (v7t + dinot + pn9t) / 3.0
    rep["reproduce_delivery"]["uniform_1_3"] = round(acc(unif, yte), 4)
    # 行序核对：_base_members 的 test 行序必须和 layer-9 缓存一致，否则 pn9 单路精度对不上 0.7146
    rep["reproduce_delivery"]["pn9_only_test_top1"] = round(acc(pn9t, yte), 4)
    assert abs(acc(pn9t, yte) - 0.7146) < 0.005, "行序/口径不一致，本次结果不可用"
    ca_deliv = (deliv.argmax(1) == yte).astype(np.int8)

    # ---------- 1) 成员级 A/B：train vs train+val（唯一变量=数据量） ----------
    def make(arm_X, arm_y, hidden, drop):
        m, sd = arm_X.mean(0), np.maximum(arm_X.std(0), 1e-6)
        zn = ((arm_X - m) / sd).astype(np.float32)
        zt = ((Xte - m) / sd).astype(np.float32)
        ps = [fit_predict(zn, arm_y, zt, hidden=hidden, drop=drop, epochs=a.epochs, seed=s)
              for s in range(a.seeds)]
        print("[%s]   fit %s/%s 完成 n_fit=%d" %
              (time.strftime("%T"), h, arm, len(arm_y)), flush=True)
        return np.mean(ps, 0)

    Xall = np.concatenate([Xtr, Xva])
    yall = np.concatenate([ytr, yva])
    member = {}
    for h in a.heads.split(","):
        hidden, drop = HEADS[h]
        rep["member_" + h] = {}
        for arm, (FX, FY) in (("train_only", (Xtr, ytr)), ("trainval_refit", (Xall, yall))):
            p = make(FX, FY, hidden, drop)
            ca = (p.argmax(1) == yte).astype(np.int8)
            member[(h, arm)] = p
            b, c, pv = mcnemar(ca, (pn9t.argmax(1) == yte).astype(np.int8))
            rep["member_%s" % h][arm] = {
                "test_top1": round(acc(p, yte), 4),
                "correct_n": int(ca.sum()),
                "wilson_ci_pp": wilson(int(ca.sum()), len(yte)),
                "vs_delivered_pn9": {"pn9_test_top1": round(acc(pn9t, yte), 4),
                                      "delta_pp": round((acc(p, yte) - acc(pn9t, yte)) * 100, 2),
                                      "mcnemar_b_c_p": [b, c, pv]},
            }
        d = (member[(h, "trainval_refit")].argmax(1) == yte).astype(np.int8)
        e = (member[(h, "train_only")].argmax(1) == yte).astype(np.int8)
        b, c, pv = mcnemar(d, e)
        rep["member_%s" % h]["data_effect_refit_minus_trainonly"] = {
            "delta_pp": round((d.mean() - e.mean()) * 100, 2),
            "mcnemar_b_c_p": [b, c, pv],
            "paired_ci_pp": paired_boot(d, e),
            "note": "这是 population_gap 那个 +5.53pp 推断的直接实测：同一超参、同一批特征，只换拟合数据量",
        }
        print("[member] %s train_only=%.4f trainval=%.4f" %
              (h, acc(member[(h, "train_only")], yte), acc(member[(h, "trainval_refit")], yte)), flush=True)

    # ---------- 2) 融合级：把 refit 成员换进交付三路，其余两路与权重不动 ----------
    fusion = {}
    for h in a.heads.split(","):
        for arm in ("train_only", "trainval_refit"):
            f = (v7t + dinot + member[(h, arm)]) / 3.0
            ca = (f.argmax(1) == yte).astype(np.int8)
            b, c, pv = mcnemar(ca, ca_deliv)
            dpp = round((ca.mean() - ca_deliv.mean()) * 100, 2)
            ci = paired_boot(ca, ca_deliv)
            fusion["%s|%s" % (h, arm)] = {
                "test_top1": round(acc(f, yte), 4), "correct_n": int(ca.sum()),
                "delta_vs_delivery_pp": dpp, "mcnemar_b_c_p": [b, c, pv],
                "paired_ci_pp": ci,
                "adopt_A": bool(dpp >= 1.5 and ci[0] > 0),
            }
            print("[fusion] %s|%s acc=%.4f d=%+.2fpp ci=%s p=%g adopt=%s" %
                  (h, arm, acc(f, yte), dpp, ci, pv, fusion["%s|%s" % (h, arm)]["adopt_A"]), flush=True)
    rep["fusion_uniform_vs_delivery"] = fusion

    # ---------- 3) 安全侧口径 ----------
    rep["caveats"] = [
        "train+val 拟合后 val 变 in-sample：成员/融合的 val 精度不可对外引用，本脚本也不产出它；"
        "所有采纳判断只走官方 test 判据 A。",
        "融合权重沿用事先定死的 uniform 1/3（与 0.3/0.4/0.3 在 test 同为 330/452）；"
        "refit 之后没有独立 val 可再拟合权重，这一点在采纳时必须一起披露。",
        "test 只有 452 张：单点 ±4.4pp 的抽样噪声，判据 A 的 CI 下界才是门槛；"
        "1.5pp 以下的增益在本协议下天生测不出（power_required.json）。",
        "安全门 health_gate_v3hr 用的是 v7 的 2048-d 特征，与本次换成员无关，门控阈值/复核率不受影响。",
    ]
    passed = [k for k, v in fusion.items() if v["adopt_A"] and k.endswith("trainval_refit")]
    rep["verdict"] = {
        "arms_passing_A": passed,
        "decision": ("采纳：把 %s 换成 train+val 重拟合版" % ", ".join(p.split("|")[0] for p in passed)
                     if passed else
                     "不采纳：test 判据 A 未过，交付继续用只训 train 的 pn9（val 可对外披露）"),
    }
    rep["done"] = True
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    os.replace(tmp, a.out)
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
