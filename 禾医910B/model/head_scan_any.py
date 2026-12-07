# -*- coding: utf-8 -*-
"""把"换头"这个已验证的结论套到另外两个已缓存特征的家庭上（零 NPU 成本）。

今晚已经有功效地证明：同一批冻结特征上 **MLP 头显著强于线性头**
（PlantNet layer-9：两路线性 → 双 MLP128，8,886 张 McNemar b=384/c=181，p≈0）。
而池子里最弱的一路恰好是 **DINOv2-small：val .7497 → test .6681（落差 8.2pp）**，
它用的正是一个线性探针（`dinov2_probe.npz`，"trained on pd_v3 train only"）。
`cache/featlevel_{dinov2s,dinov2s_cls,plantnet,v7}.npz` 三套划分的特征都已落盘，
所以换头只需要 CPU。

三层判据一次跑完，与 OVERNIGHT 里预先登记的 A/B/C 对齐：
  1) **闸门**：线性头必须复现该家族已知的成员数字（dino .7497/.6681），差 >1.5pp 直接中止——
     复现不了说明这份缓存与交付那一路不是同一个东西，后面所有对比都不成立；
  2) **A 层 官方口径**：train(6,720) 拟合、val(1,714) 选 best epoch、test(452) 单评、3 种子平均，
     概率落盘成 `_vitmix_probs_<family>_<head>.npz`，自动进 `member_select` 的池子；
  3) **B 层 有功效的方向判据**：8,886 张 5 折 CV（固定轮数、不 early stop、留出折只算一次），
     MLP vs 线性做 McNemar 不一致对精确检验 + 配对 bootstrap。这层只判方向。
  改不改交付口径仍只看 A 层（Δtest ≥ 1.5pp 且 CI 下界 > 0），C 层要求 A/B 同向。

用法：
  python model/head_scan_any.py --family dinov2s --gate-val 0.7497 --gate-test 0.6681
  python model/head_scan_any.py --family dinov2s_cls            # 无已知成员可复现就不设闸门
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cv_head_capacity import acc, boot_paired, folds  # noqa: E402
from mcnemar_report import mcnemar_exact  # noqa: E402

R = os.path.join(ROOT, "results")
CA = os.path.join(ROOT, "cache")
HEADS = {"linear": (0, 0.0), "mlp128": (128, 0.3), "mlp256": (256, 0.4),
         "mlp512": (512, 0.5)}
NCLS = 27


def build(dim, hid, drop):
    return nn.Sequential(*([nn.Linear(dim, hid), nn.GELU(), nn.Dropout(drop),
                            nn.Linear(hid, NCLS)] if hid else [nn.Linear(dim, NCLS)]))


def train_head(Xtr, ytr, evals, hid=0, drop=0.0, epochs=60, lr=1e-3, wd=1e-3, bs=512,
               seed=0, early_val=None):
    """训一个头，对 `evals` 里的每个矩阵各返回一份概率（一次训练、多处评估，别重复训练）。

    early_val=(Xva, yva) 时按 val 每轮选 best 权重（交付口径）；None 时固定轮数（CV 用，
    这样留出折只在最后算一次，不存在"看留出折挑轮数"）。
    """
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr); Yt = torch.as_tensor(ytr)
    net = build(Xtr.shape[1], hid, drop)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05 if early_val is not None else 0.0)

    def predict(Z):
        net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(Z), 4096):
                outs.append(torch.softmax(net(torch.as_tensor(Z[i:i + 4096])), 1).numpy())
        return outs

    best_v, best_state = -1.0, None
    for _ in range(epochs):
        perm = torch.randperm(len(Yt))
        for i in range(0, len(Yt), bs):
            j = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            lf(net(Xt[j]), Yt[j]).backward()
            opt.step()
        if early_val is None:
            continue
        Xv, yv = early_val
        with torch.no_grad():
            v = float((net(torch.as_tensor(Xv)).argmax(1)
                       == torch.as_tensor(yv)).float().mean())
        if v > best_v:
            best_v, best_state = v, {k: t.detach().clone()
                                     for k, t in net.state_dict().items()}
    if early_val is not None:
        net.load_state_dict(best_state)
    return [np.concatenate(predict(Z)) for Z in evals]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, help="featlevel_<family>.npz 的 <family>")
    ap.add_argument("--heads", default="linear,mlp128,mlp256")
    ap.add_argument("--gate-val", type=float, default=None, help="线性头应复现的 val；不设则跳过闸门")
    ap.add_argument("--gate-test", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no-cv", action="store_true", help="只跑官方口径，省时间")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_json = a.out or os.path.join(R, "head_scan_%s.json" % a.family)
    rep = {"started": time.strftime("%F %T"), "family": a.family, "epochs": a.epochs,
           "protocol": "A 层官方：train 拟合 / val 选 best epoch / test 单评 / 3 种子平均；"
                       "B 层 8,886 张 5 折 CV + McNemar 精确检验（只判方向）；"
                       "改交付口径只看 A 层 Δtest≥1.5pp 且 CI 下界>0"}

    z = np.load(os.path.join(CA, "featlevel_%s.npz" % a.family), allow_pickle=True)
    X = {s: z[s].astype(np.float32) for s in ("train", "val", "test")}
    y = {s: z[s + "_y"].astype(np.int64) for s in ("train", "val", "test")}
    mu, sd = X["train"].mean(0), np.maximum(X["train"].std(0), 1e-6)
    S = {s: ((X[s] - mu) / sd).astype(np.float32) for s in X}
    rep["dim"] = int(X["train"].shape[1])
    print("family=%s dim=%d train=%d val=%d test=%d" %
          (a.family, X["train"].shape[1], len(y["train"]), len(y["val"]), len(y["test"])),
          flush=True)

    heads = [h.strip() for h in a.heads.split(",") if h.strip()]
    official = {}
    for head in heads:
        hid, dr = HEADS[head]
        t0 = time.time()
        ev = (S["val"], y["val"])
        # 一次训练同时评估 val 与 test：省一半算力，且保证两个概率来自同一份权重
        pr = [train_head(S["train"], y["train"], [S["val"], S["test"]], hid, dr,
                         a.epochs, seed=s, early_val=ev) for s in (0, 1, 2)]
        pv, pt = np.mean([q[0] for q in pr], 0), np.mean([q[1] for q in pr], 0)
        official[head] = (pv, pt)
        av, at = acc(pv, y["val"]), acc(pt, y["test"])
        rep.setdefault("official", {})[head] = {"val": round(av, 4), "test": round(at, 4),
                                                "sec": round(time.time() - t0, 1)}
        np.savez_compressed(os.path.join(R, "_vitmix_probs_%s_%s.npz" % (a.family, head)),
                            pv=pv.astype(np.float32), pt=pt.astype(np.float32),
                            yv=y["val"], yt=y["test"])
        print("官方 %-8s val=%.4f test=%.4f (%.0fs)" % (head, av, at, time.time() - t0), flush=True)
        if head == "linear" and a.gate_val is not None:
            gt = a.gate_test if a.gate_test is not None else av
            if abs(av - a.gate_val) > 0.015 or abs(at - gt) > 0.015:
                rep["aborted"] = "gate_repro"
                rep["gate"] = {"seen": [round(av, 4), round(at, 4)],
                               "expect": [a.gate_val, a.gate_test]}
                json.dump(rep, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                print("中止：线性头没复现已知成员 %s vs %s —— 这份缓存不是交付那一路，"
                      "后面的对比全部作废" % ([round(av, 4), round(at, 4)],
                                              [a.gate_val, a.gate_test]), flush=True)
                return

    if a.no_cv:
        rep["done"] = True
        json.dump(rep, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("wrote %s（跳过 CV）" % out_json, flush=True)
        return

    Xall = np.concatenate([S["train"], S["val"], S["test"]])
    yall = np.concatenate([y["train"], y["val"], y["test"]])
    fs = folds(yall, 5)
    oof = {}
    for head in heads:
        hid, dr = HEADS[head]
        t0 = time.time()
        pr = np.zeros((len(yall), NCLS), dtype=np.float32)
        for j, te in enumerate(fs):
            tr = np.concatenate([fs[i] for i in range(5) if i != j])
            pr[te] = train_head(Xall[tr], yall[tr], [Xall[te]], hid, dr,
                                a.epochs, seed=0)[0]
        oof[head] = pr
        rep.setdefault("cv", {})[head] = {"acc": round(acc(pr, yall), 4),
                                          "sec": round(time.time() - t0, 1)}
        print("CV %-8s = %.4f (%.0fs)" % (head, acc(pr, yall), time.time() - t0), flush=True)
    if "linear" in oof:
        rep["mcnemar_vs_linear"] = {}
        ca = (oof["linear"].argmax(1) == yall)
        for head, pr in oof.items():
            if head == "linear":
                continue
            cb = (pr.argmax(1) == yall)
            b, c = int((~ca & cb).sum()), int((ca & ~cb).sum())
            p = mcnemar_exact(b, c)
            rep["mcnemar_vs_linear"][head] = {
                "delta_pp": round(float(cb.mean() - ca.mean()) * 100, 2),
                "b_candidate_only": b, "c_reference_only": c,
                "exact_p": round(p, 6), "significant": bool(p < 0.05),
                "bootstrap_ci95_pp": boot_paired(pr, oof["linear"], yall)}
            print("CV %s vs linear：Δ=%+.2fpp b=%d c=%d p=%.4g %s" %
                  (head, rep["mcnemar_vs_linear"][head]["delta_pp"], b, c, p,
                   "显著" if p < 0.05 else "不显著"), flush=True)
    rep["done"] = True
    json.dump(rep, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote " + out_json, flush=True)


if __name__ == "__main__":
    main()
