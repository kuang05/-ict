# -*- coding: utf-8 -*-
"""成员探针容量实验：线性 vs 两层 MLP（按**融合级**评估）。

背景
----
§24.5 给出了本轮最重要的方法论教训：
**单路变好 ≠ 融合整体变好**。物种先验把 PlantNet 单路从 71.46% 提到 72.12%，
交付级 test 却是 0.00pp。

因此本实验从一开始就用「三路融合 test」作为唯一判据，而不是单路精度。

假设
----
现有三个成员的 27 类头都是**线性探针**（PlantNet 768 维 → 27）。
768 维输入、6,720 个样本，线性探针可能欠拟合（表示能力不足）。
两层 MLP（768→h→27）若配合足够正则，可能多拿 1~3pp，
进而通过融合传递。

但风险同样明确：参数量从 768×27=20,736 涨到 768h+h×27。
h=128 时约 10 万，是样本的 15 倍——正是 §23 特征级失败的原因。
所以必须：
  · 强 dropout（0.3）
  · 只训 2 层（不堆深）
  · val 早停
  · 3 种子平均
  · **最终只认融合级增益**

对 v7 不做 MLP（它已是端到端微调的卷积网络，探针容量不是瓶颈）。

产出 results/probe_capacity.json
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

NCLS = 27
# 探针只吃缓存特征（几千×数百维），CPU 完全够用且不会与其它 NPU 进程抢上下文。
DEV = os.environ.get("HEYI_DEV", "cpu")
if DEV == "npu":
    try:
        if not torch.npu.is_available():
            DEV = "cpu"
    except Exception:
        DEV = "cpu"


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def norm(p):
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def grid(n, step=10):
    for cs in itertools.product(range(step + 1), repeat=n - 1):
        last = step - sum(cs)
        if last < 0:
            continue
        yield np.array([c / step for c in cs] + [last / step])


def search(P, y, step=10):
    best = (-1, None)
    for w in grid(len(P), step):
        v = acc(norm(sum(wi * p for wi, p in zip(w, P))), y)
        if v > best[0]:
            best = (v, w)
    return best


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def load_feats():
    """复用 fusion_featurelevel 的特征缓存（已与部署配方对齐）。"""
    out = {}
    for nm in ("v7", "dinov2s_cls", "plantnet"):
        p = os.path.join(ROOT, "cache", "featlevel_%s.npz" % nm)
        if not os.path.exists(p):
            raise SystemExit("缺缓存 %s，先跑 model/fusion_featurelevel.py" % p)
        d = np.load(p, allow_pickle=True)
        out[nm] = {s: (d[s].astype(np.float64), d["%s_y" % s])
                   for s in ("train", "val", "test")}
    return out


def fit_mlp(Xtr, ytr, Xva, yva, Xte, yte, hidden, drop, seeds=(0, 1, 2),
            epochs=100, lr=1e-3, wd=1e-3, bs=256):
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=DEV)
    Xte = torch.as_tensor(Xte, dtype=torch.float32, device=DEV)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=DEV)
    yva_t = torch.as_tensor(yva, dtype=torch.long, device=DEV)
    pvs, pts, vals = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        if hidden:
            net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(hidden, NCLS)).to(DEV)
        else:
            net = nn.Linear(Xtr.shape[1], NCLS).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        lf = nn.CrossEntropyLoss()
        bv, bst = -1.0, None
        for _ in range(epochs):
            perm = torch.randperm(len(ytr), device=DEV)
            for i in range(0, len(ytr), bs):
                j = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                lf(net(Xtr[j]), ytr_t[j]).backward()
                opt.step()
            with torch.no_grad():
                v = float((net(Xva).argmax(1) == yva_t).float().mean())
            if v > bv:
                bv = v
                bst = {k: t.detach().clone() for k, t in net.state_dict().items()}
        net.load_state_dict(bst)
        net.eval()
        with torch.no_grad():
            pvs.append(torch.softmax(net(Xva), 1).cpu().numpy())
            pts.append(torch.softmax(net(Xte), 1).cpu().numpy())
        vals.append(bv)
    return np.mean(pvs, 0), np.mean(pts, 0), float(np.mean(vals))


def main():
    F = load_feats()
    y = {s: F["v7"][s][1] for s in ("train", "val", "test")}
    rep = {"note": "判据是**融合级** test（非单路）；val 选参，test 单次"}

    def sc(X):
        return X / max(float(X.std()), 1e-6)

    # v7 保持原样（端到端模型，无探针）；另两路做线性/MLP 对比
    v7 = {s: sc(F["v7"][s][0]) for s in ("train", "val", "test")}
    members = {}
    for nm, tag in (("dinov2s_cls", "dinov2s"), ("plantnet", "plantnet")):
        X = {s: sc(F[nm][s][0]) for s in ("train", "val", "test")}
        variants = {}
        for label, h, drop in (("linear", 0, 0.0), ("mlp128", 128, 0.3),
                               ("mlp256", 256, 0.4)):
            pv, pt, v = fit_mlp(X["train"], y["train"], X["val"], y["val"],
                                X["test"], y["test"], h, drop)
            variants[label] = {"val": round(v, 4),
                               "test": round(acc(pt, y["test"]), 4),
                               "pv": pv, "pt": pt}
            print("  %-9s %-7s val=%.4f test=%.4f"
                  % (tag, label, v, variants[label]["test"]), flush=True)
        members[tag] = {"X": X, "variants": variants}

    # ---------- 融合级评估 ----------
    # v7 在此缓存里是 2048 维特征（不是概率），故先训一个线性头转成概率。
    # 这是本实验内部的近似（无 TTA），绝对值会低于部署的 69.03%，
    # 只用于**同口径横向比较**，不作对外口径。
    v7pv, v7pt, v7val = fit_mlp(v7["train"], y["train"], v7["val"], y["val"],
                                v7["test"], y["test"], 0, 0.0)
    print("  v7 线性头 val=%.4f test=%.4f（近似，非对外口径）"
          % (v7val, acc(v7pt, y["test"])), flush=True)
    rep["v7_linear_head"] = {"val": round(v7val, 4),
                             "test": round(acc(v7pt, y["test"]), 4)}

    combos = [("linear", "linear"), ("mlp128", "linear"), ("linear", "mlp128"),
              ("mlp256", "mlp256"), ("mlp128", "mlp128")]
    results = []
    for d_lab, p_lab in combos:
        V = [v7pv, members["dinov2s"]["variants"][d_lab]["pv"],
             members["plantnet"]["variants"][p_lab]["pv"]]
        T = [v7pt, members["dinov2s"]["variants"][d_lab]["pt"],
             members["plantnet"]["variants"][p_lab]["pt"]]
        va, w = search(V, y["val"])
        pt_ = norm(sum(w_ * p for w_, p in zip(w, T)))
        results.append({"dinov2": d_lab, "plantnet": p_lab,
                        "weights": w.tolist(), "macro_val": round(va, 4),
                        "macro_test": round(acc(pt_, y["test"]), 4),
                        "pt": pt_, "pv": norm(sum(w_ * p for w_, p in zip(w, V)))})
        print("  融合 dino=%-7s plant=%-7s val=%.4f test=%.4f"
              % (d_lab, p_lab, va, results[-1]["macro_test"]), flush=True)

    rep["fusion_grid"] = [{k: v for k, v in r.items() if k not in ("pt", "pv")}
                          for r in results]

    base = [r for r in results if r["dinov2"] == "linear" and r["plantnet"] == "linear"][0]
    best = max(results, key=lambda r: r["macro_val"])
    d = (best["pt"].argmax(1) == y["test"]).astype(np.float64) - \
        (base["pt"].argmax(1) == y["test"]).astype(np.float64)
    rep["base_fusion"] = {"val": base["macro_val"], "test": base["macro_test"]}
    rep["best_fusion"] = {"dinov2": best["dinov2"], "plantnet": best["plantnet"],
                          "val": best["macro_val"], "test": best["macro_test"]}
    rep["delta_pp"] = round(100 * float(d.mean()), 2)
    rep["delta_ci95_pp"] = boot(d)
    rep["delta_significant"] = bool(rep["delta_ci95_pp"][0] > 0
                                    or rep["delta_ci95_pp"][1] < 0)
    print("Δtest（最优组合 vs 全线性）= %+.2fpp CI=%s"
          % (rep["delta_pp"], rep["delta_ci95_pp"]), flush=True)

    ok = (rep["delta_pp"] > 0 and rep["delta_significant"]
          and best["macro_val"] > base["macro_val"])
    rep["verdict"] = ("MLP 探针入选" if ok else
                      "不入选：MLP 探针未带来显著的融合级增益")
    print("裁定:", rep["verdict"], flush=True)

    with open(os.path.join(ROOT, "results", "probe_capacity.json"), "w",
              encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/probe_capacity.json", flush=True)


if __name__ == "__main__":
    main()
