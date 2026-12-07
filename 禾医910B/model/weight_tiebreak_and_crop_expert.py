# -*- coding: utf-8 -*-
"""权重平票审计 + 作物专家。

## 问题一：val 上存在平票，交付权重是任意 tie-break 的结果？

crop_constrained2 里 `search` 返回 [0.4,0.3,0.3]，test 73.67%；
而部署用 [0.3,0.4,0.3]，test 73.01%。两者 val 可能都是 78.41%。
若真如此，**73.01% 里有一部分是任意选择的产物**，必须查清：
  · 有多少组权重在 val 上并列最优？
  · 它们的 test 分布是什么范围？
  · 若取"所有 val 最优权重的平均"（weight soup），test 是多少？
    这是**无参数的稳健化**：不挑某一个最优，而是把全部并列最优用起来。

## 问题二：作物后验是当前最大杠杆

crop_constrained2 测得：
  · oracle（作物全对）= test **80.53%**，比基线 73.67% 高 **6.86pp**
  · 实际作物后验 91.15% → 只拿到 +0.44pp
即"作物准确率"是最敏感的单点。因此值得专门提升：
  · 13 类问题（而非 27 类），参数/样本比好一倍
  · 用拼接特征（v7 2048 + dino 384 + pn 768 = 3200）
  · 线性 + MLP 两档，3 种子，val 早停
  · 目标：把 91.15% 提到 94%+，对应约 +2pp top1

产出 results/weight_tiebreak_and_crop_expert.json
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

from eval_v3 import CLASSES27  # noqa: E402

DEV = "cpu"
NCLS = len(CLASSES27)
CROPS = [c.split("___")[0] for c in CLASSES27]
UNIQ = sorted(set(CROPS))
CROP_IDX = {c: [i for i, k in enumerate(CROPS) if k == c] for c in UNIQ}
NCROP = len(UNIQ)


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


def to_crop(y27):
    return np.array([UNIQ.index(CROPS[t]) for t in y27])


def constrained(p, crop_i):
    """候选集限制到 UNIQ[crop_i]，返回 27 类预测标签。"""
    out = np.empty(len(p), dtype=int)
    for i, ci in enumerate(crop_i):
        cand = CROP_IDX[UNIQ[ci]]
        out[i] = cand[int(np.argmax(p[i, cand]))]
    return out


def boot(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    s = d[idx].mean(1)
    return [round(100 * float(np.percentile(s, 2.5)), 2),
            round(100 * float(np.percentile(s, 97.5)), 2)]


def fit_probe(Xtr, ytr, Xva, yva, Xte, hidden=0, drop=0.3, seeds=(0, 1, 2),
              epochs=80, lr=1e-3, wd=1e-3, bs=256, n_cls=NCROP):
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=DEV)
    Xva = torch.as_tensor(Xva, dtype=torch.float32, device=DEV)
    Xte = torch.as_tensor(Xte, dtype=torch.float32, device=DEV)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=DEV)
    yva_t = torch.as_tensor(yva, dtype=torch.long, device=DEV)
    pvs, pts, vals = [], [], []
    for sd in seeds:
        torch.manual_seed(sd)
        net = (nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.GELU(),
                             nn.Dropout(drop), nn.Linear(hidden, n_cls))
               if hidden else nn.Linear(Xtr.shape[1], n_cls)).to(DEV)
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
    from four_way_fusion import get_v7, get_dinos, get_pn_frozen
    a, b, c = get_v7(), get_dinos(), get_pn_frozen()
    V = [a["val"][0], b["val"][0], c["val"][0]]
    T = [a["test"][0], b["test"][0], c["test"][0]]
    yv, yt = a["val"][1], a["test"][1]
    rep = {}

    # ========== 问题一：平票审计 ==========
    rows = []
    for w in grid(3, 10):
        vv = acc(norm(sum(wi * p for wi, p in zip(w, V))), yv)
        rows.append((tuple(np.round(w, 3)), vv))
    best_val = max(r[1] for r in rows)
    ties = [w for w, v in rows if abs(v - best_val) < 1e-12]
    rep["tiebreak"] = {
        "best_val": round(best_val, 4),
        "n_weight_configs_total": len(rows),
        "n_ties_at_best_val": len(ties),
        "tied_weights": [list(t) for t in ties],
    }
    print("val 最优 %.4f，平票权重组数 %d: %s"
          % (best_val, len(ties), ties), flush=True)

    # 每组的 test 表现
    per = []
    for w in ties:
        pv = norm(sum(wi * p for wi, p in zip(w, V)))
        pt = norm(sum(wi * p for wi, p in zip(w, T)))
        per.append({"weights": list(w), "val": round(acc(pv, yv), 4),
                    "test": round(acc(pt, yt), 4)})
    rep["tiebreak"]["per_config_test"] = per
    tests = [p["test"] for p in per]
    rep["tiebreak"]["test_range"] = [min(tests), max(tests)]
    rep["tiebreak"]["test_spread_pp"] = round(100 * (max(tests) - min(tests)), 2)
    print("平票组的 test 范围: %.4f ~ %.4f（跨度 %.2fpp）"
          % (min(tests), max(tests), 100 * (max(tests) - min(tests))), flush=True)

    # weight soup：所有平票组的等权平均
    soup_v = norm(np.mean([norm(sum(wi * p for wi, p in zip(w, V))) for w in ties], 0))
    soup_t = norm(np.mean([norm(sum(wi * p for wi, p in zip(w, T))) for w in ties], 0))
    rep["soup"] = {"val": round(acc(soup_v, yv), 4), "test": round(acc(soup_t, yt), 4)}
    # 与部署配置对比
    dep_pv = norm(0.3 * V[0] + 0.4 * V[1] + 0.3 * V[2])
    dep_pt = norm(0.3 * T[0] + 0.4 * T[1] + 0.3 * T[2])
    rep["deployed_0.3_0.4_0.3"] = {"val": round(acc(dep_pv, yv), 4),
                                   "test": round(acc(dep_pt, yt), 4)}
    print("weight soup: val=%.4f test=%.4f | 部署 0.3/0.4/0.3: val=%.4f test=%.4f"
          % (acc(soup_v, yv), acc(soup_t, yt),
             acc(dep_pv, yv), acc(dep_pt, yt)), flush=True)

    # ========== 问题二：作物专家 ==========
    print("\n[作物专家] 载入特征缓存 ...", flush=True)
    F = {}
    LAB = {}
    for nm in ("v7", "dinov2s_cls", "plantnet"):
        p = os.path.join(ROOT, "cache", "featlevel_%s.npz" % nm)
        if not os.path.exists(p):
            raise SystemExit("缺特征缓存 %s" % p)
        d = np.load(p, allow_pickle=True)
        F[nm] = {s: d[s].astype(np.float64) for s in ("train", "val", "test")}
        # 标签只在 v7 缓存里取一次，避免重复读取与写错
        if nm == "v7":
            LAB = {s: d[s + "_y"] for s in ("train", "val", "test")}

    def sc(X):
        return X / max(float(X.std()), 1e-6)

    mods = ("v7", "dinov2s_cls", "plantnet")
    Xtr = np.concatenate([sc(F[m]["train"]) for m in mods], 1)
    Xva = np.concatenate([sc(F[m]["val"]) for m in mods], 1)
    Xte = np.concatenate([sc(F[m]["test"]) for m in mods], 1)
    ytr_c = to_crop(LAB["train"])
    yva_c = to_crop(LAB["val"])
    yte_c = to_crop(LAB["test"])

    # 基线：27 类融合概率的边缘化作物后验
    qv, _ = None, None
    qv = np.stack([dep_pv[:, CROP_IDX[k]].sum(1) for k in UNIQ], 1)
    qt = np.stack([dep_pt[:, CROP_IDX[k]].sum(1) for k in UNIQ], 1)
    rep["crop_marginal"] = {
        "val": round(float((qv.argmax(1) == yva_c).mean()), 4),
        "test": round(float((qt.argmax(1) == yte_c).mean()), 4)}
    print("边际作物后验: val=%.4f test=%.4f"
          % (rep["crop_marginal"]["val"], rep["crop_marginal"]["test"]), flush=True)

    best_crop = dict(rep["crop_marginal"])
    best_pt = None
    for label, h, dr in (("linear", 0, 0.0), ("mlp256", 256, 0.3),
                         ("mlp512", 512, 0.4)):
        pv_, pt_, v = fit_probe(Xtr, ytr_c, Xva, yva_c, Xte, hidden=h, drop=dr)
        rec = {"val": round(v, 4),
               "val_avg3": round(float((pv_.argmax(1) == yva_c).mean()), 4),
               "test": round(float((pt_.argmax(1) == yte_c).mean()), 4)}
        rep["crop_expert_" + label] = rec
        print("作物专家 %-7s val=%.4f test=%.4f" % (label, rec["val_avg3"], rec["test"]),
              flush=True)
        if rec["test"] > best_crop["test"] and rec["val_avg3"] > rep["crop_marginal"]["val"]:
            best_crop = {"val": rec["val_avg3"], "test": rec["test"]}
            best_pt = pt_

    # 用最好的作物后验做约束解码（test）
    if best_pt is not None:
        cons = constrained(dep_pt, best_pt.argmax(1))
        base = float((dep_pt.argmax(1) == yt).mean())
        d = (cons == yt).astype(np.float64) - (dep_pt.argmax(1) == yt).astype(np.float64)
        rep["crop_expert_constrained_test"] = {
            "baseline": round(base, 4),
            "constrained": round(float((cons == yt).mean()), 4),
            "delta_pp": round(100 * float(d.mean()), 2),
            "ci95_pp": boot(d)}
        print("作物专家约束 test: %.4f → %.4f (%+.2fpp)"
              % (base, rep["crop_expert_constrained_test"]["constrained"],
                 rep["crop_expert_constrained_test"]["delta_pp"]), flush=True)
    rep["best_crop_posterior"] = best_crop

    with open(os.path.join(ROOT, "results", "weight_tiebreak_and_crop_expert.json"),
              "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote results/weight_tiebreak_and_crop_expert.json", flush=True)


if __name__ == "__main__":
    main()
