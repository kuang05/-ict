# -*- coding: utf-8 -*-
"""禾医 · 安全-代价曲线与通用健康门。

要解决的问题：现有"置信度守门"把高危漏诊清零的代价是 **全局拒识**（τ=0.6 时近半样本
转人工），产品上不可用。本脚本验证一条更省钱的路——只在**模型判成"健康"的那些样本**上
加一道二分类健康门（冻结骨干特征 + 线性探针），把"病叶说成健康"这一危险方向单独兜住。

协议（与 eval_ensemble / compute_hr 严格一致，保证指标可比）：
  · 数据 pd_v3（原图级无泄漏），27 类，TTA 224/288 × 水平翻转；
  · **所有超参（温度 T、门阈值 t）只在 val(1714) 上选**，test(452) 只评测一次；
  · 高危清单与 healthy 判定沿用 compute_hr.HIGH_RISK_CLASSES / "___healthy" 后缀。

用法：
  python model/eval_safety.py --ens-ckpt model/checkpoints/best_v7.pth --backbone resnet50 \
      --probe-ckpt model/checkpoints/best_v7.pth model/checkpoints/best_v3_hr.pth \
      --data /home/ma-user/work/data/pd_v3 --out results/safety_v7.json
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_v3 import CropSet, make_tf, CLASSES27          # noqa: E402
import eval_ensemble as ens                               # noqa: E402

HIGH_RISK = {"Corn___Northern_Leaf_Blight", "Potato___Late_blight", "Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"}
FEAT_NAMES = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"]


def pick_device():
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    if getattr(torch, "npu", None) is not None and torch.npu.is_available():
        return "npu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def hr_metrics(probs, gts, classes):
    """高危三口径：recall@1、判成任意错类、判成健康（最危险）。与 compute_hr 口径一致。"""
    hr_idx = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    hy_idx = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    pred = probs.argmax(1)
    mask = np.isin(gts, hr_idx)
    n = int(mask.sum())
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "high_risk_n": n,
        "high_risk_recall@1": round(float((pred[mask] == gts[mask]).mean()), 4),
        "high_risk_recall@3": round(float(sum(g in t for t, g in zip(top3[mask], gts[mask])) / n), 4),
        "high_risk_missed_as_healthy": round(float(np.isin(pred[mask], hy_idx).mean()), 4),
    }


def ece(probs, gts, bins=15):
    pred = probs.argmax(1)
    conf = probs.max(1)
    ok = (pred == gts).astype(float)
    total, err = 0.0, 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi) if b else (conf <= hi)
        if not m.any():
            continue
        total += m.mean()
        err += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return round(float(err / total), 4)


def fit_temperature(val_probs, val_gts):
    """在 val 上网格搜标量温度 T 最小化 NLL（比 scipy 优化器更可复现，且够用）。"""
    eps = 1e-12
    logits = np.log(np.clip(val_probs, eps, 1.0))
    best = (1.0, float("inf"))
    for t in np.round(np.arange(0.50, 4.01, 0.02), 2):
        z = logits / t
        z -= z.max(1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        nll = float(-np.log(np.clip(p[np.arange(len(val_gts)), val_gts], eps, 1.0)).mean())
        if nll < best[1]:
            best = (float(t), nll)
    return best


def apply_temperature(probs, t):
    eps = 1e-12
    z = np.log(np.clip(probs, eps, 1.0)) / t
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


@torch.no_grad()
def extract_features(backbone, root, device, size=224, batch=128, workers=16):
    """冻结骨干 avgpool 后的 2048 维特征（与 app/vision.py 的 corn_gate 探针特征同口径）。"""
    trunk = nn.Sequential(*[getattr(backbone, n) for n in FEAT_NAMES]).eval().to(device)
    ds = CropSet(root, make_tf(size, False))
    X, y = [], []
    for xb, yb in DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True):
        X.append(trunk(xb.to(device)).flatten(1).float().cpu())
        y.append(yb)
    return torch.cat(X), torch.cat(y).numpy()


def feat_cached(backbone_name, net, root, device, cache_dir):
    """冻结特征同样落缓存（train 全量 2048 维仅 ~55MB），换阈值/换策略不必重提特征。"""
    key = os.path.join(cache_dir, "feat_%s_%s.npy" % (backbone_name, os.path.basename(root)))
    if os.path.exists(key):
        a = np.load(key)
        return torch.from_numpy(a[:, :-1].astype("float32")), a[:, -1].astype(int)
    X, y = extract_features(net, root, device)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(key, np.concatenate([X.numpy(), y[:, None]], axis=1))
    return X, y


def train_probe(X, y, in_dim, seed=0, epochs=30, batch=256, lr=1e-3, wd=1e-4):
    """类别不均衡（健康类天然少），用反频率类权重的交叉熵，不抽样丢数据。

    探针全程 CPU：特征是冻结骨干的 2048 维向量（train 全量仅 ~55MB），
    CPU 训练既够快又与 NPU 无关，评委在任何机器上都能复跑同一个门。
    """
    cnt = np.bincount(y, minlength=2).astype(float)
    w = torch.tensor((cnt.sum() / (2.0 * np.maximum(cnt, 1.0))).tolist(), dtype=torch.float32)
    torch.manual_seed(seed)
    gate = nn.Linear(in_dim, 2)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xc, yv = X.cpu(), torch.tensor(y).long()
    for _ in range(epochs):
        perm = torch.randperm(len(Xc))
        for i in range(0, len(Xc), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(gate(Xc[idx]), yv[idx])
            loss.backward()
            opt.step()
    return gate.eval()


def binary_metrics(gate, X, y):
    with torch.no_grad():
        p = torch.softmax(gate(X.cpu()), dim=1).numpy()
    pred = p.argmax(1)
    out = {
        "acc": round(float((pred == y).mean()), 4),
        "disease_recall": round(float(((pred == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)), 4),
        "healthy_recall": round(float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)), 4),
        "p_disease": p[:, 0],
    }
    return out


def select_threshold(probs, gts, classes, p_dis_val, grid):
    """在 val 上选门阈值 t：约束"val 上高危漏诊清零"，代价最小（被复核的样本占比最低）。"""
    pred = probs.argmax(1)
    hy_idx = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    hr_idx = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    hr_mask = np.isin(gts, hr_idx)
    pred_h = np.isin(pred, hy_idx)
    best = None
    for t in grid:
        flag = pred_h & (p_dis_val >= t)
        n_hr_miss = int((hr_mask & pred_h & ~flag).sum())
        if n_hr_miss == 0:
            cost = int(flag.sum())
            if best is None or cost < best[1]:
                best = (float(t), cost)
    if best is None:                      # val 上无法清零（漏诊样本的门分数很低）→ 退化为最高召回阈值
        best = (float(grid[0]), int((pred_h & (p_dis_val >= grid[0])).sum()))
    return best[0]


def conf_curve(probs, gts, classes, taus):
    hr_idx = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    hy_idx = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    mask, pred, conf = np.isin(gts, hr_idx), probs.argmax(1), probs.max(1)
    rows = []
    for tau in taus:
        kept = conf >= tau
        hk = mask & kept
        rows.append({"tau": tau, "reject_rate": round(float(1 - kept.mean()), 4),
                     "hr_healthy_miss_after_gate": round(
                         float(np.isin(pred[hk], hy_idx).sum() / max(mask.sum(), 1)), 4)})
    return rows


def policy_frontier(probs, gts, p_dis, classes, tau_grid, t_grid):
    """联合策略前沿：置信度守门(τ, 全量拒识) + 健康门(仅对判成健康的样本定向复核)。

    产出的是一条"安全红线 ↔ 人工代价"的权衡曲线——单看 τ 或单看门都不足以说明
    "漏诊清零到底要付多少人工"，前沿上的每一点才是可答辩的结论。
    """
    hr_idx = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    hy_idx = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    pred, conf = probs.argmax(1), probs.max(1)
    hr_mask, pred_h = np.isin(gts, hr_idx), np.isin(pred, hy_idx)
    n_hr = max(int(hr_mask.sum()), 1)
    rows = []
    for tau in tau_grid:
        conf_ok = conf >= tau
        for t in t_grid:
            flag = pred_h & (p_dis >= t)
            answered = conf_ok & ~flag
            rows.append({
                "tau": tau, "gate_t": t,
                "review_rate": round(float(1 - answered.mean()), 4),
                "auto_answer_share": round(float(answered.mean()), 4),
                "hr_healthy_miss": round(float((hr_mask & answered & pred_h).sum() / n_hr), 4),
                "top1_on_auto_answered": round(float((pred[answered] == gts[answered]).mean()), 4)
                if answered.any() else None,
            })
    zero = [r for r in rows if r["hr_healthy_miss"] == 0.0]
    cheapest_zero = min(zero, key=lambda r: r["review_rate"]) if zero else None
    under5 = [r for r in rows if r["review_rate"] <= 0.05]
    best_under5 = min(under5, key=lambda r: (r["hr_healthy_miss"], r["review_rate"])) if under5 else None
    return {"points": rows, "cheapest_zero_miss_point": cheapest_zero,
            "best_point_under_5pct_review": best_under5,
            "n_points": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens-ckpt", nargs="+", required=True)
    ap.add_argument("--probe-ckpt", nargs="+", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cache-dir", default="/tmp/heyi_safety_cache")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = pick_device()
    sizes, flips = ([224, 288] if args.tta else [224]), ([False, True] if args.tta else [False])

    nets, tags, classes = [], [], None
    for p in args.ens_ckpt:
        net, cls, tag = ens.load_net(p, args.backbone, device)
        nets.append(net); tags.append(tag)
        if classes is None:
            classes = cls
    print(f"[safety] ens={tags} backbone={args.backbone} device={device} tta={bool(args.tta)}", flush=True)

    def ens_eval(split):
        """缓存 TTA 集成概率：策略分析（阈值/前沿）迭代时不必每次重跑 NPU 推理。"""
        root = os.path.join(args.data, split)
        key = os.path.join(args.cache_dir, f"{args.tag}_{split}_{'x'.join(tags)}.npy")
        if os.path.exists(key):
            a = np.load(key)
            return a[:, :-1], a[:, -1].astype(int)
        probs, gts = ens.run_ensemble(nets, root, device, sizes, flips, args.batch)
        os.makedirs(args.cache_dir, exist_ok=True)
        np.save(key, np.concatenate([probs, gts[:, None]], axis=1))
        return probs, gts

    val_probs, val_gts = ens_eval("val")
    test_probs, test_gts = ens_eval("test")
    cls_metrics = {
        "val": {"n": int(len(val_gts)),
                "top1": round(float((val_probs.argmax(1) == val_gts).mean()), 4), **hr_metrics(val_probs, val_gts, classes)},
        "test": {"n": int(len(test_gts)),
                 "top1": round(float((test_probs.argmax(1) == test_gts).mean()), 4), **hr_metrics(test_probs, test_gts, classes)},
    }

    T, val_nll = fit_temperature(val_probs, val_gts)
    val_cal = apply_temperature(val_probs, T)
    test_cal = apply_temperature(test_probs, T)
    calib = {"temperature": T, "val_nll_after": round(val_nll, 4),
             "ece_val_before": ece(val_probs, val_gts), "ece_val_after": ece(val_cal, val_gts),
             "ece_test_before": ece(test_probs, test_gts), "ece_test_after": ece(test_cal, test_gts),
             "top1_unchanged_by_T": bool((test_cal.argmax(1) == test_probs.argmax(1)).all())}

    taus = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
    curves = {"confidence_raw": conf_curve(test_probs, test_gts, classes, taus),
              "confidence_calibrated": conf_curve(test_cal, test_gts, classes, taus)}

    hy_idx = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    hr_idx = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    grid = [round(t, 2) for t in np.arange(0.50, 0.995, 0.01)]
    probes = []
    for pc in args.probe_ckpt:
        ck = torch.load(pc, map_location="cpu", weights_only=False)
        bb = ens.load_net(pc, ck.get("backbone", args.backbone), device)[0]
        lab = lambda arr: np.where([classes[i].endswith("___healthy") for i in arr], 1, 0)
        Xtr, ytr = feat_cached(os.path.basename(pc), bb, os.path.join(args.data, "train"),
                               device, args.cache_dir)
        Xva, yva = feat_cached(os.path.basename(pc), bb, os.path.join(args.data, "val"),
                               device, args.cache_dir)
        Xte, yte = feat_cached(os.path.basename(pc), bb, os.path.join(args.data, "test"),
                               device, args.cache_dir)
        gate = train_probe(Xtr, lab(ytr), Xtr.shape[1])
        mva = binary_metrics(gate, Xva, lab(yva))
        mte = binary_metrics(gate, Xte, lab(yte))
        p_val, p_test = mva.pop("p_disease"), mte.pop("p_disease")
        auc = float(roc_auc(lab(yva), p_val))
        t_star = select_threshold(val_probs, val_gts, classes, p_val, grid)

        pred_te = test_probs.argmax(1)
        hr_mask = np.isin(test_gts, hr_idx)
        pred_h = np.isin(pred_te, hy_idx)
        flag = pred_h & (p_test >= t_star)
        base_miss = float(np.isin(pred_te[hr_mask], hy_idx).mean())
        after_miss = float((hr_mask & pred_h & ~flag).sum() / hr_mask.sum())
        probes.append({
            "probe_ckpt": os.path.basename(pc), "feat_dim": int(Xtr.shape[1]),
            "binary_gate_val": {**mva, "auc_healthy_vs_disease": round(auc, 4)},
            "binary_gate_test": mte,
            "threshold_selected_on_val": t_star,
            "policy_frontier": policy_frontier(test_probs, test_gts, p_test, classes,
                                               [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7], grid),
            "policy_on_test": {
                "applied_to": "仅对分类器判为 *_healthy 的样本复核",
                "n_predicted_healthy": int(pred_h.sum()),
                "n_flagged_for_review": int(flag.sum()),
                "review_rate_of_all_test": round(float(flag.mean()), 4),
                "hr_healthy_miss_before": round(base_miss, 4),
                "hr_healthy_miss_after": round(after_miss, 4),
                "high_risk_caught": int((hr_mask & pred_h & flag).sum()),
                "high_risk_predicted_healthy": int((hr_mask & pred_h).sum()),
            },
        })

    out = {
        "protocol": "pd_v3 原图级无泄漏; 27类; TTA 224/288x翻转; 温度T与阈值t仅在val(1714)上选; test(452)单次评测",
        "ensemble": tags, "tag": args.tag or "+".join(tags), "backbone": args.backbone,
        "device": device, "classifier": cls_metrics, "calibration": calib,
        "gate_curves": curves, "health_gates": probes,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({"classifier_test": cls_metrics["test"], "calibration": calib,
                      "gates": [{k: v for k, v in p["policy_on_test"].items()} for p in probes]},
                     ensure_ascii=False, indent=2), flush=True)
    print("saved ->", args.out, flush=True)


def roc_auc(y, score):
    """AUC 用秩和公式，避免引入 sklearn 依赖（服务器/CI 都能跑）。"""
    pos = y == 0                       # 0 = disease
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    s = np.sort(score)
    i = 0
    while i < len(s):                  # 并列取平均秩
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[np.isin(score, s[i])] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


if __name__ == "__main__":
    main()
