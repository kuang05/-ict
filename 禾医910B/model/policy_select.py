# -*- coding: utf-8 -*-
"""安全策略选型：(τ, t) 全部在 val(1714) 上选，test(452) 只评测一次。

为什么单独写这个脚本：eval_safety.py 里的 policy_frontier 会在 test 上扫 τ×t 网格并
报出"最便宜的零漏诊点"，那是**在测试集上选超参**，数字偏乐观、答辩时站不住。
本脚本把选型放回 val，test 只跑一次固定策略，才是可交付的口径。

依赖 eval_safety.py 落下的两份缓存（都不需要 NPU，纯 numpy/CPU）：
  {tag}_{split}_{ckptx}.npy   TTA 集成概率 + 标签
  feat_{probe}_{split}.npy    冻结骨干 2048 维特征 + 标签
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_ensemble as ens
from eval_safety import (HIGH_RISK, apply_temperature, fit_temperature,
                         train_probe, binary_metrics, roc_auc)

TAUS = [round(t, 2) for t in np.arange(0.0, 0.701, 0.05)]
TGRID = [round(t, 2) for t in np.arange(0.50, 0.951, 0.01)]


def sweep(probs, gts, p_dis, classes, taus=TAUS, tgrid=TGRID):
    """返回 τ×t 网格上的 (复核率, 高危漏诊率, 自动作答准确率)。漏诊按全体高危样本计。"""
    hy = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    hr = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    pred, conf = probs.argmax(1), probs.max(1)
    hr_mask, pred_h = np.isin(gts, hr), np.isin(pred, hy)
    n_hr = max(int(hr_mask.sum()), 1)
    rows = []
    for tau in taus:
        ok = conf >= tau
        for t in tgrid:
            answered = ok & ~(pred_h & (p_dis >= t))
            rows.append({
                "tau": float(tau), "gate_t": float(t),
                "review_rate": round(float(1 - answered.mean()), 4),
                "auto_answer_share": round(float(answered.mean()), 4),
                "hr_healthy_miss": round(float((hr_mask & answered & pred_h).sum() / n_hr), 4),
                "n_flagged_by_gate": int((pred_h & (p_dis >= t)).sum()),
                "top1_on_auto_answered": round(float((pred[answered] == gts[answered]).mean()), 4)
                if answered.any() else None,
            })
    return rows


def pick(rows):
    """val 上的两个候选：清零里最省人工的；复核预算≤5% 里最安全的。"""
    zero = [r for r in rows if r["hr_healthy_miss"] == 0.0]
    cheapest_zero = min(zero, key=lambda r: (r["review_rate"], r["top1_on_auto_answered"] or 0)) if zero else None
    b5 = [r for r in rows if r["review_rate"] <= 0.05]
    under5 = min(b5, key=lambda r: (r["hr_healthy_miss"], r["review_rate"])) if b5 else None
    return cheapest_zero, under5


def apply_policy(probs, gts, p_dis, classes, tau, t):
    """固定策略在目标集上的一次评测（不再扫参）。"""
    hy = [i for i, c in enumerate(classes) if c.endswith("___healthy")]
    hr = [i for i, c in enumerate(classes) if c in HIGH_RISK]
    pred, conf = probs.argmax(1), probs.max(1)
    hr_mask, pred_h = np.isin(gts, hr), np.isin(pred, hy)
    flag = pred_h & (p_dis >= t)
    answered = (conf >= tau) & ~flag
    n_hr = max(int(hr_mask.sum()), 1)
    return {
        "tau": tau, "gate_t": t,
        "n": int(len(gts)),
        "n_review": int(len(gts) - answered.sum()),
        "review_rate": round(float(1 - answered.mean()), 4),
        "hr_healthy_miss": round(float((hr_mask & answered & pred_h).sum() / n_hr), 4),
        "hr_healthy_miss_baseline": round(float((hr_mask & pred_h).sum() / n_hr), 4),
        "high_risk_caught_by_policy": int((hr_mask & ~answered).sum()),
        "top1": round(float((pred == gts).mean()), 4),
        "top1_on_auto_answered": round(float((pred[answered] == gts[answered]).mean()), 4)
        if answered.any() else None,
        "n_predicted_healthy": int(pred_h.sum()),
        "n_flagged_by_gate": int(flag.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens-ckpt", nargs="+", required=True)
    ap.add_argument("--probe-ckpt", nargs="+", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-gate", default="", help="把选中的门权重(含 τ*, t*)存成 .pt，供 app 直接加载")
    ap.add_argument("--save-gate-point", default="cheapest_zero_miss",
                  choices=["cheapest_zero_miss", "best_under_5pct_review"],
                  help="存进 .pt 的是哪个 val 选点；线上更常用的是 under-5%-review 点")
    ap.add_argument("--calibrated", type=int, default=1, help="1=用温度缩放后的概率做守门（与 app 一致）")
    ap.add_argument("--extra-policies", default="",
                    help="额外固定策略点(逗号分隔的 tau/t)，用于评测线上真实 Operating Point，如 0.78/0.81,0.78/1.0")
    args = ap.parse_args()

    classes = torch.load(args.ens_ckpt[0], map_location="cpu", weights_only=False)["classes"]
    tags = [os.path.basename(p) for p in args.ens_ckpt]

    def load_probs(split):
        key = os.path.join(args.cache_dir, f"{args.tag}_{split}_{'x'.join(tags)}.npy")
        if not os.path.exists(key):
            raise SystemExit(f"缺少概率缓存: {key}（先跑 eval_safety.py）")
        a = np.load(key)
        return a[:, :-1], a[:, -1].astype(int)

    val_probs, val_gts = load_probs("val")
    test_probs, test_gts = load_probs("test")

    T, val_nll = fit_temperature(val_probs, val_gts)
    if args.calibrated:
        v_sel, t_eval = apply_temperature(val_probs, T), apply_temperature(test_probs, T)
    else:
        v_sel, t_eval = val_probs, test_probs

    out = {"protocol": "pd_v3; 27类; TTA 224/288x翻转; τ 与 t 只在 val(1714) 上选; test(452) 单次评测",
           "selection_split": "val", "tag": args.tag, "ensemble": tags,
           "backbone": args.backbone, "temperature": T, "val_nll_after": round(val_nll, 4),
           "calibrated": bool(args.calibrated),
           "tau_grid": TAUS, "gate_t_grid": TGRID, "probes": []}

    lab = lambda arr: np.where([classes[i].endswith("___healthy") for i in arr], 1, 0)
    for pc in args.probe_ckpt:
        name = os.path.basename(pc)
        fkeys = {s: os.path.join(args.cache_dir, f"feat_{name}_{s}.npy") for s in ("train", "val", "test")}
        if not all(os.path.exists(p) for p in fkeys.values()):
            print(f"[skip] {name} 特征缓存不全: {fkeys}", flush=True)
            continue
        a = {s: np.load(p) for s, p in fkeys.items()}
        Xtr = torch.from_numpy(a["train"][:, :-1].astype("float32"))
        ytr = a["train"][:, -1].astype(int)
        yva, yte = a["val"][:, -1].astype(int), a["test"][:, -1].astype(int)
        gate = train_probe(Xtr, lab(ytr), Xtr.shape[1])
        mva, mte = binary_metrics(gate, torch.from_numpy(a["val"][:, :-1].astype("float32")), lab(yva)), \
                   binary_metrics(gate, torch.from_numpy(a["test"][:, :-1].astype("float32")), lab(yte))
        p_val, p_test = mva.pop("p_disease"), mte.pop("p_disease")
        mva["auc_healthy_vs_disease"] = round(float(roc_auc(lab(yva), p_val)), 4)

        rows_val = sweep(v_sel, val_gts, p_val, classes)
        cz, u5 = pick(rows_val)
        rec = {"probe_ckpt": name, "feat_dim": int(Xtr.shape[1]),
               "gate_on_val": mva, "gate_on_test": mte,
               "val_best_point": {"cheapest_zero_miss": cz, "best_under_5pct_review": u5},
               "test_at_val_selected": {
                   "cheapest_zero_miss": apply_policy(t_eval, test_gts, p_test, classes, **_pt(cz)),
                   "best_under_5pct_review": apply_policy(t_eval, test_gts, p_test, classes, **_pt(u5)),
               },
               "test_no_gate_tau_only": [
                   apply_policy(t_eval, test_gts, np.zeros(len(test_gts)), classes, tau, 1.0)
                   for tau in TAUS]}
        out["probes"].append(rec)
        if args.extra_policies:
            ops = []
            for spec in args.extra_policies.split(","):
                tau_s, t_s = spec.split("/")
                tau_f, t_f = float(tau_s), float(t_s)
                ops.append({"label": spec,
                            "val": apply_policy(v_sel, val_gts, p_val, classes, tau_f, t_f),
                            "test": apply_policy(t_eval, test_gts, p_test, classes, tau_f, t_f)})
            rec["operating_points"] = ops
        print(json.dumps({k: rec[k] for k in rec if k != "test_no_gate_tau_only"},
                         ensure_ascii=False, indent=2), flush=True)
        chosen = {"cheapest_zero_miss": cz, "best_under_5pct_review": u5}[args.save_gate_point]
        if args.save_gate and chosen:
            torch.save({"gate": gate.state_dict(), "feat_dim": int(Xtr.shape[1]),
                        "classes": ["disease", "healthy"], "tau": chosen["tau"],
                        "gate_t": chosen["gate_t"], "selected_on_point": args.save_gate_point,
                        "temperature": T, "selected_on": "val(1714)", "probe_ckpt": name},
                       args.save_gate)
            out["gate_saved"] = args.save_gate

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", args.out)


def _pt(point):
    """把网格点拆成 apply_policy 需要的 kwargs；None → 退化成不复核。"""
    if not point:
        return {"tau": 0.0, "t": 1.0}
    return {"tau": point["tau"], "t": point["gate_t"]}


if __name__ == "__main__":
    main()
