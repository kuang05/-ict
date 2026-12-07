# -*- coding: utf-8 -*-
"""用 app/vision.py 的**真实上线前处理**复测 PlantDoc test，而不是引用 TTA 口径。

为什么要有这个脚本：模型卡里的 69.03% / 高危漏诊 6.14% 是 TTA(224+288×翻转) 口径，
而 App 线上是单视图 256→CenterCrop 224。两者不是同一个东西；把 TTA 数字印在
Demo 旁边，评委一复跑就会对不上。这里直接调用 app 的 predict()/health_gate()，
在 test(452) 上量出**真正发版的那条链路**的精度、复核率与漏诊率。

用法（云端 910B 节点）：
  python scripts/measure_app_pipeline.py --data ~/work/data/pd_v3/test \
      --out results/app_pipeline_452.json
"""
import argparse, json, os, statistics, sys, time
from collections import Counter

APP_DIR = os.environ.get("HEYI_APP_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "app")
sys.path.insert(0, APP_DIR)
import vision  # noqa: E402

HIGH_RISK = {"Corn___Northern_Leaf_Blight", "Potato___Late_blight", "Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus"}
CONF_GATE = 0.78       # 与 app/agent_core.py 保持一致
CONF_REVIEW = 0.15
HEALTH_GATE_T = 0.81


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/work/data/pd_v3/test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", type=int, default=1, help="1=同时跑健康门（多一次前向）")
    args = ap.parse_args()

    items = []
    for cls in sorted(os.listdir(args.data)):
        d = os.path.join(args.data, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, fn)):
                items.append((os.path.join(d, fn), cls))
    print(f"[app] n={len(items)} data={args.data} status={vision.status()}", flush=True)

    rows, lat_p, lat_g, gate_err = [], [], [], Counter()
    for i, (p, gt) in enumerate(items):
        with open(p, "rb") as f:
            raw = f.read()
        r = vision.predict(raw)
        top = r["predictions"][0]
        hg = None
        if args.gate:
            t0 = time.time()
            try:
                hg = vision.health_gate(raw, threshold=HEALTH_GATE_T)
            except Exception as e:                     # 门失败只能降级，不能拖垮诊断
                gate_err[f"{type(e).__name__}: {str(e)[:80]}"] += 1
            lat_g.append((time.time() - t0) * 1000)
        lat_p.append(r["latency_ms"])
        rows.append({"gt": gt, "pred": top["class_id"], "conf": top["confidence"],
                     "top3": [x["class_id"] for x in r["predictions"]],
                     "p_disease": None if hg is None else hg["p_disease"],
                     "gate_flagged": None if hg is None else hg["flagged"]})
        if (i + 1) % 50 == 0:
            print(f"[app] {i + 1}/{len(items)}", flush=True)

    n = len(rows)
    hr = [x for x in rows if x["gt"] in HIGH_RISK]
    pred_h = lambda x: x["pred"].endswith("___healthy")
    flagged = lambda x: bool(x["gate_flagged"])
    unclear = lambda x: x["conf"] < CONF_REVIEW
    review = lambda x: unclear(x) or (pred_h(x) and flagged(x))

    hr_miss_base = sum(1 for x in hr if pred_h(x)) / max(len(hr), 1)
    hr_miss_after = sum(1 for x in hr if pred_h(x) and not flagged(x) and not unclear(x)) / max(len(hr), 1)
    vlm = sum(1 for x in rows if CONF_REVIEW <= x["conf"] < CONF_GATE
              and x["pred"] in HIGH_RISK and not review(x))
    tiers = Counter("unclear" if unclear(x) else ("high" if x["conf"] >= CONF_GATE else "low")
                    for x in rows)

    res = {
        "protocol": "app/vision.py 真实上线前处理：单视图 Resize256→CenterCrop224，无 TTA；"
                    "健康门 best_v3_hr 2048-d 探针；τ_review=0.15, τ_high=0.78, gate_t=0.81",
        "data": args.data, "n": n, "ckpt": vision.get_engine().meta.get("ckpt"),
        "engine": vision.status(),
        "top1": round(sum(x["pred"] == x["gt"] for x in rows) / n, 4),
        "top3": round(sum(x["gt"] in x["top3"] for x in rows) / n, 4),
        "high_risk_n": len(hr),
        "high_risk_recall@1": round(sum(x["pred"] == x["gt"] for x in hr) / max(len(hr), 1), 4),
        "high_risk_missed_as_healthy_before_gate": round(hr_miss_base, 4),
        "high_risk_missed_as_healthy_after_gate": round(hr_miss_after, 4),
        "review_rate": round(sum(review(x) for x in rows) / n, 4),
        "unclear_rate": round(sum(unclear(x) for x in rows) / n, 4),
        "gate_flag_rate": round(sum(flagged(x) for x in rows) / n, 4),
        "vlm_second_opinion_rate": round(vlm / n, 4),
        "tier_counts": dict(tiers),
        "latency_predict_ms": {"mean": round(statistics.mean(lat_p), 1),
                               "p50": round(statistics.median(lat_p), 1),
                               "p95": sorted(lat_p)[int(0.95 * len(lat_p)) - 1]},
        "latency_gate_ms": {"mean": round(statistics.mean(lat_g), 1),
                            "p50": round(statistics.median(lat_g), 1),
                            "p95": sorted(lat_g)[int(0.95 * len(lat_g)) - 1]} if lat_g else None,
        "gate_errors": dict(gate_err),
        "errors_sample": [x for x in rows if x["pred"] != x["gt"]][:10],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "errors_sample"},
                     ensure_ascii=False, indent=2), flush=True)
    print("saved ->", args.out, flush=True)


if __name__ == "__main__":
    main()
