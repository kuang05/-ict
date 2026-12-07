# -*- coding: utf-8 -*-
from __future__ import annotations
"""复诊时序对比（疗效验证）—— 与 he-yi 仓库 agent/followup.py 同源逻辑。
同一叶片两次拍照 → 病害信号变化率 → 改善/恶化/稳定 + 建议。全确定性，不经大模型。
"""
DISEASE_KEYS = ("dark_pct", "rust_pct", "mildew_pct", "yellow_pct")
THRESH = 0.20


def _signal(f: dict) -> float:
    f = f or {}
    return sum(float(f.get(k, 0) or 0) for k in DISEASE_KEYS)


def compare(before_feat: dict, after_feat: dict, before_pred: dict | None = None,
            after_pred: dict | None = None) -> dict:
    sb, sa = _signal(before_feat), _signal(after_feat)
    rel = 0.0 if sb <= 1e-6 else (sa - sb) / sb
    pb = (before_pred or {}).get("top") or {}
    pa = (after_pred or {}).get("top") or {}
    cls_b, cls_a = pb.get("class_id") or pb.get("class_name"), pa.get("class_id") or pa.get("class_name")
    changed = bool(cls_b and cls_a and cls_b != cls_a)

    if rel <= -THRESH:
        verdict, label = "improved", "改善"
    elif rel >= THRESH:
        verdict, label = "worsened", "恶化"
    else:
        verdict, label = "stable", "稳定"

    if changed:
        advice = (f"⚠ 两次识别结果不同（{cls_b} → {cls_a}），可能是拍摄部位/角度不同或病情变化。"
                  "建议重拍同一叶片正反面，或联系当地植保站复核后再决定用药。")
    elif verdict == "improved":
        advice = (f"病斑信号下降 {abs(rel)*100:.0f}%，处置有效。继续当前方案，保持通风降湿；"
                  "2 周后再复诊一次确认巩固。")
    elif verdict == "worsened":
        advice = (f"病斑信号上升 {rel*100:.0f}%，处置未奏效或在扩散。建议立即联系当地植保站，"
                  "必要时隔离病株；连续用药 2 次无改善应考虑换药。")
    else:
        advice = ("病斑信号无明显变化（±20% 内）。若已用药 5~7 天仍无改善，"
                  "建议联系植保站评估是否换药或调整浓度。")

    return {"verdict": verdict, "verdict_cn": label,
            "signal_before": round(sb, 2), "signal_after": round(sa, 2),
            "change_pct": round(rel * 100, 1),
            "class_before": cls_b, "class_after": cls_a, "class_changed": changed,
            "features_before": before_feat, "features_after": after_feat,
            "advice": advice,
            "note": "信号=暗斑+锈斑+霉层+黄化占比之和；阈值 ±20%；确定性计算、不经大模型"}
