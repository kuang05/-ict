# -*- coding: utf-8 -*-
"""禾医 · 实验自动登记与选型系统（消除手动选择偏差）

原则：
  1. 模型选择只看验证集(PDval)，测试集(452)只对入选模型报告一次；
  2. 所有实验的参数/指标自动入册（results/experiment_registry.jsonl）；
  3. 自动生成对照表（results/experiment_summary.md），禁止手工挑选数字。

用法:
  python scripts/experiment_harness.py backfill   # 从已有 json 回填注册表
  python scripts/experiment_harness.py eval --tag v13 --ckpt best_v13.pth [--backbone ...] [--sizes 288,320]
  python scripts/experiment_harness.py summary    # 生成对照表并自动选型
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")
REGISTRY = os.path.join(RESULTS, "experiment_registry.jsonl")
SUMMARY = os.path.join(RESULTS, "experiment_summary.md")

# 实验元数据登记表（预注册：假设在结果前写定）
EXPERIMENTS = {
    "v3_npu": {"hypothesis": "基线复现（历史权重遗失后 NPU 重建）", "levers": "ResNet50@224, PV600/类+PD×3, 20ep"},
    "v3_hr": {"hypothesis": "代价敏感加权降低高危漏诊", "levers": "+高危加权×3"},
    "v4a": {"hypothesis": "实验室数据扩容有效", "levers": "PV 600→3000/类（×2.2）", "prediction": "增益<1pp"},
    "v4b": {"hypothesis": "补数据+加权双优", "levers": "v4a+高危加权×3", "prediction": "漏诊率下降"},
    "v5": {"hypothesis": "外部田间数据(Kaggle玉米)有效", "levers": "+田间1,880张"},
    "v6": {"hypothesis": "HF田间数据(test)有效", "levers": "+HF 1,976张"},
    "v7": {"hypothesis": "目标域数据存在规模阈值(≥2万突破)", "levers": "+HF train/valid 17,691 张（计21,627）", "prediction": "突破平台期"},
    "v8": {"hypothesis": "规模化后加权转为有效", "levers": "v7+高危加权×3", "prediction": "漏诊率下降"},
    "v10": {"hypothesis": "高分辨率提升细粒度区分", "levers": "224→288（同预算）", "prediction": "+1~3pp"},
    "v11": {"hypothesis": "更大容量提升精度", "levers": "ResNet101", "prediction": "+1pp"},
    "v12": {"hypothesis": "EMA+MixUp+40轮提升", "levers": "EMA0.999+MixUp0.2+40ep", "prediction": "≥71%"},
    "v13": {"hypothesis": "30类扩展+全部杠杆组合=世界级", "levers": "30类+224+EMA+MixUp+×1重复+40ep", "prediction": "70~73%"},
}


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def backfill():
    """从已有结果文件自动回填注册表"""
    os.makedirs(RESULTS, exist_ok=True)
    records = {}
    if os.path.exists(REGISTRY):
        with open(REGISTRY, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    records[r["tag"]] = r

    ev_map = {
        "v3_npu": "results/eval_test_best_v3_npu.json",
        "v4a": "results/eval_test_best_v4a.json",
        "v4b": "results/eval_test_best_v4b.json",
        "v5": "results/eval_test_best_v5.json",
        "v6": "results/eval_test_best_v6.json",
        "v7": "results/eval_test_best_v7.json",
        "v8": "results/eval_test_best_v8.json",
        "v10": "results/eval_test_best_v10.json",
        "v11": "results/eval_test_best_v11.json",
        "v12": "results/eval_test_best_v12.json",
        "v13": "results/eval_test_best_v13.json",
    }
    hr_map = {
        "v3_npu": "results/hr_v3_npu.json",
        "v7": "results/hr_v7.json",
        "v8": "results/hr_v8.json",
        "v11": "results/hr_v11.json",
        "v12": "results/hr_v12.json",
        "v13": "results/hr_v13.json",
    }
    train_map = {
        "v3_npu": "results/best_v3_train_record.json",
        "v3_hr": "results/best_v3_hr_train_record.json",
        "v4a": "results/best_v4a_train_record.json",
        "v4b": "results/best_v4b_train_record.json",
        "v7": "results/best_v7_train_record.json",
        "v8": "results/best_v8_train_record.json",
        "v11": "results/best_v11_train_record.json",
        "v12": "results/best_v12_train_record.json",
        "v13": "results/best_v13_train_record.json",
    }

    for tag, meta in EXPERIMENTS.items():
        rec = records.get(tag, {"tag": tag})
        rec.update({k: v for k, v in meta.items() if v})
        ev = load_json(os.path.join(ROOT, ev_map.get(tag, ""))) if ev_map.get(tag) else None
        if ev:
            rec["test_top1"] = ev.get("top1")
            rec["test_top3"] = ev.get("top3")
            rec["test_crop_acc"] = ev.get("crop_acc")
        hr = load_json(os.path.join(ROOT, hr_map.get(tag, ""))) if hr_map.get(tag) else None
        if hr:
            rec["hr_recall@1"] = hr.get("high_risk_recall@1")
            rec["hr_missed_as_healthy"] = hr.get("high_risk_missed_as_healthy")
        tr = load_json(os.path.join(ROOT, train_map.get(tag, ""))) if train_map.get(tag) else None
        if tr:
            rec["pdval"] = tr.get("best_pd_val_acc")
            rec["best_epoch"] = tr.get("best_epoch")
        records[tag] = rec

    with open(REGISTRY, "w", encoding="utf-8") as f:
        for tag in sorted(records):
            f.write(json.dumps(records[tag], ensure_ascii=False) + "\n")
    print(f"注册表回填完成: {len(records)} 条 -> {REGISTRY}")
    return records


def summary(records):
    """自动生成对照表 + 按 PDval 自动选型（测试集只对入选者解读）"""
    rows = []
    for tag, r in records.items():
        rows.append({
            "tag": tag,
            "pdval": r.get("pdval") or 0,
            "top1": r.get("test_top1"),
            "top3": r.get("test_top3"),
            "crop": r.get("test_crop_acc"),
            "hr_miss": r.get("hr_missed_as_healthy"),
            "levers": r.get("levers", ""),
            "hypothesis": r.get("hypothesis", ""),
        })
    # 选型: 仅按 PDval（验证集），测试列只作报告
    ranked = sorted(rows, key=lambda r: -r["pdval"])
    selected = ranked[0] if ranked else None

    lines = ["# 实验对照表（自动生成，禁止手改数字）", "",
             "| 排名 | 模型 | PDval(选择指标) | test top1(报告) | top3 | crop | 高危漏诊率 | 杠杆 |",
             "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        t1 = f"{r['top1']*100:.2f}%" if r["top1"] else "—"
        t3 = f"{r['top3']*100:.2f}%" if r["top3"] else "—"
        cr = f"{r['crop']*100:.2f}%" if r["crop"] else "—"
        hm = f"{r['hr_miss']*100:.2f}%" if r["hr_miss"] else "—"
        star = " ⭐入选" if i == 1 else ""
        lines.append(f"| {i} | **{r['tag']}**{star} | {r['pdval']*100:.2f}% | {t1} | {t3} | {cr} | {hm} | {r['levers']} |")
    lines += ["", f"**自动选型（仅依据 PDval）：`{selected['tag']}`**" if selected else "",
              "", "## 各实验假设与结果对照", ""]
    for r in ranked:
        pred = ""
        for tag, m in EXPERIMENTS.items():
            if m.get("prediction") and tag == r["tag"]:
                pred = f"（预注册预测: {m['prediction']}）"
        lines.append(f"- **{r['tag']}**: {r['hypothesis']} {pred}")
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"...\n完整表 -> {SUMMARY}")
    if selected:
        print(f"\n⭐ 自动选型: {selected['tag']} (PDval {selected['pdval']*100:.2f}%)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "backfill" or cmd == "summary":
        recs = backfill()
        if cmd == "summary":
            summary(recs)
    else:
        print("用法: backfill | summary")
