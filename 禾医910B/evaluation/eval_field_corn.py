# -*- coding: utf-8 -*-
"""
跨打包一致性验证: AgML corn (PlantDoc 衍生重打包, 4类/4188图) → v3_hr CPU 推理
==============================================================================
协议定位(诚实声明): AgML corn 引用 PlantDoc 论文, 与 v3_hr 训练语料同源;
本验证证明"部署模型在第三方打包管线下的端到端可用性",
NOT 独立泛化测试(独立泛化见 PlantDoc test 66.59%)。
抽样: 每类最多 40 张, 固定种子。
"""
import json, os, sys, random
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import vision  # noqa: E402

PARQUET = os.path.join(ROOT, "data", "field_validation_corn", "train.parquet")
OUT = os.path.join(ROOT, "docs", "field_validation_corn_result.json")

LABEL_MAP = {
    "Blight": "Corn___Northern_Leaf_Blight",
    "Common_Rust": "Corn___Common_rust",
    "Gray_Leaf_Spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Healthy": "Corn___healthy",
}

def main():
    t = pq.read_table(PARQUET, columns=["image", "label"])
    rows = t.to_pylist()
    INT2NAME = {0: "Blight", 1: "Common_Rust", 2: "Gray_Leaf_Spot", 3: "Healthy"}
    random.seed(42)
    per_class_cap = 40
    picked = {}
    for r in rows:
        lab = INT2NAME.get(r["label"])
        if lab is None:
            continue
        picked.setdefault(lab, []).append(r)
    sel = []
    for lab, rs in picked.items():
        random.shuffle(rs)
        sel.extend((lab, r) for r in rs[:per_class_cap])
    print(f"抽样: {len(sel)} 张 (每类≤{per_class_cap})")

    vision.get_engine()   # 预热引擎（原误存到未用变量 eng，保留加载副作用）
    correct = n = 0
    correct_gate = 0
    per_class = {}
    for lab, r in sel:
        img_bytes = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        pr = vision.predict(img_bytes)
        pred_cls = pr["predictions"][0]["class_id"]
        gt = LABEL_MAP[lab]
        # 含玉米健康门的完整链路（与 app/agent_core.image_diagnose 的兜底逻辑一致）
        pred_gate = pred_cls
        if pred_cls.startswith("Corn___"):
            g = vision.corn_gate(img_bytes)
            if g["healthy"] and g["confidence"] >= 0.90:
                pred_gate = "Corn___healthy"
        ok = pred_cls == gt
        ok_gate = pred_gate == gt
        correct += ok; correct_gate += ok_gate; n += 1
        d = per_class.setdefault(gt, [0, 0, 0]); d[0] += ok; d[1] += ok_gate; d[2] += 1
    acc = round(correct / max(n, 1), 4)
    acc_gate = round(correct_gate / max(n, 1), 4)
    per_class_out = {k: {"acc": round(a / c, 4), "acc_with_gate": round(b / c, 4), "n": c}
                     for k, (a, b, c) in sorted(per_class.items())}
    result = {
        "protocol": "AgML corn (PlantDoc-derived repack) → v3_hr CPU inference, 每类≤40张",
        "positioning": "跨打包一致性验证(同源语料), NOT 独立泛化",
        "n": n, "top1": acc, "top1_with_corn_gate": acc_gate, "per_class": per_class_out,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, ensure_ascii=False))
    for k, v in per_class_out.items():
        print(f"  {k:52s} 裸{v['acc']*100:5.1f}%  含门{v['acc_with_gate']*100:5.1f}%  n={v['n']}")
    json.dump(result, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", OUT)

if __name__ == "__main__":
    main()
