# -*- coding: utf-8 -*-
"""置信度校准: 健康类误报(0/40) vs 病害类召回 的门槛权衡实测
输出: 校准曲线 + 推荐阈值 + 分裂验证(校准半/报告半)"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import vision  # noqa: E402

LABEL_MAP = {"Blight": "Corn___Northern_Leaf_Blight", "Common_Rust": "Corn___Common_rust",
             "Gray_Leaf_Spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Healthy": "Corn___healthy"}
INT2NAME = {0: "Blight", 1: "Common_Rust", 2: "Gray_Leaf_Spot", 3: "Healthy"}
PARQUET = os.path.join(ROOT, "data", "field_validation_corn", "train.parquet")

def main():
    import pyarrow.parquet as pq
    t = pq.read_table(PARQUET, columns=["image", "label"])
    rows = t.to_pylist()
    recs = []   # (gt_is_healthy, pred_class, conf)
    for r in rows:
        lab = INT2NAME.get(r["label"])
        gt = LABEL_MAP.get(lab)
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        pr = vision.predict(b)
        recs.append({"healthy": gt == "Corn___healthy", "gt": gt,
                     "pred": pr["predictions"][0]["class_id"],
                     "conf": pr["predictions"][0]["confidence"]})
    print(f"总样本: {len(recs)} (健康{sum(1 for r in recs if r['healthy'])})")
    # 分裂: 每类前一半校准, 后一半报告
    cal, rep = [], []
    by_key = {}
    for r in recs:
        by_key.setdefault(r["gt"], []).append(r)
    for k, rs in by_key.items():
        half = len(rs) // 2
        cal.extend(rs[:half]); rep.extend(rs[half:])
    print(f"校准集={len(cal)} 报告集={len(rep)}")

    def fp_fn(dataset, t):
        fp = sum(1 for r in dataset if r["healthy"] and r["conf"] >= t)          # 健康误判为病
        unclear_disease = sum(1 for r in dataset if not r["healthy"] and r["conf"] < t)
        disease_ok = sum(1 for r in dataset if not r["healthy"] and r["conf"] >= t
                         and r["pred"] == r["gt"])
        n_dis = sum(1 for r in dataset if not r["healthy"])
        return fp, disease_ok, unclear_disease, n_dis

    print(f"{'阈值':>6} {'健康误报(校准)':>14} {'病害召回(校准)':>14} {'健康误报(报告)':>14} {'病害召回(报告)':>14}")
    for t100 in range(50, 100, 5):
        t = t100 / 100
        fp_c = sum(1 for r in cal if r["healthy"] and r["conf"] >= t)
        rec_c = sum(1 for r in cal if not r["healthy"] and r["conf"] >= t and r["pred"] == r["gt"])
        n_dis_c = sum(1 for r in cal if not r["healthy"])
        fp_r = sum(1 for r in rep if r["healthy"] and r["conf"] >= t)
        rec_r = sum(1 for r in rep if not r["healthy"] and r["conf"] >= t and r["pred"] == r["gt"])
        n_dis_r = sum(1 for r in rep if not r["healthy"])
        print(f"{t:>6.2f} {fp_c:>10}/{sum(1 for r in cal if r['healthy'])} {rec_c:>8}/{n_dis_c} "
              f"{fp_r:>10}/{sum(1 for r in rep if r['healthy'])} {rec_r:>8}/{n_dis_r}")
    json.dump(recs, open(os.path.join(ROOT, "docs", "confidence_calibration_raw.json"), "w",
                         encoding="utf-8"), ensure_ascii=False)

if __name__ == "__main__":
    main()
