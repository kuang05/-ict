# -*- coding: utf-8 -*-
"""自检 `model/ingest_field_data.py` 的管线（不碰卡、不加载权重）。

仓库里写着"一手田间数据接入管线已就位，只缺数据"。今晚已经两次发现"已就位"的脚本其实没跑过
（`vitmix_mlphead` 的构造器签名、u4mix 的 stub json），所以这条也先跑一遍再声称可用。
`eng.predict()` 那一环需要真模型（要占卡），这里用桩替掉——**桩只替代模型输出**，
目录校验、中文 label_map、逐字节重复检查、指标计算、落盘全部走真代码，
而且断言的是**精确数值**（不是"跑通了"），否则测不出列错位这类 bug。

跑法（CPU，秒级）：python scripts/selftest_ingest_field_data.py
"""
import io
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "model"), os.path.join(ROOT, "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

TMP = os.path.join(ROOT, "results", "_selftest_field")
REF = os.path.join(ROOT, "results", "_selftest_ref")
OUT = os.path.join(ROOT, "results", "_selftest_field_eval.json")
RAW_DIRS = ["Tomato___Late_blight", "Tomato___healthy", u"马铃薯晚疫病"]
MAP = {u"马铃薯晚疫病": "Potato___Late_blight"}
NPER = 4

TRUTH = []          # 按 dataset 顺序展开的真实标签（中文目录已映射）
TYPES = set()       # 引擎实际收到的 blob 类型


def mkimg(p, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray((rng.random((48, 48, 3)) * 255).astype("uint8")).save(p, "JPEG")


def build():
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(REF, ignore_errors=True)
    os.makedirs(TMP); os.makedirs(REF)
    io.open(os.path.join(TMP, "label_map.json"), "w", encoding="utf-8").write(
        json.dumps(MAP, ensure_ascii=False))
    made = []
    for ci, cls in enumerate(sorted(RAW_DIRS)):          # FieldSet 用 sorted(os.listdir)
        d = os.path.join(TMP, cls)
        os.makedirs(d)
        for j in range(NPER):
            p = os.path.join(d, "img%d.jpg" % j)
            mkimg(p, 100 + ci * 10 + j)
            made.append(p)
            TRUTH.append(MAP.get(cls, cls))
    shutil.copyfile(made[0], os.path.join(REF, "dup.jpg"))   # 逐字节重复的那一张
    mkimg(os.path.join(REF, "other.jpg"), 999)
    return made


class StubEngine(object):
    """第 k 次调用：k%4==0 时把**病害**判成 healthy（制造漏诊），其余判对；k%7==0 打 OOD 标记。
    这样期望值可以手算，断言才有意义。"""
    def __init__(self):
        self.k = -1

    def predict(self, blob, topk=3):
        self.k += 1
        k = self.k
        TYPES.add(type(blob).__name__)
        truth = TRUTH[k]
        is_dis = not truth.endswith("___healthy")
        pred = "Tomato___healthy" if (is_dis and k % 4 == 0) else truth
        return {"predictions": [{"class_id": pred, "confidence": 0.42 + (k % 50) / 100.0},
                                {"class_id": "Tomato___Early_blight", "confidence": 0.2},
                                {"class_id": "Potato___Early_blight", "confidence": 0.1}],
                "ood": {"max_center_sim": 0.11 if k % 7 == 0 else 0.66,
                        "unknown": bool(k % 7 == 0)}}


def expect():
    dis = [i for i, t in enumerate(TRUTH) if not t.endswith("___healthy")]
    miss = [i for i in dis if i % 4 == 0]
    correct = len(TRUTH) - len(miss)
    return {"n": len(TRUTH), "top1": round(correct / len(TRUTH), 4),
            "high_risk_n": len(dis), "missed": round(len(miss) / len(dis), 4),
            "recall": round((len(dis) - len(miss)) / len(dis), 4),
            "ood": sum(1 for i in range(len(TRUTH)) if i % 7 == 0)}


def main():
    made = build()
    if os.path.exists(OUT):
        os.remove(OUT)
    import vision
    vision.get_engine = lambda *a, **k: StubEngine()
    sys.argv = ["ingest_field_data.py", "--root", TMP, "--reference", REF, "--out", OUT]
    import ingest_field_data as ing
    ing.main()

    d = json.load(io.open(OUT, encoding="utf-8"))
    e = expect()
    checks = [
        ("n=%d（中文目录经 label_map 入池）" % e["n"], d.get("n") == e["n"]),
        ("blob 真的按 bytes 传给引擎（default_collate 没把它拆成一堆 int）：%s" % sorted(TYPES),
         TYPES == {"bytes"}),
        ("逐字节重复被查出（1 张）",
         (d.get("duplicate_with_reference") or {}).get("n_dup") == 1),
        ("top1 = %.4f（手算一致）" % e["top1"], abs(d.get("top1", -1) - e["top1"]) < 1e-9),
        ("高危数 n=%d（晚疫/病毒类）" % e["high_risk_n"], d.get("high_risk_n") == e["high_risk_n"]),
        ("高危判成健康率 = %.4f" % e["missed"],
         d.get("high_risk_missed_as_healthy") == e["missed"]),
        ("高危召回 = %.4f" % e["recall"], d.get("high_risk_recall") == e["recall"]),
        ("top1 有 Wilson CI 且 n=12 时区间很宽（不许只报点估计）",
         isinstance(d.get("top1_ci95"), list) and d["top1_ci95"][1] - d["top1_ci95"][0] > 0.15),
        ("OOD 计数 = %d" % e["ood"], d.get("ood_flagged") == e["ood"]),
        ("per_class 覆盖 3 个映射后的类", len(d.get("per_class") or {}) == 3),
    ]
    ok = all(v for _, v in checks)
    print("\n=== ingest_field_data 自检 ===", flush=True)
    for nm, v in checks:
        print(("  PASS  " if v else "  FAIL  ") + nm, flush=True)
    print("报告关键字段:", json.dumps({k: d.get(k) for k in
          ("n", "top1", "top1_ci95", "high_risk_n", "high_risk_missed_as_healthy",
           "ood_flagged", "skipped_labels")}, ensure_ascii=False), flush=True)
    shutil.rmtree(TMP, ignore_errors=True); shutil.rmtree(REF, ignore_errors=True)
    if os.path.exists(OUT):
        os.remove(OUT)
    print("结论：%s" % ("管线除 eng.predict 内部（需真卡）外全部实测通过" if ok
                        else "有环节不通——不许再对外说'已就位'"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
