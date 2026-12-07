# -*- coding: utf-8 -*-
"""检索质量评测: Recall@3 与 MRR（对照 GitHub 同类工作 agri-rag-agent 的 Hybrid Recall@3=1.000 / MRR=0.944）
用法: cd evaluation && python eval_retrieval.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT := os.path.join(HERE, ".."), "app"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))
from knowledge_base import KB  # noqa: E402
from hybrid_kb import SEMANTIC_RRF_WEIGHT  # noqa: E402

# 30条标注检索用例: (查询, 期望类)
CASES = [
    ("番茄叶片背面有紫灰色霉层怎么办", "Tomato___Leaf_Mold"),
    ("番茄叶上深褐色同心轮纹病斑", "Tomato___Early_blight"),
    ("番茄叶尖水浸状暗绿斑叶背白霉轮", "Tomato___Late_blight"),
    ("番茄新叶卷曲黄化变厚植株矮化", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
    ("番茄叶片黄绿相间花叶皱缩", "Tomato___Tomato_mosaic_virus"),
    ("番茄叶背灰紫色绒状霉层大棚蔓延", "Tomato___Leaf_Mold"),
    ("番茄叶上褐色病斑同心轮纹易穿孔", "Tomato___Target_Spot"),
    ("番茄叶密布针尖黄白点叶背红虫丝网", "Tomato___Spider_mites Two-spotted_spider_mite"),
    ("番茄下部叶灰白小圆点像鱼目", "Tomato___Septoria_leaf_spot"),
    ("番茄茎叶黑褐色条斑暴发", "Tomato___Late_blight"),
    ("苹果叶正面橄榄绿绒毯状霉斑", "Apple___Apple_scab"),
    ("苹果叶蛙眼状轮纹斑边缘紫黑", "Apple___Black_rot"),
    ("苹果叶背隆起丛生黄褐毛状物", "Apple___Cedar_apple_rust"),
    ("葡萄果软腐皱缩黑色僵果", "Grape___Black_rot"),
    ("葡萄叶黄白条纹褪绿边缘坏死", "Grape___Esca_(Black_Measles)"),
    ("葡萄叶褐色不规则斑早期落叶", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"),
    ("玉米叶灰褐色矩形条斑沿叶脉", "Corn___Cercospora_leaf_spot Gray_leaf_spot"),
    ("玉米叶两面散生肉桂色孢子堆", "Corn___Common_rust"),
    ("玉米长梭形大斑黑灰霉层", "Corn___Northern_Leaf_Blight"),
    ("柑橘红鼻子果实斑驳黄化", "Orange___Haunglongbing_(Citrus_greening)"),
    ("桃叶紫褐斑点脱落成穿孔", "Peach___Bacterial_spot"),
    ("辣椒叶水浸小点变褐疮痂状", "Pepper,_bell___Bacterial_spot"),
    ("马铃薯叶同心轮纹靶斑黄晕", "Potato___Early_blight"),
    ("马铃薯叶水浸暗绿斑叶背白霉轮", "Potato___Late_blight"),
    ("南瓜叶面白色粉状霉斑连片", "Squash___Powdery_mildew"),
    ("草莓叶紫红不规则斑块叶缘焦枯", "Strawberry___Leaf_scorch"),
    ("樱桃叶面白色粉状霉斑", "Cherry___Powdery_mildew"),
    ("番茄叶缘向上卷曲杯状变厚变脆", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
    ("玉米叶背白色霉轮三天毁田", "Corn___Northern_Leaf_Blight"),
    ("番茄果蒂凹陷黑褐色轮纹斑", "Tomato___Early_blight"),
]

def main():
    kb = KB()
    hits3 = 0
    rr_sum = 0.0
    rows = []
    for q, expect in CASES:
        hits = [h["class_id"] for h in kb.search(q, topk=3)]
        if expect in hits:
            hits3 += 1
            rank = hits.index(expect) + 1
            rr_sum += 1.0 / rank
            rows.append(f"[HIT r{rank}] {q} -> {hits}")
        else:
            rows.append(f"[MISS  ] {q} -> {hits} (expect {expect})")
    n = len(CASES)
    # 证据自描述: 语义通道是否真加载 + 本次生效的 RRF 权重, 随证据 JSON 一起落盘。
    # 没有这两个字段, "汇总 MRR 与明细/运行环境矛盾" 时无法自证通道配置。
    report = {
        "n_cases": n,
        "recall@3": round(hits3 / n, 4),
        "MRR": round(rr_sum / n, 4),
        "semantic_channel": getattr(kb, "_sem", None) is not None,
        "semantic_rrf_weight": SEMANTIC_RRF_WEIGHT,
        "benchmark_ref": "agri-rag-agent: Hybrid Recall@3=1.000, MRR=0.944 (30条标注用例)",
    }
    print("\n".join(rows))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    json.dump({"cases": rows, **report},
              open(os.path.join(HERE, "retrieval_eval_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
