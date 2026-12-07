# -*- coding: utf-8 -*-
"""筛选 PlantDoc 的 794 篇被引文献，定位「同协议（train 标签 + official split）分类基线」。

数据源：OpenAlex（免密钥，`filter=cites:W2989646980`），已拉全 794 条含摘要倒排索引。

三级筛选：
  L1 摘要必须提到 PlantDoc（排除只是参考文献里带过的）
  L2 摘要需含分类相关词（classification / accuracy / top-1）
  L3 摘要需含"用了 train 标签"或"official split"的迹象，并排除 UDA/few-shot/detection-only

对通过 L3 的候选，人工（本脚本输出清单）逐一判断。
"""
import json
import os
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, ".tmp_cite", "citing_all.json")
OUT = os.path.join(ROOT, "results", "plantdoc_citing_screen.json")


def abstract_of(r):
    inv = r.get("abstract_inverted_index")
    if not inv:
        return ""
    pos = {}
    for w, idxs in inv.items():
        for i in idxs:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


CLASS_WORDS = ("classification", "classifier", "classify", "top-1", "top1",
               "accuracy", "fine-tun", "fine tun", "transfer learning", "supervised")
EXCLUDE_WORDS = ("unsupervised domain adaptation", "uda ", "zero-shot", "few-shot",
                 "few shot", "object detection", "detection", "segmentation", "yolo",
                 "robotic", "robot", "weed", "spray", "drone", "uav")
PROTO_WORDS = ("train", "training set", "official", "split", "held-out", "hold-out")


def main():
    items = json.load(open(SRC, encoding="utf-8"))
    print("total citing works:", len(items), flush=True)

    l1, l2, l3 = [], [], []
    for r in items:
        ab = abstract_of(r).lower()
        title = (r.get("title") or "").lower()
        blob = title + " " + ab
        rec = {"doi": (r.get("doi") or "").replace("https://doi.org/", ""),
               "title": r.get("title") or "",
               "year": r.get("publication_year"),
               "cited_by": r.get("cited_by_count"),
               "has_abstract": bool(ab),
               "abstract_len": len(ab)}
        if "plantdoc" in blob:
            l1.append(rec)
            if any(w in ab for w in CLASS_WORDS):
                l2.append(rec)
                has_proto = any(w in ab for w in PROTO_WORDS)
                excluded = any(w in ab for w in EXCLUDE_WORDS)
                if has_proto and not excluded:
                    l3.append(rec)

    print("L1 提到 PlantDoc:", len(l1), flush=True)
    print("L2 且含分类相关词:", len(l2), flush=True)
    print("L3 且含 split/训练迹象、排除 UDA/few-shot/detection:", len(l3), flush=True)

    # 对 L2 按年份与引用数排序，输出可人工复核的清单
    l2_sorted = sorted(l2, key=lambda x: (-(x["cited_by"] or 0)))
    l3_sorted = sorted(l3, key=lambda x: (-(x["cited_by"] or 0)))

    rep = {"source": "OpenAlex filter=cites:W2989646980",
           "total_citing": len(items),
           "with_abstract": sum(1 for r in items if abstract_of(r)),
           "L1_mentions_plantdoc": len(l1),
           "L2_classification_words": len(l2),
           "L3_train_split_and_not_excluded": len(l3),
           "L3_candidates": l3_sorted,
           "L2_top50_by_citations": l2_sorted[:50]}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\n=== L3 候选（同协议最可能）===", flush=True)
    for c in l3_sorted[:40]:
        print("  [%s] c=%-4d %s" % (c["year"], c["cited_by"] or 0, c["title"][:82]))
        if c["doi"]:
            print("         %s" % c["doi"])
    print("\n=== L2 引用数前 25（含分类词但协议不明）===", flush=True)
    for c in l2_sorted[:25]:
        print("  [%s] c=%-4d %s" % (c["year"], c["cited_by"] or 0, c["title"][:82]))
        if c["doi"]:
            print("         %s" % c["doi"])
    print("\nwrote", OUT, flush=True)


if __name__ == "__main__":
    main()
