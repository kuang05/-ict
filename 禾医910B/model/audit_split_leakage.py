# -*- coding: utf-8 -*-
"""数据划分泄漏审计：train/val/test 三方逐文件哈希求交。

背景：pd_v2 曾有 8 张 test 图同时出现在 train/val（3 train + 5 val，其中 5 张是高危 TYLCV），
导致"69.03% 含泄漏"的口径问题。pd_v3 已重建，本脚本是可复跑的独立证据。
用法: python model/audit_split_leakage.py --data /path/pd_v3 [--out results/split_leakage_audit.json]
"""
import argparse, hashlib, json, os, sys


def hashes(root):
    out = {}
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            out.setdefault(h, []).append(f"{cls}/{f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
    ap.add_argument("--out", default="/home/ma-user/work/new/results/split_leakage_audit.json")
    a = ap.parse_args()

    splits = {}
    for s in ("train", "val", "test"):
        p = os.path.join(a.data, s)
        if os.path.isdir(p):
            splits[s] = hashes(p)
    keys = list(splits)

    report = {"data_root": a.data, "splits": {k: len(v) for k, v in splits.items()},
              "pairwise_overlap": {}, "leaked_files": {}}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            x, y = keys[i], keys[j]
            inter = set(splits[x]) & set(splits[y])
            report["pairwise_overlap"][f"{x}∩{y}"] = len(inter)
            if inter:
                report["leaked_files"][f"{x}∩{y}"] = sorted(
                    (splits[x][h] + splits[y][h]) for h in inter)[:50]
    report["clean"] = all(v == 0 for v in report["pairwise_overlap"].values())

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(report, open(a.out, "w"), ensure_ascii=False, indent=2)
        print("wrote", a.out)
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())
