#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 new/ 打包为**自包含**参赛交付 zip。

用法:
    python scripts/make_delivery.py [输出目录]     # 默认输出到 ../dist/

设计原则:
1. **fail-fast**：交付必需权重（被 gitignore 但功能必需）缺失时直接退出 1，
   绝不产出残缺包——避免"交上去跑不起来"。
2. 排除 .git / __pycache__ / .pytest_cache / models/ 与大数据集 data/，
   只保留 data/demo_images、data/knowledge（demo 与测试需要，体积小）。
3. 大权重(>5MB)用 ZIP_STORED 直存，压缩只对文本生效，打包快且不虚增。
"""
import datetime
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(ROOT), "dist")

REQUIRED = [
    "model/checkpoints/best_v7_portable.pt",  # 默认主识别底座（CKPT_CHAIN 首选）
    "model/checkpoints/best_v3_hr.pth",       # 两个门的探针骨干（硬绑定，禁止替换）
    "model/checkpoints/health_gate_v3hr.pt",  # 健康门探针（val AUC 0.9845）
    "model/checkpoints/corn_gate.pt",         # 玉米门探针
]
OPTIONAL = [
    "model/checkpoints/best_v7.pth",
    "model/checkpoints/best_v3_portable.pt",
    "model/checkpoints/best_v3.pth",
    "model/deploy/best_v3_Ascend310B4.om",
]
PRUNE_DIRS = {".git", "__pycache__", ".pytest_cache", "models", "dist", "node_modules",
              "cache"}                                   # cache = torch_npu 算子缓存，非交付物
KEEP_IN_DATA = {"demo_images", "knowledge"}   # data/ 里只保留这两个小子目录
SKIP_FILES = {"records.jsonl", ".DS_Store"}
# 交付不需要的历代权重：只是训练脚本的产物，运行时不被引用（排除以缩小包体）
EXCLUDE_REL = {
    "model/checkpoints/best_fieldhealthy.pth",
    "model/checkpoints/best_unified.pth",
}
# 顶层白名单：只收这些条目。任何游离脚本/日志/软链/缓存都不会进包（防"云端漂移产物"混入）。
INCLUDE_TOP = {
    "README.md", "MODEL_CARD.md", "CHANGELOG.md", "REPRODUCE.md",
    "DATA_SOURCES.md", "LICENSE", "requirements-dev.txt", ".gitignore",
    ".github", "app", "agentarts", "docs", "evaluation", "model",
    "retrieval", "results", "scripts", "tests", "data",
}
ZIP_PREFIX = "new"


def fail(msg):
    print("[FAIL] " + msg)
    return 1


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(ROOT, f))]
    if missing:
        print("[FAIL] 交付必需权重缺失，已中止（不会产出残缺包）：")
        for f in missing:
            print("   - " + f)
        return 1
    for f in OPTIONAL:
        if not os.path.isfile(os.path.join(ROOT, f)):
            print("[warn] 可选资产缺失（不影响运行，回退链少一环）：" + f)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out = os.path.join(OUT_DIR, "heyi_%s.zip" % stamp)

    n_files, total, skipped = 0, 0, []
    with zipfile.ZipFile(out, "w") as z:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            rel = os.path.relpath(dirpath, ROOT).replace("\\", "/")
            if rel == ".":
                dirnames[:] = [d for d in dirnames if d in INCLUDE_TOP]
            elif rel == "data":
                dirnames[:] = [d for d in dirnames if d in KEEP_IN_DATA]
            else:
                dirnames[:] = [d for d in dirnames if d not in PRUNE_DIRS]
            for fn in filenames:
                if fn in SKIP_FILES:
                    continue
                full = os.path.join(dirpath, fn)
                if not os.path.isfile(full) or os.path.islink(full):
                    continue                      # 不跟随软链（避免把 he-yi 的 best_v11.pth 打进来）
                r = os.path.relpath(full, ROOT).replace("\\", "/")
                if r.split("/")[0] not in INCLUDE_TOP or r in EXCLUDE_REL:
                    skipped.append(r)
                    continue
                sz = os.path.getsize(full)
                # 大文件直存（不压缩）：快，且对 .pth/.zip 等本就没收益
                z.write(full, os.path.join(ZIP_PREFIX, r),
                        compress_type=zipfile.ZIP_STORED if sz > 5 * 1024 * 1024
                        else zipfile.ZIP_DEFLATED)
                n_files += 1
                total += sz

    print("[OK] " + out)
    print("     %d 个文件, %.1f MB" % (n_files, total / 1048576.0))
    if skipped:
        uniq = sorted(set(skipped))
        print("     已排除 %d 个非交付文件（漂移产物/软链/历代权重）：%s%s"
              % (len(skipped), ", ".join(uniq[:6]), " ..." if len(uniq) > 6 else ""))
    print("     解压即为完整交付: pip install -r new/app/requirements.txt && python new/app/main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
