# -*- coding: utf-8 -*-
"""把训练机(torch 2.1 + 昇腾)产出的 ckpt 重存为可移植 CPU 格式。

踩到的坑：best_v7.pth / best_v3.pth 在云端 torch 2.1.0 能正常加载，但用
torch 2.12 本地加载直接 `RuntimeError: record size (37632 bytes) does not match
expected size (200704 bytes ...)`——zip 序列化里的 storage 长度记录在新版本被按
另一种口径解析。评委/队友在自己的 Windows/macOS 环境里 clone 下来会直接撞上，
Demo 的视觉链路整体哑掉，所以必须随仓提供**跨版本可读**的权重。

本脚本只做三件事：全部张量落到 CPU 且 contiguous → 只保留推理需要的字段 →
逐张量比对确保数值与原始 ckpt 完全一致（改格式不能改数字）。

用法：
  python model/export_portable.py --in model/checkpoints/best_v7.pth \
      --out model/checkpoints/best_v7_portable.pth
"""
import argparse, hashlib, json

import torch

KEEP = ("classes", "backbone", "tag", "protocol", "pd_val_acc", "val_acc",
        "test_acc", "train_record", "arch", "crops", "note")


def digest(sd):
    """按 (键, dtype, shape, 字节) 生成指纹——用于证明重存没改动任何数值。"""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    if not isinstance(sd, dict):
        raise SystemExit(f"{args.src} 里没有 state_dict")
    before = digest(sd)

    out = {"model": {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}}
    for key in KEEP:
        if key in ck:
            out[key] = ck[key]
    out["portable_from"] = args.src
    torch.save(out, args.dst)

    chk = torch.load(args.dst, map_location="cpu", weights_only=False)
    after = digest(chk["model"])
    rec = {"src": args.src, "dst": args.dst, "n_keys": len(out["model"]),
           "classes": len(out.get("classes") or []), "backbone": out.get("backbone"),
           "digest_before": before, "digest_after": after,
           "values_identical": before == after,
           "torch_version": torch.__version__}
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    if not rec["values_identical"]:
        raise SystemExit("重存后数值指纹变化 → 拒绝交付")


if __name__ == "__main__":
    main()
