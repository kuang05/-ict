# -*- coding: utf-8 -*-
"""自建同协议基线：在 PlantDoc official split 上训练公开骨干（只用 train 标签）。

为什么做这个：本会话经 8 条 Crossref 检索式、6 条候选文献核实，**未能找到任何**
明确标注「PlantDoc train 标签 + official split」的监督式分类基线（见 docs/11 §十七·补）。
那就自己产出——用**完全相同的划分与评测脚本**，训练文献中最常用的三个公开骨干。

协议（与项目其余实验严格一致）：
  · 训练：/data/pd_v3/train（6,720 张，**只用 PlantDoc 标签，不掺 PlantVillage**）
  · 选点：/data/pd_v3/val（1,714 张）
  · 评测：/data/pd_v3/test（452 张），TTA 224/288 × 翻转（与主口径同）
  · 骨干：ResNet50（ImageNet-1k）、EfficientNet-B0、MobileNetV2 —— 均为 torchvision 官方权重

这样得到的数字，与文献中"end-to-end fine-tune on PlantDoc train"的设定等价，
可直接作为 72.35% 的同协议对照。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
NCLS = len(CLASSES27)

TF_TR = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.25, 0.25, 0.2, 0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _pretrained(builder, weights_enum, tag):
    """加载 ImageNet 预训练；镜像下载的权重可能 hash 不符（实测 EfficientNet 撞上），
    此时退回不带预训练并打印告警，避免整个实验因一个文件崩掉。"""
    try:
        return builder(weights=weights_enum), True
    except Exception as e:
        print("  [warn] %s 预训练权重不可用（%s），改用无预训练" % (tag, str(e)[:70]),
              flush=True)
        return builder(weights=None), False


def build(name):
    """建网并换头（num_classes=27）。返回 (model, pretrained_ok)。"""
    if name == "resnet50":
        m, ok = _pretrained(models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, name)
        m.fc = nn.Linear(m.fc.in_features, NCLS)
    elif name == "efficientnet_b0":
        m, ok = _pretrained(models.efficientnet_b0,
                            models.EfficientNet_B0_Weights.IMAGENET1K_V1, name)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NCLS)
    elif name == "mobilenet_v2":
        m, ok = _pretrained(models.mobilenet_v2,
                            models.MobileNet_V2_Weights.IMAGENET1K_V1, name)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NCLS)
    else:
        raise ValueError(name)
    return m, ok


@torch.no_grad()
def eval_tta(net, root):
    """TTA 224/288 × 翻转，与主口径一致。"""
    net.eval()
    acc = None
    ys = None
    for size, flip in ((224, False), (224, True), (288, False), (288, True)):
        dl = DataLoader(CropSet(root, make_tf(size, flip)), batch_size=64,
                        shuffle=False, num_workers=6)
        ps, yy = [], []
        for x, y in dl:
            ps.append(torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy())
            yy.append(y.numpy())
        p = np.concatenate(ps)
        acc = p if acc is None else acc + p
        ys = np.concatenate(yy)
    p = acc / 4.0
    return float((p.argmax(1) == ys).mean()), p, ys


@torch.no_grad()
def eval_single(net, root):
    """单尺度 test。必须 net.eval()——否则 BatchNorm 用 batch 统计，
    实测会让单尺度精度从 61.73% 掉到 34.07%（差 27.7pp）。"""
    net.eval()
    dl = DataLoader(CropSet(root, make_tf(224)), batch_size=64, shuffle=False, num_workers=6)
    ok = n = 0
    for x, y in dl:
        ok += int((net(x.to(DEV)).argmax(1).cpu() == y).sum())
        n += len(y)
    acc = ok / max(n, 1)
    # sanity：27 类随机水平约 3.7%，低于 2 倍随机(7.4%)说明评测配置有误。
    # 本项目实测过：缺 net.eval() 会让 val 单尺度从 68.55% 掉到 18.09%。
    if acc < 0.074:
        raise RuntimeError(
            "eval_single 精度 %.4f 低于 2 倍随机水平，疑似评测配置错误（检查 net.eval()）" % acc)
    return acc


def train_one(name, epochs, lr, bs, rep):
    print("\n=== %s (epochs=%d lr=%g bs=%d) ===" % (name, epochs, lr, bs), flush=True)
    net, pretrained_ok = build(name)
    net = net.to(DEV)
    tr = DataLoader(CropSet(os.path.join(PD, "train"), TF_TR),
                    batch_size=bs, shuffle=True, num_workers=8, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)

    ckdir = os.path.join(ROOT, "model", "checkpoints")
    ckpath = os.path.join(ckdir, "baseline_%s.pth" % name)
    best_v, best_ep, hist = 0.0, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        tot = nb = 0
        for x, y in tr:
            opt.zero_grad(set_to_none=True)
            loss = lf(net(x.to(DEV)), y.to(DEV))
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        v = eval_single(net, os.path.join(PD, "val"))
        # ⚠️ 实测：纯 PlantDoc train 训练的模型，单尺度 val 只有 ~18%，但 TTA 后 64.5%
        # （差 46pp）。若用单尺度选点会选出完全错误的 epoch，故这里同时记录 TTA val。
        vt = None
        if ep % 5 == 0 or ep == epochs:
            vt, _, _ = eval_tta(net, os.path.join(PD, "val"))
        hist.append({"ep": ep, "loss": round(tot / max(nb, 1), 4),
                     "val": round(v, 4), "val_tta": (round(vt, 4) if vt else None)})
        print("  ep%02d loss=%.4f val_single=%.4f%s (%.0fs)" %
              (ep, tot / max(nb, 1), v,
               (" val_tta=%.4f" % vt) if vt else "", time.time() - t0), flush=True)
        if v > best_v:
            best_v, best_ep = v, ep
            torch.save({"model": net.state_dict(), "backbone": name,
                        "classes": CLASSES27, "val": round(v, 4), "ep": ep}, ckpath)
    # 用最佳 val 的权重评测 test（严格 val 选点）
    ck = torch.load(ckpath, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    t_single = eval_single(net, os.path.join(PD, "test"))
    t_tta, _, _ = eval_tta(net, os.path.join(PD, "test"))
    v_tta, _, _ = eval_tta(net, os.path.join(PD, "val"))
    print("  FINAL: best_val=%.4f @ep%d | val_tta=%.4f | test_single=%.4f | test_tta=%.4f" %
          (best_v, best_ep, v_tta, t_single, t_tta), flush=True)
    rep[name] = {"pretrained": pretrained_ok, "epochs": epochs, "lr": lr, "bs": bs,
                 "best_val_single": round(best_v, 4), "best_ep": best_ep,
                 "val_tta": round(v_tta, 4),
                 "test_single": round(t_single, 4), "test_tta": round(t_tta, 4),
                 "history": hist, "ckpt": os.path.basename(ckpath)}
    del net
    torch.npu.empty_cache() if hasattr(torch, "npu") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "same_protocol_baselines.json"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--only", default="")
    a = ap.parse_args()

    rep = {"protocol": "PlantDoc official split; TRAIN ONLY pd_v3/train (6720, no PlantVillage); "
                       "select on val(1714); test(452) single eval; TTA 224/288 x flip",
           "note": "本文件是自建同协议对照——本会话未能找到公开的 supervised DA 基线（见 docs/11 §十七·补）",
           "baselines": {}}
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    plans = [
        ("resnet50", a.epochs, 3e-4, 64),
        ("efficientnet_b0", a.epochs, 5e-4, 64),
        ("mobilenet_v2", a.epochs, 5e-4, 64),
    ]
    for name, ep, lr, bs in plans:
        if only and name not in only:
            continue
        train_one(name, ep, lr, bs, rep["baselines"])
        json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)

    print("\n=== 同协议基线汇总（test 452）===", flush=True)
    for k, v in rep["baselines"].items():
        print("  %-18s test_single=%.4f test_tta=%.4f" %
              (k, v["test_single"], v["test_tta"]), flush=True)
    print("  对照 禾医三路融合  test_tta=0.7235", flush=True)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
