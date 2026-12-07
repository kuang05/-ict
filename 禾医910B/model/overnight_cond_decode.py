# -*- coding: utf-8 -*-
"""无人值守长跑流水线：把作物路由器做到 ≥90%，然后兑现作物条件化解码的 +7.74pp。

背景（docs/17 §6.5）：
  · 用真实作物标签强制"同作物内 argmax"，test 上界 76.77%（现状 69.03%，+7.74pp）；
  · 但用现有路由器（86.34%）只能到 ~66%，低于现状；
  · 门槛约 90% —— 本脚本就是去跨这个门槛。

三步，全自动，每步落盘：
  A. 训练更好的作物路由器（20 轮 + 路由器侧 TTA 推理）
  B. 评测路由器：pd_v3 test 作物准确率 + 水稻 holdout 路由率
  C. 条件化解码：只在 router 置信度 ≥ t 时约束到预测作物内，扫 t，val 选 / test 单评

产出：/home/ma-user/work/new/results/conditional_decode_v2.json（含全部中间量）
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402

OUT = "/home/ma-user/work/new/results/conditional_decode_v2.json"
CK_ROUTER = "/home/ma-user/work/new/model/checkpoints/router_v2.pth"
CK_MAIN = "/home/ma-user/work/new/model/checkpoints/best_v7.pth"
PD = "/home/ma-user/work/data/pd_v3"
RICE = "/home/ma-user/work/data/rice_images"
DEV = "npu" if torch.npu.is_available() else "cpu"

TF_TR = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.55, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.25, 0.06),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TF_VA = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

STATE = {"stage": "init", "t0": time.time(), "log": []}


def log(msg):
    line = "[%6.1f%%] %s" % ((time.time() - STATE["t0"]) / 3600 * 100, msg)
    print(line, flush=True)
    STATE["log"].append(line)
    STATE["stage"] = msg.split("|")[0].strip() if "|" in msg else STATE["stage"]
    try:
        json.dump(STATE, open(OUT + ".progress", "w"), ensure_ascii=False, indent=1)
    except Exception:
        pass


def build(bb, n):
    b = {"resnet50": models.resnet50, "resnet101": models.resnet101}[bb]
    net = b(weights=None)
    net.fc = nn.Linear(net.fc.in_features, n)
    return net


def nk(sd):
    o = {}
    for k, v in sd.items():
        if k.startswith(("crop_head.", "head_dis.", "aux_head.")):
            continue
        for nm in ("layer1", "layer2", "layer3", "layer4"):
            p = nm + ".0.0."
            if k.startswith(p):
                k = nm + ".0." + k[len(p):]
                break
        if k.startswith("backbone."):
            k = k[len("backbone."):]
        o[k] = v
    return o


class DS(Dataset):
    def __init__(self, items, tf):
        self.it, self.tf = items, tf

    def __len__(self):
        return len(self.it)

    def __getitem__(self, i):
        p, y = self.it[i]
        try:
            return self.tf(Image.open(p).convert("RGB")), y
        except Exception:
            for j in range(1, 6):
                p2, y2 = self.it[(i + j) % len(self.it)]
                try:
                    return self.tf(Image.open(p2).convert("RGB")), y2
                except Exception:
                    continue
            return torch.zeros(3, 224, 224), y


def collect_items():
    """作物级样本：pd_v3(train/val/test) + rice(85/15)"""
    data = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        ds = CropSet(os.path.join(PD, split), TF_VA)
        for p, y in ds.items:
            data[split].append((p, CLASSES27[y].split("___")[0]))
    if os.path.isdir(RICE):
        for c in sorted(os.listdir(RICE)):
            d = os.path.join(RICE, c)
            if not os.path.isdir(d):
                continue
            fs = sorted(os.listdir(d))
            cut = int(len(fs) * 0.85)
            crop = c.split("___")[0]
            data["train"] += [(os.path.join(d, f), crop) for f in fs[:cut]]
            # rice 的 15% 追加进 val（作物级），用于路由器评估
            data["val"] += [(os.path.join(d, f), crop) for f in fs[cut:]]
    return data


def main():
    log("A1 | 收集作物级样本")
    data = collect_items()
    crops = sorted({c for st in data.values() for _, c in st})
    c2i = {c: i for i, c in enumerate(crops)}
    log("A2 | 作物 %d 类: %s" % (len(crops), crops))
    for st in ("train", "val", "test"):
        log("     %s n=%d" % (st, len(data[st])))

    RESUME = os.environ.get("RESUME_ROUTER", "1") == "1" and os.path.exists(CK_ROUTER)
    lr, ep_total, bs = 4e-4, 24, 64
    ck = torch.load(CK_MAIN, map_location="cpu", weights_only=False)

    def train_router():
        net = build("resnet50", 27)
        miss, _ = net.load_state_dict(nk(ck["model"]), strict=False)
        real = [k for k in miss if "mix" not in k]
        assert not real, real[:3]
        net.fc = nn.Linear(net.fc.in_features, len(crops))
        net.to(DEV)
        log("A3 | 从 v7 backbone 初始化（fc 全新，%d 类）" % len(crops))
        tr = [(p_, c2i[c]) for p_, c in data["train"] if c in c2i]
        va = [(p_, c2i[c]) for p_, c in data["val"] if c in c2i]
        dltr = DataLoader(DS(tr, TF_TR), batch_size=bs, shuffle=True,
                          num_workers=8, drop_last=True)
        dlva = DataLoader(DS(va, TF_VA), batch_size=64, shuffle=False, num_workers=8)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_total)

        def ev(dl):
            net.eval()
            ok = n = 0
            with torch.no_grad():
                for x, y in dl:
                    ok += int((net(x.to(DEV)).argmax(1).cpu() == y).sum())
                    n += len(y)
            net.train()
            return ok / max(n, 1)

        best, hist = 0.0, []
        for ep in range(1, ep_total + 1):
            t0 = time.time()
            tot = nb = 0
            net.train()
            for x, y in dltr:
                opt.zero_grad(set_to_none=True)
                loss = lossf(net(x.to(DEV)), y.to(DEV))
                loss.backward()
                opt.step()
                tot += float(loss)
                nb += 1
            sched.step()
            a = ev(dlva)
            hist.append({"ep": ep, "loss": round(tot / max(nb, 1), 4), "val_crop": round(a, 4)})
            log("A4 | ep%02d loss=%.4f val_crop=%.4f (%.0fs)" %
                (ep, tot / max(nb, 1), a, time.time() - t0))
            if a > best:
                best = a
                torch.save({"model": net.state_dict(), "crops": crops, "backbone": "resnet50",
                            "protocol": "crop router v2", "val_crop": round(a, 4), "ep": ep},
                           CK_ROUTER)
                log("     saved best val_crop=%.4f @ep%d" % (a, ep))
        return net, best, hist

    if RESUME:
        log("A0 | 检测到 router_v2.pth，跳过训练（RESUME_ROUTER=1）")
        ck_r = torch.load(CK_ROUTER, map_location="cpu", weights_only=False)
        crops = ck_r["crops"]
        c2i = {c: i for i, c in enumerate(crops)}
        best = float(ck_r.get("val_crop", 0))
        hist = []
        net = build("resnet50", len(crops))
        net.load_state_dict(ck_r["model"])
        net.eval().to(DEV)
        log("A0 | 已载入路由器 val_crop=%.4f（%d 类）" % (best, len(crops)))
    else:
        net, best, hist = train_router()

    log("A5 | 路由器训练完成 best val_crop=%.4f" % best)

    # ---------- B. 路由器 TTA 评测 ----------
    net.load_state_dict(torch.load(CK_ROUTER, map_location="cpu", weights_only=False)["model"])
    net.eval().to(DEV)

    @torch.no_grad()
    def router_probs(root_or_items, is_items=False):
        """返回 (probs, labels)。标签必须用 np.concatenate 收集全部批次——
        直接把最后一个 batch 赋给 ys 会得到只有尾批大小(如 4)的数组，
        与 452 维概率做比较时 broadcast 失败（本项目已犯过三次同类错误）。"""
        acc = None
        ys = None
        if is_items:
            items = root_or_items
            dl = DataLoader(DS(items, TF_VA), batch_size=64, shuffle=False, num_workers=8)
            ps, yy = [], []
            for x, y in dl:
                ps.append(torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy())
                yy.append(y.numpy())
            acc, ys = np.concatenate(ps), np.concatenate(yy)
        else:
            for size, flip in ((224, False), (224, True), (288, False), (288, True)):
                dl = DataLoader(CropSet(root_or_items, make_tf(size, flip)), batch_size=64,
                                shuffle=False, num_workers=8)
                ps, yy = [], []
                for x, y in dl:
                    ps.append(torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy())
                    yy.append(y.numpy())
                p = np.concatenate(ps)
                acc = p if acc is None else acc + p
                ys = np.concatenate(yy)
            acc = acc / 4.0
        return acc, ys

    log("B1 | 路由器 TTA 评测（pd_v3 test 作物准确率）")
    # pd test 是 27 类标签 → 转作物
    ds_test = CropSet(os.path.join(PD, "test"), make_tf(224))
    test_items = [(p, c2i[CLASSES27[y].split("___")[0]]) for p, y in ds_test.items]
    p_crop_test, y_crop_test = router_probs(test_items, is_items=True)
    crop_acc_test = float((p_crop_test.argmax(1) == y_crop_test).mean())
    log("B2 | pd test 作物准确率 = %.4f (n=%d)" % (crop_acc_test, len(y_crop_test)))

    rice_i = crops.index("Rice")
    # rice 的 15% holdout（作物级）单独收集，用于验证"新作物能否被路由到"
    rice_val = []
    if os.path.isdir(RICE):
        for c in sorted(os.listdir(RICE)):
            d = os.path.join(RICE, c)
            if not os.path.isdir(d) or c.split("___")[0] != "Rice":
                continue
            fs = sorted(os.listdir(d))
            for f in fs[int(len(fs) * 0.85):]:
                rice_val.append((os.path.join(d, f), "Rice"))
    rice_routed = None
    if rice_val:
        p_r, _ = router_probs([(p, rice_i) for p, _ in rice_val], is_items=True)
        rice_routed = float((p_r.argmax(1) == rice_i).mean())
        log("B3 | 水稻路由命中率 = %.4f (n=%d)" % (rice_routed, len(rice_val)))

    rep = {"stages": {"router_train": {"best_val_crop": round(best, 4), "history": hist},
                      "router_eval": {"pd_test_crop_acc": round(crop_acc_test, 4),
                                      "rice_routed": rice_routed}},
           "crops": crops}
    json.dump(rep, open(OUT, "w"), indent=2, ensure_ascii=False)

    # ---------- C. 条件化解码 ----------
    log("C1 | 载入主模型 v7（27 类）并算 pd val/test 概率")
    main_net = build("resnet50", 27)
    main_net.load_state_dict(nk(ck["model"]), strict=False)
    main_net.eval().to(DEV)

    @torch.no_grad()
    def main_probs(root):
        acc = None
        ys = None
        for size, flip in ((224, False), (224, True), (288, False), (288, True)):
            dl = DataLoader(CropSet(root, make_tf(size, flip)), batch_size=64,
                            shuffle=False, num_workers=8)
            ps, yy = [], []
            for x, y in dl:
                ps.append(torch.softmax(main_net(x.to(DEV)).float(), 1).cpu().numpy())
                yy.append(y.numpy())
            p = np.concatenate(ps)
            acc = p if acc is None else acc + p
            ys = np.concatenate(yy)
        return acc / 4.0, ys

    class_crop = [c.split("___")[0] for c in CLASSES27]
    cls_crop_idx = np.array([c2i[c] for c in class_crop])
    masks = {ci: np.where(cls_crop_idx == ci)[0] for ci in range(len(crops))}

    split_res = {}
    for split in ("val", "test"):
        p_main, y_true = main_probs(os.path.join(PD, split))
        # 该 split 的 router 概率：按 CropSet 顺序重算（与 p_main 对齐）
        dsi = CropSet(os.path.join(PD, split), make_tf(224))
        items = [(p, c2i[CLASSES27[y].split("___")[0]]) for p, y in dsi.items]
        p_crop, _ = router_probs(items, is_items=True)
        base = float((p_main.argmax(1) == y_true).mean())
        row = {"n": int(len(y_true)), "baseline_tta4": round(base, 4), "sweep": {}}
        log("C2 | %s baseline=%.4f" % (split, base))
        for t in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            rc = p_crop.argmax(1)
            conf = p_crop.max(1)
            pred = p_main.argmax(1).copy()
            use = conf >= t
            for i in np.where(use)[0]:
                m = masks.get(int(rc[i]))
                if m is None or len(m) == 0:
                    continue
                pred[i] = m[int(np.argmax(p_main[i][m]))]
            a = float((pred == y_true).mean())
            row["sweep"]["%.2f" % t] = {"applied": int(use.sum()), "top1": round(a, 4),
                                        "delta_pp": round((a - base) * 100, 3)}
            log("     t=%.2f applied=%d top1=%.4f (%+.2fpp)" %
                (t, int(use.sum()), a, (a - base) * 100))
        split_res[split] = row

    rep["conditional_decode"] = split_res
    # 选点：val 上最优 t
    vt = split_res["val"]["sweep"]
    best_t = max(vt, key=lambda k: vt[k]["top1"])
    rep["selected_t"] = best_t
    rep["selected"] = {"val": vt[best_t], "test": split_res["test"]["sweep"][best_t]}
    log("C3 | 选定 t=%s → val %.4f / test %.4f（基线 test %.4f）" %
        (best_t, vt[best_t]["top1"], split_res["test"]["sweep"][best_t]["top1"],
         split_res["test"]["baseline_tta4"]))
    json.dump(rep, open(OUT, "w"), indent=2, ensure_ascii=False)
    log("DONE | 结果写入 " + OUT)


if __name__ == "__main__":
    main()
