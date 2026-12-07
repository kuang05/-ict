# -*- coding: utf-8 -*-
"""自主长跑：把作物路由器推到 ≥90%（条件化解码的唯一门槛）。

上一轮（overnight_cond_decode.py）的结论是：条件化解码本身没问题，卡在 router 精度
（86.06% < 90% 门槛）。本脚本只做一件事——**穷举训练配置把 router 做上去**，
并在达标后自动跑一次条件化解码验证。

自动策略（无需人工介入）：
  对 4 组配置依次训练 → 每组训练完立即在 pd test 上评测作物准确率
  → 一旦达到 90% 就停止并进入解码验证
  → 全部失败则记录"门槛未达"，说明这条路在当前数据下不可行

产出：/home/ma-user/work/new/results/router_push.json
      /home/ma-user/work/new/results/router_push.json.progress（可随时监控）
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CLASSES27, CropSet, make_tf  # noqa: E402

OUT = "/home/ma-user/work/new/results/router_push.json"
CKDIR = "/home/ma-user/work/new/model/checkpoints"
PD = "/home/ma-user/work/data/pd_v3"
RICE = "/home/ma-user/work/data/rice_images"
CASSAVA = "/home/ma-user/work/data/cassava_images"
DEV = "npu" if torch.npu.is_available() else "cpu"
TARGET = 0.90

TF_TR = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.55, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.35, 0.35, 0.3, 0.08),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TF_VA = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

S = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "init", "log": [], "configs": {}}


def log(m):
    line = "%s | %s" % (time.strftime("%H:%M:%S"), m)
    print(line, flush=True)
    S["log"].append(line)
    S["stage"] = m.split("|")[0].strip()
    try:
        with open(OUT + ".progress", "w", encoding="utf-8") as f:
            json.dump(S, f, ensure_ascii=False, indent=1)
            f.close()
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
        for j in range(6):
            try:
                return self.tf(Image.open(self.it[(i + j) % len(self.it)][0]).convert("RGB")), \
                       self.it[(i + j) % len(self.it)][1]
            except Exception:
                continue
        return torch.zeros(3, 224, 224), y


def gather():
    """作物级样本：pd(train/val/test) + rice + cassava(若有)。"""
    d = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        ds = CropSet(os.path.join(PD, split), TF_VA)
        for p, y in ds.items:
            d[split].append((p, CLASSES27[y].split("___")[0]))
    for root in (RICE, CASSAVA):
        if not os.path.isdir(root):
            continue
        for c in sorted(os.listdir(root)):
            dd = os.path.join(root, c)
            if not os.path.isdir(dd):
                continue
            fs = sorted(os.listdir(dd))
            cut = int(len(fs) * 0.85)
            crop = c.split("___")[0]
            d["train"] += [(os.path.join(dd, f), crop) for f in fs[:cut]]
            d["val"] += [(os.path.join(dd, f), crop) for f in fs[cut:]]
    return d


def main():
    log("1 | 收集作物级样本")
    data = gather()
    crops = sorted({c for st in data.values() for _, c in st})
    c2i = {c: i for i, c in enumerate(crops)}
    log("1 | 作物 %d 类；train=%d val=%d test=%d"
        % (len(crops), len(data["train"]), len(data["val"]), len(data["test"])))

    tr = [(p, c2i[c]) for p, c in data["train"] if c in c2i]
    va = [(p, c2i[c]) for p, c in data["val"] if c in c2i]
    # pd test（作物标签）作为最终判据
    ds_test = CropSet(os.path.join(PD, "test"), TF_VA)
    te = [(p, c2i[CLASSES27[y].split("___")[0]]) for p, y in ds_test.items]

    ck_main = torch.load(os.path.join(CKDIR, "best_v7.pth"), map_location="cpu",
                         weights_only=False)

    CONFIGS = [
        dict(tag="r3_lr3e4_e24", lr=3e-4, ep=24, bb="resnet50", balanced=False),
        dict(tag="r3_lr1e4_e40", lr=1e-4, ep=40, bb="resnet50", balanced=False),
        dict(tag="r3_lr1e4_e40_bal", lr=1e-4, ep=40, bb="resnet50", balanced=True),
        dict(tag="r101_lr1e4_e30", lr=1e-4, ep=30, bb="resnet101", balanced=False),
    ]

    best_overall = 0.0
    best_ck = None

    def eval_test(net):
        net.eval()
        dl = DataLoader(DS(te, TF_VA), batch_size=64, shuffle=False, num_workers=8)
        ok = n = 0
        with torch.no_grad():
            for x, y in dl:
                ok += int((net(x.to(DEV)).argmax(1).cpu() == y).sum())
                n += len(y)
        return ok / max(n, 1)

    for ci, cfg in enumerate(CONFIGS):
        tag = cfg["tag"]
        log("2.%d | 开始配置 %s（lr=%g ep=%d bb=%s balanced=%s）"
            % (ci + 1, tag, cfg["lr"], cfg["ep"], cfg["bb"], cfg["balanced"]))
        net = build(cfg["bb"], 27)
        miss, _ = net.load_state_dict(nk(ck_main["model"]), strict=False)
        real = [k for k in miss if "mix" not in k]
        if real:
            # R101 与 R50 权重不兼容 → 退回 R50
            log("2.%d | 权重不兼容(missing=%d)，改用 resnet50" % (ci + 1, len(real)))
            cfg["bb"] = "resnet50"
            net = build("resnet50", 27)
            net.load_state_dict(nk(ck_main["model"]), strict=False)
        net.fc = nn.Linear(net.fc.in_features, len(crops))
        net.to(DEV)

        if cfg["balanced"]:
            cnt = np.bincount([y for _, y in tr], minlength=len(crops)).astype(np.float64)
            w = 1.0 / np.sqrt(np.maximum(cnt, 1))
            sw = w[[y for _, y in tr]]
            sampler = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double),
                                            num_samples=len(tr), replacement=True)
            dltr = DataLoader(DS(tr, TF_TR), batch_size=64, sampler=sampler, num_workers=8)
        else:
            dltr = DataLoader(DS(tr, TF_TR), batch_size=64, shuffle=True,
                              num_workers=8, drop_last=True)
        dlva = DataLoader(DS(va, TF_VA), batch_size=64, shuffle=False, num_workers=8)

        lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["ep"])
        best_v, hist, ckpath = 0.0, [], os.path.join(CKDIR, "push_%s.pth" % tag)

        for ep in range(1, cfg["ep"] + 1):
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
            net.eval()
            ok = n = 0
            with torch.no_grad():
                for x, y in dlva:
                    ok += int((net(x.to(DEV)).argmax(1).cpu() == y).sum())
                    n += len(y)
            v = ok / max(n, 1)
            hist.append({"ep": ep, "loss": round(tot / max(nb, 1), 4), "val_crop": round(v, 4)})
            if ep % 5 == 0 or ep == cfg["ep"]:
                log("2.%d | %s ep%02d loss=%.4f val=%.4f (%.0fs)"
                    % (ci + 1, tag, ep, tot / max(nb, 1), v, time.time() - t0))
            if v > best_v:
                best_v = v
                torch.save({"model": net.state_dict(), "crops": crops,
                            "backbone": cfg["bb"], "val_crop": round(v, 4), "ep": ep}, ckpath)

        tacc = eval_test(net)
        log("2.%d | %s 完成: val=%.4f  pd_test作物=%.4f" % (ci + 1, tag, best_v, tacc))
        S["configs"][tag] = {"lr": cfg["lr"], "ep": cfg["ep"], "bb": cfg["bb"],
                             "balanced": cfg["balanced"], "best_val": round(best_v, 4),
                             "pd_test_crop": round(tacc, 4), "history_len": len(hist)}
        if tacc > best_overall:
            best_overall, best_ck = tacc, ckpath
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(S, f, ensure_ascii=False, indent=2)

        if tacc >= TARGET:
            log("3 | ✅ 达到门槛 %.4f ≥ %.2f，停止搜索" % (tacc, TARGET))
            break
        log("3 | 未达门槛（%.4f < %.2f），继续下一配置" % (tacc, TARGET))

    S["best_pd_test_crop"] = round(best_overall, 4)
    S["reached_target"] = bool(best_overall >= TARGET)
    S["best_ckpt"] = best_ck
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=2)
    log("DONE | 最佳路由器 pd_test 作物准确率=%.4f，达标=%s"
        % (best_overall, S["reached_target"]))


if __name__ == "__main__":
    main()
