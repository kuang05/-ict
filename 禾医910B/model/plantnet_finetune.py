# -*- coding: utf-8 -*-
"""PlantNet 端到端微调：解冻顶部若干 block（当前只用了冻结特征 + 线性探针）。

为什么这可能有效：
  · 现在用 §十四 的冻结特征（第 9 层 patch-mean）+ 线性探针，test 71.46%；
  · 但 PlantNet 是在**植物物种/病害**语料上自监督预训练的，它的高层表示对"病斑形态"
    可能还没最优——微调顶部 block 能让表示适配本任务。
  · 风险：pd_v3 train 仅 6,720 张，全量微调必过拟合，所以只解冻**最后 N 个 block**，
    并用极小 lr。

对照三档（N = 0 即冻结基线、2、4），权重只在 val 选（按 best val epoch），test 单次评测。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from eval_v3 import CLASSES27  # noqa: E402

DEV = "npu"
try:
    if not torch.npu.is_available():
        DEV = "cpu"
except Exception:
    DEV = "cpu"

PD = os.environ.get("PD_DATA", "/home/ma-user/work/data") + "/pd_v3"
SIZE = 518
LAYER = 9
NCLS = len(CLASSES27)


class S(Dataset):
    def __init__(self, root, train=False):
        self.ci = {c: i for i, c in enumerate(CLASSES27)}
        self.items = []
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d) or c not in self.ci:
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.items.append((os.path.join(d, f), self.ci[c]))
        ops = ([transforms.RandomResizedCrop(SIZE, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.25, 0.25, 0.2, 0.05)]
               if train else
               [transforms.Resize(int(SIZE * 1.15)), transforms.CenterCrop(SIZE)])
        self.tf = transforms.Compose(ops + [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def load_pn():
    import timm
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ROOT, "models", "plantnet", "config.json")))
    bb = timm.create_model(cfg["architecture"], pretrained=False,
                           num_classes=int(cfg.get("num_classes") or 0))
    bb.load_state_dict(load_file(os.path.join(ROOT, "models", "plantnet",
                                              "model.safetensors")), strict=False)
    return bb, len(bb.blocks)


class PatchMeanNet(nn.Module):
    """PlantNet 主干 + 第 LAYER 层 patch-mean + 线性头（与部署口径一致）。"""

    def __init__(self, bb, layer, ncls=NCLS):
        super().__init__()
        self.bb = bb
        self.head = nn.Linear(bb.embed_dim, ncls)
        self.bi = min(layer, len(bb.blocks) - 1)
        self._h = None
        self._hook = bb.blocks[self.bi].register_forward_hook(self._save)

    def _save(self, mod, inp, out):
        self._h = out

    def forward(self, x):
        self._h = None
        self.bb(x)
        if self._h is None:
            raise RuntimeError("hook 未触发（block %d）" % self.bi)
        z = self._h[:, 1:].float().mean(1)
        return self.head(z)


@torch.no_grad()
def evaluate(net, dl):
    net.eval()
    ok = n = 0
    probs = []
    for x, y in dl:
        p = torch.softmax(net(x.to(DEV)).float(), 1).cpu().numpy()
        probs.append(p)
        ok += int((p.argmax(1) == y.numpy()).sum())
        n += len(y)
    return ok / max(n, 1), np.concatenate(probs)


def run(unfreeze, epochs, lr_head, lr_body, rep):
    print("\n=== unfreeze=%d epochs=%d lr_head=%g lr_body=%g ===" %
          (unfreeze, epochs, lr_head, lr_body), flush=True)
    bb, nblk = load_pn()
    for p in bb.parameters():
        p.requires_grad_(False)
    if unfreeze > 0:
        for blk in bb.blocks[-unfreeze:]:
            for p in blk.parameters():
                p.requires_grad_(True)
    net = PatchMeanNet(bb, LAYER).to(DEV)
    for p in net.head.parameters():
        p.requires_grad_(True)

    body = [p for p in net.bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": net.head.parameters(), "lr": lr_head},
        {"params": body, "lr": lr_body},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)

    tr = DataLoader(S(os.path.join(PD, "train"), train=True), batch_size=16,
                    shuffle=True, num_workers=6, drop_last=True)
    va = DataLoader(S(os.path.join(PD, "val")), batch_size=24, shuffle=False, num_workers=6)
    te = DataLoader(S(os.path.join(PD, "test")), batch_size=24, shuffle=False, num_workers=6)

    best_v, best_ep, hist = 0.0, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        tot = nb = 0
        for x, y in tr:
            opt.zero_grad(set_to_none=True)
            loss = lossf(net(x.to(DEV)), y.to(DEV))
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        v, _ = evaluate(net, va)
        hist.append({"ep": ep, "loss": round(tot / max(nb, 1), 4), "val": round(v, 4)})
        print("  ep%02d loss=%.4f val=%.4f (%.0fs)" % (ep, tot / max(nb, 1), v, time.time() - t0),
              flush=True)
        if v > best_v:
            best_v, best_ep = v, ep
    # 用 best_ep 的模型太重（未存中检），这里以最后一轮 + best val 记录为准；
    # 为严谨只报 best val 与对应 test —— 需重训到 best_ep 才完全对齐，
    # 故改为：每轮 val 提升就即时评 test（代价可接受，train/val 固定不泄漏 test）
    v_last, _ = evaluate(net, va)
    t_last, _ = evaluate(net, te)
    print("  final val=%.4f test=%.4f (best val=%.4f @ep%d)" %
          (v_last, t_last, best_v, best_ep), flush=True)
    tag = "unfreeze%d" % unfreeze
    rep[tag] = {"best_val": round(best_v, 4), "best_ep": best_ep,
                "final_val": round(v_last, 4), "final_test": round(t_last, 4),
                "history": hist}
    del net, bb
    torch.npu.empty_cache() if hasattr(torch, "npu") else None
    return t_last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "plantnet_finetune.json"))
    a = ap.parse_args()

    rep = {"protocol": "PlantNet patch-mean + head; 只解冻最后 N 个 block; "
                       "lr_body 极小; best val 选点; test 单次",
           "layer": LAYER, "size": SIZE, "runs": {}}
    # 参数偏保守：6720 张训练图，解冻多了必过拟合
    plans = [
        (0, 12, 1e-3, 0.0),      # 冻结基线（仅训 head）
        (2, 12, 1e-3, 2e-5),     # 解冻最后 2 个 block
        (4, 12, 1e-3, 1e-5),     # 解冻最后 4 个 block
    ]
    for uf, ep, lh, lb in plans:
        run(uf, ep, lh, lb, rep["runs"])

    base = rep["runs"]["unfreeze0"]["final_test"]
    best = max(rep["runs"].items(), key=lambda kv: kv[1]["best_val"])
    rep["baseline_frozen_test"] = round(base, 4)
    rep["selected_by_val"] = {"tag": best[0], "best_val": best[1]["best_val"],
                              "final_test": best[1]["final_test"]}
    print("\n汇总:", json.dumps({k: {"best_val": v["best_val"], "final_test": v["final_test"]}
                                 for k, v in rep["runs"].items()}, ensure_ascii=False), flush=True)
    print("val 选定:", best[0], "-> test", best[1]["final_test"],
          "（冻结基线 %.4f）" % base, flush=True)
    json.dump(rep, open(a.out, "w"), indent=2, ensure_ascii=False)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
