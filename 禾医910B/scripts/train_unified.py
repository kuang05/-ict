# -*- coding: utf-8 -*-
"""统一语料训练器(CPU/GPU双模式): ImageFolder → ResNet18/50 迁移 → 类平衡采样 → 早停
用法: python train_unified.py --data data/unified --arch resnet18 --img 224 --epochs 8 --device auto"""
import argparse, json, os, sys, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/unified")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="model/checkpoints/best_unified.pth")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[unified] device={device} img={args.img}")
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomAutocontrast(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(args.img * 256 / 224)), transforms.CenterCrop(args.img),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    full_tr = datasets.ImageFolder(os.path.join(args.data, "train"), transform=train_tf)
    full_va = datasets.ImageFolder(os.path.join(args.data, "val"), transform=val_tf)
    classes = full_tr.classes
    print(f"[unified] classes={len(classes)} train={len(full_tr)} val={len(full_va)}")
    # 类平衡采样
    counts = torch.zeros(len(classes))
    for _, y in full_tr.samples:
        counts[y] += 1
    ws = [1.0 / counts[y] for _, y in full_tr.samples]
    sampler = WeightedRandomSampler(ws, num_samples=len(full_tr), replacement=True)
    tl = DataLoader(full_tr, batch_size=args.batch, sampler=sampler,
                    num_workers=args.workers, pin_memory=True)
    vl = DataLoader(full_va, batch_size=args.batch, num_workers=args.workers, pin_memory=True)

    arch = models.__dict__[args.arch](weights=models.ResNet18_Weights.IMAGENET1K_V1 if args.arch=="resnet18" else None)
    for p in arch.parameters(): p.requires_grad = False
    for p in arch.layer4.parameters(): p.requires_grad = True
    arch.fc = torch.nn.Linear(arch.fc.in_features, len(classes))
    arch = arch.to(device)
    params = [p for p in arch.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        arch.train(); t0 = time.time(); run = 0.0
        for i, (x, y) in enumerate(tl):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(arch(x), y)
            loss.backward(); opt.step()
            run += loss.item()
        sched.step()
        arch.eval(); ok = n = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                ok += int((arch(x).argmax(1) == y).sum()); n += y.numel()
        acc = ok / max(n, 1)
        print(f"ep{ep} loss={run/max(1,len(tl)):.4f} val_acc={acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            torch.save({"model": arch.state_dict(), "classes": classes, "val_acc": acc,
                        "arch": args.arch, "img": args.img, "epoch": ep}, args.out)
            print(f"saved {args.out}", flush=True)
    print(f"[unified] done. best_val_acc={best:.4f}")
    json.dump({"classes": classes, "best_val_acc": best},
              open(os.path.splitext(args.out)[0] + "_meta.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

if __name__ == "__main__":
    main()
