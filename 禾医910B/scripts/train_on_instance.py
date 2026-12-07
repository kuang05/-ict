# -*- coding: utf-8 -*-
"""
自包含训练脚本: 直接读 parquet → GPU 训练 ResNet18 → 保存
数据: /root/data/rice/*.parquet + /root/data/corn/*.parquet
输出: /root/model/checkpoints/best_unified.pth + training_log.txt
"""
import io, json, os, sys, time, random
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import pyarrow.parquet as pq

# ---- 配置 ----
DATA_DIRS = ["/root/data/rice", "/root/data/corn"]
OUT_DIR = "/root/model/checkpoints"
LOG = "/root/train_log.txt"
IMG_SIZE = 224
BATCH = 64
EPOCHS = 8
LR = 3e-4
NUM_WORKERS = 8
DEVICE = "cuda"

# ---- 数据集 ----
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomAutocontrast(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 256 / 224)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class ParquetDataset(Dataset):
    def __init__(self, samples, transform, class_to_idx):
        self.samples = samples  # [(bytes, class_name)]
        self.transform = transform
        self.c2i = class_to_idx
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        img_bytes, label_name = self.samples[idx]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return self.transform(img), self.c2i[label_name]

def load_all_samples():
    """读取全部 parquet, 返回 [(bytes, class_name)]"""
    samples = []
    for data_dir in DATA_DIRS:
        parquets = sorted(f for f in os.listdir(data_dir) if f.endswith(".parquet"))
        for pqf in parquets:
            path = os.path.join(data_dir, pqf)
            t = pq.read_table(path, columns=["image", "label"])
            # 从 schema 获取 ClassLabel names
            sch = pq.read_schema(path)
            names = None
            try:
                meta = sch.metadata
                if meta and b"huggingface" in meta:
                    hf = json.loads(meta[b"huggingface"].decode())
                    for feat in hf.get("info", {}).get("features", []):
                        if isinstance(feat, dict) and feat.get("label", {}).get("names"):
                            names = feat["label"]["names"]
                            break
            except Exception:
                pass
            if names is None:
                # fallback: 从 dataset_info 获取
                names = {0: "Bacterial_Leaf_Blight", 1: "Brown_Spot", 2: "Healthy_Rice_Leaf",
                         3: "Leaf_Blast", 4: "Leaf_Scald", 5: "Sheath_Blight"} if "rice" in path else None
            if names is None:
                print(f"[WARN] Cannot get class names for {path}, skipping")
                continue
            int2name = {int(k): v for k, v in names.items()}
            for r in t.to_pylist():
                cls_name = int2name.get(r["label"])
                if cls_name is None:
                    continue
                # 映射到规范类名。加前缀必须幂等：原类名已带 "Rice___"/"Corn___" 时不再拼接，
                # 否则会产出 "Rice___Rice___Leaf_Blast" 这类污染类别空间的假类。
                if "Corn" in cls_name or "corn" in cls_name.lower():
                    mapped = ("Corn___" + cls_name.split("Corn_")[-1]
                              if "Corn_" in cls_name else cls_name)
                elif "Rice" in cls_name or "rice" in cls_name.lower():
                    mapped = cls_name if cls_name.startswith("Rice___") else "Rice___" + cls_name
                else:
                    mapped = cls_name
                b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
                samples.append((b, mapped))
    return samples

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log_f = open(LOG, "a")
    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()

    log("=== 加载数据 ===")
    all_samples = load_all_samples()
    all_classes = sorted({c for _, c in all_samples})
    c2i = {c: i for i, c in enumerate(all_classes)}
    log(f"总图片: {len(all_samples)}, 类数: {len(all_classes)}")
    log(f"类列表: {all_classes}")

    # 按类分层 90/10
    random.seed(42)
    by_cls = {}
    for s in all_samples:
        by_cls.setdefault(s[1], []).append(s)
    train_samples, val_samples = [], []
    for c, lst in by_cls.items():
        random.shuffle(lst)
        k = max(1, int(len(lst) * 0.1))
        val_samples.extend(lst[:k])
        train_samples.extend(lst[k:])
    log(f"train={len(train_samples)} val={len(val_samples)}")

    train_ds = ParquetDataset(train_samples, TRAIN_TF, c2i)
    val_ds = ParquetDataset(val_samples, EVAL_TF, c2i)
    tl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                    num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
    vl = DataLoader(val_ds, batch_size=BATCH, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=True)

    # 模型
    log("=== 加载模型 ===")
    arch = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in arch.parameters(): p.requires_grad = False
    for p in arch.layer4.parameters(): p.requires_grad = True
    arch.fc = torch.nn.Linear(arch.fc.in_features, len(all_classes))
    arch = arch.to(DEVICE)

    opt = torch.optim.AdamW([p for p in arch.parameters() if p.requires_grad],
                            lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    log("=== 开始训练 ===")
    best = 0.0
    for ep in range(1, EPOCHS + 1):
        arch.train(); t0 = time.time(); running = 0.0
        for i, (x, y) in enumerate(tl):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(arch(x), y)
            loss.backward(); opt.step()
            running += loss.item()
        sched.step()
        arch.eval(); ok = n = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                ok += int((arch(x).argmax(1) == y).sum()); n += y.numel()
        acc = ok / max(n, 1)
        msg = f"ep{ep} loss={running/max(1,len(tl)):.4f} val_acc={acc:.4f} ({time.time()-t0:.0f}s)"
        log(msg)
        if acc > best:
            best = acc
            torch.save({"model": arch.state_dict(), "classes": all_classes,
                        "val_acc": acc, "epoch": ep, "arch": "resnet18_unified"},
                       os.path.join(OUT_DIR, "best_unified.pth"))
            log(f"saved best_unified.pth (val_acc={acc:.4f})")

    log(f"=== 训练完成 best_val_acc={best:.4f} ===")
    json.dump({"classes": all_classes, "best_val_acc": best, "n_train": len(train_samples),
               "n_val": len(val_samples), "epochs": EPOCHS, "device": DEVICE},
              open(os.path.join(OUT_DIR, "unified_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log_f.close()

if __name__ == "__main__":
    main()
