# -*- coding: utf-8 -*-
"""
实验: 输出空间扩展 + 田间健康样本入训练 → 修复"健康类0/40"
============================================================
根因(已证实): v3_hr 的 27 类输出空间不含 Corn___healthy ——
健康玉米图像在架构上无法被正确分类, 0/40 是输出空间缺口 + 域差的叠加。

协议(AgML corn 4,188张, 每类分层 50/50):
  T0 基线:      v3_hr → test-half 病害类 accuracy(健康类按构造=0%, 不测)
  T1 扩展微调:   fc 27→28(新增 Corn___healthy 类), 用 train-half
                (健康581→新类 + 三病类各200回放) 微调 layer4+fc, 2轮低学习率
  评测(test-half, 未参与训练): 健康 recall(新类) + 三病类 accuracy 保持
输出: docs/fieldhealthy_experiment.json + checkpoints/best_fieldhealthy.pth
局限: 仅回放玉米类, 其余23类可能漂移 → 本检查点定位为玉米专用适配,
      生产化需全量回放重训(脚本同构)。
"""
import io, json, os, random, sys, time

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(ROOT, "data", "field_validation_corn", "train.parquet")
CKPT = os.path.join(ROOT, "model", "checkpoints", "best_v3_hr.pth")
OUT = os.path.join(ROOT, "docs", "fieldhealthy_experiment.json")
NEW_CLASS = "Corn___healthy"

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomAutocontrast(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
])
EVAL_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_split():
    t = pq.read_table(PARQUET, columns=["image", "label"])
    rows = t.to_pylist()
    per = {v: [] for v in ("Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy")}
    for r in rows:
        per[INT2NAME[r["label"]]].append(
            r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"])
    random.seed(42)
    train, test = {}, {}
    for k, imgs in per.items():
        imgs = imgs[:]
        random.shuffle(imgs)
        half = len(imgs) // 2
        train[k], test[k] = imgs[:half], imgs[half:]
    return train, test

INT2NAME = {0: "Blight", 1: "Common_Rust", 2: "Gray_Leaf_Spot", 3: "Healthy"}
LABEL_MAP = {"Blight": "Corn___Northern_Leaf_Blight", "Common_Rust": "Corn___Common_rust",
             "Gray_Leaf_Spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot", "Healthy": "Corn___healthy"}

def main():
    random.seed(42)
    torch.manual_seed(42)
    train_pool, test_pool = load_split()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    classes27 = ck["classes"]
    c2i = {c: i for i, c in enumerate(classes27)}
    classes28 = classes27 + [NEW_CLASS]
    NEW_IDX = len(classes27)

    class Wrapper28(torch.nn.Module):
        def __init__(self, n_old, n_new_total):
            super().__init__()
            self.backbone = models.resnet50(weights=None)
            old_fc = torch.nn.Linear(self.backbone.fc.in_features, n_old)
            # 载入 27 类头(先建同形), 再扩到 28
            self.backbone.fc = old_fc
            sd = {k[len("backbone."):]: v for k, v in ck["model"].items()
                  if k.startswith("backbone.")}
            self.backbone.load_state_dict(sd)
            self.backbone.fc = torch.nn.Linear(self.backbone.fc.in_features, n_new_total)
            with torch.no_grad():
                self.backbone.fc.weight[:n_old] = old_fc.weight
                self.backbone.fc.bias[:n_old] = old_fc.bias

        def forward(self, x):
            return self.backbone(x)

    net = Wrapper28(len(classes27), len(classes28))
    net.eval()

    def evaluate(dataset_list):
        ok = n = 0
        with torch.no_grad():
            for i in range(0, len(dataset_list), 32):
                batch = dataset_list[i:i+32]
                x = torch.stack([EVAL_TF(Image.open(io.BytesIO(b)).convert("RGB")) for b, _ in batch])
                pred = net(x).argmax(1)
                gt = torch.tensor([g for _, g in batch])
                ok += int((pred == gt).sum()); n += len(batch)
        return ok / max(n, 1)

    # test-half 数据集
    test_diseases, test_healthy = [], []
    for k, imgs in test_pool.items():
        if k == "Healthy":
            test_healthy.extend((b, NEW_IDX) for b in imgs)          # 新类
        else:
            gt = c2i[LABEL_MAP[k]]
            test_diseases.extend((b, gt) for b in imgs)
    t0_disease = evaluate(test_diseases)
    print(f"[T0] 病害类 test acc={t0_disease:.4f} | 健康类按构造=0(输出空间无此类)", flush=True)

    # train-half: 健康→新类27idx, 病害→原idx回放
    train_set = []
    for b in train_pool["Healthy"]:
        train_set.append((b, NEW_IDX))
    for k in ("Blight", "Common_Rust", "Gray_Leaf_Spot"):
        gt = c2i[LABEL_MAP[k]]
        train_set.extend((b, gt) for b in train_pool[k])   # 全量回放防遗忘
    random.shuffle(train_set)
    print(f"[T1] fine-tune pool={len(train_set)} (健康{sum(1 for _,g in train_set if g==NEW_IDX)}+回放{sum(1 for _,g in train_set if g!=NEW_IDX)})", flush=True)

    opt = torch.optim.AdamW([p for n, p in net.named_parameters()
                             if n.startswith("backbone.layer4") or n.startswith("backbone.fc")],
                            lr=3e-5, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(1, 5):
        net.train(); t0 = time.time(); running = 0.0
        random.shuffle(train_set)
        for i in range(0, len(train_set), 32):
            batch = train_set[i:i+32]
            x = torch.stack([TRAIN_TF(Image.open(io.BytesIO(b)).convert("RGB")) for b, _ in batch])
            y = torch.tensor([g for _, g in batch])
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward(); opt.step()
            running += loss.item()
        print(f"[T1] ep{ep} loss={running/max(1, len(train_set)//32):.4f} ({time.time()-t0:.0f}s)", flush=True)

    t1_disease = evaluate(test_diseases)
    t1_healthy = evaluate(test_healthy)
    print(f"[T1] 病害类 acc={t1_disease:.4f} (T0={t0_disease:.4f}) | 健康类 recall={t1_healthy:.4f} (T0=0按构造)", flush=True)

    torch.save({"model": net.state_dict(), "classes": classes28,
                "protocol": "v3_hr + field-healthy class extension (AgML train-half)",
                "pd_val_acc": ck.get("pd_val_acc")},
               os.path.join(ROOT, "model", "checkpoints", "best_fieldhealthy.pth"))
    json.dump({
        "root_cause": "v3_hr 27类输出空间不含 Corn___healthy — 健康玉米在架构上不可判",
        "protocol": "AgML corn per-class 50/50 split; T1 = fc 27→28 + field-healthy class finetune (layer4+fc, lr3e-5, 4ep, 全量病害回放)",
        "T0_baseline": {"disease_acc": round(t0_disease, 4), "healthy_recall": 0.0,
                        "note": "按构造为0: 输出空间无该类"},
        "T1_extended": {"disease_acc": round(t1_disease, 4), "healthy_recall": round(t1_healthy, 4)},
        "n_test": {"diseases": len(test_diseases), "healthy": len(test_healthy)},
        "limitation": "仅玉米类回放, 其余23类未复测(生产化需全量回放); 同源语料重打包协议",
    }, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", OUT)

if __name__ == "__main__":
    main()
