# -*- coding: utf-8 -*-
"""
玉米"健康/病害"二分类门(冻结特征 + 线性探针)
==============================================
动机: 单模型微调加新类导致灾难性遗忘(病害98.2%→36.2%);
     改用架构解法——v3_hr 保持不动, 前置一个轻量二分类门。
数据: AgML corn train-half(健康581+病害抽样581) 训练; test-half 评测。
输出: model/checkpoints/corn_gate.pt + docs/binary_gate_result.json
"""
import hashlib, io, json, os, random, sys, time

import pyarrow.parquet as pq
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
PARQUET = os.path.join(ROOT, "data", "field_validation_corn", "train.parquet")
CKPT = os.path.join(ROOT, "model", "checkpoints", "best_v3_hr.pth")
OUT_W = os.path.join(ROOT, "model", "checkpoints", "corn_gate.pt")
OUT_R = os.path.join(ROOT, "docs", "binary_gate_result.json")

EVAL_TF = __import__("transforms", fromlist=["x"]) if False else None
from torchvision import transforms  # noqa: E402
EVAL_TF = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
INT2NAME = {0: "Blight", 1: "Common_Rust", 2: "Gray_Leaf_Spot", 3: "Healthy"}

def features(net_backbone, img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = EVAL_TF(img).unsqueeze(0)
    b = net_backbone
    with torch.no_grad():
        x = b.conv1(x); x = b.bn1(x); x = b.relu(x); x = b.maxpool(x)
        x = b.layer1(x); x = b.layer2(x); x = b.layer3(x); x = b.layer4(x)
        x = b.avgpool(x)
    return x.flatten(1)          # 2048

def main():
    random.seed(42); torch.manual_seed(42)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = __import__("torchvision").models.resnet50(weights=None)
            self.backbone.fc = torch.nn.Linear(self.backbone.fc.in_features, len(ck["classes"]))
        def forward(self, x):
            return self.backbone(x)
    net = Wrapper()
    net.load_state_dict(ck["model"]); net.eval()
    bb = net.backbone

    t = pq.read_table(PARQUET, columns=["image", "label"])
    rows = t.to_pylist()
    train, test = {"healthy": [], "disease": []}, {"healthy": [], "disease": []}
    for r in rows:
        lab = INT2NAME[r["label"]]
        b = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        key = "healthy" if lab == "Healthy" else "disease"
        # 划分必须可复现：内置 hash() 受 PYTHONHASHSEED 随机化，换进程就换划分，
        # corn_gate 与 binary_gate_result.json 将无法复核（红线①）。用 md5 定死。
        bucket = int(hashlib.md5(b).hexdigest()[:8], 16) % 2
        (train if bucket == 0 else test)[key].append(b)
    # 平衡: 病害抽样到与健康同量
    n = min(len(train["healthy"]), len(train["disease"]))
    random.shuffle(train["disease"]); train["disease"] = train["disease"][:n]
    train["healthy"] = train["healthy"][:n]
    n_te = min(len(test["healthy"]), len(test["disease"]))
    random.shuffle(test["disease"]); test["disease"] = test["disease"][:n_te]
    test["healthy"] = test["healthy"][:n_te]
    print(f"train: healthy={len(train['healthy'])} disease={len(train['disease'])} | "
          f"test: {len(test['healthy'])}/{len(test['disease'])}", flush=True)

    def feats(imgs):
        return torch.cat([features(bb, b) for b in imgs])

    Xh = feats(train["healthy"]); Xd = feats(train["disease"])
    X = torch.cat([Xd, Xh]); y = torch.cat([torch.zeros(len(Xd)), torch.ones(len(Xh))]).long()
    Xh_te = feats(test["healthy"]); Xd_te = feats(test["disease"])
    Xte = torch.cat([Xd_te, Xh_te])
    yte = torch.cat([torch.zeros(len(Xd_te)), torch.ones(len(Xh_te))]).long()

    torch.manual_seed(0)
    gate = torch.nn.Linear(2048, 2)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    for ep in range(1, 31):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            idx = perm[i:i+128]
            opt.zero_grad()
            loss = loss_fn(gate(X[idx]), y[idx])
            loss.backward(); opt.step()
        with torch.no_grad():
            acc = float((gate(Xte).argmax(1) == yte).float().mean())
        print(f"ep{ep} loss={loss.item():.4f} test_acc={acc:.4f}", flush=True)

    torch.save({"gate": gate.state_dict(), "feat": "v3_hr_backbone_avgpool_2048",
                "classes": ["disease", "healthy"]}, OUT_W)

    # 评测明细
    with torch.no_grad():
        pd_ = torch.softmax(gate(Xte), dim=1)
    healthy_recall = float(((pd_.argmax(1) == 1) & (yte == 1)).sum() / (yte == 1).sum())
    disease_recall = float(((pd_.argmax(1) == 0) & (yte == 0)).sum() / (yte == 0).sum())
    result = {
        "protocol": "AgML corn binary gate (frozen v3_hr features + linear), balanced train/test",
        "n_test": int(len(yte)),
        "healthy_recall": round(healthy_recall, 4),
        "disease_recall": round(disease_recall, 4),
        "binary_acc": round(float((pd_.argmax(1) == yte).float().mean()), 4),
    }
    print(json.dumps(result, ensure_ascii=False))
    json.dump(result, open(OUT_R, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved ->", OUT_W, OUT_R)

if __name__ == "__main__":
    main()
