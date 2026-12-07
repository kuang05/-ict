import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf
from torch.utils.data import DataLoader
from torchvision import models
try:
    import torch_npu
except ImportError:
    pass
CKP = "/home/ma-user/work/new/model/checkpoints/baseline_resnet50.pth"
DATA = "/home/ma-user/work/data/pd_v3/test"
ck = torch.load(CKP, map_location="cpu", weights_only=False)
net = models.resnet50(weights=None)
net.fc = nn.Linear(net.fc.in_features, 27)
net.load_state_dict(ck["model"], strict=False)

def ev(dev, tta=True):
    net.eval().to(dev)
    acc = None; ys = None
    combos = ((224, False), (224, True), (288, False), (288, True)) if tta else ((224, False),)
    for size, flip in combos:
        dl = DataLoader(CropSet(DATA, make_tf(size, flip)), batch_size=64,
                        shuffle=False, num_workers=4)
        ps, yy = [], []
        with torch.no_grad():
            for x, y in dl:
                ps.append(torch.softmax(net(x.to(dev)).float(), 1).cpu().numpy())
                yy.append(y.numpy())
        p = np.concatenate(ps); acc = p if acc is None else acc + p; ys = np.concatenate(yy)
    return float((acc.argmax(1) == ys).mean())

print("RESULT NPU_tta=%.4f CPU_tta=%.4f NPU_single=%.4f CPU_single=%.4f" %
      (ev("npu", True), ev("cpu", True), ev("npu", False), ev("cpu", False)))
