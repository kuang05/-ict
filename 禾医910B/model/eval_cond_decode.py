# -*- coding: utf-8 -*-
"""作物条件化解码评测。
主模型 p(k|x)（27 类，含 TTA）+ 独立作物头 q(c|x)（13 类）融合：
    score(k) = p(k|x) * q(crop(k)|x)^gamma
gamma 只在 val 上选，test 单次评测。同时记录融合前后的 top1 与高危指标。
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
sys.path.insert(0, "/home/ma-user/work/new/model")
from eval_v3 import CropSet, make_tf

HIGH_RISK = {"Corn___Northern_Leaf_Blight","Potato___Late_blight","Tomato___Late_blight",
             "Tomato___Tomato_Yellow_Leaf_Curl_Virus","Tomato___Tomato_mosaic_virus"}

def build_r50(n):
    from torchvision import models
    net=models.resnet50(weights=None); net.fc=nn.Linear(net.fc.in_features,n); return net

def norm_keys(sd):
    out={}
    for k,v in sd.items():
        if k.startswith(("crop_head.","head_dis.","aux_head.")): continue
        for nm in ("layer1","layer2","layer3","layer4"):
            p=nm+".0.0."
            if k.startswith(p): k=nm+".0."+k[len(p):]; break
        if k.startswith("backbone."): k=k[len("backbone."):]
        out[k]=v
    return out

ap=argparse.ArgumentParser()
ap.add_argument("--main", default="/home/ma-user/work/new/model/checkpoints/best_v7.pth")
ap.add_argument("--crop-head", default="/home/ma-user/work/new/model/checkpoints/crop_head_v7.pt")
ap.add_argument("--data", default="/home/ma-user/work/data/pd_v3")
ap.add_argument("--out", default="/home/ma-user/work/new/results/cond_decode_v7.json")
a=ap.parse_args()

dev="npu" if torch.npu.is_available() else "cpu"
ck=torch.load(a.main,map_location="cpu",weights_only=False)
classes=ck["classes"]; C=len(classes)
crop_of=np.array([c.split("___")[0] for c in classes])
crops=sorted(set(crop_of)); cidx={c:i for i,c in enumerate(crops)}
crop_mask=np.zeros((C,len(crops)))
for i,c in enumerate(crop_of): crop_mask[i,cidx[c]]=1.0

# 主模型：保留原 fc；同时用 backbone 特征喂作物头
net=build_r50(C); net.load_state_dict(norm_keys(ck["model"]),strict=False); net.eval().to(dev)
ckh=torch.load(a.crop_head,map_location="cpu",weights_only=False)
head=nn.Linear(int(ckh["feat_dim"]),len(ckh["crops"])); head.load_state_dict(ckh["gate"]); head.eval().to(dev)

def collect(split):
    root=os.path.join(a.data,split); P=None; Q=None; Y=[]
    for size,flip in [(224,False),(224,True),(288,False),(288,True)]:
        ds=CropSet(root,make_tf(size,flip)); dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=8)
        ps=[]; qs=[]; ys=[]
        with torch.no_grad():
            for x,y in dl:
                xb=x.to(dev)
                logits=net(xb)                       # 主模型 27 类
                f=net.avgpool(net.layer4(net.layer3(net.layer2(net.layer1(
                    net.maxpool(net.relu(net.bn1(net.conv1(xb))))))))).flatten(1)
                ps.append(torch.softmax(logits.float(),dim=1).cpu().numpy())
                qs.append(torch.softmax(head(f).float(),dim=1).cpu().numpy())
                ys.extend(y.tolist())
        p=np.concatenate(ps); q=np.concatenate(qs)
        P=p if P is None else P+p; Q=q if Q is None else Q+q; Y=ys
        print(f"  {split} {size} flip={flip}",flush=True)
    return P/4, Q/4, np.array(Y)

def hr(P,Q,Y,gamma):
    """返回 (top1, 高危召回, 高危判成健康率)"""
    q=np.power(np.maximum(Q,1e-12),gamma)
    sc=P*q[:, [cidx[c] for c in crop_of]]
    pred=sc.argmax(1)
    hr_idx=[i for i,c in enumerate(classes) if c in HIGH_RISK]
    hy_idx=[i for i,c in enumerate(classes) if c.endswith("___healthy")]
    m=np.isin(Y,hr_idx)
    return (float((pred==Y).mean()),
            float((pred[m]==Y[m]).mean()) if m.sum() else None,
            float(np.isin(pred[m],hy_idx).mean()) if m.sum() else None)

data={}
for s in ["val","test"]:
    print("collect",s,flush=True)
    data[s]=collect(s)

res={"meta":{"main":os.path.basename(a.main),"crop_head":os.path.basename(a.crop_head),
             "protocol":"TTA 224/288 x flip; gamma 选在 val, test 单次"}}
res["baseline"]={s:{"top1":hr(*data[s],gamma=0.0)[0],"gamma":0.0} for s in data}
print("baseline:",res["baseline"],flush=True)

grid=[0.0,0.25,0.5,0.75,1.0,1.5,2.0,3.0,4.0]
val_scores={}
for g in grid:
    t,hr_r,hy=hr(*data["val"],gamma=g); val_scores[g]=(t,hr_r,hy)
    print(f"  gamma={g}: val top1={t:.4f} HRrecall={hr_r:.4f} HR->healthy={hy:.4f}",flush=True)
best_gamma=max(grid,key=lambda g:val_scores[g][0])
res["gamma_sweep_val"]={str(k):{"top1":v[0],"hr_recall":v[1],"hr_as_healthy":v[2]} for k,v in val_scores.items()}
res["selected_gamma"]=best_gamma
t,hr_r,hy=hr(*data["test"],gamma=best_gamma)
res["test_at_selected"]={"top1":t,"hr_recall":hr_r,"hr_as_healthy":hy,"gamma":best_gamma}
res["test_baseline"]={"top1":hr(*data["test"],gamma=0.0)[0]}
print("SELECTED gamma=",best_gamma," TEST top1=",round(t,4),flush=True)
json.dump(res,open(a.out,"w"),indent=2,ensure_ascii=False)
print("wrote",a.out,flush=True)
