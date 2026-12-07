# -*- coding: utf-8 -*-
"""融合稳健性复核：探针有 ±2pp 随机性，需确认融合增益不是巧合。

跑 5 个不同随机种子的探针，每个都与 v7 融合（w=0.4/0.5），
看 test 增益的分布——若稳定 >+1pp 才可信。
"""
import json, os, sys
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
try:
    import torch_npu  # noqa: F401
except ImportError:
    pass
HERE="/home/ma-user/work/new/model"; sys.path.insert(0,HERE)
from eval_v3 import CLASSES27, CropSet, make_tf
DEV="npu" if torch.npu.is_available() else "cpu"
TF=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
    transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
PD="/home/ma-user/work/data/pd_v3"
class S(Dataset):
    def __init__(s,root):
        s.ci={c:i for i,c in enumerate(CLASSES27)}; s.it=[]
        for c in sorted(os.listdir(root)):
            d=os.path.join(root,c)
            if not os.path.isdir(d) or c not in s.ci: continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg",".jpeg",".png")): s.it.append((os.path.join(d,f),s.ci[c]))
    def __len__(s): return len(s.it)
    def __getitem__(s,i):
        p,y=s.it[i]; return TF(Image.open(p).convert("RGB")),y
from transformers import AutoModel
bb=AutoModel.from_pretrained("/home/ma-user/work/new/models/dinov2plant").eval().to(DEV)
@torch.no_grad()
def feats(root):
    dl=DataLoader(S(root),batch_size=64,shuffle=False,num_workers=6); Z=[];Y=[]
    for x,y in dl:
        Z.append(bb(pixel_values=x.to(DEV)).last_hidden_state[:,0].float().cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Z),np.concatenate(Y)
Ztr,Ytr=feats(os.path.join(PD,"train")); Zva,Yva=feats(os.path.join(PD,"val")); Zte,Yte=feats(os.path.join(PD,"test"))
def cnn(ckn,bbn):
    ck=torch.load(os.path.join("/home/ma-user/work/new/model/checkpoints",ckn),map_location="cpu",weights_only=False)
    b={"resnet50":models.resnet50,"resnet101":models.resnet101}[bbn]
    net=b(weights=None); net.fc=nn.Linear(net.fc.in_features,len(ck["classes"]))
    sd={}
    for k,v in ck["model"].items():
        if k.startswith(("crop_head.","head_dis.","aux_head.")): continue
        for nm in ("layer1","layer2","layer3","layer4"):
            p=nm+".0.0."
            if k.startswith(p): k=nm+".0."+k[len(p):]; break
        if k.startswith("backbone."): k=k[len("backbone."):]
        sd[k]=v
    net.load_state_dict(sd,strict=False); return net.eval().to(DEV)
def probs(net,root):
    acc=None; ys=None
    for size,flip in ((224,False),(224,True),(288,False),(288,True)):
        dl=DataLoader(CropSet(root,make_tf(size,flip)),batch_size=64,shuffle=False,num_workers=6)
        ps=[];yy=[]
        with torch.no_grad():
            for x,y in dl:
                ps.append(torch.softmax(net(x.to(DEV)).float(),1).cpu().numpy()); yy.append(y.numpy())
        p=np.concatenate(ps); acc=p if acc is None else acc+p; ys=np.concatenate(yy)
    return acc/4.0, ys
v7=cnn("best_v7_portable.pt","resnet50")
p7v,yv=probs(v7,os.path.join(PD,"val")); p7t,yt=probs(v7,os.path.join(PD,"test"))
print("v7 val=%.4f test=%.4f"%((p7v.argmax(1)==yv).mean(),(p7t.argmax(1)==yt).mean()),flush=True)
Xtr=torch.as_tensor(Ztr,dtype=torch.float32,device=DEV); Ytr_t=torch.as_tensor(Ytr,dtype=torch.long,device=DEV)
Xva=torch.as_tensor(Zva,dtype=torch.float32,device=DEV); Yva_t=torch.as_tensor(Yva,dtype=torch.long,device=DEV)
Xte=torch.as_tensor(Zte,dtype=torch.float32,device=DEV); Yte_t=torch.as_tensor(Yte,dtype=torch.long,device=DEV)
res={"seeds":[]}
for seed in [0,1,2,3,4]:
    torch.manual_seed(seed); np.random.seed(seed)
    pr=nn.Linear(Xtr.shape[1],27).to(DEV); opt=torch.optim.AdamW(pr.parameters(),lr=1e-3,weight_decay=1e-4)
    lf=nn.CrossEntropyLoss(); bv=0; bs=None
    for ep in range(60):
        perm=torch.randperm(len(Ytr),device=DEV)
        for i in range(0,len(Ytr),256):
            j=perm[i:i+256]; opt.zero_grad(set_to_none=True); lf(pr(Xtr[j]),Ytr_t[j]).backward(); opt.step()
        with torch.no_grad(): va=float((pr(Xva).argmax(1)==Yva_t).float().mean())
        if va>bv: bv=va; bs={k:v.detach().clone() for k,v in pr.state_dict().items()}
    pr.load_state_dict(bs)
    with torch.no_grad():
        pdv=torch.softmax(pr(Xva),1).cpu().numpy(); pdt=torch.softmax(pr(Xte),1).cpu().numpy()
    row={"seed":seed,"probe_val":round(bv,4),
         "probe_test":round(float((pdt.argmax(1)==Yte).mean()),4)}
    for w in (0.4,0.5,0.6):
        fv=(1-w)*p7v+w*pdv; ft=(1-w)*p7t+w*pdt
        row[f"fuse_w{w}"]={"val":round(float((fv.argmax(1)==yv).mean()),4),
                            "test":round(float((ft.argmax(1)==yt).mean()),4)}
    res["seeds"].append(row)
    print(json.dumps(row),flush=True)
gains=[r["fuse_w0.5"]["test"]-0.6903 for r in res["seeds"]]
res["fuse_w0.5_gain"]={"mean":round(float(np.mean(gains)),4),
                        "min":round(float(np.min(gains)),4),
                        "max":round(float(np.max(gains)),4)}
print("FUSE w=0.5 gain over v7: mean=%.4f min=%.4f max=%.4f"%(np.mean(gains),np.min(gains),np.max(gains)),flush=True)
json.dump(res,open("/home/ma-user/work/new/results/fusion_robustness.json","w"),indent=2,ensure_ascii=False)
print("wrote fusion_robustness.json",flush=True)
