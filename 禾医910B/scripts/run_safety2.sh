#!/bin/bash
cd ~/work/he-yi || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
PY=/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python
CK=$HOME/work/new/model/checkpoints
H=$HOME/work/he-yi/model/checkpoints
D=$HOME/work/data/pd_v3
# 1) 等前一轮（无缓存版）跑完，避免抢 NPU
while pgrep -f "eval_safety.py" > /dev/null; do sleep 20; done
echo "=== chain start $(date) ==="
$PY model/eval_safety.py --ens-ckpt $CK/best_v7.pth --backbone resnet50 \
  --probe-ckpt $CK/best_v7.pth $CK/best_v3_hr.pth --data $D --tta 1 \
  --tag v7_single --out results/safety_v7.json
echo "=== v7 done $(date) ==="
$PY model/eval_safety.py --ens-ckpt $H/best_fold0.pth $H/best_fold1.pth $H/best_fold2.pth $H/best_fold3.pth $H/best_fold4.pth \
  --backbone resnet101 --probe-ckpt $CK/best_v7.pth $CK/best_v3_hr.pth --data $D --tta 1 \
  --tag kfold5_ensemble --out results/safety_kfold5.json
echo "=== chain done $(date) ==="
