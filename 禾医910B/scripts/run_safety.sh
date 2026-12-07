#!/bin/bash
cd ~/work/he-yi || exit 1
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null
PY=/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python
CK=$HOME/work/new/model/checkpoints
D=$HOME/work/data/pd_v3
mkdir -p results
echo "=== [1/2] v7 single (delivery口径) $(date) ==="
$PY model/eval_safety.py --ens-ckpt $CK/best_v7.pth --backbone resnet50 \
  --probe-ckpt $CK/best_v7.pth $CK/best_v3_hr.pth --data $D --tta 1 \
  --tag v7_single --out results/safety_v7.json
echo "=== [2/2] 5-fold ensemble (系统口径) $(date) ==="
H=$HOME/work/he-yi/model/checkpoints
$PY model/eval_safety.py --ens-ckpt $H/best_fold0.pth $H/best_fold1.pth $H/best_fold2.pth $H/best_fold3.pth $H/best_fold4.pth \
  --backbone resnet101 --probe-ckpt $CK/best_v7.pth $CK/best_v3_hr.pth --data $D --tta 1 \
  --tag kfold5_ensemble --out results/safety_kfold5.json
echo "=== done $(date) ==="
