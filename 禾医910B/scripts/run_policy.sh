#!/bin/bash
# 策略选型（纯 CPU，读 eval_safety 落下的缓存）：τ/t 只在 val(1714) 上选，test(452) 单次评测。
set -e
cd ~/work/he-yi
PY=/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python
CACHE=~/work/he-yi/results/safety_cache
V7=/home/ma-user/work/new/model/checkpoints/best_v7.pth
HR=/home/ma-user/work/new/model/checkpoints/best_v3_hr.pth
mkdir -p "$CACHE"
cp -n /tmp/heyi_safety_cache/*.npy "$CACHE"/ 2>/dev/null || true
ls "$CACHE" | wc -l

for CAL in 0 1; do
  echo "### v7 calibrated=$CAL"
  $PY model/policy_select.py --ens-ckpt $V7 --probe-ckpt $V7 $HR \
    --backbone resnet50 --data ~/work/data/pd_v3 --tag v7_single \
    --cache-dir "$CACHE" --calibrated $CAL \
    --out results/policy_v7_cal$CAL.json 2>&1 | grep -v SyntaxWarning | tail -60
done

echo "### v7 + 存通用健康门"
$PY model/policy_select.py --ens-ckpt $V7 --probe-ckpt $HR \
  --backbone resnet50 --data ~/work/data/pd_v3 --tag v7_single \
  --cache-dir "$CACHE" --calibrated 1 \
  --save-gate ~/work/he-yi/model/checkpoints/health_gate_v3hr.pt \
  --out results/policy_v7_gate.json 2>&1 | grep -v SyntaxWarning | tail -40

echo "### 5折集成（val 被污染，只作对照）"
FD=~/work/he-yi/model/checkpoints
$PY model/policy_select.py --ens-ckpt $FD/best_fold0.pth $FD/best_fold1.pth $FD/best_fold2.pth $FD/best_fold3.pth $FD/best_fold4.pth \
  --probe-ckpt $V7 $HR \
  --backbone resnet101 --data ~/work/data/pd_v3 --tag kfold5_ensemble \
  --cache-dir "$CACHE" --calibrated 0 \
  --out results/policy_kfold5.json 2>&1 | grep -v SyntaxWarning | tail -60
echo "policy done"
