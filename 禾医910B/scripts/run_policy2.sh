#!/bin/bash
# 第二轮：① 线上真实 Operating Point(τ=0.78) 的实测 ② 存下要接进 app 的通用健康门
# ③ 把训练机格式权重重存为跨 torch 版本可读的 portable 版（本地 torch 2.12 读不了 v7/v3）
set -e
cd ~/work/he-yi
PY=/home/ma-user/anaconda3/envs/PyTorch-2.1.0/bin/python
CACHE=~/work/he-yi/results/safety_cache
V7=/home/ma-user/work/new/model/checkpoints/best_v7.pth
HR=/home/ma-user/work/new/model/checkpoints/best_v3_hr.pth

echo "### 1) v7 线上口径 operating points（原始概率；门阈值 t 均来自 val）"
$PY model/policy_select.py --ens-ckpt $V7 --probe-ckpt $V7 $HR \
  --backbone resnet50 --data ~/work/data/pd_v3 --tag v7_single \
  --cache-dir "$CACHE" --calibrated 0 \
  --extra-policies 0.78/1.0,0.78/0.81,0.78/0.73,0.15/0.81,0.0/0.81 \
  --out results/policy_v7_online.json 2>&1 | grep -av SyntaxWarning

echo "### 2) 存通用健康门（v3_hr 特征 + val 选的 under-5% 复核点）"
$PY model/policy_select.py --ens-ckpt $V7 --probe-ckpt $HR \
  --backbone resnet50 --data ~/work/data/pd_v3 --tag v7_single \
  --cache-dir "$CACHE" --calibrated 0 \
  --save-gate ~/work/he-yi/model/checkpoints/health_gate_v3hr.pt \
  --save-gate-point best_under_5pct_review \
  --out results/policy_gate_under5.json 2>&1 | grep -av SyntaxWarning

echo "### 3) 可移植权重"
for f in best_v7 best_v3; do
  $PY model/export_portable.py --in /home/ma-user/work/new/model/checkpoints/$f.pth \
      --out ~/work/he-yi/model/checkpoints/${f}_portable.pt 2>&1 | grep -av SyntaxWarning
done
ls -la ~/work/he-yi/model/checkpoints/*portable* ~/work/he-yi/model/checkpoints/health_gate_v3hr.pt
echo "round2 done"
