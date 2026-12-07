# 复现指南（REPRODUCE）—— 从零还原禾医识别底座全部实验

> 2026-12-07 技术整理入口：[训练数据与实验复现](../技术文档/04-训练数据与实验复现.md)、[运行配置与模型资源](../技术文档/06-运行配置与模型资源.md)。下文保留原实验配方和研究记录；当前应用的未校准门控复核须显式使用 `--calibrated 0`，资源恢复及 SHA-256 清单也见技术文档。

> 目标：任何人按本文档可在昇腾环境完整还原 v3/v4/v5/v6 全部训练与评测结果。
> 配套：`DATA_SOURCES.md`（数据许可）、`MODEL_CARD.md`（指标）、`docs/15`（环境实录）。
> ⚠️ 唯一不可复刻项：随机数在不同硬件（AMD ROCm vs 昇腾 910B）下无法逐位复现，
> 预期结果为同配方正常波动（±1pp，见 docs/17）。

## 1. 环境

| 组件 | 版本 | 获取 |
|---|---|---|
| 硬件 | 昇腾 910B（32GB HBM）单卡 | ModelArts 弹性开发节点（或任意 910B 环境） |
| 驱动/CANN | npu-smi 24.1.0 / CANN 7.0.RC1 aarch64 | 节点镜像预装 |
| Python | 3.9.18 | 节点 conda env `PyTorch-2.1.0` |
| torch + torch_npu | 2.1.0 + 2.1.0rc1 | 节点预装（⚠️ 勿升级 post17：需 CANN 正式版） |
| torchvision | 0.16.0 | `pip install --no-deps torchvision==0.16.0` |
| pyarrow / pandas | 任意近期版 | `pip install pyarrow pandas` |
| onnx（仅端侧转换） | 最新 | `pip install onnx`（⚠️ 会升 protobuf，评测时需 `export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`） |
| 环境变量 | — | `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |

## 2. 数据获取（含许可，详见 DATA_SOURCES.md）

### 2.1 PlantVillage（源域，868MB，实测 9.4MB/s）
```bash
curl -sL --retry 8 -C - -o pv.zip \
  "https://modelscope.cn/api/v1/datasets/OmniData/PlantVillage/repo?Revision=master&FilePath=raw/Plant_leaf_diseases_dataset_without_augmentation.zip"
mkdir -p data/pv && unzip pv.zip -d data/pv
# → data/pv/Plant_leave_diseases_dataset_without_augmentation/<39类目录>/
```

### 2.2 PlantDoc v2 → pd_v3（目标域，原图级去重）
```bash
# pd_v2 原始目录见仓库备份（heyi_data.tgz）；pd_v3 由脚本重建：
python scripts/rebuild_pd_v3.py --src ~/work/data/pd_v2 --out ~/work/data/pd_v3
# 语义：从 train/val 中删除与 test 逐字节相同的 8 张（3 train + 5 val），test 保持 452；
# 复验 train∩test = val∩test = 0。⚠️ 早期文档把 8 张错算到 test 上写成"444 张"，已作废。
# 训练/评测/安全分析统一使用 pd_v3；v7 原始权重训练于 pd_v2（含 8 张泄漏），
# 无泄漏重训版为 best_v7c.pth（见 §4）。
```

### 2.3 Kaggle 玉米集（外部田间，161MB，实测 11MB/s）
```bash
TOKEN=<Kaggle访问令牌, 格式 KGAT_xxx>   # ~/.kaggle/access_token
curl -sL -H "Authorization: Bearer $TOKEN" -o corn.zip \
  "https://www.kaggle.com/api/v1/datasets/download/smaranjitghose/corn-or-maize-leaf-disease-dataset"
unzip corn.zip -d data/kaggle/corn
```

### 2.4 Kaggle 田间分割集（240 张，847MB，CC BY-NC 4.0）
```bash
curl -sL -H "Authorization: Bearer $TOKEN" -o field_seg.zip \
  "https://www.kaggle.com/api/v1/datasets/download/alexzcheny/testdataset"
unzip field_seg.zip -d data/kaggle/field_seg
```

### 2.5 HF 田间数据集（12,423 张 test 分片，2GB，实测 15.7MB/s）
```bash
# ⚠️ 受限数据集：先在网页上点同意（HuggingFace 或 hf-mirror 同页面）
#    https://hf-mirror.com/datasets/Saon110/bd-crop-vegetable-plant-disease-dataset
T=<HF token, 格式 hf_xxx>
for i in 0 1 2 3; do
  curl -sL -H "Authorization: Bearer $T" -o test-0000$i-of-00004.parquet \
    "https://hf-mirror.com/datasets/Saon110/bd-crop-vegetable-plant-disease-dataset/resolve/main/data/test-0000$i-of-00004.parquet"
done
# 提取命中 27 类的图片（映射表内置）：
python scripts/extract_hf_field.py   # → data/pv_extra/<27类名>/hf_*.jpg
```
> ⚠️ **这条路已经判死，不必重跑**（2026-11-01 实测，`results/hf_field_probe.json`）：
> 该数据集 111,165 行 / 94 个标签里只有 **14,921 行**能映射进这 27 类（其余是香蕉/茶树/棉花/芒果/水稻/甘蔗），
> 而 `pv_extra` 早就含 **17,691 张同源图** → 可映射部分已全部进过训练，再抽一遍不会带来新信息。
> 脚本保留只为审计（`scripts/probe_hf_field.py` 是它的只读普查版）。

## 3. 外部数据目录结构（v5/v6 用）

```
data/pv_extra/                                   # --extra-data 指向此目录
├── Corn___Cercospora_leaf_spot Gray_leaf_spot/  # Kaggle 574 + HF 58
├── Corn___Common_rust/                          # Kaggle 1,306 + HF 131
├── Apple___Cedar_apple_rust/                    # field_seg 80 + (无HF)
├── Tomato___Bacterial_spot/                     # HF 214
├── Tomato___Early_blight/                       # HF 100
├── Tomato___Late_blight/                        # HF 192
├── Tomato___Leaf_Mold/                          # HF 96
├── Tomato___Septoria_leaf_spot/                 # HF 178
├── Tomato___Spider_mites Two-spotted_spider_mite/  # HF 168
├── Tomato___Target_Spot/                        # HF 142
├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/      # HF 537
└── Tomato___healthy/                            # HF 160
```
注：Corn___healthy（Kaggle 1,162 张）**不在 27 类输出空间**，不可用；
Kaggle Blight 类（1,146 张）症状混杂（人工抽验），**不进训练**。

## 4. 训练命令（配方逐版本对照）

```bash
P=data/pv/Plant_leave_diseases_dataset_without_augmentation
D=data/pd_v3
E=data/pv_extra

# v7 原始版（pd_v2 训练；含 8 张 test 泄漏，仅作历史对照）
# v7c 无泄漏重训（pd_v3；推荐复现口径）
python model/train_field_v3.py --pv-data $P --pd-root $D --backbone resnet50 \
  --epochs 20 --batch 64 --lr 3e-4 --workers 32 --pv-per-class 600 \
  --extra-data $E --pd-repeat 3 --mix-p 0.5 \
  --out model/checkpoints/best_v7c.pth --tag v7c

# v3 基线（PDval 70.80 / test 65.93）
python model/train_field_v3.py --pv-data $P --pd-root $D --epochs 20 --batch 64 \
  --workers 32 --out model/checkpoints/best_v3.pth --tag v3

# v3_hr 高危加权（历史：test 66.59 / 漏诊 7.02%）
python model/train_field_v3.py --pv-data $P --pd-root $D --epochs 20 --batch 64 \
  --workers 32 --high-risk-weight 3.0 --out model/checkpoints/best_v3_hr.pth --tag v3_hr

# v4a 补数据（test 66.15）｜v4b 补数据+加权（test 64.38）
python model/train_field_v3.py ... --pv-per-class 3000 --out .../best_v4a.pth --tag v4a
python model/train_field_v3.py ... --pv-per-class 3000 --high-risk-weight 3.0 --out .../best_v4b.pth --tag v4b

# v5 外部田间数据定向补强（Kaggle 玉米+field_seg，1,960 张）—— 训练中
# v6 v5 + HF 番茄/玉米家族（累计 3,936 张外部田间数据）—— 排队中
python model/train_field_v3.py ... --extra-data data/pv_extra --out .../best_v5.pth --tag v5
python model/train_field_v3.py ... --extra-data data/pv_extra --out .../best_v6.pth --tag v6
```
NPU 适配已内置（fp32/bf16 自动选择、损失 NPU 端累积）；**编译预热首轮 ~220s，后续 ~100s/epoch**。

## 5. 评测命令

```bash
# 单模型（test 452, TTA 224/288×翻转, 27 类）—— portable 权重任意 torch 版本可读
python model/eval_v3.py --ckpt model/checkpoints/best_v7c_portable.pt \
  --data data/pd_v3/test --backbone resnet50 --tta 1 --out results/eval_test_best_v7c.json

# 多模型概率集成
python model/eval_ensemble.py --ckpt ckpt1.pth ckpt2.pth ... \
  --data data/pd_v3/test --tta 1 --out results/eval_ens.json

# 安全-代价前沿：概率/特征缓存 + 校准 + 健康门（NPU/CPU 均可）
python model/eval_safety.py --ens-ckpt model/checkpoints/best_v7c_portable.pt \
  --probe-ckpt model/checkpoints/best_v7c_portable.pt model/checkpoints/best_v3_hr.pth \
  --data data/pd_v3 --tta 1 --cache-dir /tmp/heyi_safety_cache --out results/safety_v7c.json

# val 选点 + test 单次评测 + 导出线上门权重（纯 CPU）
python model/policy_select.py --ens-ckpt model/checkpoints/best_v7c_portable.pt \
  --probe-ckpt model/checkpoints/best_v3_hr.pth --data data/pd_v3 --tag v7c \
  --cache-dir /tmp/heyi_safety_cache --out results/policy_v7c_online.json \
  --save-gate model/checkpoints/health_gate_v3hr.pt --save-gate-point best_under_5pct_review \
  --extra-policies 0.78/1.0,0.15/0.81

# 发版链路复测（App 单视图，无 TTA）
python scripts/measure_app_pipeline.py --data data/pd_v3/test --out results/app_pipeline_452.json
```

## 6. 端侧转换与权重可移植化

```bash
# 训练机(torch2.1+昇腾) ckpt → 任意 torch 版本可读；逐张量 sha256 校验数值不变
python model/export_portable.py --in model/checkpoints/best_v7c.pth \
  --out model/checkpoints/best_v7c_portable.pt

python -c "torch.onnx.export(...)"   # 或见 model/deploy/ 说明
atc --model=best_v3.onnx --framework=5 --output=best_v3_Ascend310B4 \
  --soc_version=Ascend310B4 --input_format=NCHW --input_shape="input:1,3,224,224"
# → model/deploy/best_v3_Ascend310B4.om (OrangePi AIpro 可直接加载)
```

## 7. 结果档案（当前）

| 版本 | PDval | test top1 | top3 | 证据 |
|---|---|---|---|---|
| v3 (NPU fp32) | 70.80% | 65.93% | 84.07% | eval_test_best_v3_npu.json + train_v3_npu.log |
| v3_hr | — | 66.59% | — | results/best_v3_hr_train_record.json |
| v4a | 69.75% | 66.15% | 82.74% | eval_test_best_v4a.json |
| v4b | 70.68% | 64.38% | 82.96% | eval_test_best_v4b.json |
| 集成(4模型) | — | 66.59% | 85.18% | eval_ens_all4.json |
| v5 / v6 | — | 65.27% / 66.15% | — | logs/train_v5.log / train_v6.log |
| **v7（随仓主权重）** | 69.17% | **69.03%** | 85.40% | eval_test_best_v7.json；无泄漏 444 复核 68.69%（eval_v7_noleak444.json） |
| **v7c（无泄漏重训参照）** | 68.96% | **66.37%** | 86.50% | eval_test_best_v7c.json（pd_v3 重训，未挑 seed） |
| 8 模型集成（研究记录） | — | 70.13% | 86.06% | BEST_ensemble8_tta5.json（权重未随仓） |
| 5 折 R101 集成（已排除） | — | 69.69% | — | safety_kfold5.json（漏诊 9.65%，val 被污染） |

## 8. 已知不可复现项与协议更正（如实声明）

1. 跨硬件逐位复现不可行（AMD ROCm 原始权重已遗失；NPU 重训为同配方重建）；
2. HF 受限数据集需逐账号网页授权（一次性点击）；
3. Kaggle 玉米集 Blight 类因症状混杂未使用——若需使用须先人工逐张核验；
4. **数据泄漏更正（2026-10-21）**：pd_v2 的 train/val 中有 8 张与 test 逐字节相同
   （3 train + 5 val，其中 5 张属高危 TYLCV）。v7 原始权重因此见过这 8 张 test 图，
   其在 452 上的 69.03% 与 6.14% 漏诊率**偏乐观**。对策：① `rebuild_pd_v3.py` 从
   train/val 删除这 8 张并复验交集为 0；② 无泄漏 444 子集评测（`results/eval_v7_noleak444.json`）
   复核 v7 权重 = **68.69%**（泄漏量 0.34pp）；③ 在 pd_v3 上无泄漏重训 `best_v7c.pth`
   = **66.37%**（452，top3 86.50%，未挑 seed），作为无泄漏参照。对外三个口径同时披露，
   不把 69.03% 说成无泄漏结论。
5. **torch 版本可移植性**：训练机 torch 2.1 的 `.pth` 在 torch ≥2.12 上 `torch.load` 报
   `record size … does not match expected size`。交付的 `*_portable.pt` 经
   `export_portable.py` 重存并逐张量 sha256 校验，v7/v3 均已覆盖。

## 9. 复核 2026-11-01 全部结论的命令（除注明外都是 CPU，**不占 910B**）

前置缓存（缺任一条先补，别在缺证据的情况下读结论）：
`results/probs_v7_tta4.json`、`results/_base_members.npz`、`results/_pn_layer9_cache/{train,val,test}.npz`、
`results/_member_diversity_probs.npz`；权重 `model/checkpoints/{baseline_mobilenet_v2.pth,plantnet9_probe.npz}`。
每条命令都会**先复现一个已知锚点**（69.03/71.46/73.01/76.14 等），对不上就 abort 而不是给数。

| # | 命令 | 实测耗时 | 它证明什么（预期输出） |
|---|---|---|---|
| 1 | `python scripts/audit_numbers.py --strict` | <1 min | 文档里每个对外数字都能落到 JSON；未命中项须在 `ALLOWED_UNBACKED` 登记（Windows 编码坑已修） |
| 2 | `python model/audit_extra_leakage.py` | ~5 min | 48,956 文件 SHA256 + dHash 双级：**pv_extra/PV 对 pd_v3/test 精确 0、近似 0**；对 val 近似 19 |
| 3 | `python model/clean_val_sensitivity.py` | ~10 s | 剔掉那 19 张重搜格点：**仍选回 0.3/0.4/0.3，test 变化 0.00pp** |
| 4 | `python model/baseline_significance.py` | ~12 s（NPU）/CPU 约 12 min | 主口径 vs 最强同协议基线：**+5.53pp、McNemar p=0.0080、CI[+1.55,+9.51]**；逐成员：pn9 p=.069 / v7 p=.51 / **dino −0.66pp** |
| 5 | `python model/baseline_significance_val.py` | ~12 min（CPU） | 同一检验放 val(1714)：**+12.49pp、p=1.4e-33** → **选点乐观 ≈7pp**；对外只引 test |
| 6 | `python model/member_select.py --out results/x.json` | ~6 min | 18 成员贪子：val 涨到 .8011 而 **test 73.01%、Δ+0.00pp、CI 跨 0 → 不入选** |
| 7 | `python model/member_replacement.py` | ~3 min | 顶替 pn9 的最好组合 **+0.88pp（不达 1.5pp）**；随机权重对照 max 74.34% |
| 8 | `python model/select_cv_stopping.py` | ~1 min | **test-盲 CV 定停止步数**：折外精度随步数降（.7766→.7717）→ **k*=1**，证明贪子过拟合的是选择过程本身 |
| 9 | `python model/random_control_with_hmix.py` | ~1 min | 同池随机 6 成员对照：中位 72.35%、p95 74.12% → val 选出那组在第 **98.3** 百分位（有效应、缺功效） |
| 10 | `python model/pairwise_expert.py` / `model/crop_pairwise.py` | 2 / 8 min | 第 14/15 次证伪：窄门控精度 56% 但只触发 3 张；宽门控精度 11~33% → **val 自己选出"完全不干预"** |
| 11 | **需 910B**：`python model/vit_res_probe.py --sizes 630,756` | ~35 min | 518 对照 **max|Δp|=0.00000** 后，630 −1.77pp、756 −0.66pp → 推理期放大分辨率无效 |
| 12 | **需 910B**：`python model/vitmix_push.py --plans u4mix [--mix-p 0.5]` | 6 轮 ≈ 8.5 h | 端到端解冻 6~9 层 + 混合源域；`--mix-p` 默认关（v7 有 MixStyle、ViT 臂原本没有） |

### 9.1 同日 12:00 之后追加的复核命令（全部 CPU，零 NPU、零外部推理成本）

| # | 命令 | 实测耗时 | 它证明什么（预期输出） |
|---|---|---|---|
| 13 | `python model/uniform_weight_check.py` | <10 s | 均匀 1/3 与交付 0.3/0.4/0.3 在 452 张上**同为 330/452**（10 张预测不同、对错数相同）→ 权重层零增益 |
| 14 | `python model/cv_set_swap.py --trials 120` | ~4.5 min | 8,886 张 OOF 上 41 个组合全枚举：`mean_mlp128+mean_mlp256` **+2.63pp、CI[+2.12,+3.13]、b406/c172、p<1e-6**；单成员 mean_mlp256 已值 +2.34pp；随机子集对照 p95（并说明该宇宙只有 6/15/20 个子集，对照会退化） |
| 15 | `python model/swap_a_layer.py` | ~1 min | 把 14 选出的组合**替换 pn9** 回官方 452：**val +1.23~+1.40pp 而 Δtest +0.00~+0.44pp，无一过 A** → 瓶颈是域差不是容量 |
| 16 | `python model/nested_select_cv.py --repeats 20` | ~5 min | 给"选择过程本身"做嵌套 CV：相对全成员均匀 **+0.99pp、CI[+0.57,+1.42]、p<1e-4**，但**定死成员比每轮重选还高 0.10pp**、随机对照逐折赢自己 p95 的折数 **0/5**、作弊上界只高 0.39pp |
| 17 | `python model/ablate_members.py` | ~1 min | 四成员 15 个子集全按 val 选权：**无一过 A**，≥2 成员 test 全距 **1.99pp**；ρ(val,test)=0.85；逐成员贡献**必须同规模比** |
| 18 | `python model/band_arbiter_probe.py` | ~4 s | 7 个免费内部仲裁器 × 4 个 δ = 28 组合**无一例 p<0.05**；test 上无一个为正；外部 VLM 复核的硬门槛是**带内 ≥49.3%**（融合带内只有 38.8%） |
| 19 | `python model/population_gap.py` | ~30 s | 同一路 mean_linear 分段 OOF **train .8180 / val .8186 / test .7699**，加折内多训 1,371 张 val 的 +5.53pp → 解释"CV 0.82 vs 官方 0.73"；并给出 test 近重复子集反而更难（33 张 .5758 vs 419 张 .7422，n 太小只作待查） |
| 20 | `python model/power_required.py` | ~2 min | 452 张确认 1.5pp 的**功效只有 0.307**；要到 0.80 需 **≈1,233 张**同人群标注图（解析式与蒙特卡洛在推荐点互验） |
| 21 | `python model/policy_transfer.py` | ~1 min | 门控工作点换人群的漂移：同一 τ 复核率 +0.34~+3.06pp、保留 top1 −4.3~−5.4pp；8,886 张上"多复核→少漏诊"是**单调且有功效**的（2.86% [2.16,3.71] → 1.42% [0.93,2.16]） |
| 22 | `python model/stats_appendix.py` | <1 min | 把以上全部收进**证伪台账**（`results/STATS_APPENDIX.md`，现 42 行），每条带 verdict/证据文件名 |
| 23 | `python scripts/selftest_ingest_field_data.py` | ~30 s | 一手田间数据接入管线的 10 项精确断言（重复检查、中文 label_map、手算 top1/漏诊率与报告逐位一致）；`eng.predict` 内部仍需真卡冒烟一次 |
| 24 | `python -m pytest tests -q` | ~7 min | **152 项用例：148 通过 / 4 跳过**；其中 `test_predict_latency` 在超卖时按证据 skip（阈值 10s 未放宽），实测中位 4.30s 时通过 |
| 25 | `python scripts/smoke_app_e2e.py` | ~3 min | **起真进程**的端到端冒烟 **10/10**：服务 6.1s 起来、图片诊断出 27 类标签（engine=`resnet50_cpu`）、文字问诊出处方、假药被拒、留痕真的写入、SSE 五类事件齐全（route/source/escalation/answer/record）、MCP HTTP 形态**真暴露 8 个工具**且可调用。pytest 走 TestClient，证明不了这三件事 |

**判定门（全仓统一，事先登记不后改）**：Δtest ≥ +1.5pp **且** 配对 bootstrap 95% CI 下界 > 0，
且选择/停止规则**只用 val**；不满足就记证伪、不改交付口径。
