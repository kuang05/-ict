# 模型卡 · Model Card（禾医识别底座）

## 模型
- 生产底座：**ResNet50 + MixStyle 跨域版 27 类输出空间**（PlantDoc 协议，见下溯源节）。
- 资产两代：①39 类输出（ResNet18 基线，含 Background_without_leaves，仅历史对照，不交付）
- ②**27 类跨域版（ResNet50 + MixStyle，主力交付）**

## 权重真身与代码默认对照（2026-10-21 更新）
- **主识别底座默认 = `best_v7_portable.pt`**（ResNet50，27 类，test top1 **69.03%** / top3 85.40% / 高危漏诊 **6.14%**）。
  与 `best_v7.pth` 逐张量数值同指纹（sha256 `e62603d1…`），但重存为纯 CPU zip 格式，**torch 2.1 / 2.12 均可直接读取**。
- 回退链：`best_v7_portable.pt` → `best_v7.pth` → `best_v3_portable.pt`（66.81% / NPU 65.93%，有记录）→
  `best_v3.pth` → `best_v3_hr.pth`（代价敏感，健康门探针骨干）。加载器逐个试读，跳过原因写入 `/health`。
- **无泄漏重训 `best_v7c.pth`**（2026-10-21，pd_v3：train 6720 / val 1714 / test 452，交集已复验为 0）：
  test top1 **66.37%** / top3 86.50% / crop_acc 86.28%。仅作**无泄漏参照**，不与 v7 混用、不做 seed 挑选。
- **线上安全策略**：三档置信（0.78 / 0.15）+ 健康门（t=0.81）。
  val(1714) 选点、test(452) 单次评测：人工复核 **2.65%**，高危漏诊 **6.14% → 3.51%**；
  零漏诊点的真实代价是 **47.12%** 复核。完整前沿与证伪记录见 `docs/20-安全策略与代价前沿.md`。
- **健康门 `health_gate_v3hr.pt` 绑定 `best_v3_hr.pth` 的 2048 维特征**（探针内 `feat=v3_hr_backbone_avgpool_2048`），
  **不可替换骨干**；`best_v3_hr.pth` 仅作门探针骨干，其自身 test top1 不计入主精度口径。
- `best_v11.pth`（ResNet101, 67.92%）体积 164MB，**不随 new/ 交付**（超仓库限制），需时从 he-yi 取。
- 环境变量 `HEYI_VISION_CKPT` 可强制指定首选权重；缺失或不可读时按回退链自动选择。

## 跨版本可移植性（踩坑记录）
训练机为 torch 2.1.0 + 昇腾，其 `.pth` 在 torch ≥2.12 上 `torch.load` 直接报
`record size … does not match expected size`。`model/export_portable.py` 把张量落到 CPU/contiguous 后重存，
并逐张量 sha256 比对证明**数值未变**（`values_identical: true`）；仓库内 v7/v3 均提供 portable 版本。

## 数据
- 训练: PlantVillage 55,448 张（受控实验室拍摄）+ PlantDoc 训练集裁叶（真实田间）
- 评测: PlantVillage 随机分层 5%（2,772 张, seed=42）；PlantDoc test 452 个标注叶目标

## 指标
| 协议 | Top-1 | 备注 |
|---|---|---|
| **★ 对外主口径：三路异质融合（v7+DINOv2+PlantNet9, 27类, TTA）** | **73.01%** | **交付默认（`HEYI_QUALITY=best`），val 78.41%；权重 0.3/0.4/0.3 由 val 选出；`results/deploy_verify.json` 交付路径实测复核。72.35% 是上一版权重 0.2/0.4/0.4 的历史值** |
| **balanced 档：两路融合（v7+DINOv2, 27类, TTA）** | 70.80% | 实时交互默认；CPU 中位 259ms（`results/app_latency_local.json`） |
| PV 同分布（基线） | 99.31% | 39类 |
| PV 同分布（强增强） | 99.57% | 增强兼作正则。⚠ 该值在当前 `results/` 中无逐一对应的机读 JSON（历史训练记录），引用时请标注为历史值 |
| PlantDoc 零样本 | 28.32% | 域差如实披露 |
| PlantDoc 域适应+代价敏感 | 66.59% | 高危漏诊率 7.02% |
| PlantDoc 域适应（v3, 27类, TTA） | 66.81% | 原权重遗失，已由 NPU 重训复现（见下） |
| PlantDoc 域适应（v3 NPU 重训, 27类, TTA） | 65.93% | **昇腾 910B fp32 实跑**；best PDval 70.80%（原 69.63%） |
| PlantDoc 域适应（**v7 目标域数据规模化**, 27类, TTA） | **69.03%** | 外部田间数据 21,627 张（多来源），top3 85.40%；**随仓单模型权重**（泄漏披露见下节） |
| PlantDoc 域适应（**v7c 无泄漏重训**, 27类, TTA） | 66.37% | pd_v3 重训 20 ep（同配方、未挑 seed），top3 86.50%；**无泄漏参照，不随仓主用** |
| PlantDoc（8 模型集成, 27类, 3尺度 TTA） | 70.13% | 研究记录，权重未随仓；高危漏诊 5.26% |
| PlantDoc（5 折 R101 集成, 27类, TTA） | 69.69% | **已排除**：高危漏诊 9.65%，val 被训练折污染（97.96%） |
| PlantDoc 域适应（v13 全组合证伪, 30类, TTA） | 64.38% | 30类扩展+×1重复+MixUp+EMA 联合劣化——**v7 配方确认为局部最优** |
| PlantDoc 域适应（v8 = v7+高危加权×3, 27类, TTA） | 66.37% | 漏诊率 7.89%——加权二次证伪，见 docs/17 |

**对外主数字（随仓单模型 v7）：69.03% / top3 85.40% / 高危漏诊 6.14%；
线上健康门后：复核 2.65% 时漏诊 3.51%（val 选点，test 单次）。**
高危漏诊率口径：真实高危病害样本被判成“健康”的比例（114 个高危 test 样本，compute_hr.py）

## 数据泄漏与三口径披露（2026-10-21）
v7 权重训练于 `pd_v2`，其 train/val 中事后发现 **8 张与 test 逐字节相同**（3 train + 5 val，含 5 张 TYLCV）。
因此 69.03% 不是严格无泄漏数字。三个口径同时披露，不混用：

| 口径 | top1 | 说明 |
|---|---|---|
| v7 原始 test 452 | 69.03% | 含 8 张训练泄漏 |
| v7 无泄漏 444 子集 | **68.69%** | 剔除 8 张后复核（`results/eval_v7_noleak444.json`），泄漏量 0.34pp |
| v7c 无泄漏重训 452 | 66.37% | pd_v3 干净训练集重训，反映单次训练方差（`results/eval_test_best_v7c.json`） |

旧文档中的“干净集 444 张”是把从 train/val 剔除的 8 张错算到 test 上（test 仍为 452），已作废。

## 安全门指标（val 选点，test 单评）
| 指标 | val(1714) | test(452) |
|---|---|---|
| 健康/病害二分类准确率 | 94.57% | 95.35% |
| 病害召回（高危兜底方向） | 96.93% | 94.83% |
| 健康召回 | 92.27% | 96.13% |
| AUC（健康 vs 病害） | **0.9845** | — |
| 门阈值 t（`best_under_5pct_review`） | 0.81 | — |
| 复核率 / 高危漏诊 | 1.69% / 1.18% | **2.65% / 3.51%** |

> 仅健康门（τ=0）在 test 上复核 2.43%，漏诊同样 6.14%→3.51%；
> 6.14% 是 **TTA 协议**下的基线，App 单视图链路另行复测（`results/app_pipeline_452.json`）。

## 训练与部署溯源（2026-10-06 更新）
- **重训环境**：华为云 ModelArts 弹性开发节点 · 昇腾 910B（32GB HBM）· PyTorch 2.1.0 + torch_npu 2.1.0rc1 · CANN 7.0.RC1 · aarch64
- **重训配方**：与原 v3 逐项一致（ResNet50 + MixStyle p=0.5、20 epochs、batch 64、lr 3e-4、PV27=14,771 + PlantDoc 6,723×3、pv_per_class 600、seed 42）；NPU 上以 fp32 运行（CANN RC1 与 torch_npu rc1 的 fp16 GradScaler 兼容问题，见 docs/15）
- **结果**：best PDval **70.80%**（原 69.63%，+1.17pp）；test top1 65.93% / top3 84.07% / crop_acc 86.73%（452 裁叶 TTA，同协议）
- **产物**：`model/checkpoints/best_v3.pth` + `best_v3_train_record.json`；评测 `docs/eval_test_best_v3_npu.json`；训练日志 `docs/train_v3_npu.log`
- **数据获取**：PlantVillage 经 ModelScope（OmniData/PlantVillage）国内镜像直下；PlantDoc v2 为本地准备数据（原图级留出）
- **v7 目标域数据**：Kaggle 玉米集（1,880 张）+ Kaggle 田间分割（80 张）+ HF BD-Crop（test+train/valid 提取 19,647 张，CC BY-NC-SA 4.0）——全部许可与映射见 DATA_SOURCES.md
- **外部复核入口**：`tests/test_kb_bridge.py`（27类输出→39类知识库桥接校验）

## 局限与偏差
1. PlantVillage 为受控拍摄，田间光照/背景/多叶场景性能显著下降（已量化）；
2. 病害早期症状与近缘病害（早疫/晚疫）存在混淆；
3. 仅覆盖 14 种作物，未含储藏期病害与虫害全谱；
4. **"健康类"的难点是作物相关的**：跨打包验证实测健康玉米 0/40 误判为病害
   （47~81%置信度）——田间健康叶的逆境斑纹与病斑在模型特征空间不可分；
   但 27 类全局逐类统计（docs/17 §发现3）显示健康类平均迁移精度显著高于病害类（v3：78.5% vs 57.3%；v7：78.3% vs 64.9%），
   表述应为"特定作物的田间健康叶"而非全局结论；
   部署缓解：置信度门槛 + 健康类字段增广 + 人工复核；
5. AgML corn 第三来源验证：病害类 97.5%~100% / 健康类 0%（
   docs/field_validation_corn_result.json，同源语料跨打包协议）；
6. **精度瓶颈已定位为"域差"，不是模型容量**（2026-11-01 通宵实测，全部可在 `results/*.json` 回读，
   汇总见 `results/STATS_APPENDIX.md`，证伪台账 33 行）：
   - **权重层无增益**：均匀 1/3 与交付 0.3/0.4/0.3 在 452 张上同为 **73.01%（330/452）**，
     两者在 10 张上预测不同、但对错数相同；val 上均匀还更高（0.7859 vs 0.7841）（`uniform_vs_grid.json`）；
   - **头容量在域内为真、跨域不兑现**：8,886 张 5 折 CV 上把 pn9 换成 mean×MLP 头是显著的
     （最好组合 **+2.63pp，CI[+2.12,+3.13]，McNemar b406/c172，p<1e-6**；单个 mean_mlp256 就值 +2.34pp），
     但搬回官方跨域口径只有 **Δtest +0.00~+0.44pp**，而 val 每次都涨 +1.2~+1.4pp
     （`cv_set_swap.json` → `swap_a_layer.json`）；
   - **选择层读到的是噪声**：16 成员 oracle 90.04%，val 贪子选出的组合 test 仍是 73.01%，
     **低于随机子集对照的 p95（73.90%）**（`selection_ceiling.json`）；
   - **二义复核（含接大模型）有硬门槛**：δ=0.15 带内融合只有 38.8%，要过采纳判据需仲裁器带内 **≥49.3%**，
     而 7 个只用训练标签/预测本身的免费仲裁器最高 40.0%，28 个组合**无一例 p<0.05**（`band_arbiter.json`）；
   - **公开数据侧已见底**：能映射进这 27 类的公开田间图（hf_field 111,165 行中的 14,921 行）已全部进过训练，
     AgML corn 是 PlantDoc 衍生重打包（同源，不能当独立泛化证据）；
   - **评测功效是硬上限**（`power_required.json`）：现在这张 452 张 test，确认 1.5pp 提升的功效只有 **0.307**；
     要把它说到 80% 功效需要约 **1,233 张**同人群（田间难人群）标注图。在此之前，任何 <1.5pp 的变化
     **在结构上不可确认**——这不是模型问题，是样本量问题；
   - **CV 与官方不是同一个人群**（`population_gap.json`）：同一路 mean_linear 的分段 OOF 是
     train 0.8180 / val 0.8186 / **test 0.7699**，再叠上折内多训 ~1,371 张 val 的 +5.53pp
     → CV 报 0.82、官方报 0.73 的差距被完全解释；引用 CV 的 ±1.1pp 功效时必须写明它测的是 train+val 主导的人群；
   - **融合层到顶**（`ablate_members.json`）：四成员 15 个子集全按 val 选权、test 各评一次，
     **无一过采纳判据**，≥2 成员子集 test 全距只有 1.99pp（<452 张自身噪声 ±4.4pp）；
     单路最差的 DINOv2-S（66.81%）在同规模消融里贡献不为负 → 融合吃的是误差互补，不是单路精度；
   - → 还能涨分的**唯一路径是一手田间照片**：采集/去重与伪标注管线（`model/ingest_field_data.py`、
     `model/pseudo_label.py`）已就位，缺的是数据，不是算力，也不是调参。
7. 训练数据以欧美作物品种为主，本地品种表现未验证。

## 用途与禁用
- 用途：辅助诊断与防控决策参考，输出必须由农户/农技员结合实际确认；
- 禁用：作为唯一诊断依据直接施药；用于检疫执法判定。

## 维护
- 训练/评测脚本随仓库；数据来源与协议见 docs/06 与 MODEL_CARD 引用的结果文件。
