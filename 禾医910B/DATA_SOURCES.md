# 数据来源与许可登记（DATA_SOURCES）

> 用途：开源合规与数据治理。所有外部数据集逐条登记来源/许可/用量/映射。
> 原则：**只有登记了许可的数据才能进入训练**；NC（非商业）许可的数据可用于
> 比赛与研究并注明出处，但**不得随开源仓库再分发**（仓库只放下载指引）。

## 1. PlantVillage（实验室源域，主训练数据）
- 来源：ModelScope `OmniData/PlantVillage`（国内镜像，9.4MB/s）
- 许可：数据文件 © Mendeley / CC，引用 Mohanty et al., 2016
- 用量：PV27 子集 14,771 张（v3/v3_hr）/ 32,419 张（v4 系列）
- 位置：ModelArts 节点 `/home/ma-user/data/pv/`

## 2. PlantDoc v2（田间目标域，域适应 + test 452）
- 来源：PlantDoc（原始为网络采集田间图），本地整理为原图级留出
- 许可：CC BY 4.0（原数据集），本地 v2 整理遵循同许可
- 用量：train 6,723×3 / val 1,719 / test 452

## 3. AgML corn（第三方田间验证）
- 来源：AgML 开放数据（AI Institute for Agriculture）
- 用量：玉米田间 4,188 张（健康误报校准）+ 581 跨打包验证（docs/06）
- 结果：field_validation_corn_result.json（top1 74.38%）

## 4. Kaggle · Corn or Maize Leaf Disease（2026-10-06 新增）
- 来源：kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset
- 许可：Data files © Original Authors（**训练使用+引用可以，不得再分发**）
- 内容：Blight 1,146 / Common_Rust 1,306 / Gray_Leaf_Spot 574 / Healthy 1,162（实拍风格，非 PlantVillage 实验室背景）
- 位置：ModelArts 节点 `/home/ma-user/data/kaggle/corn/`
- 核验结论（2026-10-06 人工抽验 6 张）：图片为真实拍摄风格 ✓；
  **Blight 类症状混杂**（疑似锈病斑与多种枯萎混合），无法干净映射 → 不进训练；
  Healthy 类（1,162 张）因 27 类空间无 Corn___healthy 无法映射 → 不使用
- 映射执行：Gray_Leaf_Spot→Corn___Cercospora_leaf_spot Gray_leaf_spot（574）；
  Common_Rust→Corn___Common_rust（1,306）。共 1,880 张进 v5
- 状态：✅ 已核验入库
- ⚠️ 标签空间边界（重要）：27 类输出空间**不含** Target_Spot（1,404）、Spider_mites（1,676）
  （PlantDoc 源样本不足被剪枝）与 Corn___healthy（1,162，源缺失）——外部数据中这三类
  共 4,242 张无法映射已正确排除；实际入训 18,547 张（v5/v6/v7 共用 pv_extra）

## 5. Kaggle · Field-acquired Plant Disease Dataset（2026-10-06 新增）
- 来源：kaggle.com/datasets/alexzcheny/testdataset（"Field-acquired Plant Disease Dataset"）
- 许可：**CC BY-NC 4.0**（可比赛/研究使用+署名，不得再分发、不得商用）
- 内容：240 张田间实拍原图 + 分割 mask（cedar_apple_rust 80 / soybean_bacterial_blight 80 / wheat_stripe_rust 80）
- 可用部分：**Apple___Cedar_apple_rust 80 张田间图**（该类 PV 仅 275 张，为 27 类中最稀缺）；
  另两类不在 27 类空间，留作分割域适应素材
- 位置：ModelArts 节点 `/home/ma-user/data/kaggle/field_seg/`
- 核验结论：真实果园景深背景、橙色轮纹病斑典型 ✓（人工抽验）
- 状态：✅ 已核验，80 张进 v5/v6/v7 训练

## 6. 计划中（等待账号/API Key）
- Roboflow Universe：田间检测集（番茄/辣椒/葡萄，CC-BY 为主）— 待 API Key
- HuggingFace 数据集：备用源 — 待 Access Token
- 自采田间照片（100~300 张）：**不可替代的真数据**，拍摄指引 docs/09
