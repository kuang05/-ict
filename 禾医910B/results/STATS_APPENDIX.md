# 禾医 · 统计附录与证伪台账（自动生成，禁止手改数字）

生成：2026-11-01 14:37:53 ｜ 来源全部是 `results/*.json` 原文，本文件不重算任何指标。

## 1. 主口径与它的热区间

| 项 | 值 |
|---|---|
| 交付三路融合 test（对外主口径） | **73.01%** |
| 同组合 val | 78.41% |
| test 样本量 / 95% CI 半宽 | 452 张 / ≈ ±4.4pp |
| val 源域近重复比例 | 1.1%（test 为 0%，故主口径干净） |

> 结论：**<1.5pp 的增益在官方口径上不可能被确认**；所有采纳判定都必须同时给出功效边界。

## 2. 选择层的上限（为什么不再投融合/选择）

| 指标 | 值 | 证据 |
|---|---|---|
| 16 成员 oracle（至少一路对） | 90.04 | `selection_ceiling.json` |
| 三路时的 oracle | 83.41 | 同上 |
| 置信 oracle（可实现上界） | 72.35 | 同上 |
| 全池 val 贪子实际接住 | 73.01%（Δ=+0.00pp） | `member_select_early.json` |
| 未接住 | **17.03pp** | 同上 |
| 随机抽 3~6 成员 ×60 次 | mean 72.41% / p95 73.90% / max 74.56% | 同上 |

> **随机对照是这一节的关键**：val 贪子的成绩低于随机子集分布的 p95 → 在 val 被 1.1% 近重复污染、test 只有 ±4.4pp 功效的条件下，"选组合"读到的就是噪声。以后任何"我选出更好组合"的主张必须先赢过同规模随机对照的 p95。

## 3. 头容量：域内有功效（p<1e-6），**跨域不兑现**——今晚最重要的一张表

| 对比（8,886 张 5 折 OOF） | Δ | 配对 95% CI | 证据 |
|---|---|---|---|
| mean 池化 mlp128_vs_linear | +2.12pp | [1.58, 2.69] | `cv_head_capacity.json` |
| mean 池化 mlp256_vs_linear | +2.82pp | [2.27, 3.38] | `cv_head_capacity.json` |
| mean 池化 mlp256_vs_mlp128 | +0.71pp | [0.2, 1.25] | `cv_head_capacity.json` |
| 两路线性 → mean_mlp128 单路 | +1.63pp | [1.1, 2.21] | `cv_fuse_sets.json` |
| 两路线性 → mean+maxv 双 MLP128 | +2.05pp | [1.54, 2.59] | `cv_fuse_sets.json` |
| 两路线性 → 线性+双 MLP128 三路 | +1.96pp | [1.46, 2.45] | `cv_fuse_sets.json` |
| 两路线性 → mean+maxv 双 MLP256 | +2.33pp | [1.78, 2.85] | `cv_fuse_sets.json` |

| McNemar 不一致对 | b/c | p | 证据 |
|---|---|---|---|
| CV 8,886 张：双 MLP128 | 384/181 | 0.0 | `mcnemar_report.json` |
| CV 8,886 张：双 MLP256 | 373/157 | 0.0 | `mcnemar_report.json` |
| 官方 452 张：加两路:mean_mlp128+maxv_mlp128 | 11/5 | 0.2101 | `mcnemar_report.json` |
| 官方 452 张：加两路+pn9 | 11/5 | 0.2101 | `mcnemar_report.json` |
| 官方 452 张：替换pn9:mean_mlp128 | 15/11 | 0.5572 | `mcnemar_report.json` |

B 层自己的结论（`cv_set_swap.json`，参照=两路线性 CV 0.8205，随机子集对照 size2 p95=+2.34pp）：最好组合 **mean_mlp128+mean_mlp256 Δ+2.63pp**，但**单个成员 mean_mlp256 就值 +2.34pp**——加第二个头只再多 +0.29pp，而这个宇宙只有 6/15/20 个子集，对照 p95≈该规模最大值，所以选哪一对分不出来，采纳理由只能用简约性。

把 **B 层（有功效的 CV）预先选出**的组合搬回官方 452 张，替换 pn9、其余照交付：

| CV 选出的组合 | CV Δ | 官方 val | 官方 test | Δtest | b/c | p | A 判据 |
|---|---|---|---|---|---|---|---|
| mean_mlp128+mean_mlp256 | +2.63pp | 0.7964 | 0.7301 | +0.00pp | 13/13 | 1.000 | 不过 |
| mean_linear+mean_mlp128+mean_mlp256 | +2.63pp | 0.7964 | 0.7301 | +0.00pp | 13/13 | 1.000 | 不过 |
| maxv_linear+mean_mlp128+mean_mlp256 | +2.60pp | 0.7970 | 0.7345 | +0.44pp | 12/10 | 0.832 | 不过 |
| maxv_mlp128+mean_mlp128+mean_mlp256 | +2.58pp | 0.7964 | 0.7301 | +0.00pp | 13/13 | 1.000 | 不过 |
| maxv_mlp256+mean_mlp128+mean_mlp256 | +2.45pp | 0.7975 | 0.7345 | +0.44pp | 14/12 | 0.845 | 不过 |
| maxv_linear+maxv_mlp256+mean_mlp256 | +2.42pp | 0.7981 | 0.7301 | +0.00pp | 12/12 | 1.000 | 不过 |

> **这一节改写了结论的措辞**：换头在域内是真的（CV +2.4~+2.6pp、CI 下界 >1.7pp、p<1e-6，见上表与 `cv_set_swap.json`），回到跨域口径只剩 +0.00~+0.44pp，而 val 每次都涨 +1.2~+1.4pp。所以**限制交付的变量是 PV(实验室)→田间的域差，不是探针容量**；对外不能再把「头容量」当方向卖，只能说「域内已榨干、跨域不兑现」。

> 官方 452 张上最强候选 **+1.33pp（b=11/c=5, p=0.21，不显著）**——不是结论冲突，是小样本没功效。按预先登记的 A/B/C 判据：**B 过、A 不过 → 只披露为候选，交付口径不变。**

## 4. 证伪台账（我们为什么不再投这些方向）

| 假设/方向 | Δtest(pp) | CI | 采纳 | 证据 |
|---|---|---|---|---|
| crop_pairwise | — | — | 否 | `crop_pairwise.json` |
| 16 成员全池 val 贪子选择 | 0.0 | [-1.99, 1.99] | 否 | `member_select_early.json` |
| member_select_final | 0.0 | [-2.65, 2.43] | 否 | `member_select_final.json` |
| member_select_hmix | 0.0 | [-1.99, 1.99] | 否 | `member_select_hmix.json` |
| member_select_hmix_final | 1.55 | [-0.66, 3.76] | 否 | `member_select_hmix_final.json` |
| member_select_latest | 0.0 | [-2.65, 2.43] | 否 | `member_select_latest.json` |
| 全池 val 贪子选择（并行会话） | 0.0 | [-1.99, 1.99] | 否 | `member_select_mine.json` |
| pairwise_expert | — | — | 否 | `pairwise_expert.json` |
| vitmix_h_mix | — | — | 否 | `vitmix_h_mix.json` |
| 四成员全子集消融（谁是瓶颈） | — | — | n/a | `ablate_members.json` |
| 窄带内部仲裁器（免费信号能否替外部复核） | — | — | n/a | `band_arbiter.json` |
| baseline_significance_val | — | — | n/a | `baseline_significance_val.json` |
| clean_val_sensitivity | — | — | n/a | `clean_val_sensitivity.json` |
| crop_constrained | — | — | n/a | `crop_constrained.json` |
| 作物后验约束解码 | — | — | n/a | `crop_constrained2.json` |
| cv_head_capacity | — | — | n/a | `cv_head_capacity.json` |
| cv_head_maxv | — | — | n/a | `cv_head_maxv.json` |
| CV 上有功效地选 pn9 该换成哪个池化×头组合 | — | — | n/a | `cv_set_swap.json` |
| 投票/置信门/分歧取最强 | — | — | n/a | `decision_rules.json` |
| 按类权重+收缩 | -2.65 | [-4.42, -1.11] | n/a | `fusion_classwise.json` |
| fusion_diff | — | — | n/a | `fusion_diff.json` |
| 特征级拼接探针 | — | [-8.63, -2.21] | n/a | `fusion_featurelevel.json` |
| fusion_weight_robustness | — | — | n/a | `fusion_weight_robustness.json` |
| 新头/新池化作为额外成员 | — | — | n/a | `member_diversity.json` |
| 给选择过程本身做嵌套 CV（定死成员 vs 每轮重选） | — | — | n/a | `nested_select_cv.json` |
| 门控工作点换人群会漂多少（含 8,886 张有功效的曲线形状） | — | — | n/a | `policy_transfer.json` |
| CV 的 0.82 与官方的 0.73 差在哪（人群难度/折内多训） | — | — | n/a | `population_gap.json` |
| 确认 1.5pp 需要多少张难人群标注图（功效模拟） | — | — | n/a | `power_required.json` |
| probe_capacity | 1.11 | [-0.66, 3.1] | n/a | `probe_capacity.json` |
| random_control_with_hmix | — | — | n/a | `random_control_with_hmix.json` |
| 二义复核的上限与盈亏线 | — | — | n/a | `second_opinion_headroom.json` |
| select_cv_stopping | — | — | n/a | `select_cv_stopping.json` |
| 选择层上限与随机对照 | 17.03 | — | n/a | `selection_ceiling.json` |
| 加入 SigLIP 第四路 | 0.22 | — | n/a | `siglip_fusion.json` |
| species_prior | 0.66 | [-1.99, 3.32] | n/a | `species_prior.json` |
| 物种先验强化 PlantNet 单路 | — | — | n/a | `species_prior_delivery.json` |
| 嵌套 CV 学组合器 | — | — | n/a | `stacked_combiner.json` |
| 把 CV 选出的组合拿回官方 452 张裁（B→A） | — | — | n/a | `swap_a_layer.json` |
| 均匀权重 vs 交付权重（回答“口径是调出来的”） | — | — | n/a | `uniform_vs_grid.json` |
| vit_res_probe | -0.66 | — | n/a | `vit_res_probe.json` |
| 输入分辨率轴 | — | — | n/a | `vit_size_probe.json` |
| member_replacement | — | — | n/a | `member_replacement.json` |

生成脚本：`model/stats_appendix.py`（只读 JSON，不重算）。任何数字争议回到对应 JSON 原文。
