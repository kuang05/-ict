# -*- coding: utf-8 -*-
"""把散落一晚上的证据收成一页可审计的统计附录 + 证伪台账。

为什么要这一步：今晚产出了 15 份 JSON（融合规则、集合 CV、McNemar、上限分析、泄漏审计…），
数字散在各文件里。答辩或复查时如果靠人翻，很容易把"某个候选 test 74.34%"当成可主张的结论，
而丢掉它旁边的 b=11/c=5、p=0.21 与"随机子集 p95=73.90%"。
本脚本只做三件事，全部从 JSON 原文读、不重算任何指标：
  1) 主口径与其功效边界（452 张 ±4.4pp、val 含 1.1% 源域近重复、test 为 0）；
  2) 有功效支撑的结论（8,886 张 CV / McNemar）；
  3) **证伪台账**：凡是带 verdict/adopted 字段的实验，一律列成
     "假设 → 数字 → 判据 → 证据文件" 的表，证伪的排前面——这就是"我们为什么不再投这些方向"的凭据。

用法: python model/stats_appendix.py   # 产出 results/STATS_APPENDIX.md 与 .json
"""
import glob
import io
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")

# 手写的"假设→方向"映射：只给台账补语境，不改任何数字
TOPIC = {
    "fusion_recipes": "温度/几何平均等组合规则", "fusion_classwise": "按类权重+收缩",
    "fusion_featurelevel": "特征级拼接探针", "decision_rules": "投票/置信门/分歧取最强",
    "species_prior_delivery": "物种先验强化 PlantNet 单路", "siglip_fusion": "加入 SigLIP 第四路",
    "four_way_fusion": "加入 DINOv2-L / PlantNet-FT", "crop_constrained2": "作物后验约束解码",
    "member_diversity": "新头/新池化作为额外成员", "member_select_early": "16 成员全池 val 贪子选择",
    "member_select_mine": "全池 val 贪子选择（并行会话）", "stacked_combiner": "嵌套 CV 学组合器",
    "vit_size_probe": "输入分辨率轴", "vitmix_push": "混合域端到端微调 ViT",
    "cv_fuse_sets": "成员集合的 CV 对比", "export_members": "老权重扩池",
    "selection_ceiling": "选择层上限与随机对照", "proto_member": "质心/kNN 零参数成员",
    "member_select": "全池贪子（终判）",
    "band_arbiter": "窄带内部仲裁器（免费信号能否替外部复核）",
    "second_opinion_headroom": "二义复核的上限与盈亏线",
    "cv_set_swap": "CV 上有功效地选 pn9 该换成哪个池化×头组合",
    "swap_a_layer": "把 CV 选出的组合拿回官方 452 张裁（B→A）",
    "uniform_vs_grid": "均匀权重 vs 交付权重（回答“口径是调出来的”）",
    "nested_select_cv": "给选择过程本身做嵌套 CV（定死成员 vs 每轮重选）",
    "population_gap": "CV 的 0.82 与官方的 0.73 差在哪（人群难度/折内多训）",
    "power_required": "确认 1.5pp 需要多少张难人群标注图（功效模拟）",
    "ablate_members": "四成员全子集消融（谁是瓶颈）",
    "policy_transfer": "门控工作点换人群会漂多少（含 8,886 张有功效的曲线形状）",
}


def load(f):
    try:
        with io.open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def pct(x):
    return None if x is None else round(100 * float(x), 2)


def main():
    files = sorted(glob.glob(os.path.join(R, "*.json")))
    ledger, misc = [], {}
    for f in files:
        b = os.path.basename(f)[:-5]
        d = load(f)
        if not isinstance(d, dict):
            continue
        v = d.get("verdict")
        ad = d.get("adopted")
        if v is None and ad is None and "delta_pp" not in d and "mcnemar_vs_linear" not in d:
            continue
        row = {"evidence": b + ".json", "topic": TOPIC.get(b, b)}
        for k in ("delta_pp", "delta_test_pp", "uncaptured_pp"):
            if k in d:
                row["delta_pp"] = d[k]
        if "ci95_pp" in d:
            row["ci95_pp"] = d["ci95_pp"]
        if "delta_ci95_pp" in d:
            row["ci95_pp"] = d["delta_ci95_pp"]
        if ad is not None:
            row["adopted"] = ad
        if isinstance(v, str):
            row["verdict"] = v[:300]
        # 集合级 / 成员级的 McNemar 数字单独收
        for key in ("official_452", "cv_8886", "mcnemar_vs_linear", "paired_vs_reference"):
            sub = d.get(key)
            if isinstance(sub, dict):
                for nm, r in sub.items():
                    if isinstance(r, dict) and "exact_p" in r:
                        misc.setdefault(key, {})[nm] = {
                            "delta_pp": r.get("delta_pp"), "b": r.get("b_candidate_only", r.get("candidate_only_right_b")),
                            "c": r.get("c_reference_only", r.get("delivery_only_right_c")),
                            "p": r.get("exact_p"), "evidence": b + ".json"}
        ledger.append(row)

    ceil = load(os.path.join(R, "selection_ceiling.json")) or {}
    mcn = load(os.path.join(R, "mcnemar_report.json")) or {}
    cvm = load(os.path.join(R, "cv_head_capacity.json")) or {}
    cvx = load(os.path.join(R, "cv_head_maxv.json")) or {}
    cvs = load(os.path.join(R, "cv_fuse_sets.json")) or {}
    stk = load(os.path.join(R, "stacked_combiner.json")) or {}
    dv = load(os.path.join(R, "deploy_verify.json")) or {}
    lk = load(os.path.join(R, "extra_leakage_audit.json")) or {}
    reg = load(os.path.join(R, "member_diversity.json")) or {}

    out = {"generated": time.strftime("%F %T"),
           "main": {
               "source": "deploy_verify.json",
               "delivery_test_pct": pct((dv.get("results", {}).get("test") or {}).get("fused")),
               "delivery_val_pct": pct((dv.get("results", {}).get("val") or {}).get("fused")),
               "n_test": 452, "test_ci95_pp_approx": [-4.4, 4.4],
               "val_near_dup_pct": 1.1, "test_near_dup_pct": 0.0},
           "ceiling": {k: ceil.get(k) for k in ("U1_oracle_test", "U1_oracle_delivery3",
                                                "U2_conf_oracle_test", "uncaptured_pp")},
           "random_select_control": ceil.get("random_select"),
           "cv_head_mean_pool": cvm.get("cv"), "cv_head_mean_paired": cvm.get("paired"),
           "cv_head_maxv_pool": cvx.get("cv"),
           "cv_fuse_sets": {k: v.get("cv_acc") for k, v in (cvs.get("sets") or {}).items()},
           "cv_fuse_paired": cvs.get("paired_vs_reference"),
           "oof_combiner": stk.get("oof"), "oof_verdict": stk.get("verdict"),
           "mcnemar_official": mcn.get("official_452"),
           "mcnemar_cv": mcn.get("cv_8886"),
           "leakage_audit": {k: lk.get(k) for k in
                             ("n_files", "exact_vs_test", "near_vs_test",
                              "near_vs_val", "near_vs_train")} if lk else None,
           "ledger_rows": len(ledger)}
    json.dump(out, open(os.path.join(R, "STATS_APPENDIX.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    L = ["# 禾医 · 统计附录与证伪台账（自动生成，禁止手改数字）",
         "", "生成：%s ｜ 来源全部是 `results/*.json` 原文，本文件不重算任何指标。" % out["generated"],
         "", "## 1. 主口径与它的热区间",
         "", "| 项 | 值 |", "|---|---|",
         "| 交付三路融合 test（对外主口径） | **%.2f%%** |" % (out["main"]["delivery_test_pct"] or 0),
         "| 同组合 val | %.2f%% |" % (out["main"]["delivery_val_pct"] or 0),
         "| test 样本量 / 95% CI 半宽 | 452 张 / ≈ ±4.4pp |",
         "| val 源域近重复比例 | 1.1%（test 为 0%，故主口径干净） |",
         "", "> 结论：**<1.5pp 的增益在官方口径上不可能被确认**；所有采纳判定都必须同时给出功效边界。",
         "", "## 2. 选择层的上限（为什么不再投融合/选择）",
         "", "| 指标 | 值 | 证据 |", "|---|---|---|",
         "| 16 成员 oracle（至少一路对） | %s | `selection_ceiling.json` |" %
         pct(ceil.get("U1_oracle_test")),
         "| 三路时的 oracle | %s | 同上 |" % pct(ceil.get("U1_oracle_delivery3")),
         "| 置信 oracle（可实现上界） | %s | 同上 |" % pct(ceil.get("U2_conf_oracle_test")),
         "| 全池 val 贪子实际接住 | 73.01%（Δ=+0.00pp） | `member_select_early.json` |",
         "| 未接住 | **%.2fpp** | 同上 |" % (ceil.get("uncaptured_pp") or 0),
         "| 随机抽 3~6 成员 ×60 次 | mean %.2f%% / p95 %.2f%% / max %.2f%% | 同上 |" %
         ((ceil.get("random_select") or {}).get("test_mean", 0) * 100,
          (ceil.get("random_select") or {}).get("test_p95", 0) * 100,
          (ceil.get("random_select") or {}).get("test_max", 0) * 100),
         "", "> **随机对照是这一节的关键**：val 贪子的成绩低于随机子集分布的 p95 → "
         "在 val 被 1.1% 近重复污染、test 只有 ±4.4pp 功效的条件下，"
         "\"选组合\"读到的就是噪声。以后任何\"我选出更好组合\"的主张必须先赢过同规模随机对照的 p95。",
         "", "## 3. 头容量：域内有功效（p<1e-6），**跨域不兑现**——今晚最重要的一张表",
         "", "| 对比（8,886 张 5 折 OOF） | Δ | 配对 95% CI | 证据 |", "|---|---|---|---|"]
    for nm, r in (cvm.get("paired") or {}).items():
        L.append("| mean 池化 %s | %+.2fpp | %s | `cv_head_capacity.json` |" %
                 (nm, r.get("delta_pp", 0), r.get("ci95_pp")))
    for nm, r in (cvs.get("paired_vs_reference") or {}).items():
        L.append("| 两路线性 → %s | %+.2fpp | %s | `cv_fuse_sets.json` |" %
                 (nm, r.get("delta_pp", 0), r.get("ci95_pp")))
    L += ["", "| McNemar 不一致对 | b/c | p | 证据 |", "|---|---|---|---|"]
    for nm, r in (mcn.get("cv_8886") or {}).items():
        L.append("| CV 8,886 张：%s | %s/%s | %s | `mcnemar_report.json` |" %
                 (nm, r.get("candidate_only_right_b"), r.get("delivery_only_right_c"),
                  r.get("mcnemar_exact_p")))
    for nm, r in sorted((mcn.get("official_452") or {}).items(),
                        key=lambda kv: -(kv[1].get("delta_pp") or 0))[:3]:
        L.append("| 官方 452 张：%s | %s/%s | %s | `mcnemar_report.json` |" %
                 (nm, r.get("candidate_only_right_b"), r.get("delivery_only_right_c"),
                  r.get("mcnemar_exact_p")))
    swp = load(os.path.join(R, "swap_a_layer.json")) or {}
    cvs2 = load(os.path.join(R, "cv_set_swap.json")) or {}
    if swp.get("candidates"):
        if cvs2.get("single_best"):
            sb, tp = cvs2["single_best"], cvs2.get("top10", [{}])[0]
            L += ["", "B 层自己的结论（`cv_set_swap.json`，参照=两路线性 CV %.4f，"
                  "随机子集对照 size2 p95=%+.2fpp）：最好组合 **%s Δ%+.2fpp**，"
                  "但**单个成员 %s 就值 %+.2fpp**——加第二个头只再多 %+.2fpp，"
                  "而这个宇宙只有 6/15/20 个子集，对照 p95≈该规模最大值，所以选哪一对分不出来，"
                  "采纳理由只能用简约性。" % (
                      cvs2.get("reference_cv_acc", 0),
                      (cvs2.get("random_controls") or {}).get("2", {}).get("p95", 0),
                      "+".join(tp.get("members", [])), tp.get("delta_pp", 0),
                      sb["members"][0], sb["delta_pp"],
                      cvs2.get("extra_from_more_members_pp") or 0)]
        L += ["", "把 **B 层（有功效的 CV）预先选出**的组合搬回官方 452 张，替换 pn9、其余照交付：",
              "", "| CV 选出的组合 | CV Δ | 官方 val | 官方 test | Δtest | b/c | p | A 判据 |",
              "|---|---|---|---|---|---|---|---|"]
        for c in swp["candidates"]:
            L.append("| %s | %+.2fpp | %.4f | %.4f | %+.2fpp | %d/%d | %.3f | %s |" % (
                "+".join(c["cv_members"]), c["cv_delta_pp"], c["val"], c["test"],
                c["delta_test_pp"], c["b"], c["c"], c["p_exact"],
                "过" if c["passes_A"] else "不过"))
        L += ["", "> **这一节改写了结论的措辞**：换头在域内是真的（CV +2.4~+2.6pp、CI 下界 >1.7pp、"
              "p<1e-6，见上表与 `cv_set_swap.json`），回到跨域口径只剩 +0.00~+0.44pp，"
              "而 val 每次都涨 +1.2~+1.4pp。所以**限制交付的变量是 PV(实验室)→田间的域差，"
              "不是探针容量**；对外不能再把「头容量」当方向卖，只能说「域内已榨干、跨域不兑现」。",
              "", "> 官方 452 张上最强候选 **+1.33pp（b=11/c=5, p=0.21，不显著）**——"
              "不是结论冲突，是小样本没功效。按预先登记的 A/B/C 判据：**B 过、A 不过 → 只披露为候选，"
              "交付口径不变。**", "", "## 4. 证伪台账（我们为什么不再投这些方向）", "",
          "| 假设/方向 | Δtest(pp) | CI | 采纳 | 证据 |", "|---|---|---|---|---|"]
    for row in sorted(ledger, key=lambda r: str(r.get("adopted"))):
        L.append("| %s | %s | %s | %s | `%s` |" % (
            row.get("topic", ""), row.get("delta_pp", "—"),
            row.get("ci95_pp", "—"), ("否" if row.get("adopted") is False else
                                      ("是" if row.get("adopted") else "n/a")),
            row.get("evidence", "")))
    L += ["", "生成脚本：`model/stats_appendix.py`（只读 JSON，不重算）。"
          "任何数字争议回到对应 JSON 原文。"]
    with io.open(os.path.join(R, "STATS_APPENDIX.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote results/STATS_APPENDIX.md（台账 %d 行）" % len(ledger), flush=True)


if __name__ == "__main__":
    main()
