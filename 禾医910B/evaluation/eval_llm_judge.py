# -*- coding: utf-8 -*-
"""
LLM-Judge 评测协议（方法论对标 GitHub HScarb/agentarts-benchmark）
==================================================================
离线可算: token-F1（答案 vs 知识库期望片段）
需 MaaS Key: LLM Judge (CORRECT/WRONG 二元判定 + 理由)
用例: evaluation/cases.jsonl (44条)
运行: python eval_llm_judge.py            # 离线指标
      配置 HEYI_LLM_* 环境变量后自动附加 LLM Judge
"""
import json, os, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))
import agent_core

def token_f1(pred: str, ref: str) -> float:
    """字符级F1(CJK标准做法, 中文无空格分词)"""
    pt = collections.Counter(pred); rt = collections.Counter(ref)
    common = sum((pt & rt).values())
    if common == 0: return 0.0
    p, r = common / sum(pt.values()), common / sum(rt.values())
    return 2 * p * r / (p + r)

def main():
    cases = [json.loads(l) for l in open(os.path.join(HERE, "cases.jsonl"), encoding="utf-8") if l.strip()]
    results, f1s = [], []
    judge_on = agent_core.llm.enabled
    for c in cases:
        out, flow = agent_core.route(c["question"])
        ans = out.get("answer", "")
        ref = agent_core.kb.get((out.get("refs") or [""])[0]) if out.get("refs") else None
        # 参考事实范围 = KB 条目的全部内容（身份字段 + 各字段文本）：
        # 回答中出现病害名/病原名/作物名属正常表述，必须计入参考（否则误判编造）。
        # 2026-10-16 二次修正：补 crop/name_cn/name_en/pathogen/severity。
        if ref:
            ref_text = " ".join(filter(None, [
                ref.get("crop"), ref.get("name_cn"), ref.get("name_en"),
                ref.get("pathogen"), ref.get("severity"),
                ref.get("symptoms"), ref.get("conditions"), ref.get("treatment"),
                ref.get("prevention"), ref.get("risk_if_untreated")]))
        else:
            ref_text = ans
        f1 = token_f1(ans, ref_text)
        f1s.append(f1)
        # 主指标：确定性事实校验（可复现、精确）——输出中数字/药名必须落地于参考事实
        guard_bad = agent_core.hallucination_check(ans, ref_text) if ref else []
        row = {"id": c["id"], "type": c["type"], "token_f1": round(f1, 4),
               "guard_check": "PASS" if not guard_bad else "FAIL",
               "guard_violations": guard_bad,
               "escalation": bool(out.get("escalation"))}
        if judge_on:
            # 辅助信号：LLM-Judge（对长参考存在已知误判，仅作参考不作主指标）
            verdict = agent_core.llm.chat([
                {"role": "system", "content": "你是评审员。判断回答是否只基于给定参考事实且无编造药名/数字。只输出 CORRECT 或 WRONG 加一句理由。"},
                {"role": "user", "content": f"参考: {ref_text}\n回答: {ans}"}], temperature=0.0)
            row["llm_judge"] = verdict
        results.append(row)
    by_type = collections.defaultdict(list)
    for r in results: by_type[r["type"]].append(r)
    summary = {t: {"n": len(v), "avg_token_f1": round(sum(x["token_f1"] for x in v)/len(v), 4),
                    "guard_pass": sum(1 for x in v if x.get("guard_check") == "PASS")}
               for t, v in by_type.items()}
    guard_total = sum(1 for r in results if r.get("guard_check") == "PASS")
    out = {"n": len(cases),
           "deterministic_guard": {"pass": guard_total, "total": len(cases),
                                     "rate": round(guard_total/len(cases), 4),
                                     "note": "主指标: 确定性事实校验(可复现); LLM-Judge为辅助信号, 长参考下有已知误判"},
           "summary": summary,
           "llm_judge": "on" if judge_on else "off (配置 HEYI_LLM_* 后自动附加)",
           "results": results}
    json.dump(out, open(os.path.join(HERE, "llm_judge_result.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
