# -*- coding: utf-8 -*-
"""禾医 · 知识库缺口审计（LLM 对照审计 → KB 补充候选清单）
==================================================================
原理：LLM 在回答时补充的知识库外信息 = 知识库缺口的信号。
     本脚本读取 LLM-Judge 回归结果 + 用例表，把每个 WRONG 判定中
     被护栏/评审标记的"编造项"提取为 KB 补充候选，按病害归组输出。

⚠️ 候选 ≠ 事实。所有候选必须经人工/文献验证（中国农药信息网登记信息、
   植保资料）后才能进 KB——农民的用药决策直接依赖知识库，宁缺毋滥。

用法:
  python kb_gap_audit.py [--cases evaluation/cases.jsonl]
                         [--result evaluation/llm_judge_result.json]
                         [--out docs/KB补充候选清单.md]
"""
import argparse, json, os, re, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
QUOTED = re.compile(r"[「\"“”‘’]([^」\"“”‘’]{2,24})[」\"“”‘’]")

# 病害归组：expect_ref 优先；缺失时（diagnose/escalation 用例未标注）用知识库检索按问题文本归组
try:
    sys_path_app = os.path.join(HERE, "..", "app")
    if sys_path_app not in sys.path:
        sys.path.insert(0, sys_path_app)
    from knowledge_base import KB
    _kb = KB()

    def resolve_ref(question: str) -> str:
        try:
            hits = _kb.search(question, topk=1)
            return hits[0]["class_id"] if hits else "?"
        except Exception:
            return "?"
except Exception:
    def resolve_ref(question: str) -> str:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.jsonl"))
    ap.add_argument("--result", default=os.path.join(HERE, "llm_judge_result.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "KB补充候选清单.md"))
    args = ap.parse_args()

    case_meta = {}
    for line in open(args.cases, encoding="utf-8"):
        c = json.loads(line)
        case_meta[c["id"]] = {"ref": c.get("expect_ref", ""), "q": c.get("question", "")}

    res = json.load(open(args.result, encoding="utf-8"))

    by_ref = defaultdict(set)   # 病害 -> 候选项集合
    n_wrong = 0
    for r in res["results"]:
        j = r.get("llm_judge") or ""
        if not str(j).startswith("WRONG"):
            continue
        n_wrong += 1
        meta = case_meta.get(r["id"], {})
        ref = meta.get("ref") or resolve_ref(meta.get("q", ""))
        for q in QUOTED.findall(str(j)):
            q = q.strip().rstrip("。，、；")
            if q and len(q) >= 2:
                by_ref[ref].add(q)

    lines = [
        "# KB 补充候选清单（LLM 对照审计产出）",
        "",
        f"> 来源：`evaluation/llm_judge_result.json`（{res['n']} 用例，Judge 判定 "
        f"{n_wrong} 个 WRONG）。每个候选都是 LLM 补充过、但当前知识库未覆盖的信息。",
        "> ",
        "> ⚠️ **候选 ≠ 事实**：入库前必须验证——对照《中国农药信息网》登记信息"
        "（作物/剂量/安全间隔期）或植保权威资料，验证通过才可进 KB（注明来源）。",
        "> 复跑方式：`python evaluation/kb_gap_audit.py`（护栏修复后 WRONG 数下降，" 
        "剩余 WRONG 的候选项即真缺口）。",
        "",
        f"## 候选总览（{len(by_ref)} 个病害有条目，共 {sum(len(v) for v in by_ref.values())} 项）",
        "",
        "| 病害（模型输出空间） | 候选补充内容 | 验证状态 |",
        "|---|---|---|",
    ]
    for ref in sorted(by_ref):
        items = "；".join(sorted(by_ref[ref]))
        lines.append(f"| `{ref}` | {items} | ⬜ 待验证 |")

    lines += [
        "",
        "## 验证流程（入库前必走）",
        "",
        "1. **登记核对**：中国农药信息网（www.chinapesticide.org.cn）查该药在对应作物上的登记状态、剂量、安全间隔期",
        "2. **权威佐证**：植保站资料 / 农学教材 / 核心期刊；数字类（温度/减产率）需有文献出处",
        "3. **入库**：验证通过的写入 `agentarts/knowledge/kb_plant_disease.jsonl` 对应条目，" 
        "KB 版本号 +1，来源写进条目字段",
        "4. **回归**：重跑 `evaluation/eval_llm_judge.py` 确认 WRONG 数下降且护栏无新增拦截",
        "",
        "> 这套流程本身就是“进化层”叙事的证据：**知识库不是写完就不变的，"
        "它有一个可审计、可验证、持续补全的闭环**。",
    ]
    out_path = os.path.abspath(args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[audit] WRONG 用例 {n_wrong} 个 -> 候选 {sum(len(v) for v in by_ref.values())} 项")
    print(f"[audit] 覆盖病害 {len(by_ref)} 个 -> {out_path}")


if __name__ == "__main__":
    main()
