# -*- coding: utf-8 -*-
"""禾医 · 全量回归一键跑（持续改进闭环）
==================================================================
一条命令跑完全部质量门禁，输出汇总表 + 机器可读报告（regression_report.json）。
改进循环：改代码 → 跑本脚本 → 看数字变化 → 再改。

包含:
  1. 单元测试      pytest tests/            （117 用例，纯本地）
  2. 检索评测      eval_retrieval.py        （30 标注用例，recall@3 / MRR）
  3. LLM 回归      eval_llm_judge.py        （44 用例 + LLM-Judge，需 HEYI_LLM_* 配置）
  4. KB 缺口审计   kb_gap_audit.py          （把 LLM 加戏信号转成 KB 补充候选）

用法:
  python evaluation/run_all.py                 # 全跑（需 API Key）
  python evaluation/run_all.py --no-llm        # 跳过 LLM 回归（无 Key/离线时）
  python evaluation/run_all.py --json out.json # 指定报告路径
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def run(name, args, timeout=1800):
    t0 = time.time()
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True,
                       timeout=timeout, encoding="utf-8", errors="replace")
    return {"name": name, "code": p.returncode, "secs": round(time.time() - t0, 1),
            "tail": (p.stdout or "").strip().splitlines()[-6:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--json", default=os.path.join(HERE, "regression_report.json"))
    args = ap.parse_args()

    steps = [
        ("单元测试", [os.path.join(HERE, "..", "tests"), "-q"], ["-m", "pytest"]),
        ("检索评测", [os.path.join("evaluation", "eval_retrieval.py")], []),
    ]
    if not args.no_llm:
        steps += [
            ("LLM回归", [os.path.join("evaluation", "eval_llm_judge.py")], []),
            ("KB缺口审计", [os.path.join("evaluation", "kb_gap_audit.py")], []),
        ]

    report = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}
    print("=" * 66)
    print("禾医 · 全量回归")
    print("=" * 66)
    for name, path_args, pre in steps:
        r = run(name, pre + path_args)
        report["steps"].append(r)
        flag = "PASS" if r["code"] == 0 else "FAIL"
        print(f"[{flag}] {name:10s} {r['secs']:7.1f}s  {r['tail'][-1] if r['tail'] else ''}")

    # 汇总关键指标
    metrics = {}
    for f, keys in (("evaluation/llm_judge_result.json", ("n", "summary")),
                    ("evaluation/retrieval_eval_result.json", ("n_cases", "recall@3", "MRR"))):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            for k in keys:
                if k in d:
                    metrics.setdefault(f.split("/")[-1], {})[k] = d[k]
    report["metrics"] = metrics
    json.dump(report, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("-" * 66)
    for f, m in metrics.items():
        print(f"{f}: {json.dumps(m, ensure_ascii=False)[:160]}")
    print(f"报告 -> {os.path.abspath(args.json)}")
    fails = [s["name"] for s in report["steps"] if s["code"] != 0]
    print("结论:", "全部通过 ✅" if not fails else f"失败项: {fails} ❌")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
