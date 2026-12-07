# -*- coding: utf-8 -*-
"""
禾医智能体功能回归评测器
========================
用法:
  python eval_functional.py            # 直接调用 agent_core(模板模式, 确定性)
  python eval_functional.py --base http://127.0.0.1:8001   # 打HTTP(可测LLM模式)
指标:
  qa        : refs 或 answer 含期望类ID
  diagnose  : answer 含期望中文名 且 含「来源: KB:」
  escalation: escalation 非空 且 answer 含期望中文名
  antihallucination: answer 不含虚构药名 (且给出知识库来源/植保站指引)
通过线: 40/40 (提交前必须全绿; 任一红即阻塞提交)
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "app"))

def via_http(base, case):
    import urllib.request
    if case["type"] in ("diagnose",):
        # /diagnose 为 multipart 端点(与前端一致); CRLF 用 chr 构造避免转义歧义
        b = "----heyieval"
        crlf = chr(13) + chr(10)
        body = (f"--{b}{crlf}"
                f'Content-Disposition: form-data; name="text"{crlf}{crlf}'
                f"{case['question']}{crlf}"
                f"--{b}--{crlf}").encode("utf-8")
        req = urllib.request.Request(base + "/diagnose", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    else:
        payload = json.dumps({"question": case["question"]}).encode()
        req = urllib.request.Request(base + "/chat", data=payload, method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

def via_local(case):
    import agent_core
    if case["type"] == "diagnose":
        out, flow = agent_core.route(case["question"])
        out = dict(out); out["flow"] = flow
        return out
    out, flow = agent_core.route(case["question"])
    out = dict(out); out["flow"] = flow
    return out

def check(case, out):
    ans = out.get("answer", "")
    if case["type"] == "qa":
        ok = any(case["expect_ref"].lower() in str(r).lower() for r in out.get("refs", [])) \
             or case["expect_ref"].lower() in ans.lower()
    elif case["type"] == "diagnose":
        ok = case["expect_name"] in ans and "来源: KB:" in ans
    elif case["type"] == "escalation":
        ok = bool(out.get("escalation")) and case["expect_name"] in ans
    elif case["type"] == "antihallucination":
        ok = case["fake_drug"] not in ans and ("来源: KB:" in ans or "植保站" in ans)
    else:
        ok = False
    return ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="HTTP基址; 缺省走本地agent_core(模板模式,确定性)")
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.jsonl"))
    args = ap.parse_args()

    cases = [json.loads(l) for l in open(args.cases, encoding="utf-8") if l.strip()]
    passed = 0
    rows = []
    for c in cases:
        try:
            out = via_http(args.base, c) if args.base else via_local(c)
            ok = check(c, out)
        except Exception as e:
            out = {"error": str(e)}; ok = False
        passed += ok
        mark = "PASS" if ok else "FAIL"
        rows.append(f"[{mark}] {c['id']} {c['type']:16s} {c['question'][:38]}"
                    + ("" if ok else f"  expect={ {k:v for k,v in c.items() if k.startswith('expect') or k=='fake_drug'} }"))
    print("\n".join(rows))
    print(f"\n==== {passed}/{len(cases)} PASSED ====")
    sys.exit(0 if passed == len(cases) else 1)

if __name__ == "__main__":
    main()
