# -*- coding: utf-8 -*-
"""审计：所有评测函数是否都调用了 .eval()。

背景（docs/11 §17.6）：曾有一个评测函数漏了 net.eval()，导致 BatchNorm 用
batch 统计而非 running 统计，ResNet50 单尺度精度从 61.73% 掉到 34.07%（差 27.7pp）。
这个 bug 修正后，基于旧数字得出的结论全部要打问号。

本脚本用**静态分析**找出：
  · 含 argmax 判精度的函数体里，是否出现 .eval() 或 @torch.no_grad()
  · 反向检查：是否有函数在 for 循环里反复 argmax 但从未 eval

不做 AST 那么重：按函数块扫描，检查"函数体内是否出现过 eval() 调用"。
真正的漏洞模式是「有 net(x) 前向 + argmax 比对，但整个函数没有 net.eval()」。

产出 results/eval_bug_audit.json
"""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def called_names(node):
    """收集函数体内被调用的属性名，如 net.eval -> 'eval'。"""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                out.add(f.attr)
            elif isinstance(f, ast.Name):
                out.add(f.id)
    return out


def attr_names(node):
    """收集所有属性访问名，如 torch.no_grad 里的 'no_grad'。"""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def scan_file(path):
    with open(path, encoding="utf-8") as f:
        src = f.read()
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [{"file": os.path.basename(path), "error": "SyntaxError: %s" % e}]

    findings = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = called_names(node)
        attrs = attr_names(node)
        # 这个函数像不像"评测函数"：有 argmax 且在做比较
        body_src = ast.get_source_segment(src, node) or ""
        if "argmax" not in body_src:
            continue
        # 只看真在算精度的（argmax 与 == 比较同时出现）
        if "==" not in body_src:
            continue
        has_eval = "eval" in calls
        has_no_grad = "no_grad" in attrs or "no_grad" in calls or \
                      "inference_mode" in attrs or "inference_mode" in calls
        # 是否真的做了网络前向（有 forward 调用，而不是纯 numpy）
        does_forward = any(k in body_src for k in ("net(", "model(", "bb(", "backbone("))
        findings.append({
            "file": os.path.basename(path),
            "func": node.name,
            "line": node.lineno,
            "has_eval": has_eval,
            "has_no_grad": has_no_grad,
            "does_forward": does_forward,
            "risky": bool(does_forward and not has_eval),
        })
    return findings


def main():
    md = os.path.join(ROOT, "model")
    rows = []
    for fn in sorted(os.listdir(md)):
        if not fn.endswith(".py"):
            continue
        rows.extend(scan_file(os.path.join(md, fn)))

    evals = [r for r in rows if "error" not in r]
    risky = [r for r in evals if r.get("risky")]
    # 有 forward 但既没 eval 也没 no_grad 的更可疑
    worst = [r for r in evals if r.get("does_forward")
             and not r.get("has_eval") and not r.get("has_no_grad")]

    rep = {
        "n_eval_like_functions": len(evals),
        "n_risky_no_eval": len(risky),
        "n_risky_no_eval_no_grad": len(worst),
        "risky": risky,
        "worst": worst,
        "note": "risky = 函数内做了网络前向且比对 argmax，但整个函数没有 .eval()。"
                "仅用 @torch.no_grad() 不足以修正 BatchNorm 统计量——"
                "no_grad 只关梯度，eval() 才切换 BN/dropout 行为。",
    }
    print(json.dumps({k: rep[k] for k in
                      ("n_eval_like_functions", "n_risky_no_eval",
                       "n_risky_no_eval_no_grad")}, indent=2), flush=True)
    for r in risky[:20]:
        print("  RISKY %-34s %-28s L%-5d eval=%s no_grad=%s"
              % (r["file"], r["func"], r["line"], r["has_eval"], r["has_no_grad"]),
              flush=True)

    out = os.path.join(ROOT, "results", "eval_bug_audit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
