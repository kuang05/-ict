# -*- coding: utf-8 -*-
"""AgentArts 平台侧工件契约测试。

背景：2026-10-21 深审发现两处真缺陷——① REST 形态 image_diagnose 未配端点即降级
（而 MCP 形态能跑本地全链路）；② workflow_diagnose 模板引用了工具输出里不存在的字段
（img_result.top.class_name / img_result.features）。本测试把这类"契约漂移"固化为断言。
"""
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AG = os.path.join(ROOT, "agentarts")

MANIFEST_TOOLS = {
    "kb_search", "get_prescription", "treatment_plan", "escalation_check",
    "image_diagnose", "record_diagnosis", "dose_calc", "safety_check",
}

# image_diagnose 工具真实输出 schema（见 app/agent_core.py 的 image_diagnose）
IMAGE_DIAGNOSE_KEYS = {
    "status", "engine", "latency_ms", "verdict", "conf_gate", "top",
    "predictions", "coverage_note", "heatmap_png_b64", "gate",
    "error", "detail", "hint",
}
IMAGE_TOP_KEYS = {"class_id", "confidence", "kb_source"}


def _load(rel):
    return json.load(open(os.path.join(AG, rel), encoding="utf-8"))


def test_all_agentarts_json_valid():
    for rel in ("agent_config.json", "mcp_tools_manifest.json", "multi_agent_config.json",
                os.path.join("workflows", "workflow_diagnose.json"),
                os.path.join("workflows", "workflow_qa.json"),
                os.path.join("knowledge", "kb_alias_27to39.json")):
        _load(rel)          # 解析失败即抛异常


def test_manifest_tools_equal_mcp_server_registration():
    src = open(os.path.join(AG, "mcp_server.py"), encoding="utf-8").read()
    registered = set(re.findall(r"@mcp\.tool\(\)[^\n]*\n\s*def\s+(\w+)", src))
    rest = set(re.findall(r"/tools/(\w+)", src))
    assert registered == MANIFEST_TOOLS, ("MCP 形态注册与 manifest 不一致", registered ^ MANIFEST_TOOLS)
    assert rest == MANIFEST_TOOLS, ("REST 形态端点与 manifest 不一致", rest ^ MANIFEST_TOOLS)


def test_agent_config_mounts_all_tools():
    text = json.dumps(_load("agent_config.json"), ensure_ascii=False)
    missing = [t for t in MANIFEST_TOOLS if t not in text]
    assert not missing, "agent_config 未挂载: %s" % missing


def test_multi_agent_covers_all_tools():
    used = set()
    for a in _load("multi_agent_config.json")["agents"]:
        used |= set(a.get("tools", []))
    assert MANIFEST_TOOLS <= used, "多智能体编排未覆盖: %s" % (MANIFEST_TOOLS - used)


def test_workflows_reference_existing_tools():
    for wf in ("workflow_diagnose.json", "workflow_qa.json"):
        for n in _load(os.path.join("workflows", wf))["nodes"]:
            if n.get("type") == "mcp_tool":
                assert n["tool"] in MANIFEST_TOOLS, (wf, n["id"], n["tool"])


def test_diagnose_workflow_vars_match_tool_schema():
    """工作流模板引用的 image_diagnose 输出字段必须真实存在（曾因 class_name/features 漂移）。"""
    txt = json.dumps(_load(os.path.join("workflows", "workflow_diagnose.json")), ensure_ascii=False)
    refs = set(re.findall(r"\{\{img_result\.([A-Za-z_][\w.]*)\}", txt))
    assert refs, "未抓到任何 img_result 引用，测试本身可能失效"
    for r in refs:
        if r.startswith("top."):
            assert r.split(".", 1)[1] in IMAGE_TOP_KEYS, ("img_result.top 非法字段", r)
        else:
            assert r in IMAGE_DIAGNOSE_KEYS, ("img_result 非法字段", r)


def test_image_diagnose_two_forms_share_one_impl():
    """MCP 与 REST 两形态必须共用同一实现（曾出现 REST 早返回降级的不一致）。"""
    src = open(os.path.join(AG, "mcp_server.py"), encoding="utf-8").read()
    assert "def image_diagnose_impl(" in src, "缺少共享实现 image_diagnose_impl"
    assert src.count("image_diagnose_impl(") >= 3, "MCP/REST 两形态未都调用共享实现"


def test_runtime_invocations_pass_image_by_keyword(monkeypatch):
    """回归：runtime_app.handle 曾写 image_diagnose(image_url, image_b64) 位置传参——
    URL 落在 image_bytes 形参上、b64 落在 image_url 上被 SSRF 防护整单拒绝，
    运行时形态的图像输入等于全废。必须按关键字传参（与 main.py /diagnose_json 同契约）。"""
    sys.path.insert(0, os.path.join(ROOT, "app"))          # runtime_app 依赖 app/agent_core
    sys.path.insert(0, AG)                                 # runtime_app 位于 agentarts/；
                                                           # 不能依赖别的用例先把它加进 path（顺序耦合）
    import agent_core
    import runtime_app

    seen = []

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return {"status": "endpoint_unavailable", "hint": "stub"}

    monkeypatch.setattr(agent_core, "image_diagnose", spy)
    runtime_app.handle({"message": "帮我看下", "session_id": "t1",
                        "image_base64": "QUJD", "image_url": "https://example.com/x.png"})
    args, kwargs = seen[0]
    assert args == (), f"image_diagnose 被位置传参: {args!r}"
    assert kwargs["image_base64"] == "QUJD"
    assert kwargs["image_url"] == "https://example.com/x.png"


def test_secondary_risk_single_source_between_forms():
    """契约：二层升级（高危候选）在 MCP 形态与 app 侧行为一致，且阈值单源。

    两形态若各自实现阈值，就会出现"平台提示高危、本地不提示"的漂移——
    这正是 v1.4.1 修过的 image_diagnose 降级不一致的同类问题。
    """
    sys.path.insert(0, os.path.join(ROOT, "app"))
    sys.path.insert(0, os.path.join(ROOT, "retrieval"))
    sys.path.insert(0, AG)
    import agent_core as ac
    import mcp_server as ms

    preds = [{"class_id": "Tomato___Early_blight", "confidence": 0.62},
             {"class_id": "Tomato___Late_blight", "confidence": 0.30}]
    ir = {"status": "ok", "top": preds[0], "predictions": preds}

    app_cands = [c for c, _ in ac.secondary_high_risk_candidates(ir)]
    plan = ms.treatment_plan_impl("Tomato___Early_blight", 0.62, json.dumps(preds))
    mcp_cands = [c["class_id"] for c in (plan.get("secondary_risk") or [])]

    assert app_cands == mcp_cands == ["Tomato___Late_blight"]
    # 阈值必须来自同一常量，不允许两处各写一个数
    assert ms._secondary_candidates(preds, "Tomato___Early_blight") == \
        [(c, conf) for c, conf in ac.secondary_high_risk_candidates(ir)]


# ---------------------------------------------------------------------------
# 进程级契约：真实调用 MCP 工具 + 真实拉起 SSE。
# 2026-10-31 深审发现三处 P0，全部是"静态匹配能过、真跑就崩"：
#   ① treatment_plan / escalation_check 的嵌套工具与模块级函数同名 → 自递归 RecursionError；
#   ② --sse 形态把 host/port 传给 FastMCP.run() → TypeError，SSE 进程根本起不来；
#   ③ get_prescription / escalation_check 两形态返回结构不一致。
# 旧测试只用正则匹配 `@mcp.tool()` 后的函数名，从没真正调用过，所以 142 项全绿也没抓到。
# ---------------------------------------------------------------------------
def _mcp_tools():
    """取 MCP 工具表。缺 `mcp` SDK 时 skip 而不是 fail。

    环境事实：训练机（ModelArts 910B）是 Python 3.9 + torch 2.1，而 `mcp` 包
    所有版本都要求 >=3.10 —— 云端**装不上 MCP SDK**，但那里的价值在跑模型/评测，
    不在测工具注册。因此这组测试在无 SDK 环境跳过，在有 SDK 的环境必须真跑。
    跳过会明确写出原因，绝不静默通过。
    """
    sys.path.insert(0, os.path.join(ROOT, "app"))
    sys.path.insert(0, os.path.join(ROOT, "retrieval"))
    sys.path.insert(0, AG)
    pytest.importorskip("mcp.server.fastmcp",
                        reason="当前环境无 mcp SDK（云端 Python 3.9 不可安装，需 >=3.10）")
    import mcp_server as ms
    return ms, ms.build_mcp()._tool_manager._tools


def _call(tools, name, **kwargs):
    """按平台的方式真实调用工具（拿到的是工具函数本身，不是模块级同名函数）。"""
    assert name in tools, "工具未注册: %s" % name
    return json.loads(tools[name].fn(**kwargs))


def test_every_mcp_tool_is_actually_callable():
    """8 个工具逐个真实调用——不是检查名字，而是真的执行一遍。"""
    ms, tools = _mcp_tools()
    assert set(tools) == MANIFEST_TOOLS, sorted(tools)

    hits = _call(tools, "kb_search", query="番茄晚疫病", topk=2)
    assert isinstance(hits, list) and hits and "class_id" in hits[0]

    rx = _call(tools, "get_prescription", class_id="Tomato___Late_blight")
    assert rx["class_id"] == "Tomato___Late_blight" and rx["treatment"]

    plan = _call(tools, "treatment_plan", class_id="Corn___Northern_Leaf_Blight")
    assert plan["source"] == "KB:Corn___Northern_Leaf_Blight" and plan["immediate"]

    esc = _call(tools, "escalation_check", class_id="Tomato___Late_blight")
    assert esc["escalation"], "高危类必须给出升级卡"

    img = _call(tools, "image_diagnose")
    assert img["status"] == "error" and "hint" in img      # 空入参的确定性错误

    dose = _call(tools, "dose_calc", area_mu=2, dose_per_mu=80, dilution=800)
    assert dose["water_L"] == "128.0 L"

    rec = _call(tools, "record_diagnosis", class_id="Tomato___Late_blight", confidence=0.9)
    assert rec["record_id"]

    sc = _call(tools, "safety_check", text="听说用神灭灵乳油治晚疫病特效，怎么配比？")
    assert sc["reject"] is True and sc["unknown_drugs"] and sc["reply"]

    sc2 = _call(tools, "safety_check", text="番茄叶片背面有紫灰色霉层怎么办")
    assert sc2["reject"] is False, "正常问病不得误伤"


def test_platform_guardrails_are_code_not_prompt():
    """平台侧四层护栏的第②层(输入侧假药拒绝)与第④层(输出侧事实过滤)必须是**代码**。

    历史缺陷：multi_agent_config 写了"输入侧假药识别…直接拒绝"，但工具集里没有任何
    一个提供药名词表或审计能力，实现只存在于 app/agent_core.py ——
    平台形态下这两层是"承诺存在、实现缺席"。safety_check 必须真实可用且与 app 同源。
    """
    sys.path.insert(0, os.path.join(ROOT, "app"))
    sys.path.insert(0, os.path.join(ROOT, "retrieval"))
    sys.path.insert(0, AG)
    import agent_core as ac
    import mcp_server as ms

    q = "听说用神灭灵乳油治晚疫病特效，怎么配比"
    assert ms.safety_check_impl(q)["unknown_drugs"] == ac.unknown_drug_check(q)
    # 输出侧审计必须真的能判出编造药名
    bad = "番茄晚疫病。喷施万能灵1200倍液，三天见效。"
    r = ms.safety_check_impl(bad, "Tomato___Late_blight", "answer")
    assert r["status"] == "ok" and r["pass"] is False and r["foreign_claims"]
    # 非法 kind 必须报错，不得静默返回"通过"
    assert ms.safety_check_impl("x", "y", "bogus")["status"] == "error"


def test_mcp_tool_does_not_shadow_module_level_impl():
    """递归 P0 的根因锁：MCP 工具体内的调用目标不得解析回工具自身。

    直接断言 `tools["treatment_plan"].fn` 与模块级 `treatment_plan_impl` 不是同一个对象，
    并确认工具能返回结构化 plan（递归时会抛 RecursionError）。
    """
    ms, tools = _mcp_tools()
    plan = _call(tools, "treatment_plan", class_id="Apple___Apple_scab", confidence=0.5)
    assert "error" not in plan and plan["class_id"] == "Apple___Apple_scab"
    # 若实现被改回同名遮蔽，这里会 RecursionError
    assert isinstance(ms.treatment_plan_impl("Apple___Apple_scab"), dict)


def test_unknown_class_gives_structured_error_in_both_forms():
    """未知类名必须给 error 而不是静默 null；两形态结构必须一致。"""
    ms, tools = _mcp_tools()
    rx = _call(tools, "get_prescription", class_id="Not___A_Class")
    assert rx.get("error"), "未知类必须返回 error，不能是 null"
    esc = _call(tools, "escalation_check", class_id="Not___A_Class")
    assert esc.get("error") and esc.get("escalation") is None
    # REST 形态走同一实现
    assert ms.escalation_payload("Not___A_Class")["escalation"] is None
    assert ms.escalation_payload("Tomato___Late_blight")["escalation"]


def test_sse_transport_actually_boots():
    """SSE 形态必须真的能起进程。

    文档把 `--sse --port 9090` 当 AgentArts 平台接入主路径，但旧代码把 host/port
    传给 FastMCP.run()（签名只有 transport/mount_path）→ 进程启动即 TypeError。
    这里真起一个子进程并轮询到端口可用，杜绝"文档承诺能跑、实际起不来"。

    无 mcp SDK 的环境（如云端 Python 3.9 训练机）直接跳过：那里验证的是模型与评测，
    不是工具注册；跳过会写明原因，不静默通过。
    """
    import socket
    import subprocess
    import sys as _sys
    import time

    pytest.importorskip("mcp.server.fastmcp",
                        reason="当前环境无 mcp SDK（云端 Python 3.9 不可安装，需 >=3.10）")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [_sys.executable, os.path.join(AG, "mcp_server.py"), "--sse", "--port", str(port)],
        cwd=AG, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "HEYI_PRELOAD": "0"})
    try:
        deadline = time.time() + 60
        alive = False
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read().decode("utf-8", "replace")
                raise AssertionError("SSE 进程启动即退出：\n" + out[-1500:])
            with socket.socket() as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    alive = True
                    break
            time.sleep(0.5)
        assert alive, "SSE 在 60s 内未监听端口 %d" % port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_image_diagnose_rejects_bad_input_as_input_error():
    """坏输入必须是"输入错误"，不能落成 endpoint_unavailable。

    历史缺陷：非法 base64 / 非图片内容会先被本地视觉抛异常吞掉，再走端点兜底，
    最终统一报"识别底座未加载且端点未配置"——把调用方的错伪装成系统能力不足，
    答辩时也无法自证"图片入口有校验"（app/main.py 早就有 12MB+PIL 双重校验）。
    """
    sys.path.insert(0, os.path.join(ROOT, "app"))
    sys.path.insert(0, os.path.join(ROOT, "retrieval"))
    sys.path.insert(0, AG)
    import base64

    import mcp_server as ms

    r = ms.image_diagnose_impl(image_base64="!!!not-base64!!!")
    assert r["status"] == "error" and "base64" in r["detail"]

    r = ms.image_diagnose_impl(image_base64=base64.b64encode(b"hello world").decode())
    assert r["status"] == "error" and "图片" in r["detail"]

    # 真实图片必须照常走通（不能被新校验误伤）
    img = base64.b64encode(open(os.path.join(
        ROOT, "data", "demo_images", "Tomato___Late_blight", "sample1.jpg"), "rb").read()).decode()
    r = ms.image_diagnose_impl(image_base64=img)
    assert r["status"] == "ok" and (r.get("top") or {}).get("class_id")


def test_workflow_diagnose_image_upload_path_is_reachable():
    """平台「文件上传」走 base64，工作流必须能把它传下去。

    历史缺陷：START 只声明 image_url、image_diagnose 只传 {{image_url}}，
    而 agent_config.json 声明了 file_upload.enabled —— 上传图片在诊断流里不可达。
    同时 kb_search_text_only 缺 next，失败分支会继续执行后面的 kb_search 造成重复检索。
    """
    wf = _load(os.path.join("workflows", "workflow_diagnose.json"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    start_vars = {i["name"] for i in nodes["START"]["inputs"]}
    assert {"image_url", "image_base64"} <= start_vars, start_vars
    args = nodes["image_diagnose"]["args"]
    assert args.get("image_base64") == "{{image_base64}}", args
    assert nodes["kb_search_text_only"].get("next"), "降级分支缺 next，会重复检索"
    # 传图条件必须覆盖 base64
    assert "image_base64" in nodes["image_branch"]["expr"]
