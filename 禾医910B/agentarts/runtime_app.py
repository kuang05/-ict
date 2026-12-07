# -*- coding: utf-8 -*-
"""
禾农智能体 · AgentArts 运行时部署入口（官方 SDK 包装）
======================================================
参考 huaweicloud/agentarts-sdk-python 官方模式:
    AgentArtsRuntimeApp + @app.entrypoint → 暴露 POST /invocations, GET /ping, WS /ws
    pip install agentarts-sdk

本文件把 agent_core 的智能体逻辑包装为 AgentArts 运行时标准服务:
    payload: {"message": "症状描述或问题", "session_id": "...", "image_base64": "可选"}
    return: {"response": "...", "refs": [...], "escalation": ..., "flow": ...}

SDK 未安装时自动退化为 FastAPI 本地服务(同样暴露 /invocations 与 /ping)，
保证"部署代码"在任何环境可验证。
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import agent_core
from knowledge_base import remember, context_expand   # 单源: app/knowledge_base.py（LRU 有界）

SDK_AVAILABLE = False
try:
    from agentarts.sdk import AgentArtsRuntimeApp, RequestContext  # noqa: E402
    SDK_AVAILABLE = True
except ImportError:
    from fastapi import FastAPI  # noqa: E402

# 会话记忆复用 app/knowledge_base.py 的单源实现（remember/context_expand，LRU 有界）。
# 原先这里的本地 SESSIONS 副本与 knowledge_base 逻辑重复，存在漂移与无界增长两处隐患。

def handle(payload: dict) -> dict:
    message = (payload or {}).get("message", "")
    sid = (payload or {}).get("session_id", "default")
    image_b64 = (payload or {}).get("image_base64", "")
    image_url = (payload or {}).get("image_url", "")

    img_result = None
    if image_b64 or image_url:
        # 必须按关键字传：image_diagnose 首位参数是 image_bytes，位置传参曾把 URL
        # 当字节流喂给视觉引擎、b64 落进 image_url 被 SSRF 防护整单拒绝（同 main.py 旧缺陷）。
        img_result = agent_core.image_diagnose(image_url=image_url, image_base64=image_b64)

    # 多轮: 短追问(<12字)自动带上一轮主题（省略式追问"那这种药打几次"）。
    # context_expand 返回的串**已包含**当前问题（"上一轮主题 + message"），故不能再拼 message，
    # 否则每次请求的问题都会被重复一遍（污染检索打分与留痕）。
    context_q = (context_expand(sid, message) if message else "")
    out, flow = agent_core.route(context_q or message, img_result)
    remember(sid, message, out.get("answer", ""))
    return {"response": out.get("answer", ""), "refs": out.get("refs", []),
            "escalation": out.get("escalation"), "flow": flow, "mode": out.get("mode")}

if SDK_AVAILABLE:
    app = AgentArtsRuntimeApp()

    @app.entrypoint
    async def handler(payload: dict, context: RequestContext = None) -> dict:  # noqa: F811
        return handle(payload or {})

    if __name__ == "__main__":
        app.run()
else:
    # SDK 未安装: 本地孪生服务(同样暴露 /invocations 与 /ping)
    from fastapi import FastAPI
    from pydantic import BaseModel
    import uvicorn

    web = FastAPI(title="HeYi AgentArts Runtime Twin")

    class InvokeIn(BaseModel):
        message: str = ""
        session_id: str = "default"
        image_base64: str = ""
        image_url: str = ""

    @web.post("/invocations")
    def invocations(inp: InvokeIn):
        return handle(inp.dict())

    @web.get("/ping")
    def ping():
        return {"status": "Healthy"}

    if __name__ == "__main__":
        uvicorn.run(web, host="0.0.0.0", port=int(os.environ.get("PORT", "8090")))
