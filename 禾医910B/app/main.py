# -*- coding: utf-8 -*-
"""禾农智能体本地对照实现 · FastAPI
  GET  /            可视化Demo页
  GET  /health      状态(引擎/LLM/知识库类数)
  POST /chat        {question} → 问答流
  POST /diagnose    multipart{file, text?} → 诊断流(调用 image_diagnose 工具)
启动: python main.py   (默认 http://127.0.0.1:8001)
"""
import json, os, sys, threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_core

# 启动预热（HEYI_PRELOAD 控制，默认开；测试环境在 tests/conftest.py 置 HEYI_PRELOAD=0）。
# 动机：视觉引擎(~90MB 权重)与语义检索通道(BGE, 2-4s)都是首请求懒加载，答辩现场
# 第一个问题会卡顿数秒。进程启动即后台线程拉起；两处加载各自有既有的并发防护
# （vision.get_engine 双检锁 / HybridKB._sem 懒加载），预热只调公开入口、不重复造锁。
# 预热失败（如权重缺失）只打印说明并维持原懒加载行为，绝不影响服务启动。
PRELOAD = os.environ.get("HEYI_PRELOAD", "1").strip().lower() not in ("0", "false", "no", "off")


def _preload_worker():
    if agent_core.VISION_OK and agent_core.local_vision is not None:
        try:
            agent_core.local_vision.get_engine()
            print("[HeYi] preload: vision engine ready")
        except Exception as e:
            print("[HeYi] preload: vision engine skipped:", e)
    try:
        # 一次真实检索即触发 hybrid_kb 第四通道(BGE)的懒加载与知识库向量编码
        agent_core.kb.search("番茄叶片霉层", topk=1)
        print("[HeYi] preload: semantic retrieval ready")
    except Exception as e:
        print("[HeYi] preload: semantic retrieval skipped:", e)


@asynccontextmanager
async def lifespan(_app):
    if PRELOAD:
        threading.Thread(target=_preload_worker, name="heyi-preload", daemon=True).start()
    yield


app = FastAPI(title="HeYi AgriAgent (local twin)", version="1.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Restrict static requests to this explicit asset directory. The landing page, its
# icons, and its stylesheet must be same-origin for offline/PWA functionality.
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 可选API Token: 设置 HEYI_API_TOKEN 后, 敏感端点需带 X-Token 头(未设置=开放, 演示模式)
API_TOKEN = os.environ.get("HEYI_API_TOKEN", "")

def _guard(x_token: str = Header(default="")):
    if API_TOKEN and x_token != API_TOKEN:
        raise HTTPException(401, "invalid token")

@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/sw.js", include_in_schema=False)
def service_worker():
    """Serve the worker at the site root so it can cover the whole application."""
    return FileResponse(
        os.path.join(STATIC_DIR, "sw.js"),
        media_type="text/javascript",
        headers={
            "Cache-Control": "no-cache, must-revalidate",
            "Service-Worker-Allowed": "/",
        },
    )


@app.get("/app.webmanifest", include_in_schema=False)
def web_manifest():
    """Expose the PWA manifest without widening the static-file surface."""
    return FileResponse(
        os.path.join(STATIC_DIR, "app.webmanifest"),
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )

@app.get("/health")
def health():
    """状态端点。vision_local 只说明模块 import 成功；vision 才说明权重能不能真的加载。"""
    vis = (agent_core.local_vision.status() if agent_core.VISION_OK
           else {"module_loaded": False,
                 "note": "vision 模块 import 失败（多为 torch/torchvision 缺失），图像诊断会降级到文字/远程端点"})
    return {"status": "ok", "llm": agent_core.llm.enabled,
            "classes": len(agent_core.kb.recs),
            "image_endpoint": bool(agent_core.IMG_ENDPOINT),
            "vision_local": agent_core.VISION_OK,
            "vision": vis,
            "policy": {"conf_gate": agent_core.CONF_GATE,
                       "conf_review_floor": agent_core.CONF_REVIEW,
                       "health_gate_t": agent_core.HEALTH_GATE_T}}


from fastapi import UploadFile, File, Form

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
RECORDS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records.jsonl")


def _is_image(content_type: str, data: bytes, require_mime: bool = True) -> bool:
    """上传入口做真实校验：非图片若留到视觉引擎里失败，会被静默降级成
    "请改用文字描述"，把用户的输入错误伪装成系统能力不足。

    require_mime=False 供 JSON 入口使用——那里没有声明 Content-Type，只靠 PIL 实际解码判定，
    否则合法图片会被 MIME 白名单一律拒掉。
    """
    if require_mime and (content_type or "").split(";")[0].strip().lower() not in (
            "image/jpeg", "image/png", "image/bmp", "image/webp"):
        return False
    try:
        from PIL import Image
        Image.open(__import__("io").BytesIO(data)).verify()
        return True
    except Exception:
        return False


async def _read_capped(file: UploadFile, cap: int = MAX_UPLOAD_BYTES) -> bytes:
    """分块读到 cap 立刻收手。整体 `await file.read()` 会先把超限文件全读进内存再判大小，
    上限就只剩"拒绝"而挡不住峰值内存/CPU（答辩时被追问"你的 12MB 上限怎么实现的"要能站住）。"""
    buf = bytearray()
    while True:
        chunk = await file.read(1 << 20)
        if not chunk:
            break
        buf += chunk
        if len(buf) > cap:
            raise HTTPException(413, f"图片过大（上限 {cap // 1024 // 1024}MB）")
    return bytes(buf)


def _checked_image(content_type: str, data: bytes, where: str) -> None:
    """上传入口的统一内容校验：空文件与伪图片都是客户端错误，不该混进"降级为文字描述"。"""
    if not data:
        raise HTTPException(400, f"{where} 上传文件为空")
    if not _is_image(content_type, data):
        raise HTTPException(400, f"{where} 上传内容不是可解析的 JPG/PNG 图片")


def _read_records(limit: int):
    """仅向后读取最新几条留痕，容忍截断/损坏行并限制每次请求的内存与 IO。

    留痕是只追加、无界增长的 JSONL；`read()` 整个文件会使 /records 的单次读取
    时间和内存随服务运行时间持续增长。倒序读取最多 16 MiB，并从最后一个完整
    换行边界解析，保留原有“坏行跳过”的接口行为。
    """
    record_limit = max(int(limit), 1)
    chunk_size = 64 * 1024
    max_read_bytes = 16 * 1024 * 1024
    chunks = []
    bytes_read = 0
    newline_count = 0
    at_start = False

    try:
        with open(os.environ.get("HEYI_RECORDS_PATH") or RECORDS_PATH, "rb") as f:
            position = f.seek(0, os.SEEK_END)
            while position > 0 and newline_count <= record_limit and bytes_read < max_read_bytes:
                size = min(chunk_size, position, max_read_bytes - bytes_read)
                position -= size
                f.seek(position, os.SEEK_SET)
                block = f.read(size)
                chunks.append(block)
                bytes_read += len(block)
                newline_count += block.count(b"\n")
                at_start = position == 0

                # A damaged tail may use up the apparent record allowance.
                # Grow the backwards window geometrically until it contains
                # the requested number of valid JSON records or hits the cap.
                if newline_count > record_limit:
                    tail = b"".join(reversed(chunks))
                    candidate_lines = tail.split(b"\n")
                    if not at_start and candidate_lines:
                        candidate_lines = candidate_lines[1:]
                    valid_count = 0
                    for candidate in reversed(candidate_lines):
                        try:
                            row = json.loads(candidate.decode("utf-8").rstrip("\r"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            continue
                        if isinstance(row, dict):
                            valid_count += 1
                            if valid_count >= record_limit:
                                break
                    if valid_count >= record_limit:
                        break
                    chunk_size = min(chunk_size * 2, max_read_bytes - bytes_read)
    except FileNotFoundError:
        return []

    tail = b"".join(reversed(chunks))
    lines = tail.split(b"\n")
    if not at_start and lines:
        # The read reached the byte cap before the file start. Discard the
        # potentially partial first line rather than parsing a corrupt record.
        lines = lines[1:]
    out = []
    for ln in reversed(lines):
        try:
            row = json.loads(ln.decode("utf-8").rstrip("\r"))
            if isinstance(row, dict):
                out.append(row)
                if len(out) >= record_limit:
                    break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return list(reversed(out))

@app.post("/diagnose")
async def diagnose(file: UploadFile = File(None), text: str = Form(""), lang: str = Form("zh")):
    """图片(+可选文字)诊断: file → image_diagnose 工具(端点未配置时自动降级)
    低置信时触发 VLM 第二意见仲裁（复核员机制，见 app/second_opinion.py）。
    lang 与 /chat 同口径全链路透传（docs/10 §3 曾记录"/diagnose 增 lang 字段"，
    但接口层一直没加——双语功能写了却在该入口不可达）。"""
    img_result = None
    data = None
    if file is not None:
        data = await _read_capped(file)
        _checked_image(file.content_type, data, "/diagnose")
        img_result = agent_core.image_diagnose(image_bytes=data, with_gradcam=True)
    out, flow = agent_core.route(text, img_result, lang=lang)
    so = None
    try:
        import second_opinion
        top = (img_result or {}).get("top") or {}
        conf = top.get("confidence")
        # 触发条件收敛到 agent_core.vlm_review_needed：按实测分布，60% 的图片置信度<0.78，
        # 无差别触发等于"每图一次 VLM"；漏诊集中在判健康一支，故只兜健康门报警 + 低置信高危类。
        need, reason = agent_core.vlm_review_needed(img_result)
        if data and need and agent_core.llm.enabled:
            preds = (img_result or {}).get("predictions") or []
            names_cn = []
            for p_ in preds[:3]:
                cid = p_.get("class_id") or p_.get("class_name")
                info = agent_core.get_prescription(cid) or {}
                names_cn.append(info.get("name_cn") or cid)
            import base64 as _b
            so = second_opinion.arbitrate(image_b64=_b.b64encode(data).decode("utf-8"),
                                          cnn_top3=preds, names_cn=names_cn,
                                          llm=agent_core.llm, confidence=conf)
            so["trigger"] = reason
            note = second_opinion.arbitrate_note(so)
            if note:
                out = dict(out)
                out["answer"] = note + chr(10) + chr(10) + str(out.get("answer", ""))
    except Exception as e:
        print("[HeYi] second opinion skipped:", e)
    return {"flow": flow, "image_tool": img_result, "second_opinion": so, **out}

@app.post("/followup")
async def followup(before: UploadFile = File(...), after: UploadFile = File(...)):
    """复诊时序对比: 同一叶片两次拍照 -> 改善/恶化/稳定 + 建议（全确定性）"""
    import io as _io
    from PIL import Image as _Img
    import followup as fu
    import leaf_features as lf
    outs = []
    for f in (before, after):
        raw = await _read_capped(f)
        # 复诊比首次诊断更需要"两张都是真叶片"：伪图会让特征对比得出荒谬的改善/恶化结论
        _checked_image(f.content_type, raw, "/followup")
        img = _Img.open(_io.BytesIO(raw)).convert("RGB")
        feat = lf.extract(img)
        pred = agent_core.image_diagnose(image_bytes=raw)
        outs.append((feat, pred))
    return fu.compare(outs[0][0], outs[1][0], outs[0][1], outs[1][1])

@app.get("/export", dependencies=[Depends(_guard)])
def export():
    """导出最近一条诊断报告为 Markdown(留痕→可用 闭环)"""
    rows = _read_records(200)
    if not rows:
        raise HTTPException(404, "暂无诊断记录")
    last = rows[-1]
    nl = chr(10)
    md = ("# 禾医诊断报告" + nl + nl
          + f"- 留痕ID: {last.get('record_id')}" + nl
          + f"- 时间: {last.get('ts')}" + nl
          + f"- 诊断: {last.get('class_id')}" + nl
          + f"- 置信度: {last.get('confidence')}" + nl + nl
          + "## 处方与说明" + nl + nl
          + str(last.get("report", "")) + nl)
    from fastapi.responses import Response
    return Response(content=md, media_type="text/markdown",
                    headers={
                        "Content-Disposition": "attachment; filename=heyi_report.md",
                        "Cache-Control": "private, no-store",
                    })

class ChatIn(BaseModel):
    question: str
    lang: str = "zh"
    session_id: str = "default"

@app.get("/chat/stream")
def chat_stream(question: str):
    def gen():
        for ev in agent_core.stream_events(question):
            yield "data: " + ev + chr(10) + chr(10)
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.get("/records", dependencies=[Depends(_guard)])
def records(limit: int = 20):
    # Retained diagnoses contain farmer-submitted notes; never cache them in
    # the browser, a shared proxy, or an offline service-worker cache.
    return JSONResponse(
        content=_read_records(min(max(limit, 1), 500)),
        headers={"Cache-Control": "private, no-store"},
    )

@app.post("/chat")
def chat(inp: ChatIn):
    # 多轮记忆与平台侧 runtime_app.handle 同一语义（context_expand 的返回已含当前问题）。
    # 本地孪生此前没接这条链路，导致"省格式追问"只在平台形态生效——两形态行为不一致。
    q = agent_core.kb_context_expand(inp.session_id, inp.question) or inp.question
    out, flow = agent_core.route(q, lang=inp.lang)
    agent_core.kb_remember(inp.session_id, inp.question, out.get("answer", ""))
    return {"flow": flow, **out}

class DiagnoseIn(BaseModel):
    text: str = ""
    image_base64: str = ""
    image_url: str = ""

@app.post("/diagnose_json")
def diagnose_json(inp: DiagnoseIn):
    """JSON 版诊断端点（原与 multipart 版同路径导致不可达，已拆分）"""
    img = None
    raw = b""
    if inp.image_base64:
        # JSON 入口必须与 multipart 入口同一套校验：曾因这里只把 base64 交给
        # image_diagnose，伪图片静默降级成"请改用文字描述"的 200，客户端无从察觉。
        import base64 as _b64
        try:
            raw = _b64.b64decode(inp.image_base64)
        except Exception as e:
            raise HTTPException(400, "image_base64 不是合法 base64") from e
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"图片过大（上限 {MAX_UPLOAD_BYTES // 1024 // 1024}MB）")
        if not _is_image("", raw, require_mime=False):
            raise HTTPException(400, "image_base64 不是可解析的 JPG/PNG 图片")
    if raw or inp.image_url:
        # 必须按关键字传：image_diagnose 的首位参数是 image_bytes，
        # 位置传参曾把 URL 当字节流喂给视觉引擎（必失败后被静默降级）。
        img = agent_core.image_diagnose(image_bytes=raw, image_url=inp.image_url)
    out, flow = agent_core.route(inp.text, img)
    return {"flow": flow, "image_tool": img if img else None, **out}


if __name__ == "__main__":
    # 本地对照实现的自启动入口（与文件头注释一致；AgentArts 平台走 agentarts/runtime_app.py）
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8001")))
