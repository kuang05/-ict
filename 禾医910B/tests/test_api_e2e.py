# -*- coding: utf-8 -*-
"""禾医 FastAPI 端点端到端测试（starlette TestClient，全离线可跑）。

运行: cd new && python -m pytest tests/test_api_e2e.py -q
契约来源(逐行读过的真实签名, 非猜测):
  app/main.py       GET / · GET /health · POST /chat · GET /chat/stream
                    POST /diagnose(multipart: file + text) · POST /diagnose_json(text/image_base64/image_url)
                    POST /followup(multipart: before + after) · GET /records · GET /export
                    MAX_UPLOAD_BYTES=12MB · _is_image(MIME 白名单 + PIL verify) · _read_records(容忍半行)
                    API_TOKEN 在 import 期从 HEYI_API_TOKEN 读取(改环境需 importlib.reload)
  app/agent_core.py image_diagnose(image_bytes=, image_url=, image_base64=, with_gradcam=) · record() · CONF_GATE
  app/followup.py   compare(before_feat, after_feat, before_pred, after_pred) -> verdict 改善/恶化/稳定

断言只打"降级契约"（hint/flow/状态码），不打模型精度：LLM 无凭证时 disabled，视觉底座可能加载失败。
"""
import base64
import concurrent.futures as cf
import importlib
import io
import json
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))

import agent_core
import main

REAL_RECORDS = os.path.join(ROOT, "app", "records.jsonl")
LEAF_Q = "番茄叶片背面有紫灰色霉层怎么办"
BLIGHT_Q = "番茄晚疫病已经出现中心病株了怎么处理"


# --------------------------------------------------------------------------- 素材
def _png_bytes(size=64, color=(40, 130, 45), dark_cols=0):
    """真图片（PIL 生成，PIL.verify() 过得去）；dark_cols 控制暗斑占比供复诊时序用。"""
    im = Image.new("RGB", (size, size), color)
    for y in range(size):
        for x in range(int(size * dark_cols)):
            im.putpixel((x, y), (12, 12, 12))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def leaf_png():
    return _png_bytes()


@pytest.fixture(scope="session")
def oversize_image():
    """只构造一次的 >12MB 合法图片。BMP 无压缩 -> 纯色即可撑到 12.6MB，生成成本≈0。"""
    im = Image.new("RGB", (2200, 2000), (30, 120, 40))
    buf = io.BytesIO()
    im.save(buf, "BMP")
    raw = buf.getvalue()
    assert len(raw) > main.MAX_UPLOAD_BYTES
    return raw


@pytest.fixture(scope="session")
def oversize_b64(oversize_image):
    return base64.b64encode(oversize_image).decode("ascii")


# --------------------------------------------------------------------------- 隔离
def _point_records_at(monkeypatch, path):
    """读端 RECORDS_PATH 在 main.py、写端在 agent_core.py —— 两个模块级同名变量，
    只改一个会让 /records 读到真实文件而写入落在别处，必须同时改。"""
    monkeypatch.setattr(main, "RECORDS_PATH", str(path), raising=False)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", str(path), raising=False)
    return path


@pytest.fixture(name="records_file")
def _records_file(tmp_path, monkeypatch):
    p = tmp_path / "records.jsonl"
    return _point_records_at(monkeypatch, p)


@pytest.fixture(autouse=True)
def _never_write_real_records():
    """安全网：任何用例都不许污染真实 app/records.jsonl（答辩留痕文件）。"""
    size0 = os.path.getsize(REAL_RECORDS) if os.path.exists(REAL_RECORDS) else -1
    yield
    size1 = os.path.getsize(REAL_RECORDS) if os.path.exists(REAL_RECORDS) else -1
    assert size1 == size0, "测试写入了真实 app/records.jsonl"


@pytest.fixture(name="client")
def _client(records_file):
    with TestClient(main.app) as c:
        yield c


def _degrade_ok(body):
    """图像诊断降级时的最小契约：有状态、有可展示的提示，绝不 500。"""
    img = body["image_tool"]
    assert img is not None
    if img.get("status") == "ok":
        assert img["top"]["confidence"] >= 0
        return
    assert img["status"] in ("endpoint_unavailable", "error"), img
    assert (img.get("hint") or img.get("detail")), img
    assert body["flow"] == "degraded", body
    assert isinstance(body["answer"], str) and body["answer"]


# --------------------------------------------------------------------------- 1 状态
def test_root_serves_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert os.path.exists(os.path.join(ROOT, "app", "static", "index.html"))


def test_health_reports_llm_classes_and_vision_flags(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert set(body) >= {"status", "llm", "classes", "image_endpoint", "vision_local"}
    assert isinstance(body["llm"], bool)
    assert isinstance(body["image_endpoint"], bool)
    assert isinstance(body["vision_local"], bool)
    assert body["classes"] == len(agent_core.kb.recs) >= 27
    assert body["image_endpoint"] == bool(agent_core.IMG_ENDPOINT)


def test_health_vision_flag_reflects_a_loadable_engine(client, leaf_png):
    """/health 的 vision 块必须区分"import 成功"与"权重真能加载"（曾一律亮绿灯）。

    仓库里一个权重都没有时跳过——那是"未随附素材"，不是缺陷；只要有候选权重，
    就必须能跑出预测（读不动又不回退，正是 best_v7.pth 在 torch≥2.12 上的老故障）。
    """
    import vision
    if not client.get("/health").json()["vision_local"]:
        pytest.skip("本机没有视觉模块，标志与实况一致")
    if agent_core.IMG_ENDPOINT:
        pytest.skip("配置了远程端点，降级路径本就合法")
    if not any(os.path.exists(os.path.join(vision.CKPT_DIR, n)) for n in vision.CKPT_CHAIN):
        pytest.skip("仓库未随附任何候选权重")
    r = agent_core.image_diagnose(image_bytes=leaf_png)
    assert r.get("status") == "ok", r


# --------------------------------------------------------------------------- 2 纯文字
def test_diagnose_text_only_needs_no_image(client, records_file):
    r = client.post("/diagnose", data={"text": LEAF_Q})      # urlencoded，不带任何 file 字段
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["flow"] == "diagnose"
    assert body["image_tool"] is None
    assert "来源: KB:" in body["answer"]
    assert body["mode"] in ("kb-template", "llm")
    assert os.path.exists(records_file)                      # 诊断必留痕
    assert json.loads(records_file.read_text(encoding="utf-8").splitlines()[-1])["class_id"]


def test_diagnose_empty_text_falls_back_to_qa_without_image(client):
    r = client.post("/diagnose", data={"text": ""})
    assert r.status_code == 200
    assert r.json()["flow"] in ("qa", "degraded", "unknown-drug")
    assert r.json()["image_tool"] is None


def test_chat_oversized_question_is_bounded(client):
    """回归：10 万字符 question 曾让检索 phrase 奖励循环跑 40s+（单请求占死 worker）。
    入口/检索层按 MAX_QUERY_CHARS=512 截断后必须快速返回。语义通道在冷进程首查要
    加载 BGE（数十秒），先打一次普通问题把它暖起来再计时。"""
    assert client.post("/chat", json={"question": "番茄叶片霉层"}).status_code == 200
    t0 = time.time()
    r = client.post("/chat", json={"question": "番茄叶霉病怎么治" * 12000})
    dt = time.time() - t0
    assert r.status_code == 200, r.text[:200]
    assert r.json()["answer"], "超长输入也必须有可展示的回答"
    assert dt < 20, f"超长 question 应在截断后快速返回，实测 {dt:.1f}s（修复前 40s+）"


def test_health_reports_broken_vision_module_honestly(client, monkeypatch):
    """/health 的 vision_local 只说明模块 import 成功；模块坏掉时必须如实亮红灯并给降级说明，
    不得谎报就绪（现场排障会被假阳性带偏）。"""
    monkeypatch.setattr(agent_core, "VISION_OK", False)
    monkeypatch.setattr(agent_core, "local_vision", None)
    body = client.get("/health").json()
    assert body["vision_local"] is False
    assert body["vision"]["module_loaded"] is False
    assert "vision" in body["vision"]["note"] or "降级" in body["vision"]["note"]


# --------------------------------------------------------------------------- 3 真图 base64
def test_diagnose_json_with_real_png_base64(client, leaf_png):
    r = client.post("/diagnose_json",
                    json={"text": "帮我看下这片叶子", "image_base64": base64.b64encode(leaf_png).decode()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert {"flow", "image_tool", "answer"} <= set(body)
    _degrade_ok(body)                       # 本地引擎缺失 -> 必须有 hint，而不是 500


def test_diagnose_multipart_with_real_png(client, leaf_png):
    r = client.post("/diagnose", data={"text": ""},
                    files={"file": ("leaf.png", leaf_png, "image/png")})
    assert r.status_code == 200, r.text
    _degrade_ok(r.json())


def test_diagnose_multipart_accepts_lang_form_field(client, leaf_png):
    """/diagnose 必须与 /chat 一样支持 lang 全链路透传。

    历史缺陷：template_report/llm_polish 早就有 lang 形参、/chat 也接了，
    但 /diagnose 的签名一直是 (file, text)，照片入口的双语能力**接口层不可达**
    ——docs/10 §3 记的"已修复"实际只修了 /chat 一侧。
    """
    r = client.post("/diagnose", data={"text": "", "lang": "en"},
                    files={"file": ("leaf.png", leaf_png, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    _degrade_ok(body)
    # 真跑通链路时（模板/LLM 都没被降级）必须出现 [EN] 行
    if body.get("flow") == "diagnose" and body.get("mode") == "kb-template":
        assert "[EN]" in body.get("answer", ""), body.get("answer", "")[:300]


def test_image_diagnose_actually_returns_predictions(client, leaf_png):
    if agent_core.IMG_ENDPOINT or not agent_core.VISION_OK:
        pytest.skip("无本地底座，交给端点或降级分支")
    r = agent_core.image_diagnose(image_bytes=leaf_png)
    assert r["status"] == "ok" and len(r["predictions"]) == 3, r


# --------------------------------------------------------------------------- 4 非图片
def test_diagnose_multipart_non_image_is_400(client):
    """回归护栏：非图片必须在入口 400，不许被降级成"请改用文字描述"（把输入错误伪装成能力不足）。"""
    r = client.post("/diagnose", data={"text": ""},
                    files={"file": ("note.txt", b"hello world", "text/plain")})
    assert r.status_code == 400, r.text
    assert "图片" in r.json()["detail"]


def test_diagnose_multipart_image_mime_but_garbage_bytes_is_400(client):
    r = client.post("/diagnose", data={"text": ""},
                    files={"file": ("fake.png", b"\x00\x01\x02not an image", "image/png")})
    assert r.status_code == 400, r.text      # PIL verify 这一层要拦住（main.py:46-57）


def test_diagnose_json_non_image_base64_is_400(client):
    r = client.post("/diagnose_json",
                    json={"text": "", "image_base64": base64.b64encode(b"hello world").decode()})
    assert r.status_code == 400, r.text


def test_diagnose_json_malformed_base64_is_4xx_not_500(client):
    r = client.post("/diagnose_json", json={"text": "", "image_base64": "!!!not base64!!!"})
    assert r.status_code in (400, 415, 422), r.text


def test_diagnose_multipart_empty_file_is_4xx(client):
    r = client.post("/diagnose", data={"text": LEAF_Q},
                    files={"file": ("empty.png", b"", "image/png")})
    assert 400 <= r.status_code < 500, r.text


# --------------------------------------------------------------------------- 5 超限
def test_diagnose_multipart_oversize_is_413(client, oversize_image):
    r = client.post("/diagnose", data={"text": ""},
                    files={"file": ("big.bmp", oversize_image, "image/bmp")})
    assert r.status_code == 413, r.text
    assert "12MB" in r.json()["detail"]


def test_diagnose_json_oversize_is_413(client, oversize_b64):
    r = client.post("/diagnose_json", json={"text": "", "image_base64": oversize_b64})
    assert r.status_code == 413, r.text[:200]


def test_diagnose_multipart_just_under_limit_is_accepted(client):
    """边界另一侧：略小于上限的合法图片不该被 413 拒掉（防止把 413 写死成无条件拒绝）。"""
    im = Image.new("RGB", (900, 800), (30, 120, 40))
    buf = io.BytesIO()
    im.save(buf, "BMP")
    raw = buf.getvalue()
    assert len(raw) < main.MAX_UPLOAD_BYTES
    r = client.post("/diagnose", data={"text": ""}, files={"file": ("ok.bmp", raw, "image/bmp")})
    assert r.status_code == 200, r.text


# --------------------------------------------------------------------------- 6 复诊
def test_followup_two_uploads_returns_verdict(client):
    before = _png_bytes(64, (40, 140, 45), dark_cols=0.5)     # 半幅暗斑
    after = _png_bytes(64, (40, 140, 45), dark_cols=0.0)      # 干净绿叶
    r = client.post("/followup", files={"before": ("b.png", before, "image/png"),
                                        "after": ("a.png", after, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "improved" and body["verdict_cn"] == "改善"
    assert body["signal_before"] > body["signal_after"]
    assert body["change_pct"] < -20                            # followup.THRESH
    assert body["advice"] and body["features_before"]["dark_pct"] > 0


def test_followup_single_upload_is_4xx_not_500(client):
    r = client.post("/followup", files={"before": ("b.png", _png_bytes(64, dark_cols=0.4), "image/png")})
    assert 400 <= r.status_code < 500, r.text
    assert r.status_code == 422                                # after 为必填 File(...)


def test_followup_unparsable_image_is_400(client):
    r = client.post("/followup", files={"before": ("b.png", b"hello", "image/png"),
                                        "after": ("a.png", _png_bytes(64), "image/png")})
    assert r.status_code == 400, r.text


def test_followup_oversize_is_413(client, oversize_image):
    r = client.post("/followup", files={"before": ("b.bmp", oversize_image, "image/bmp"),
                                        "after": ("a.bmp", oversize_image, "image/bmp")})
    assert r.status_code == 413, r.text[:200]


# --------------------------------------------------------------------------- 7 image_url
def test_diagnose_json_does_not_position_shift_image_url_into_bytes(client, monkeypatch):
    """回归：曾写成 agent_core.image_diagnose(inp.image_url, inp.image_base64)，
    而 image_diagnose 的第一位参数是 image_bytes —— URL 被当字节流喂给视觉引擎。"""
    seen = []

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return {"status": "endpoint_unavailable", "hint": "stub",
                "echo_image_url": kwargs.get("image_url")}

    monkeypatch.setattr(agent_core, "image_diagnose", spy)
    url = "https://example.com/leaf.png"
    r = client.post("/diagnose_json", json={"text": "番茄晚疫病", "image_url": url})
    assert r.status_code == 200, r.text
    args, kwargs = seen[0]
    assert args == (), f"URL 被位置传参占用了 image_bytes: {args!r}"
    assert kwargs["image_url"] == url
    assert kwargs.get("image_base64", "") == ""
    assert kwargs.get("image_bytes", b"") in (b"", None)
    assert r.json()["image_tool"]["echo_image_url"] == url      # JSON 体原样回传 URL


def test_diagnose_json_image_url_is_not_fetched_past_ssrf_guard(client, monkeypatch):
    monkeypatch.setattr(agent_core, "IMG_ENDPOINT", "http://127.0.0.1:9/fake-endpoint")
    r = client.post("/diagnose_json", json={"text": "", "image_url": "http://127.0.0.1:9/leaf.png"})
    assert r.status_code == 200, r.text
    img = r.json()["image_tool"]
    assert img["status"] == "error" and "SSRF" in str(img["detail"])   # agent_core.py:432-433
    assert r.json()["flow"] == "degraded"


def test_image_diagnose_prefers_bytes_over_url(client, leaf_png):
    """agent_core.py:394 字节流优先：同时给 bytes 与 URL 时不应去碰 URL（SSRF 面）。"""
    r = agent_core.image_diagnose(image_bytes=leaf_png,
                                  image_url="http://127.0.0.1:9/x.png")
    assert r["status"] in ("ok", "endpoint_unavailable", "error"), r   # 不抛异常、不抓内网 URL
    assert agent_core._url_safe("http://127.0.0.1:9/x.png") is False   # 回环地址被拒
    assert agent_core._url_safe("ftp://example.com/x.png") is False     # 非 http/https 被拒


# --------------------------------------------------------------------------- 8 半行 JSON
def _seed_records(path, good_id="aaaa11112222", tail='{"record_id":"bbbb", "ts":"2026-10-21 00:0'):
    line = json.dumps({"record_id": good_id, "ts": "2026-10-21 00:00:00",
                       "class_id": "Tomato___Late_blight", "confidence": 0.83,
                       "report": "【诊断】番茄晚疫病"}, ensure_ascii=False)
    path.write_text(line + "\n" + tail, encoding="utf-8")       # 尾行被截断（并发追加的中途状态）
    return good_id


def test_records_tolerates_truncated_last_line(client, records_file):
    gid = _seed_records(records_file)
    r = client.get("/records", params={"limit": 10})
    assert r.status_code == 200, r.text
    rows = r.json()
    assert [x["record_id"] for x in rows] == [gid]              # 坏行跳过，整页不 500


def test_export_tolerates_truncated_last_line(client, records_file):
    gid = _seed_records(records_file)
    r = client.get("/export")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/markdown")
    assert "attachment; filename=heyi_report.md" in r.headers["content-disposition"]
    assert gid in r.text and "番茄晚疫病" in r.text


def test_records_and_export_when_only_corrupt_line(client, records_file):
    records_file.write_text('{"record_id":"xxxx", "ts":"2026', encoding="utf-8")
    assert client.get("/records").status_code == 200
    assert client.get("/records").json() == []
    assert client.get("/export").status_code == 404             # 无可用记录 -> 404，不是 500


def test_records_missing_file_is_empty_not_500(client, records_file):
    assert not os.path.exists(records_file)
    assert client.get("/records").json() == []
    assert client.get("/export").status_code == 404


def test_custom_records_path_is_shared_with_tools_and_export(client, tmp_path, monkeypatch):
    path = tmp_path / "shared.jsonl"
    monkeypatch.setenv("HEYI_RECORDS_PATH", str(path))
    monkeypatch.syspath_prepend(os.path.join(ROOT, "agentarts"))
    import mcp_server

    with TestClient(mcp_server.build_http()) as tools:
        response = tools.post("/tools/record_diagnosis", json={
            "class_id": "Tomato___Late_blight", "confidence": 0.8,
            "report": "shared-record-regression",
        })
    assert response.status_code == 200
    record_id = response.json()["record_id"]
    assert json.loads(path.read_text(encoding="utf-8").strip())["record_id"] == record_id
    assert [row["record_id"] for row in client.get("/records").json()] == [record_id]
    exported = client.get("/export")
    assert exported.status_code == 200
    assert record_id in exported.text and "shared-record-regression" in exported.text


def test_custom_missing_records_path_does_not_read_default(client, records_file, tmp_path, monkeypatch):
    _seed_records(records_file)
    monkeypatch.setenv("HEYI_RECORDS_PATH", str(tmp_path / "missing.jsonl"))
    assert client.get("/records").json() == []
    assert client.get("/export").status_code == 404


def test_records_limit_is_clamped(client, records_file):
    _seed_records(records_file)
    assert client.get("/records", params={"limit": 0}).status_code == 200
    assert client.get("/records", params={"limit": -5}).status_code == 200
    assert len(client.get("/records", params={"limit": 5000}).json()) <= 500


# --------------------------------------------------------------------------- 9 X-Token
def test_endpoints_open_when_token_unset(client, records_file):
    if os.environ.get("HEYI_API_TOKEN"):
        pytest.skip("部署侧设置了 HEYI_API_TOKEN，演示开放模式不适用")
    assert main.API_TOKEN == ""                                  # 演示模式（未设环境变量）
    assert client.get("/records").status_code == 200
    assert client.get("/health").status_code == 200


def test_token_guard_requires_import_time_reload(monkeypatch, records_file):
    """API_TOKEN 在 main.py:22 于 import 期取值 —— 只改环境变量不 reload 是无效的，
    这里同时锁定「必须 reload」这一部署契约（运维改 env 后要重启进程）。"""
    if os.environ.get("HEYI_API_TOKEN"):
        pytest.skip("部署侧已设 HEYI_API_TOKEN，import 期固化的前提不成立")
    monkeypatch.setenv("HEYI_API_TOKEN", "s3cr3t-token")
    assert main.API_TOKEN == ""                                  # import 期已固化，未被环境变量影响
    importlib.reload(main)
    _point_records_at(monkeypatch, records_file)                 # reload 会把两张路径重置回真实文件
    try:
        assert main.API_TOKEN == "s3cr3t-token"
        with TestClient(main.app) as c:
            assert c.get("/records").status_code == 401           # 缺头
            assert c.get("/records", headers={"X-Token": "nope"}).status_code == 401
            assert c.get("/export").status_code == 401
            ok = c.get("/records", headers={"X-Token": "s3cr3t-token"})
            assert ok.status_code == 200, ok.text
            assert c.get("/export", headers={"X-Token": "s3cr3t-token"}).status_code in (200, 404)
            # 演示面向农户的公开端点不在 guard 名单内（main.py:138/170 只有 records/export）
            assert c.get("/health").status_code == 200
            assert c.post("/chat", json={"question": LEAF_Q}).status_code == 200
    finally:
        monkeypatch.delenv("HEYI_API_TOKEN", raising=False)
        importlib.reload(main)                                   # 复位，避免污染后续用例
        assert main.API_TOKEN == ""


# --------------------------------------------------------------------------- 10 并发留痕
def test_concurrent_diagnose_writes_two_complete_records(records_file):
    """回归：record() 追加写曾被 uvicorn 线程池交错写成半行 JSON（agent_core.py:452-463 已加锁）。"""
    def call(q):
        with TestClient(main.app) as c:
            r = c.post("/diagnose", data={"text": q})
            return r.status_code, r.json().get("record_id")

    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        results = [f.result() for f in (ex.submit(call, LEAF_Q), ex.submit(call, BLIGHT_Q))]
    assert [s for s, _ in results] == [200, 200], results
    ids = [rid for _, rid in results]
    assert all(ids) and len(set(ids)) == 2
    lines = records_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2, lines
    recs = [json.loads(ln) for ln in lines]          # 半行会在这里抛 JSONDecodeError
    assert sorted(r["record_id"] for r in recs) == sorted(ids)
    assert all(r["class_id"] and r["report"] for r in recs)


# --------------------------------------------------------------------------- 问答/SSE
def test_chat_json_returns_kb_answer(client):
    r = client.post("/chat", json={"question": LEAF_Q})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["flow"] == "diagnose" and "来源: KB:" in body["answer"]
    assert body["refs"]


def test_chat_stream_sse_frames_reassemble_answer(client):
    r = client.get("/chat/stream", params={"question": LEAF_Q})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    frames = [json.loads(ln[len("data: "):]) for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert frames[0]["event"] == "route" and frames[0]["flow"] == "diagnose"
    assert any(f["event"] == "source" for f in frames)
    answer = "".join(f["text"] for f in frames if f["event"] == "answer")
    assert "来源: KB:" in answer
    assert any(f["event"] == "record" for f in frames)           # 流内也给出留痕ID


def test_chat_high_risk_question_carries_escalation(client):
    r = client.post("/chat", json={"question": BLIGHT_Q})
    body = r.json()
    assert body["escalation"] and "植保站" in body["escalation"]


def test_diagnose_unknown_drug_guardrail_over_http(client):
    """输入侧护栏在 HTTP 层同样生效：编造农药不得给出配比。"""
    r = client.post("/chat", json={"question": "听说用神灭灵乳油治晚疫病特效，怎么配比？"})
    body = r.json()
    assert body["flow"] == "unknown-drug"
    assert "无法确认" in body["answer"]
    assert "神灭灵" not in body["answer"]
    assert not any(k in body["answer"] for k in ("稀释", "兑水", "倍液"))
