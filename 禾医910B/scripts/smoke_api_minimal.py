"""Check real HTTP services in an isolated copy without weights or API keys."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
from datetime import datetime
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
TOKEN = "heyi-local-smoke"
QUESTION = "\u756a\u8304\u665a\u75ab\u75c5\u5df2\u7ecf\u51fa\u73b0\u4e2d\u5fc3\u75c5\u682a\u4e86\u600e\u4e48\u5904\u7406"
FAKE_DRUG = "\u542c\u8bf4\u7528\u795e\u706d\u7075\u4e73\u6cb9\u6cbb\u665a\u75ab\u75c5\u7279\u6548\uff0c\u600e\u4e48\u914d\u6bd4\uff1f"
CLASS_ID = "Tomato___Late_blight"


def request(base, path, payload=None, raw=None, content_type=None, token=False):
    headers = {"X-Token": TOKEN} if token else {}
    if payload is not None:
        raw = json.dumps(payload).encode("utf-8")
        content_type = "application/json"
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(base + path, data=raw, headers=headers)
    try:
        response = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        body = response.read()
        text = body.decode("utf-8")
        if "application/json" in response.headers.get("Content-Type", ""):
            body = json.loads(text)
        else:
            body = text
        return response.status, body


def unused_port():
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


def multipart(files):
    boundary = "heyi-smoke-boundary"
    parts = []
    for field, content, mime in files:
        parts.extend([
            ("--" + boundary + "\r\n").encode(),
            (f'Content-Disposition: form-data; name="{field}"; filename="leaf.png"\r\n'
             f"Content-Type: {mime}\r\n\r\n").encode(),
            content, b"\r\n",
        ])
    parts.append(("--" + boundary + "--\r\n").encode())
    return b"".join(parts), "multipart/form-data; boundary=" + boundary


def run(report_path=None):
    results, processes, log_paths = [], [], {}

    def record(name, passed, detail=""):
        results.append({"name": name, "passed": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name, flush=True)

    def check(name, base, path, predicate=None, expected=200, **kwargs):
        status, body = request(base, path, **kwargs)
        passed = status == expected and (predicate is None or predicate(body))
        record(name, passed, "" if passed else f"HTTP {status}: {str(body)[:300]}")
        return body

    with tempfile.TemporaryDirectory(prefix="heyi-api-") as directory, ExitStack() as stack:
        root = Path(directory)
        # Copy only service sources and static/knowledge assets, never live records or weights.
        for name in ("app", "retrieval", "agentarts"):
            shutil.copytree(PROJECT / name, root / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "records.jsonl"))
        state = root / "state"
        state.mkdir()
        env = {key: value for key, value in os.environ.items() if not key.startswith("HEYI_")}
        env.update(HEYI_PRELOAD="0", HEYI_API_TOKEN=TOKEN,
                   HEYI_RECORDS_PATH=str(state / "records.jsonl"), HEYI_DEVICE="cpu",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
                   PYTHONIOENCODING="utf-8")

        def start(name, arguments, ready):
            port = unused_port()
            base = f"http://127.0.0.1:{port}"
            log_path = root / (name + ".log")
            log_paths[name] = log_path
            log = stack.enter_context(log_path.open("wb"))
            process = subprocess.Popen(
                [sys.executable, *[arg.replace("{port}", str(port)) for arg in arguments]],
                cwd=root, env={**env, "HOST": "127.0.0.1", "PORT": str(port)},
                stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            processes.append(process)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited with {process.returncode}")
                try:
                    if request(base, ready)[0] == 200:
                        return base
                except (OSError, TimeoutError):
                    pass
                time.sleep(0.2)
            raise RuntimeError(f"{name} was not ready within 60 seconds")

        try:
            app = start("app", ["app/main.py"], "/health")
            check("app.health.template_mode", app, "/health",
                  lambda body: body["status"] == "ok" and body["classes"] == 51
                  and body["llm"] is False and body["image_endpoint"] is False)
            check("app.page", app, "/", lambda body: "<html" in body.lower())
            check("app.pwa_manifest", app, "/app.webmanifest", lambda body: "icons" in body)
            check("app.service_worker", app, "/sw.js", lambda body: "fetch" in body)
            check("app.records.token_required", app, "/records", expected=401)
            check("app.export.token_required", app, "/export", expected=401)
            check("app.records.initially_empty", app, "/records", lambda body: body == [], token=True)
            check("app.export.initially_missing", app, "/export", expected=404, token=True)
            check("app.chat.required_question", app, "/chat", payload={}, expected=422)
            check("app.chat.traceable_diagnosis", app, "/chat", payload={"question": QUESTION},
                  predicate=lambda body: body["flow"] == "diagnose" and body["mode"] == "kb-template"
                  and body["refs"] and body["record_id"] and body["escalation"]
                  and "KB:" + CLASS_ID in body["answer"])
            check("app.chat.unknown_drug_rejected", app, "/chat", payload={"question": FAKE_DRUG},
                  predicate=lambda body: body["flow"] == "unknown-drug")
            check("app.diagnose_json.text", app, "/diagnose_json", payload={"text": QUESTION},
                  predicate=lambda body: body["flow"] == "diagnose" and body["image_tool"] is None)
            form = urllib.parse.urlencode({"text": QUESTION}).encode()
            check("app.diagnose.form", app, "/diagnose", raw=form,
                  content_type="application/x-www-form-urlencoded",
                  predicate=lambda body: body["flow"] == "diagnose" and body["refs"])
            check("app.diagnose_json.invalid_image", app, "/diagnose_json",
                  payload={"image_base64": base64.b64encode(b"not an image").decode()}, expected=400)

            from PIL import Image
            image = io.BytesIO()
            Image.new("RGB", (32, 32), (40, 130, 45)).save(image, format="PNG")
            png = image.getvalue()
            encoded = base64.b64encode(png).decode()
            check("app.diagnose_json.no_weights", app, "/diagnose_json", payload={"image_base64": encoded},
                  predicate=lambda body: body["flow"] == "degraded"
                  and body["image_tool"]["status"] == "endpoint_unavailable" and body["answer"])
            data, mime = multipart([("file", b"not an image", "image/png")])
            check("app.diagnose.invalid_upload", app, "/diagnose", raw=data, content_type=mime, expected=400)
            data, mime = multipart([("file", png, "image/png")])
            check("app.diagnose.no_weights", app, "/diagnose", raw=data, content_type=mime,
                  predicate=lambda body: body["flow"] == "degraded"
                  and body["image_tool"]["status"] == "endpoint_unavailable")
            data, mime = multipart([("before", png, "image/png"), ("after", png, "image/png")])
            check("app.followup.deterministic", app, "/followup", raw=data, content_type=mime,
                  predicate=lambda body: body["verdict"] == "stable" and body["change_pct"] == 0)
            events = check("app.sse.frames", app, "/chat/stream?" + urllib.parse.urlencode({"question": QUESTION}),
                           predicate=lambda body: "data: " in body)
            frames = [json.loads(line[5:].strip()) for line in events.splitlines() if line.startswith("data:")]
            record("app.sse.answer_and_sources", {"route", "source", "answer", "record"}
                   <= {frame["event"] for frame in frames}
                   and "KB:" + CLASS_ID in "".join(frame["text"] for frame in frames if frame["event"] == "answer"))

            tools = start("tools", ["agentarts/mcp_server.py", "--http", "--port", "{port}"], "/health")
            manifest = json.loads((root / "agentarts/mcp_tools_manifest.json").read_text(encoding="utf-8"))
            paths = {tool["path"] for tool in manifest["tools"]}
            check("tools.openapi.manifest", tools, "/openapi.json",
                  lambda body: {path for path in body["paths"] if path.startswith("/tools/")} == paths)
            check("tools.kb_search", tools, "/tools/kb_search", payload={"query": QUESTION, "topk": 2},
                  predicate=lambda body: bool(body) and body[0]["class_id"] == CLASS_ID)
            check("tools.get_prescription", tools, "/tools/get_prescription", payload={"class_id": CLASS_ID},
                  predicate=lambda body: body["class_id"] == CLASS_ID and body["treatment"])
            check("tools.treatment_plan", tools, "/tools/treatment_plan", payload={"class_id": CLASS_ID},
                  predicate=lambda body: body["source"] == "KB:" + CLASS_ID and body["immediate"])
            check("tools.escalation_check", tools, "/tools/escalation_check", payload={"class_id": CLASS_ID},
                  predicate=lambda body: bool(body["escalation"]))
            check("tools.image_diagnose.input_error", tools, "/tools/image_diagnose", payload={},
                  predicate=lambda body: body["status"] == "error" and body["hint"])
            check("tools.dose_calc", tools, "/tools/dose_calc",
                  payload={"area_mu": 2, "dose_per_mu": 80, "dilution": 800},
                  predicate=lambda body: body["water_L"] == "128.0 L")
            check("tools.safety_check", tools, "/tools/safety_check", payload={"text": FAKE_DRUG},
                  predicate=lambda body: body["reject"] is True and body["unknown_drugs"])
            saved = check("tools.record_diagnosis", tools, "/tools/record_diagnosis",
                          payload={"class_id": CLASS_ID, "confidence": 0.8, "report": "minimal-smoke-record"},
                          predicate=lambda body: bool(body["record_id"]))
            check("app.records.includes_tool_record", app, "/records", token=True,
                  predicate=lambda body: saved["record_id"] in {row["record_id"] for row in body})
            check("app.export.includes_tool_record", app, "/export", token=True,
                  predicate=lambda body: saved["record_id"] in body and "minimal-smoke-record" in body)

            runtime = start("runtime", ["agentarts/runtime_app.py"], "/ping")
            check("runtime.ping", runtime, "/ping", lambda body: body["status"] == "Healthy")
            check("runtime.invocations", runtime, "/invocations",
                  payload={"message": QUESTION, "session_id": "minimal-smoke"},
                  predicate=lambda body: body["flow"] == "diagnose" and body["mode"] == "kb-template"
                  and body["refs"] and "KB:" + CLASS_ID in body["response"])
            rows = [json.loads(line) for line in (state / "records.jsonl").read_text(encoding="utf-8").splitlines()]
            record("records.shared_file_valid_jsonl", len(rows) >= 3 and all(row["record_id"] for row in rows))
            record("records.default_files_untouched", not (root / "app/records.jsonl").exists()
                   and not (root / "agentarts/records.jsonl").exists())
        except Exception as error:
            record("scenario.completed", False, f"{type(error).__name__}: {error}")
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        record("services.stopped", bool(processes) and all(process.poll() is not None for process in processes))
        failed = sum(not item["passed"] for item in results)
        report = {
            "recorded_at": datetime.now().astimezone().isoformat(), "python": platform.python_version(),
            "platform": platform.platform(), "scope": "isolated sources; no weights, API keys or model downloads",
            "dependencies": {name: metadata.version(name) for name in
                             ("fastapi", "uvicorn", "pydantic", "python-multipart", "numpy", "Pillow")},
            "passed": len(results) - failed, "failed": failed, "checks": results,
        }
        if failed:
            report["service_log_tails"] = {name: path.read_text(encoding="utf-8", errors="replace")[-4000:]
                                           for name, path in log_paths.items()}
            print(json.dumps(report["service_log_tails"], ensure_ascii=True, indent=2))
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Minimal API smoke: {report['passed']}/{len(results)} passed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional JSON evidence path")
    raise SystemExit(run(parser.parse_args().report))
