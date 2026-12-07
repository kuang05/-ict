# -*- coding: utf-8 -*-
"""HTTP contract for the public PWA files and bounded JSONL record reads."""
import json
import builtins
import os
import sys

from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "retrieval"))

import agent_core
import main


def test_service_worker_is_available_at_root_with_site_wide_scope(monkeypatch, tmp_path):
    records_file = str(tmp_path / "records.jsonl")
    monkeypatch.setattr(main, "RECORDS_PATH", records_file)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", records_file)

    with TestClient(main.app) as client:
        response = client.get("/sw.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert response.headers["service-worker-allowed"] == "/"
    assert "no-cache" in response.headers["cache-control"]
    assert "fetch" in response.text.lower()


def test_web_manifest_is_valid_and_its_icons_are_same_origin(monkeypatch, tmp_path):
    records_file = str(tmp_path / "records.jsonl")
    monkeypatch.setattr(main, "RECORDS_PATH", records_file)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", records_file)

    with TestClient(main.app) as client:
        response = client.get("/app.webmanifest")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/manifest+json")
        manifest = response.json()

        assert manifest["start_url"] == "/"
        assert manifest["scope"] == "/"
        assert manifest["display"] in {"standalone", "fullscreen"}
        assert manifest["icons"]
        for icon in manifest["icons"]:
            assert icon["src"].startswith("/static/")
            icon_response = client.get(icon["src"])
            assert icon_response.status_code == 200, icon["src"]


def test_static_mount_serves_assets_but_does_not_expose_project_files(
    monkeypatch, tmp_path
):
    records_file = str(tmp_path / "records.jsonl")
    monkeypatch.setattr(main, "RECORDS_PATH", records_file)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", records_file)

    with TestClient(main.app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/heyi.svg").status_code == 200
        outside = client.get("/static/%2e%2e/README.md")

    assert outside.status_code in (400, 404)
    assert "#" not in outside.text


def test_records_read_uses_a_bounded_tail_and_skips_invalid_utf8(
    monkeypatch, tmp_path
):
    path = tmp_path / "records.jsonl"
    valid_rows = [
        json.dumps({"record_id": f"row-{index}"}, ensure_ascii=False).encode("utf-8")
        for index in range(45_000)
    ]
    path.write_bytes(b"\n".join(valid_rows + [b"\xffbroken", b"null", b"[]"]))
    monkeypatch.setattr(main, "RECORDS_PATH", str(path))

    real_open = builtins.open
    bytes_read = 0

    class MeasuredReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            nonlocal bytes_read
            chunk = self.handle.read(size)
            bytes_read += len(chunk)
            return chunk

    def measured_open(*args, **kwargs):
        return MeasuredReader(real_open(*args, **kwargs))

    monkeypatch.setattr(builtins, "open", measured_open)
    rows = main._read_records(7)

    # The malformed final row is ignored; the last valid JSON records retain
    # their original order instead of forcing an unbounded `file.read()`.
    assert [row["record_id"] for row in rows] == [
        f"row-{index}" for index in range(44_993, 45_000)
    ]
    assert bytes_read < path.stat().st_size


def test_chat_sse_is_not_buffered_by_reverse_proxy(monkeypatch, tmp_path):
    records_file = str(tmp_path / "records.jsonl")
    monkeypatch.setattr(main, "RECORDS_PATH", records_file)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", records_file)
    monkeypatch.setattr(
        agent_core, "stream_events", lambda _question: iter(['{"event":"answer","text":"ready"}'])
    )

    with TestClient(main.app) as client:
        response = client.get("/chat/stream", params={"question": "status"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert 'data: {"event":"answer","text":"ready"}' in response.text


def test_record_api_does_not_cache_grower_data(monkeypatch, tmp_path):
    records_file = str(tmp_path / "records.jsonl")
    monkeypatch.setattr(main, "RECORDS_PATH", records_file)
    monkeypatch.setattr(agent_core, "RECORDS_PATH", records_file)

    with TestClient(main.app) as client:
        response = client.get("/records")

    assert response.status_code == 200
    assert response.json() == []
    assert response.headers["cache-control"] == "private, no-store"
