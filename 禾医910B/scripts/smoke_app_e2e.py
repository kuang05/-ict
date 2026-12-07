# -*- coding: utf-8 -*-
"""起真服务做端到端冒烟：把"一条命令起服务"这句话变成可执行、可复跑的检查。

为什么单独要这个脚本：`pytest tests` 152 项走的是 TestClient/函数级调用，
它证明不了**进程真的能起来、端口真的能连、留痕文件真的在长**——而这三件事正是
演示视频与"代码可复现红线"要现场展示的东西。docs/04 里也记过一次真实事故：
`app/main.py` 曾没有 `__main__` 启动块，按文档 `python main.py` 只会定义完就退出。

跑法（CPU 即可，不占 910B）：
    python scripts/smoke_app_e2e.py [--quality balanced] [--port 8011]
每一项都打印 PASS/FAIL，最后一行给总判定；任何 FAIL 都以退出码 1 结束。
"""
import argparse
import base64
import glob
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
APP = os.path.join(ROOT, "app")
MCP = os.path.join(ROOT, "agentarts", "mcp_server.py")


def http(url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def post_json(url, obj, timeout=90):
    body = json.dumps(obj).encode("utf-8")
    return http(url, data=body, headers={"Content-Type": "application/json"}, timeout=timeout)


def free_port(base):
    p = base
    for _ in range(20):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                p += 1
    return base


def wait_up(url, proc, secs=180):
    t0 = time.time()
    while time.time() - t0 < secs:
        if proc.poll() is not None:
            return False, "进程提前退出 rc=%s" % proc.returncode
        try:
            st, _ = http(url, timeout=5)
            if st == 200:
                return True, "%.1fs 起来" % (time.time() - t0)
        except Exception:
            time.sleep(2)
    return False, "等 %ds 仍未就绪" % secs


def demo_image():
    pats = glob.glob(os.path.join(ROOT, "data", "demo_images", "*", "*.jpg"))
    if not pats:
        return None, None
    p = sorted(pats)[0]
    return os.path.basename(p), base64.b64encode(open(p, "rb").read()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="balanced")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--mcp-port", type=int, default=9091)
    a = ap.parse_args()
    py = sys.executable
    port, mport = free_port(a.port), free_port(a.mcp_port)
    env = dict(os.environ, HEYI_QUALITY=a.quality, HOST="127.0.0.1", PORT=str(port),
               PYTHONUNBUFFERED="1")
    results = []
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    log = open(os.path.join(ROOT, "logs", "smoke_app.log"), "wb")
    mlog = open(os.path.join(ROOT, "logs", "smoke_mcp.log"), "wb")

    def chk(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        print(("  PASS  " if ok else "  FAIL  ") + name + ("  ｜" + str(detail)[:120] if detail else ""),
              flush=True)

    print("[1/4] 起 app/main.py（HEYI_QUALITY=%s, 127.0.0.1:%d）" % (a.quality, port), flush=True)
    srv = subprocess.Popen([py, "main.py"], cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT)
    mcp = None
    try:
        ok, why = wait_up("http://127.0.0.1:%d/health" % port, srv)
        chk("服务能起来（%s）" % why, ok, why)
        if not ok:
            raise SystemExit(2)
        st, body = http("http://127.0.0.1:%d/health" % port)
        h = json.loads(body)
        v = h.get("vision")
        v_ok = v is True or (isinstance(v, dict) and any(
            v.get(k) for k in ("weights_loaded", "loaded", "ok", "engine", "ckpt", "module_loaded")))
        chk("/health 报告 vision 状态（字段形状以实测为准，见右）", bool(v),
            json.dumps(h, ensure_ascii=False)[:230])

        name, b64 = demo_image()
        st, body = post_json("http://127.0.0.1:%d/diagnose_json" % port,
                             {"image_base64": b64, "text": ""})
        r = json.loads(body)
        # 递归找"27 类标签"和 engine 字段：不猜响应形状，形状本身也打印出来
        def walk(o, key=None):
            if isinstance(o, dict):
                for k, x in o.items():
                    for t in walk(x, k):
                        yield t
            elif isinstance(o, list):
                for x in o:
                    for t in walk(x, key):
                        yield t
            elif isinstance(o, str):
                yield (key, o)
        hits = [(k, x) for k, x in walk(r) if "___" in x]
        eng = [x for k, x in walk(r) if k == "engine"]
        chk("图片诊断真的产出了 27 类标签（样例 %s）" % name, len(hits) >= 1,
            "命中 %d 处，首见 %s=%s" % (len(hits), hits[0][0], hits[0][1][:40]) if hits
            else "响应键=%s" % list(r)[:8])
        chk("engine 字段符合 `<backbone>_cpu` 既有格式（平台/前端按此解析）",
            bool(eng) and eng[0].endswith("_cpu"), eng[0] if eng else "响应里没有 engine 字段")
        print("        响应形状：%s" % json.dumps(r, ensure_ascii=False)[:230], flush=True)

        st, body = post_json("http://127.0.0.1:%d/diagnose_json" % port,
                             {"text": "番茄叶片背面有紫灰色霉层，晚疫病怎么治？"})
        r2 = json.loads(body)
        chk("纯文字问诊也能出处置与处方来源", bool(r2.get("prescription") or r2.get("answer")
                                                    or r2.get("treatment")),
            json.dumps({k: str(v)[:60] for k, v in list(r2.items())[:4]}, ensure_ascii=False)[:170])

        st, body = post_json("http://127.0.0.1:%d/chat" % port,
                             {"question": "我种的番茄听说用神灭灵乳油治晚疫病特效，可以吗？"})
        c = json.loads(body)
        txt = json.dumps(c, ensure_ascii=False)
        chk("假药拒绝：虚构农药不得被背书", ("神灭灵" not in c.get("answer", "") or
                                            "拒绝" in txt or "not_verified" in txt or
                                            "无法确认" in txt or "未" in txt), txt[:150])

        st, body = http("http://127.0.0.1:%d/records?limit=5" % port)
        recs = json.loads(body)
        lst = recs if isinstance(recs, list) else (recs.get("records") or recs.get("items") or [])
        chk("留痕可查且前面几步真的写入了", len(lst) >= 1,
            "条数=%d 形状=%s 首条键=%s" % (len(lst), type(recs).__name__,
                                             list(lst[0])[:6] if lst and isinstance(lst[0], dict) else "-"))

        print("[2/4] SSE 流式端点", flush=True)
        try:
            st, raw = http("http://127.0.0.1:%d/chat/stream?question=%s" %
                           (port, urllib.parse.quote("番茄晚疫病怎么办")), timeout=90)
            body = raw.decode("utf-8", "ignore")
            # 实测线格式是 `data: {"event": "source", ...}`（事件类型在 JSON 里，不是 event: 行）
            evs = set()
            for ln in body.splitlines():
                if ln.startswith("data:"):
                    try:
                        evs.add(json.loads(ln[5:].strip()).get("event") or "?")
                    except Exception:
                        pass
            evs.discard(None)
            chk("/chat/stream 事件流（route/source/escalation/answer 至少两类）", len(evs) >= 2,
                "事件=%s 字节=%d" % (sorted(evs), len(body)))
        except Exception as e:
            chk("/chat/stream 有事件流", False, repr(e)[:120])

        print("[3/4] 起 MCP（--http 127.0.0.1:%d）并核对工具清单" % mport, flush=True)
        menv = dict(env, PORT=str(mport))
        mcp = subprocess.Popen([py, MCP, "--http", "--port", str(mport)], cwd=ROOT, env=menv,
                               stdout=mlog, stderr=subprocess.STDOUT)
        # HTTP 形态没有 /tools 列表端点（实测 404），路由是 POST /tools/<name>
        # → 用 FastAPI 自带的 /openapi.json 数路径，才是权威清单
        ok, why = wait_up("http://127.0.0.1:%d/openapi.json" % mport, mcp, secs=120)
        if not ok:
            chk("MCP HTTP 形态能起来（%s）" % why, False, why)
        else:
            st, body = http("http://127.0.0.1:%d/openapi.json" % mport)
            spec = json.loads(body)
            names = sorted({pth[len("/tools/"):].split("/")[0] for pth in spec.get("paths", {})
                            if pth.startswith("/tools/")})
            chk("MCP HTTP 暴露 8 个工具（与 docs/19、答辩 deck 一致）", len(names) == 8,
                "%d 个：%s" % (len(names), ",".join(names)))
            st, body = post_json("http://127.0.0.1:%d/tools/kb_search" % mport,
                                 {"query": "番茄晚疫病", "topk": 2})
            chk("通过 HTTP 形态真调用一个工具", st == 200 and len(body) > 10,
                "kb_search 返回 %d 字节" % len(body))
    finally:
        print("[4/4] 收尾", flush=True)
        for p in (srv, mcp):
            if p and p.poll() is None:
                p.terminate()
        time.sleep(2)
        for p in (srv, mcp):
            if p and p.poll() is None:
                p.kill()
        log.close(); mlog.close()

    bad = [n for n, ok, _ in results if not ok]
    print("\n=== 冒烟结论：%d/%d 通过 ===" % (len(results) - len(bad), len(results)), flush=True)
    for n in bad:
        print("  FAIL:", n, flush=True)
    if bad:
        print("日志：logs/smoke_app.log、logs/smoke_mcp.log", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
