# -*- coding: utf-8 -*-
"""木薯 21k 图片多线程下载器 v2 (yt0609, 未门控, 分片目录+分页枚举)
输出: data/cassava_raw/train_images/<class>/*.jpg (按 train.csv 标签归类)
用法: python download_cassava.py   (断点续传, 可重复执行)
"""
import concurrent.futures, csv, json, os, subprocess, sys, time, urllib.parse, urllib.request

BASE = "https://hf-mirror.com/datasets/yt0609/cassava-leaf-disease-classification/resolve/main"
TREE = "https://hf-mirror.com/api/datasets/yt0609/cassava-leaf-disease-classification/tree/main"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "cassava_raw", "train_images")
THREADS = 12

def api_tree(path, cursor=None):
    """curl 子进程访问 tree API(规避 urllib TLS 指纹 403), 解析 Link 头分页"""
    url = f"{TREE}/{path}?limit=1000"
    if cursor:
        url += f"&cursor={urllib.parse.quote(cursor)}"
    hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_hdr.txt")
    r = subprocess.run(["curl", "-sL", "-m", "60", "-D", hdr, url],
                       capture_output=True, text=True)
    items = json.loads(r.stdout)
    next_cursor = None
    if os.path.exists(hdr):
        for line in open(hdr, encoding="utf-8", errors="ignore"):
            if "link:" in line.lower() and 'rel="next"' in line.lower():
                import re as _re
                m = _re.search(r'[?&]cursor=([^&>\s"]+)', line)
                if m:
                    next_cursor = m.group(1)
        os.remove(hdr)
    return items, next_cursor

def list_all():
    """递归枚举 train_images 下全部文件(Link头分页)"""
    files = []
    stack = ["train_images"]
    while stack:
        path = stack.pop()
        cursor = None
        while True:
            items, nxt = api_tree(path, cursor)
            for f in items:
                if f["type"] == "directory":
                    stack.append(f["path"])
                else:
                    files.append((f["path"], f.get("size", 0)))
            if nxt is None or len(items) < 1000:
                break
            cursor = nxt
    return files

def fetch(url, out, retries=4):
    """curl 子进程下载(绕开 urllib UA 403); 已存在且非空则跳过"""
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return "skip"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for i in range(retries):
        r = subprocess.run(["curl", "-sL", "--max-time", "120", "-o", out, url],
                           capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
            return "ok"
        time.sleep(2)
    return "fail"

def main():
    os.makedirs(OUT, exist_ok=True)
    import tempfile
    tmp = os.path.join(OUT, "..", "train.csv")
    fetch(BASE + "/train.csv", tmp)
    tmp_map = os.path.join(OUT, "..", "label_map.json")
    fetch(BASE + "/label_num_to_disease_map.json", tmp_map)
    mapping = json.load(open(tmp_map, encoding="utf-8"))

    rows = {r["image_id"]: mapping[r["label"]]
            for r in csv.DictReader(open(tmp, encoding="utf-8"))}
    print("csv rows:", len(rows), flush=True)

    files = list_all()
    print("枚举到文件:", len(files), flush=True)

    jobs = []
    for path, size in files:
        fname = os.path.basename(path)
        cls = rows.get(fname)
        if cls is None:
            continue
        jobs.append((f"{BASE}/{urllib.parse.quote(path)}",
                     os.path.join(OUT, cls, fname), size))
    print("可下载(有标签):", len(jobs), flush=True)

    todo = [(u, o) for u, o, _sz in jobs if not (os.path.exists(o) and os.path.getsize(o) > 0)]
    print("待下载:", len(todo), flush=True)

    t0 = time.time(); ok = fail = 0
    with concurrent.futures.ThreadPoolExecutor(THREADS) as ex:
        futs = {ex.submit(fetch, u, o): u for u, o in todo}
        for i, fut in enumerate(concurrent.futures.as_completed(futs)):
            r = fut.result()
            ok += r in ("ok", "skip"); fail += r == "fail"
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(todo)} ok={ok} fail={fail} {time.time()-t0:.0f}s", flush=True)
    print(f"DONE ok={ok} fail={fail} total={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
