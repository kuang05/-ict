"""Build and check the technical source index without loading model weights."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
DOCS = REPO / "技术文档"
GENERATED = DOCS / "自动生成"
SMALL_ASSETS = (
    "corn_gate.pt", "health_gate_v3hr.pt", "class_centers_v7.npz",
    "dinov2_probe.npz", "plantnet9_probe.npz",
)
PROFILES = {
    "minimal": [], "text": ["semantic"],
    "fast": ["semantic", "vision", "gates", "ood"],
    "balanced": ["semantic", "vision", "gates", "ood", "dino"],
    "best": ["semantic", "vision", "gates", "ood", "dino", "plantnet"],
    "rice": ["semantic", "vision", "gates", "ood", "rice"],
    "ensemble": ["semantic", "vision", "gates", "ood", "ensemble"],
}


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(name, value):
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_index():
    modules, environments, routes = [], [], []
    for directory in ("app", "agentarts", "retrieval", "model", "evaluation", "scripts", "tests"):
        # Path ordering uses different case rules on Windows and Linux.
        for path in sorted((PROJECT / directory).rglob("*.py"), key=lambda item: item.as_posix()):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(text, filename=str(path))
            relative = path.relative_to(REPO).as_posix()
            normalized = text.replace("\r\n", "\n").encode("utf-8")
            modules.append({"path": relative, "lines": len(text.splitlines()),
                            "sha256_lf_utf8": hashlib.sha256(normalized).hexdigest(),
                            "classes": [node.name for node in tree.body if isinstance(node, ast.ClassDef)],
                            "functions": [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]})
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    call = ast.unparse(node.func)
                    if call in ("os.environ.get", "os.getenv") and node.args and isinstance(node.args[0], ast.Constant):
                        environments.append({"name": node.args[0].value, "path": relative, "line": node.lineno,
                                             "default_expression": ast.unparse(node.args[1]) if len(node.args) > 1 else "None"})
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for decorator in node.decorator_list:
                        if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                            continue
                        method = decorator.func.attr
                        if method in ("get", "post", "put", "delete", "patch") and decorator.args and isinstance(decorator.args[0], ast.Constant):
                            routes.append({"path": relative, "method": method.upper(), "route": decorator.args[0].value,
                                           "handler": node.name, "line": node.lineno})
    return {"schema_version": 1, "module_count": len(modules), "modules": modules}, environments, routes


def runtime_manifest(source):
    assets = []
    explicit = {
        "vision": ["model/checkpoints/best_v7_portable.pt"],
        "gates": ["model/checkpoints/best_v3_hr.pth", "model/checkpoints/corn_gate.pt", "model/checkpoints/health_gate_v3hr.pt"],
        "ood": ["model/checkpoints/class_centers_v7.npz"],
        "dino": ["model/checkpoints/dinov2_probe.npz"],
        "plantnet": ["model/checkpoints/plantnet9_probe.npz"],
        "rice": ["model/checkpoints/crop_router_portable.pt", "model/checkpoints/best_rice6_portable.pt"],
        "ensemble": ["model/checkpoints/best_v11_portable.pt"],
    }
    directory_groups = {"semantic": "bge-small-zh-v1.5", "dino": "dinov2plant", "plantnet": "plantnet"}
    for group, directory in directory_groups.items():
        explicit.setdefault(group, []).extend(
            path.relative_to(source).as_posix() for path in sorted((source / "models" / directory).rglob("*"))
            if path.is_file() and (group != "plantnet" or path.name in ("config.json", "model.safetensors"))
        )
    for group, paths in explicit.items():
        for relative in paths:
            path = source / relative
            if not path.is_file():
                raise FileNotFoundError("Cannot inventory missing runtime asset: " + relative)
            assets.append({"path": relative, "group": group, "bytes": path.stat().st_size,
                           "sha256": sha256(path), "in_git": path.name in SMALL_ASSETS})
    return {"schema_version": 1, "recorded_on": "2026-12-07", "profiles": PROFILES, "assets": assets}


def export_openapi():
    os.environ["HEYI_PRELOAD"] = "0"
    sys.path.insert(0, str(PROJECT / "app"))
    sys.path.insert(0, str(PROJECT / "agentarts"))
    local = importlib.import_module("main")
    tools = importlib.import_module("mcp_server")
    save("openapi-http.json", local.app.openapi())
    save("openapi-tools.json", tools.build_http().openapi())


def check():
    errors = []
    index, environment, routes = source_index()
    expected_index = json.loads((GENERATED / "源码清单.json").read_text(encoding="utf-8"))
    if index != expected_index:
        errors.append("Source index differs; run technical_audit.py --write")
    if environment != json.loads((GENERATED / "环境变量清单.json").read_text(encoding="utf-8")):
        errors.append("Environment index differs; run technical_audit.py --write")
    if routes != json.loads((GENERATED / "接口路由清单.json").read_text(encoding="utf-8")):
        errors.append("Route index differs; run technical_audit.py --write")
    manifest = json.loads((GENERATED / "运行资源清单.json").read_text(encoding="utf-8"))
    checked_assets = 0
    for asset in manifest["assets"]:
        if not asset["in_git"]:
            continue
        path = PROJECT / asset["path"]
        if not path.is_file() or path.stat().st_size != asset["bytes"] or sha256(path) != asset["sha256"]:
            errors.append("Runtime asset differs: " + asset["path"])
        checked_assets += 1
    json_count = 0
    for directory in (PROJECT / "agentarts", PROJECT / "evaluation", PROJECT / "results", PROJECT / "docs", GENERATED):
        for path in sorted(directory.rglob("*.json")):
            json.loads(path.read_text(encoding="utf-8"))
            json_count += 1
    checked_links = 0
    documents = [REPO / "README.md", REPO / "资料索引.md"] + sorted(DOCS.glob("*.md"))
    for document in documents:
        text = document.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
            target = match.group(1).split("#", 1)[0]
            if not target or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            if not (document.parent / target).exists():
                errors.append(document.name + ": broken link " + target)
            checked_links += 1
    tools = json.loads((PROJECT / "agentarts/mcp_tools_manifest.json").read_text(encoding="utf-8"))["tools"]
    rest_routes = {item["route"] for item in routes if item["path"].endswith("agentarts/mcp_server.py")}
    for tool in tools:
        if tool["path"] not in rest_routes:
            errors.append("Missing REST tool: " + tool["name"])
    result = {"source_modules": index["module_count"], "runtime_assets_in_git": checked_assets,
              "json_files": json_count, "checked_links": checked_links, "mcp_tools": len(tools), "errors": errors}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--asset-source", type=Path)
    parser.add_argument("--openapi", action="store_true")
    args = parser.parse_args()
    if args.write:
        index, environment, routes = source_index()
        save("源码清单.json", index)
        save("环境变量清单.json", environment)
        save("接口路由清单.json", routes)
    if args.asset_source:
        save("运行资源清单.json", runtime_manifest(args.asset_source))
    if args.openapi:
        export_openapi()
    return check()


if __name__ == "__main__":
    sys.exit(main())
