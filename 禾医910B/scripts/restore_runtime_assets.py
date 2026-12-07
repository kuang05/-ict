"""Verify or restore the runtime assets listed in the technical manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT.parent / "技术文档" / "自动生成" / "运行资源清单.json"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def asset_path(root, relative):
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("Asset paths must stay inside the selected project")
    root = root.resolve()
    result = (root / relative_path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Asset path escapes the selected project")
    return result


def matches(path, asset):
    return (path.is_file() and path.stat().st_size == asset["bytes"]
            and digest(path) == asset["sha256"])


def restore(assets, destination, source=None, apply=False):
    planned, errors = [], []
    for asset in assets:
        target = asset_path(destination, asset["path"])
        if target.exists():
            if matches(target, asset):
                planned.append({"path": asset["path"], "status": "verified"})
            else:
                errors.append({"path": asset["path"], "error": "destination differs; not overwritten"})
            continue
        if source is None:
            errors.append({"path": asset["path"], "error": "missing"})
            continue
        original = asset_path(source, asset["path"])
        if not matches(original, asset):
            errors.append({"path": asset["path"], "error": "source missing or checksum differs"})
            continue
        planned.append({"path": asset["path"], "status": "copy", "source": original, "target": target})

    # Validate the entire plan before writing any file.
    if apply and not errors:
        for entry in planned:
            if entry["status"] != "copy":
                continue
            target = entry["target"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output, entry["source"].open("rb") as input_stream:
                shutil.copyfileobj(input_stream, output, length=1024 * 1024)
            if digest(target) != next(item["sha256"] for item in assets if item["path"] == entry["path"]):
                raise OSError("Copied asset failed checksum verification: " + entry["path"])
            entry["status"] = "copied"
    return {
        "applied": bool(apply and not errors),
        "files": [{key: value for key, value in entry.items() if key in ("path", "status")} for entry in planned],
        "errors": errors,
    }


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(manifest["profiles"]), default="balanced")
    parser.add_argument("--source", type=Path, help="Existing local project containing the assets")
    parser.add_argument("--apply", action="store_true", help="Copy verified missing files; never overwrite")
    args = parser.parse_args()
    groups = manifest["profiles"][args.profile]
    assets = [asset for asset in manifest["assets"] if asset["group"] in groups]
    result = restore(assets, PROJECT, args.source, args.apply)
    print(json.dumps({"profile": args.profile, **result}, ensure_ascii=False, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
