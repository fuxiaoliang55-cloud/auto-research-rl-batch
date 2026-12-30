#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 - "$root" <<'PY'
import json
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
lock = json.loads((root / "repos.lock.json").read_text())
if lock["schema_version"] != 1:
    raise SystemExit("Unsupported repository lock format")
entries = lock["repositories"]
if len({entry["name"] for entry in entries}) != len(entries):
    raise SystemExit("Duplicate names in repository lock")

def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

for entry in entries:
    name, url, sha = (entry[key] for key in ("name", "url", "commit"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"Invalid pinned checkout: {name!r}")
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.git", url):
        raise SystemExit(f"Invalid upstream URL for {name}")
    path = root / "third_party" / name
    if path.is_symlink():
        raise SystemExit(f"Refusing a symlink checkout: {path}")
    if not (path / ".git").is_dir():
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise SystemExit(f"Refusing to initialize a nonempty directory: {path}")
        git(path, "init", "-q")
        git(path, "remote", "add", "origin", url)
    if git(path, "remote", "get-url", "origin") != url:
        raise SystemExit(f"Unexpected upstream in {path}")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit(f"Refusing a dirty checkout: {path}")
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != sha:
        present = subprocess.run(["git", "-C", str(path), "cat-file", "-e", f"{sha}^{{commit}}"],
                                 capture_output=True).returncode == 0
        if not present:
            git(path, "fetch", "--no-tags", "--depth", "1", "origin", sha)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", sha], check=True)
    actual = git(path, "rev-parse", "HEAD")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit(f"Checkout is dirty after bootstrap: {path}")
    if actual != sha:
        raise SystemExit(f"Checkout verification failed for {name}: {actual}")
    print(f"{name}\t{actual}")
PY
