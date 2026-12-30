#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 - "$root" <<'PY'
import json
import re
import subprocess
import sys
from urllib.request import urlopen
from pathlib import Path

root = Path(sys.argv[1])
lock = json.loads((root / "repos.lock.json").read_text())
if lock["schema_version"] != 1:
    raise SystemExit("Unsupported repository lock format")
entries = lock["repositories"]
if len({entry["name"] for entry in entries}) != len(entries):
    raise SystemExit("Duplicate names in repository lock")

GIT_BASE = ["git", "-c", "safe.directory=*", "-c", "core.symlinks=false", "-c", "core.fileMode=false"]

def git(path, *args):
    return subprocess.check_output([*GIT_BASE, "-C", str(path), *args], text=True).strip()

def recorded_repository_id(path):
    if not (path / ".git").is_dir():
        return ""
    return subprocess.run(
        [*GIT_BASE, "-C", str(path), "config", "--get", "mve.upstreamRepositoryId"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()

for entry in entries:
    name, sha = (entry[key] for key in ("name", "commit"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"Invalid pinned checkout: {name!r}")
    path = root / "third_party" / name
    if path.is_symlink():
        raise SystemExit(f"Refusing a symlink checkout: {path}")
    repo_id = entry.get("github_repository_id")
    if repo_id is None:
        url = entry["url"]
    elif type(repo_id) is int and repo_id > 0 and "url" not in entry:
        if recorded_repository_id(path) == str(repo_id):
            url = git(path, "remote", "get-url", "origin")
        else:
            with urlopen(f"https://api.github.com/repositories/{repo_id}", timeout=30) as response:
                metadata = json.load(response)
            if metadata.get("id") != repo_id or metadata.get("private") is not False:
                raise SystemExit(f"GitHub repository identity mismatch for {name}")
            url = metadata["clone_url"]
    else:
        raise SystemExit(f"Invalid GitHub repository ID for {name}")
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.git", url):
        raise SystemExit(f"Invalid upstream URL for {name}")
    if not (path / ".git").is_dir():
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise SystemExit(f"Refusing to initialize a nonempty directory: {path}")
        git(path, "init", "-q")
        git(path, "config", "core.symlinks", "false")
        git(path, "remote", "add", "origin", url)
    if git(path, "remote", "get-url", "origin") != url:
        raise SystemExit(f"Unexpected upstream in {path}")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit(f"Refusing a dirty checkout: {path}")
    head = subprocess.run([*GIT_BASE, "-C", str(path), "rev-parse", "--verify", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != sha:
        present = subprocess.run([*GIT_BASE, "-C", str(path), "cat-file", "-e", f"{sha}^{{commit}}"],
                                 capture_output=True).returncode == 0
        if not present:
            git(path, "fetch", "--no-tags", "--depth", "1", "origin", sha)
        subprocess.run([*GIT_BASE, "-C", str(path), "checkout", "--detach", sha], check=True)
    actual = git(path, "rev-parse", "HEAD")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit(f"Checkout is dirty after bootstrap: {path}")
    if actual != sha:
        raise SystemExit(f"Checkout verification failed for {name}: {actual}")
    if repo_id is not None and recorded_repository_id(path) != str(repo_id):
        git(path, "config", "mve.upstreamRepositoryId", str(repo_id))
    print(f"{name}\t{actual}")
PY
