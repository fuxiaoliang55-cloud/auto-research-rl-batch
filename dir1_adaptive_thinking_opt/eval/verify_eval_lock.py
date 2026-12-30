"""Verify this tree against its manifest and the project-root manifest seal."""
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "MANIFEST.sha256"
SEAL = HERE.parent / "eval_manifest.sha256"


def verify_eval_lock():
    manifest = HERE / MANIFEST
    if manifest.is_symlink() or SEAL.is_symlink():
        raise ValueError("The manifest and its seal must be regular files")
    data = manifest.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if SEAL.read_text(encoding="ascii").splitlines() != [f"{digest}  eval/{MANIFEST}"]:
        raise ValueError("Evaluation manifest seal mismatch")
    expected = {}
    for line in data.decode("utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError("Malformed evaluation manifest record")
        sha, name = match.groups()
        if name in expected or name == MANIFEST:
            raise ValueError(f"Invalid manifest path: {name}")
        expected[name] = sha
    actual = {}
    for path in sorted(HERE.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink in the frozen tree: {path.relative_to(HERE)}")
        if path.is_dir() or path == manifest:
            continue
        if not path.is_file():
            raise ValueError(f"Non-regular file in the frozen tree: {path.relative_to(HERE)}")
        with path.open("rb") as source:
            actual[path.relative_to(HERE).as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    if actual.keys() != expected.keys():
        raise ValueError(f"Frozen inventory changed: missing={sorted(expected.keys() - actual.keys())}, "
                         f"added={sorted(actual.keys() - expected.keys())}")
    modified = [name for name in expected if expected[name] != actual[name]]
    if modified:
        raise ValueError(f"Frozen files changed: {', '.join(modified)}")
    return digest


def check_or_exit():
    try:
        return verify_eval_lock()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Evaluation lock failed: {error}") from error


if __name__ == "__main__":
    print(f"Evaluation lock OK: {check_or_exit()}")
