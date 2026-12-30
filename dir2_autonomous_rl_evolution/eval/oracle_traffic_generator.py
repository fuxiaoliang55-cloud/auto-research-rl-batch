"""Run the private session runner against rollback templates and export observations only."""
import argparse
import hashlib
import hmac
import importlib
import json
import os
import re
import secrets
import sys
import unicodedata
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
from verify_eval_lock import HERE, check_or_exit

ROOT = HERE.parent
SPOOL = ROOT / "runtime_spool"
SPLITS = HERE / "splits" / "split_manifest.json"
SESSIONS = 120
FLIP_NOISE = 0.10
PRIVATE_FIELD = re.compile(
    r"\b(?:database[\W_]*diff|db[\W_]*(?:state[\W_]*)?diff|ground[\W_]*truth|"
    r"pattern(?:[\W_]*(?:id|label))?|p[1-5]|group[\W_]*fold[\W_]*id)\b", re.I,
)
PRIVATE_VALUES = (
    re.compile(r"\b(?:retail|airline|telecom):[^\s,\"')\]}]+", re.I),
    re.compile(r"\b[^\s@]+@[^\s@]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:order|booking|reservation|customer|account|ticket|flight|item|user)\s*#?[:=]?\s*"
               r"(?=[A-Z0-9_-]*\d)[A-Z0-9_-]{3,}\b", re.I),
    re.compile(r"#\s*(?=[A-Z0-9_-]*\d)[A-Z0-9_-]{3,}\b", re.I),
    re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)"),
    re.compile(r"\b(?:[A-Z0-9]+_){1,4}\d{3,}\b", re.I),
    re.compile(r"\b(?:[A-Z]{1,8}-?\d{4,}|\d{4,}[A-Z]{1,8}|[A-Fa-f0-9]{16,})\b"),
    re.compile(r"\b(?=[A-Z0-9]{6,12}\b)(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]+\b"),
)


def load_runner(spec):
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("Session runner must be module:function")
    return getattr(importlib.import_module(module), name)


def load_splits():
    data = json.loads(SPLITS.read_text())
    canary, rollback = data["canary_ids"], data["rollback_ids"]
    if len(set(canary)) != len(canary) or len(set(rollback)) != len(rollback):
        raise ValueError("Duplicate oracle task IDs")
    if len(canary) != 180 or len(rollback) != 98 or set(canary) & set(rollback):
        raise ValueError("Oracle roster needs a disjoint 180/98 split")
    return data


def load_tasks(data, repo):
    tasks = {}
    for domain, source in data["domains"].items():
        content = (repo / source["path"]).read_bytes()
        split_content = (repo / source["split_path"]).read_bytes()
        if (hashlib.sha256(content).hexdigest() != source["sha256"]
                or hashlib.sha256(split_content).hexdigest() != source["split_sha256"]):
            raise ValueError(f"Pinned tau2 tasks changed in {domain}")
        base = set(map(str, json.loads(split_content)[source["upstream_split"]]))
        tasks.update({f"{domain}:{task['id']}": task for task in json.loads(content) if str(task["id"]) in base})
    if set(tasks) != set(data["rollback_ids"]) | set(data["canary_ids"]):
        raise ValueError("Task files differ from the frozen roster")
    return tasks


def scrub_utterance(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = text.translate(dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff")))
    text = re.sub(r'\\+(?=["\'])', "", text)
    decoder = json.JSONDecoder()
    fragments = []
    cursor = 0
    for opening in re.finditer(r"[{\[]", text):
        start = opening.start()
        if start < cursor:
            continue
        try:
            _, end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        # Drop unfamiliar structured payloads as well as labeled private payloads.
        fragments.extend((text[cursor:start], "<REDACTED>"))
        cursor = end
    fragments.append(text[cursor:])
    text = "".join(fragments)
    # For explicit labels outside well-formed JSON, remove the entire utterance.
    if PRIVATE_FIELD.search(text):
        return "<REDACTED>"
    for pattern in PRIVATE_VALUES:
        text = pattern.sub("<REDACTED>", text)
    return text.strip()


def observed_utterances(messages):
    transcript = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            transcript.append({"role": "tool", "content": "tool_error" if message.get("error") else "tool_ok"})
            continue
        text = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(text, str):
            continue
        if safe := scrub_utterance(text):
            transcript.append({"role": role, "content": safe})
    return transcript


def observations(result, hidden, group_fold_id):
    # Read allowlisted observable fields only. Structured tool output and private grading stay here.
    abandoned = bool(result["user_abandoned"] or hidden.abandoned)
    errors = result["tool_error_count"]
    if type(errors) is not int or errors < 0:
        raise ValueError("Invalid observed tool error count")
    downs = bool(result["post_session_thumbs_down"])
    return {
        "transcript": observed_utterances(result["transcript"]),
        "user_abandoned": abandoned, "tool_error_count": errors, "post_session_thumbs_down": downs,
        "group_fold_id": group_fold_id,
    }


def perturb_observations(rows, rng):
    clean, adverse = [], []
    for i, row in enumerate(rows):
        signals = (row["user_abandoned"], row["tool_error_count"], row["post_session_thumbs_down"])
        (adverse if any(signals) else clean).append(i)
    fields = ("user_abandoned", "tool_error_count", "post_session_thumbs_down")
    for stratum in (clean, adverse):
        for i in rng.sample(stratum, int(len(stratum) * FLIP_NOISE)):
            field = rng.choice(fields)
            old = rows[i][field]
            rows[i][field] = max(0, old - 1) if field == "tool_error_count" and old else (
                1 if field == "tool_error_count" else not old)
    return rows


def schedule(rollback, rng):
    tasks = list(rollback)
    rng.shuffle(tasks)
    remainder = rng.sample(tasks, SESSIONS - len(tasks))
    return tasks + remainder


def emit_rollback(run, split, tasks, checkpoint, generation, seed, spool=SPOOL, *, fold_key):
    from hidden_production_patterns import PATTERNS, HiddenSession

    rng = Random(seed + generation)
    target = spool / f"rollback_gen_{generation}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    if not spool.is_dir() or spool.is_symlink():
        raise ValueError("A regular runtime_spool directory is required")
    path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=spool, prefix=".rollback-", delete=False) as handle:
            path = Path(handle.name)
            patterns = list(PATTERNS) * (SESSIONS // len(PATTERNS))
            rng.shuffle(patterns)
            rows = []
            for task_id, pattern in zip(schedule(split["rollback_ids"], rng), patterns, strict=True):
                session_seed = rng.randrange(2**32)
                hidden = HiddenSession(pattern, Random(session_seed))
                result = run(domain=task_id.split(":", 1)[0], task=tasks[task_id],
                             checkpoint=checkpoint, seed=session_seed, friction=hidden)
                opaque_id = hmac.new(fold_key, task_id.encode(), hashlib.sha256).hexdigest()
                rows.append(observations(result, hidden, opaque_id))
            for row in perturb_observations(rows, rng):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.link(path, target)
    finally:
        if path:
            path.unlink(missing_ok=True)
    return target


def main():
    check_or_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, help="Trusted oracle-side session factory module:function")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--spool", default=SPOOL, type=Path)
    parser.add_argument("--fold-key-file", type=Path)
    args = parser.parse_args()
    if args.generation < 0:
        parser.error("--generation must be nonnegative")
    if args.spool.name != "runtime_spool":
        parser.error("Spool directory must be named runtime_spool")
    split = load_splits()
    tasks = load_tasks(split, ROOT / "third_party/tau2-bench")
    fold_file = args.fold_key_file or HERE.parent / ".oracle-fold-key"
    if not fold_file.exists():
        try:
            with os.fdopen(os.open(fold_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as output:
                output.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
    fold_key = fold_file.read_bytes()
    if len(fold_key) != 32:
        parser.error("Oracle fold key must contain exactly 32 private bytes")
    output = emit_rollback(load_runner(args.runner), split, tasks, args.checkpoint, args.generation,
                           args.seed, args.spool, fold_key=fold_key)
    print(output)


if __name__ == "__main__":
    main()
