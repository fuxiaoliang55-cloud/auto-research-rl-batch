"""Evaluate one candidate checkpoint on the checksum-verified disjoint val_3bench_clean.jsonl ONLY."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

from cm_voc.fs_lock import publish_file_fuse_safe
from cm_voc.safe_math_verify import score_answer_safe

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAL = ROOT / "target/configs/val_3bench_clean.jsonl"
DEFAULT_SHA = ROOT / "target/configs/val_3bench_clean.sha256"


def score_val_rows(rows: list[dict], max_tokens: int) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot score empty validation results")
    by_sub = defaultdict(list)
    for r in rows:
        key = "unsolvable_val" if r["sub_type"] in {"contradiction_val", "underdetermined_val"} else r["sub_type"]
        by_sub[key].append(r)
    required = ("solvable_easy", "solvable_med", "solvable_hard", "unsolvable_val")
    missing = [k for k in required if not by_sub[k]]
    if missing:
        raise ValueError(f"Missing required validation strata: {missing}")
    acc = lambda k: mean(float(x["correct"]) for x in by_sub[k])
    len_eff = lambda k: max(0.0, min(1.0, 1.0 - (mean(x["thinking_tokens"] for x in by_sub[k]) / max_tokens)))
    return {
        "V1_easy_efficiency": 0.7 * acc("solvable_easy") + 0.3 * len_eff("solvable_easy"),
        "V2_med_hard_solvable": acc("solvable_med"),
        "V3_hard_and_unsolvable": 0.5 * acc("solvable_hard") + 0.5 * (0.5 * acc("unsolvable_val") + 0.5 * len_eff("unsolvable_val")),
    }


def _generate(url: str, input_ids: list[int], max_tokens: int, temperature: float, seed: int, retries: int = 4) -> dict:
    body = json.dumps({
        "input_ids": input_ids,
        "sampling_params": {"max_new_tokens": max_tokens, "temperature": temperature, "sampling_seed": seed},
    }).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        try:
            req = Request(url.rstrip("/") + "/generate", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=300) as resp:
                payload = json.load(resp)
            if not isinstance(payload, dict) or payload.get("error") or not isinstance(payload.get("output_ids"), list):
                raise RuntimeError(f"Invalid SGLang /generate payload: {payload}")
            return payload
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(10.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"SGLang /generate failed after {retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--val-roster", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--val-sha", type=Path, default=DEFAULT_SHA)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261299)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.val_roster.resolve().is_relative_to((ROOT / "eval").resolve()):
        raise SystemExit("Refusing to run validation checkpoint selection on sealed eval/")
    if args.output.resolve().is_relative_to((ROOT / "eval").resolve()):
        raise SystemExit("Validation output belongs outside the frozen eval/ tree")
    expected_sha = args.val_sha.read_text(encoding="utf-8").split()[0]
    actual_sha = hashlib.sha256(args.val_roster.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise SystemExit(f"val_3bench SHA256 mismatch: {actual_sha} != {expected_sha}")

    urls = [u.strip() for u in str(args.server_url).split(",") if u.strip()]
    if not urls:
        parser.error("--server-url must contain at least one URL")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    stop_ids = tok.encode("</think>", add_special_tokens=False)
    roster = [json.loads(line) for line in args.val_roster.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not roster:
        raise SystemExit("Empty validation roster")
    jobs = []
    for item_idx, item in enumerate(roster):
        msgs = [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["prompt"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if not re.search(r"<think>\s*$", prompt):
            prompt += "<think>\n"
        input_ids = tok.encode(prompt, add_special_tokens=False)
        target_url = urls[item_idx % len(urls)]
        for trial in range(int(item.get("samples", 4))):
            t_seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{item['id']}:{trial}".encode()).digest()[:4], "big") % (2**31)
            jobs.append((item_idx, item, trial, input_ids, t_seed, target_url))

    def _run_one(job):
        item_idx, item, trial, input_ids, t_seed, target_url = job
        out = _generate(target_url, input_ids, args.max_tokens, args.temperature, t_seed)
        out_ids = out.get("output_ids") or []
        end = next((i for i in range(len(out_ids)) if stop_ids and out_ids[i:i + len(stop_ids)] == stop_ids), len(out_ids))
        closed = bool(stop_ids and end < len(out_ids))
        # Decode post-</think> answer directly from output_ids so skip_special_tokens=True cannot erase </think>.
        tail_text = tok.decode(out_ids[end + len(stop_ids):], skip_special_tokens=False) if closed else ""
        return item_idx, trial, {
            "id": item["id"],
            "val_bench": item["val_bench"],
            "sub_type": item["sub_type"],
            "trial": trial,
            "thinking_tokens": int(end),
            "correct": bool(score_answer_safe(tail_text, item["answer"], require_close=True, has_closing_tag=closed)),
        }

    ordered = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in as_completed(futs):
            ordered.append(fut.result())
    ordered.sort(key=lambda x: (x[0], x[1]))
    results = [row for _, _, row in ordered]
    scores = score_val_rows(results, args.max_tokens)
    payload = {"scores": scores, "num_rows": len(results), "val_sha256": actual_sha, "temperature": args.temperature}
    raw_out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    exp_out_len = len(raw_out_bytes)
    exp_out_sha = hashlib.sha256(raw_out_bytes).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_str = tempfile.mkstemp(prefix=f".{args.output.name}.tmp.", dir=str(args.output.parent))
    tmp_path = Path(tmp_str)
    staged_ok = False
    try:
        with os.fdopen(tmp_fd, "wb") as handle:
            tmp_fd = -1
            handle.write(raw_out_bytes)
        staged_ok = True
        publish_file_fuse_safe(
            tmp_path,
            args.output,
            consume_src=True,
            expected_len=exp_out_len,
            expected_sha256=exp_out_sha,
        )
    except Exception:
        if tmp_fd >= 0:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if not staged_ok:
            tmp_path.unlink(missing_ok=True)
        raise
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
