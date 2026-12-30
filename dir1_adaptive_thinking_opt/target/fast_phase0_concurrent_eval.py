"""Concurrent SGLang client matching eval/phase0_voc_probe_eval.py schema exactly (read-only eval/).

Saturates SGLang continuous batching (e.g., 48-64 concurrent requests) so Phase-0 600x(8/16)x7
paired forced-exit probing finishes in ~20-35 min instead of ~30h sequential urlopen.
Never modifies eval/; reuses eval/phase0_voc_probe_eval.py constants and summarize() verbatim.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "target"))

import phase0_voc_probe_eval as official  # noqa: E402
from cm_voc.fs_lock import publish_file_fuse_safe
from cm_voc.safe_math_verify import score_answer_safe  # noqa: E402


def _post_generate(url: str, input_ids: list[int], budget: int, stop=None, seed=None, temp: float = 1.0, retries: int = 4) -> dict:
    params = {"max_new_tokens": int(budget), "temperature": float(temp)}
    if stop:
        params.update(stop=stop, no_stop_trim=False)
    if seed is not None:
        params["sampling_seed"] = int(seed)
    body = json.dumps({"input_ids": input_ids, "sampling_params": params}).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        try:
            req = Request(url.rstrip("/") + "/generate", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=600) as resp:
                payload = json.load(resp)
            if not isinstance(payload, dict) or payload.get("error"):
                raise RuntimeError(f"SGLang returned error payload: {payload}")
            if not isinstance(payload.get("output_ids"), list):
                raise RuntimeError(f"SGLang response missing output_ids list: keys={list(payload.keys())}")
            return payload
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(10.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"SGLang /generate failed after {retries} attempts: {last_err}")


def _process_one_trial(args_tuple):
    item, trial, base_seed, url, tokenizer, forced_ids, stop_ids, temp, cohort, pool, model, hint, calibration = args_tuple
    messages = [{"role": "user", "content": item["prompt"]}]
    if item.get("system"):
        messages.insert(0, {"role": "system", "content": item["system"]})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    import re
    if not re.search(r"<think>\s*$", text):
        text += "<think>\n"
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)
    t_seed = int.from_bytes(hashlib.sha256(f"{base_seed}:{item['id']}:{trial}".encode()).digest()[:4], "big") % (2**31)

    trace = []
    if hint is None:
        out = _post_generate(url, prompt_ids, official.BUDGETS[-1], ["</think>"], t_seed, temp)
        trace = out.get("output_ids") or []
        if stop_ids and trace[-len(stop_ids):] == stop_ids:
            trace = trace[:-len(stop_ids)]

    rows = []
    budgets = (official.BUDGETS[-1],) if calibration else official.BUDGETS
    for b in budgets:
        cur_prompt = prompt_ids
        cur_trace = trace
        if hint is not None:
            h_item = {**item, "prompt": item["prompt"] + "\n" + hint.format(budget=b)}
            h_msgs = [{"role": "user", "content": h_item["prompt"]}]
            if item.get("system"):
                h_msgs.insert(0, {"role": "system", "content": item["system"]})
            h_text = tokenizer.apply_chat_template(h_msgs, tokenize=False, add_generation_prompt=True)
            if not re.search(r"<think>\s*$", h_text):
                h_text += "<think>\n"
            cur_prompt = tokenizer.encode(h_text, add_special_tokens=False)
            if b > 0:
                out = _post_generate(url, cur_prompt, b, ["</think>"], t_seed, temp)
                cur_trace = out.get("output_ids") or []
                if stop_ids and cur_trace[-len(stop_ids):] == stop_ids:
                    cur_trace = cur_trace[:-len(stop_ids)]
            else:
                cur_trace = []
        thinking = cur_trace[:b]
        row = {
            "prompt_id": item["id"],
            "tier": int(item["tier"]),
            "difficulty": item["difficulty"],
            "trial": int(trial),
            "budget": int(b),
            "thinking_tokens": int(len(thinking)),
            "source": item["source"],
            "cohort": cohort,
            "pool": pool,
            "base_model": model,
        }
        if not calibration:
            cont = _post_generate(url, cur_prompt + thinking + forced_ids, 32, None, t_seed, temp)
            row["correct"] = bool(score_answer_safe(official.FORCED_EXIT + cont.get("text", ""), item["answer"],
                                                    require_close=True, has_closing_tag=True))
        rows.append(row)
    return rows


def main() -> None:
    official.check_or_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--lambda", dest="shadow_price", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--budget-forcing-config", type=Path)
    parser.add_argument("--calibrate-dev", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.shadow_price) or args.shadow_price <= 0:
        parser.error("--lambda must be finite and positive")
    if args.output.resolve().is_relative_to((ROOT / "eval").resolve()) or args.metrics_output.resolve().is_relative_to((ROOT / "eval").resolve()):
        parser.error("Output belongs outside the frozen eval/ tree")
    if args.calibrate_dev and args.budget_forcing_config:
        parser.error("Development calibration is a B0 thinking trace, without B1 hints")
    official.validate_identity(args.cohort, args.pool)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    forced_ids = tokenizer.encode(official.FORCED_EXIT, add_special_tokens=False)
    stop_ids = tokenizer.encode("</think>", add_special_tokens=False)

    hint = None
    temp = args.temperature
    if args.budget_forcing_config:
        import yaml
        cfg = yaml.safe_load(args.budget_forcing_config.read_text(encoding="utf-8"))
        if (cfg["training_steps"] != 0 or tuple(cfg["thinking_budgets"]) != official.BUDGETS
                or cfg["answer_tokens"] != 32 or cfg["forced_exit"] != official.FORCED_EXIT):
            parser.error("B1 must preserve the fixed scan, forced exit, 32-token answer, and zero training")
        temp = float(cfg["temperature"])
        hint = cfg["budget_hint"]

    path = official.DEV_ROSTER if args.calibrate_dev else (ROOT / "eval/data/frozen_6tier_bench.jsonl")
    roster = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = [43, 43, 43, 43, 42, 42] if args.calibrate_dev else [100] * 6
    if (len(roster) != len({row["id"] for row in roster}) or len(roster) != sum(expected)
            or [sum(row["tier"] == t for row in roster) for t in range(1, 7)] != expected
            or any(row["samples"] != (1 if args.calibrate_dev else 16 if row["tier"] == 5 else 8)
                   for row in roster)):
        parser.error("Wrong prompt IDs, tier counts, or repetitions")
    urls = [u.strip() for u in str(args.server_url).split(",") if u.strip()]
    if not urls:
        parser.error("--server-url must contain at least one URL")
    raw_jobs = [
        (item, trial)
        for item in roster
        for trial in range(int(item["samples"]))
    ]
    jobs = [
        (item, trial, args.seed, urls[idx % len(urls)], tokenizer, forced_ids, stop_ids,
         temp, args.cohort, args.pool, args.base_model, hint, args.calibrate_dev)
        for idx, (item, trial) in enumerate(raw_jobs)
    ]
    print(f"[PHASE0-CONC] Starting {len(jobs)} trials across {len(urls)} server(s) with workers={args.workers} -> {args.output}", flush=True)
    t0 = time.monotonic()
    all_rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite): {args.output}")
    tmp_out_fd, tmp_out_str = tempfile.mkstemp(prefix=f".{args.output.name}.tmp.", dir=str(args.output.parent))
    tmp_out = Path(tmp_out_str)
    staged_out_ok = False
    out_hasher = hashlib.sha256()
    exp_out_len = 0
    try:
        with os.fdopen(tmp_out_fd, "wb") as handle:
            tmp_out_fd = -1
            ordered_results: list[list[dict] | None] = [None] * len(jobs)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                fut_to_idx = {ex.submit(_process_one_trial, j): idx for idx, j in enumerate(jobs)}
                done = 0
                for fut in as_completed(fut_to_idx):
                    idx = fut_to_idx[fut]
                    ordered_results[idx] = fut.result()
                    done += 1
                    if done % 200 == 0 or done == len(jobs):
                        elapsed = time.monotonic() - t0
                        rate = done / max(1e-6, elapsed)
                        eta = (len(jobs) - done) / max(1e-6, rate)
                        print(f"[PHASE0-CONC] {done}/{len(jobs)} trials | {rate:.2f}/s | ETA {eta/60:.1f}m", flush=True)
            for rows in ordered_results:
                assert rows is not None
                for r in rows:
                    row_b = (json.dumps(r) + "\n").encode("utf-8")
                    handle.write(row_b)
                    out_hasher.update(row_b)
                    exp_out_len += len(row_b)
                    all_rows.append(r)
        staged_out_ok = True
        exp_out_sha = out_hasher.hexdigest()

        if args.calibrate_dev:
            tier_means = {t: mean(r["thinking_tokens"] for r in all_rows if r["tier"] == t) for t in range(1, 7)}
            m = mean(tier_means.values())
            summary = {"dev_rows": len(all_rows), "tier_means": tier_means, "mean_tokens": m,
                       "budget_target_tokens": 0.60 * m, "elapsed_sec": time.monotonic() - t0}
        else:
            summary = official.summarize(all_rows, args.shadow_price)
            summary["elapsed_sec"] = time.monotonic() - t0
            # Extra diagnostic: probe correlation (y* at 8192 vs y_hat at each interior budget)
            by_key = {}
            for r in all_rows:
                by_key.setdefault((r["prompt_id"], r["trial"]), {})[r["budget"]] = int(r["correct"])
            corrs = {}
            for b in official.BUDGETS[:-1]:
                xs = [v[b] for v in by_key.values() if b in v and 8192 in v]
                ys = [v[8192] for v in by_key.values() if b in v and 8192 in v]
                mx, my = mean(xs), mean(ys)
                num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
                corrs[str(b)] = num / den if den > 0 else None
            summary["probe_to_8192_corr"] = corrs

        raw_met_bytes = (json.dumps(summary, indent=2) + "\n").encode("utf-8")
        exp_met_len = len(raw_met_bytes)
        exp_met_sha = hashlib.sha256(raw_met_bytes).hexdigest()
        tmp_met_fd, tmp_met_str = tempfile.mkstemp(
            prefix=f".{args.metrics_output.name}.tmp.", dir=str(args.metrics_output.parent)
        )
        tmp_met = Path(tmp_met_str)
        staged_met_ok = False
        try:
            with os.fdopen(tmp_met_fd, "wb") as mhandle:
                tmp_met_fd = -1
                mhandle.write(raw_met_bytes)
            staged_met_ok = True
            publish_file_fuse_safe(
                tmp_out,
                args.output,
                consume_src=True,
                expected_len=exp_out_len,
                expected_sha256=exp_out_sha,
            )
            publish_file_fuse_safe(
                tmp_met,
                args.metrics_output,
                consume_src=True,
                expected_len=exp_met_len,
                expected_sha256=exp_met_sha,
            )
        except Exception:
            if tmp_met_fd >= 0:
                try:
                    os.close(tmp_met_fd)
                except OSError:
                    pass
            if not staged_met_ok:
                tmp_met.unlink(missing_ok=True)
            raise
    except Exception:
        if tmp_out_fd >= 0:
            try:
                os.close(tmp_out_fd)
            except OSError:
                pass
        if not staged_out_ok:
            tmp_out.unlink(missing_ok=True)
        raise
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt_optima"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
