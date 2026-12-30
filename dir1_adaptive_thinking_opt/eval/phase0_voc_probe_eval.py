"""Run paired forced exits on the same thinking trace against a SGLang server."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

sys.dont_write_bytecode = True
from verify_eval_lock import HERE, check_or_exit

BUDGETS = (0, 256, 512, 1024, 2048, 4096, 8192)
FORCED_EXIT = "</think>\nConsidering the limited time, the final answer is \\boxed{"
DEV_ROSTER = HERE.parent / "target/configs/dev_calibration_256.jsonl"
POOLS = {"company_a": {"lingjun-a800", "wings-hhpai-A100-chat"},
         "company_b": {"B300", "pro6000", "H20"}}


def validate_identity(company, pool):
    if (pool not in POOLS.get(company, ()) or (os.getenv("PRIMUS_JOB_RESOURCE_POOL_NAME") or pool) != pool
            or (os.getenv("MVE_COMPANY") or company) != company or (os.getenv("MVE_POOL") or pool) != pool):
        raise ValueError(f"Pool {pool!r} does not match the company or Primus allocation")


def boxed_answers(text):
    answers = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if not depth:
                answers.append(text[start:end])
                break
    return answers


def answer_matches(response, reference):
    answer = boxed_answers(response)
    expected = boxed_answers(reference) or [reference.rsplit("####", 1)[-1].strip()]
    if not answer:
        return False
    clean = lambda value: re.sub(r"\s|\\left|\\right", "", value)
    if clean(answer[-1]) == clean(expected[-1]):
        return True
    if clean(expected[-1]) == "INSUFFICIENT":
        return False
    from math_verify import parse, verify

    gold, prediction = parse(rf"\boxed{{{expected[-1]}}}"), parse(rf"\boxed{{{answer[-1]}}}")
    return bool(gold and prediction and verify(gold, prediction))


def rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            result[index] = (start + end + 1) / 2
        start = end
    return result


def spearman(left, right):
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Spearman requires equally sized vectors with at least two observations")
    a, b = rank(left), rank(right)
    ma, mb = mean(a), mean(b)
    da, db = [x - ma for x in a], [x - mb for x in b]
    den = math.sqrt(sum(x*x for x in da) * sum(y*y for y in db))
    return sum(x*y for x, y in zip(da, db)) / den if den else None


def summarize(rows, shadow_price):
    by_prompt = defaultdict(lambda: defaultdict(list))
    metadata = {}
    for row in rows:
        key = row["prompt_id"]
        item = row["tier"], row["difficulty"]
        if metadata.setdefault(key, item) != item or not math.isfinite(item[1]):
            raise ValueError("Prompt difficulty and tier must stay fixed and finite")
        by_prompt[key][row["budget"]].append(row)
    tiers = defaultdict(list)
    optima = []
    for key, trials in by_prompt.items():
        if set(trials) != set(BUDGETS):
            raise ValueError(f"Missing budget points for {key}")
        tier, difficulty = metadata[key]
        points = {budget: (mean(r["thinking_tokens"] for r in values), mean(r["correct"] for r in values))
                  for budget, values in trials.items()}
        best = max(BUDGETS, key=lambda b: (points[b][1] - shadow_price * points[b][0], -points[b][0], -b))
        optima.append({"prompt_id": key, "tier": tier, "difficulty": difficulty, "L_star": points[best][0]})
        tiers[tier].append(points)
    curves = []
    for tier in range(1, 7):
        if len(tiers[tier]) != 100:
            raise ValueError(f"Expected 100 prompts at tier {tier}")
        costs = {b: mean(p[b][0] for p in tiers[tier]) for b in BUDGETS}
        outcomes = {b: mean(p[b][1] for p in tiers[tier]) for b in BUDGETS}
        slopes = [{"left": costs[a], "right": costs[b], "slope": (outcomes[b] - outcomes[a]) / (costs[b] - costs[a])}
                  for a, b in zip(BUDGETS, BUDGETS[1:]) if costs[b] > costs[a]]
        curves.append({"tier": tier, "Acc@Budget": outcomes, "realized_thinking_tokens": costs,
                       "L_star": mean(p["L_star"] for p in optima if p["tier"] == tier),
                       "delta_acc_over_delta_L": slopes})
    solved = [p for p in optima if p["tier"] <= 5]
    rho = spearman([p["difficulty"] for p in solved], [p["L_star"] for p in solved])
    high, unsolvable = curves[4], curves[5]
    tail = [v["slope"] for v in unsolvable["delta_acc_over_delta_L"] if v["left"] >= 1024]
    monotone = rho is not None and rho >= 0.30
    drop = unsolvable["L_star"] <= 0.65 * high["L_star"]
    flat_tail = bool(tail) and max(tail) <= 0
    return {"lambda": shadow_price, "rho": rho, "rho_threshold": 0.30, "solvable_prompts": len(solved),
            "passes_solvable_rank": monotone, "passes_tier6_length": drop,
            "passes_tier6_tail": flat_tail, "kill_triggered": not (monotone and (drop or flat_tail)),
            "curves": curves, "prompt_optima": optima}


class SGLang:
    def __init__(self, url, model):
        from transformers import AutoTokenizer

        self.url = url.rstrip("/") + "/generate"
        self.tokenizer = AutoTokenizer.from_pretrained(model)

    def prompt(self, row):
        messages = [{"role": "user", "content": row["prompt"]}]
        if row.get("system"):
            messages.insert(0, {"role": "system", "content": row["system"]})
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not re.search(r"<think>\s*$", text):
            text += "<think>\n"
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate(self, prefix, budget, stop=None, seed=None, temperature=0.0):
        params = {"max_new_tokens": budget, "temperature": temperature}
        if stop:
            params.update(stop=stop, no_stop_trim=False)
        if seed is not None:
            params["sampling_seed"] = seed
        body = json.dumps({"input_ids": prefix, "sampling_params": params}).encode()
        request = Request(self.url, data=body, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as response:
            return json.load(response)


def run_probe(backend, roster, seed, temperature, cohort, pool, model, budget_hint=None, calibration=False):
    forced = backend.tokenizer.encode(FORCED_EXIT, add_special_tokens=False)
    for item in roster:
        prompt = backend.prompt(item)
        for trial in range(item["samples"]):
            trial_seed = int.from_bytes(hashlib.sha256(f"{seed}:{item['id']}:{trial}".encode()).digest()[:4],
                                        "big") % (2**31)
            stop_ids = backend.tokenizer.encode("</think>", add_special_tokens=False)
            trace = (backend.generate(prompt, BUDGETS[-1], ["</think>"], trial_seed, temperature)["output_ids"]
                     if budget_hint is None else [])
            for budget in ((BUDGETS[-1],) if calibration else BUDGETS):
                current_prompt = prompt
                if budget_hint is not None:
                    hinted = {**item, "prompt": item["prompt"] + "\n" + budget_hint.format(budget=budget)}
                    current_prompt = backend.prompt(hinted)
                    trace = (backend.generate(current_prompt, budget, ["</think>"], trial_seed,
                                              temperature)["output_ids"] if budget else [])
                visible_trace = (trace[:-len(stop_ids)]
                                 if stop_ids and trace[-len(stop_ids):] == stop_ids else trace)
                thinking = visible_trace[:budget]
                continuation = (None if calibration else backend.generate(
                    current_prompt + thinking + forced, 32, seed=trial_seed, temperature=temperature))
                yield {
                    "prompt_id": item["id"], "tier": item["tier"], "difficulty": item["difficulty"],
                    "trial": trial, "budget": budget, "thinking_tokens": len(thinking),
                    "source": item["source"],
                    **({"correct": answer_matches(FORCED_EXIT + continuation["text"], item["answer"])}
                       if continuation is not None else {}),
                    "cohort": cohort, "pool": pool, "base_model": model,
                }


def main():
    check_or_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=HERE / "data/frozen_6tier_bench.jsonl")
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--lambda", dest="shadow_price", required=True, type=float)
    parser.add_argument("--seed", default=20261224, type=int)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--budget-forcing-config", type=Path, help="Optional B1 inference-only configuration")
    parser.add_argument("--calibrate-dev", action="store_true", help="Read only the independent 256-prompt dev roster")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL path outside the frozen tree")
    args = parser.parse_args()
    if not math.isfinite(args.shadow_price) or args.shadow_price <= 0:
        parser.error("--lambda must be finite and positive")
    if args.output.resolve().is_relative_to(HERE):
        parser.error("Output belongs outside the frozen tree")
    validate_identity(args.cohort, args.pool)
    if args.calibrate_dev and args.budget_forcing_config:
        parser.error("Development calibration is a B0 thinking trace, without B1 hints")
    if not args.calibrate_dev and args.benchmark.resolve() != HERE / "data/frozen_6tier_bench.jsonl":
        parser.error("Evaluation requires the sealed frozen benchmark")
    path = DEV_ROSTER if args.calibrate_dev else args.benchmark
    roster = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = [43, 43, 43, 43, 42, 42] if args.calibrate_dev else [100] * 6
    if (len(roster) != len({row["id"] for row in roster}) or len(roster) != sum(expected)
            or [sum(row["tier"] == t for row in roster) for t in range(1, 7)] != expected
            or any(row["samples"] != (1 if args.calibrate_dev else 16 if row["tier"] == 5 else 8)
                   for row in roster)):
        parser.error("Wrong prompt IDs, tier counts, or repetitions")
    backend = SGLang(args.server_url, args.tokenizer)
    hint = None
    if args.budget_forcing_config:
        import yaml

        config = yaml.safe_load(args.budget_forcing_config.read_text())
        if (config["training_steps"] != 0 or tuple(config["thinking_budgets"]) != BUDGETS
                or config["answer_tokens"] != 32 or config["forced_exit"] != FORCED_EXIT):
            parser.error("B1 must preserve the fixed scan, forced exit, 32-token answer, and zero training")
        args.temperature = config["temperature"]
        hint = config["budget_hint"]
    with args.output.open("x", encoding="utf-8") as output:
        rows = []
        for row in run_probe(backend, roster, args.seed, args.temperature,
                             args.cohort, args.pool, args.base_model, hint, args.calibrate_dev):
            output.write(json.dumps(row) + "\n")
            rows.append(row)
    if args.calibrate_dev:
        tier_means = {t: mean(row["thinking_tokens"] for row in rows if row["tier"] == t) for t in range(1, 7)}
        length = mean(tier_means.values())
        print(json.dumps({"dev_rows": len(rows), "tier_means": tier_means, "mean_tokens": length,
                          "budget_target_tokens": 0.60 * length}, indent=2))
    else:
        print(json.dumps(summarize(rows, args.shadow_price), indent=2))


if __name__ == "__main__":
    main()
