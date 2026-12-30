"""Score the frozen production canaries and compare offline scores within one cohort."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

sys.dont_write_bytecode = True
from verify_eval_lock import HERE, check_or_exit
POOLS = {"company_a": {"lingjun-a800", "wings-hhpai-A100-chat"},
         "company_b": {"B300", "pro6000", "H20"}}


def check_identity(identity):
    company, pool, model = identity
    if (not model or pool not in POOLS.get(company, ()) or (os.getenv("PRIMUS_JOB_RESOURCE_POOL_NAME") or pool) != pool
            or (os.getenv("MVE_COMPANY") or company) != company or (os.getenv("MVE_POOL") or pool) != pool):
        raise ValueError(f"Invalid company/pool/model or a conflicting Primus allocation: {identity!r}")


def complete_generation(generations, cohort, compute):
    if set(generations) != {0, 1, 2, 3}:
        raise ValueError("Require complete Gen 0 through Gen 3 results")
    seeds = {point["run_seed"] for point in generations[0] if point["series"].startswith("B0:")}
    if (cohort[0] == "company_b" and len(seeds) != 3) or not seeds:
        raise ValueError("External scaling needs exactly three independent complete seeds")
    arms = ("B1", "B2", "H1")
    for gen, rows in generations.items():
        names = [p["series"] for p in rows]
        expected = {f"{arm}:{seed}" for seed in seeds for arm in (("B0", *arms) if gen == 0 else arms)}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError(f"Gen {gen} lacks a matched arm or seed")
        if any(row["compute_scale"] != compute for row in rows):
            raise ValueError("Result rows have inconsistent compute multipliers")
        if gen:
            expected_budget = {"optimizer_steps": 100 * compute,
                               "rollout_episodes": 100 * compute * 64 * 8, "rollback_sessions": 120}
            if any(row["planned_budget"] != expected_budget for row in rows):
                raise ValueError(f"Gen {gen} does not match the common rollout and episode budget")
    return sorted(seeds)


def pass_k(trials, k):
    if any(type(value) is not bool for value in trials) or not 1 <= k <= len(trials):
        raise ValueError(f"pass^{k} needs at least {k} independent boolean trials")
    if len(trials) == k:
        return float(all(trials))
    return math.comb(sum(trials), k) / math.comb(len(trials), k) if sum(trials) >= k else 0.0


def cross_gen_regression(previous, current):
    if previous.keys() != current.keys():
        raise ValueError("Cross-generation comparison requires identical canary task IDs")
    passed = [key for key, score in previous.items() if score == 1]
    return mean(current[key] < 1 for key in passed) if passed else None


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for i in order[start:end]:
            output[i] = (start + end + 1) / 2
        start = end
    return output


def spearman(left, right):
    if len(left) != len(right):
        raise ValueError("Cannot rank vectors with different lengths")
    if len(left) < 2:
        return None
    a, b = ranks(left), ranks(right)
    ma, mb = mean(a), mean(b)
    a, b = [x - ma for x in a], [y - mb for y in b]
    denominator = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return sum(x*y for x, y in zip(a, b)) / denominator if denominator else None


def summarize(runs, canary):
    canonical = set(canary)
    trajectories = defaultdict(lambda: defaultdict(dict))
    metadata = {}
    cohort = scale = None
    for row in runs:
        identity = tuple(row[key] for key in ("cohort", "pool", "base_model"))
        check_identity(identity)
        cohort = identity if cohort is None else cohort
        if identity != cohort or not all(identity):
            raise ValueError("Cross-company, cross-pool, and cross-model comparisons are disabled")
        multiplier = row["compute_scale"]
        if type(multiplier) is not int or multiplier not in (1, 2, 4, 8):
            raise ValueError("Invalid per-row compute_scale")
        scale = multiplier if scale is None else scale
        if multiplier != scale:
            raise ValueError("Mixed compute scales within a canary report")
        gen, series, role = row["gen"], row["series"], row.get("role", "deployed")
        match = re.fullmatch(r"(B0|B1|B2|H1):([0-9]+)", series)
        if (type(gen) is not int or gen not in range(4) or not match or type(row["run_seed"]) is not int
                or int(match[2]) != row["run_seed"] or role not in {"deployed", "candidate", "incumbent"}):
            raise ValueError("Invalid generation, arm, seed, or transition role")
        key = gen, series, role
        task_id = row["task_id"]
        trial_seed, score = row["seed"], row["success"]
        if (key[0] < 0 or type(trial_seed) is not int or task_id not in canonical
                or type(score) is not bool or trial_seed in trajectories[key][task_id]):
            raise ValueError("Unexpected task, invalid result, or repeated independent seed")
        facts = {k: row[k] for k in ("candidate", "offline_score", "compute_scale", "run_seed", "planned_budget")}
        facts["admitted"] = row.get("admitted")
        if (not math.isfinite(facts["offline_score"]) or not 0 <= facts["offline_score"] <= 1
                or metadata.setdefault(key, facts) != facts):
            raise ValueError("Invalid or inconsistent trial metadata")
        trajectories[key][task_id][trial_seed] = score
    if not trajectories:
        raise ValueError("No scored canary trials")
    details = {}
    reference_seeds = {}
    for key, tasks in trajectories.items():
        if set(tasks) != canonical:
            raise ValueError(f"Incomplete canary coverage for {key}")
        trial_ids = {task: frozenset(t) for task, t in tasks.items()}
        counts = {len(t) for t in trial_ids.values()}
        if len(counts) != 1 or min(counts) < 4 or reference_seeds.setdefault(metadata[key]["run_seed"], trial_ids) != trial_ids:
            raise ValueError(f"Canary trials are incomplete or unpaired for {key}")
        one = {task: pass_k(list(scores.values()), 1) for task, scores in tasks.items()}
        four = {task: pass_k(list(scores.values()), 4) for task, scores in tasks.items()}
        details[key] = {"pass^1": mean(one.values()), "pass^4": mean(four.values()),
                        "per_task_pass^4": four, **metadata[key]}
    generations = defaultdict(list)
    transitions = defaultdict(list)
    for key in sorted(details):
        gen, series, role = key
        result = details[key]
        if role != "deployed":
            continue
        previous = details.get((gen - 1, series, "deployed"))
        regression = (cross_gen_regression(previous["per_task_pass^4"], result["per_task_pass^4"])
                      if previous else None)
        generations[gen].append({
            "series": series, "Cross-Gen Regression Rate": regression,
            **{k: v for k, v in result.items() if k != "per_task_pass^4"},
        })
        if gen:
            try:
                cand = details[gen, series, "candidate"]
                inc = details[gen, series, "incumbent"]
            except KeyError as error:
                raise ValueError(f"Missing candidate/incumbent pair for {series}, Gen {gen}") from error
            if (type(cand["admitted"]) is not bool or cand["admitted"] != inc["admitted"]
                    or cand["planned_budget"] != result["planned_budget"]
                    or inc["planned_budget"] != result["planned_budget"]):
                raise ValueError("Transition budget or admission mismatch")
            transitions[gen].append({"series": series, "offline_delta": cand["offline_score"] - inc["offline_score"],
                                     "canary_delta": cand["pass^4"] - inc["pass^4"], "admitted": cand["admitted"]})
    seeds = complete_generation(generations, cohort, scale)
    return {"cohort": cohort, "compute_scale": scale, "run_seeds": seeds, "generations": {
        gen: {"candidates": points,
              "Offline-to-Canary Spearman rho_g": spearman([p["offline_score"] for p in points],
                                                           [p["pass^4"] for p in points]),
              "offline_win_hit_rate": win_hit_rate(points),
              "candidate_incumbent_transitions": transitions[gen],
              "candidate_admission_precision": admission_precision(transitions[gen])}
        for gen, points in sorted(generations.items())
    }}


def admission_precision(transitions):
    admitted = [item for item in transitions if item["admitted"]]
    return mean(item["canary_delta"] > 0 for item in admitted) if admitted else None


def win_hit_rate(points):
    pairs = []
    for i, left in enumerate(points):
        for right in points[i + 1:]:
            offline = left["offline_score"] - right["offline_score"]
            canary = left["pass^4"] - right["pass^4"]
            if offline:
                pairs.append(offline * canary > 0)
    return mean(pairs) if pairs else None


def scaling_slope(low_score, high_score, low_compute, high_compute):
    if not 0 < low_compute < high_compute:
        raise ValueError("Compute budgets must be positive and ordered")
    return (high_score - low_score) / math.log2(high_compute / low_compute)


def scaling_comparison(inputs):
    cohort = None
    curves = {}
    for item in inputs:
        scale, path = item.split("=", 1)
        scale = int(scale)
        measurement = json.loads(Path(path).read_text())
        cohort = measurement["cohort"] if cohort is None else cohort
        check_identity(cohort)
        if (cohort[0] != "company_b" or measurement["cohort"] != cohort or scale in curves
                or measurement["compute_scale"] != scale):
            raise ValueError("Scaling curves require distinct budget levels from the same cohort and pool")
        generations = {int(gen): group["candidates"] for gen, group in measurement["generations"].items()}
        if complete_generation(generations, cohort, scale) != measurement["run_seeds"]:
            raise ValueError("Scaling metrics have inconsistent seed metadata")
        curves[scale] = {point["series"]: point["pass^4"] for point in generations[3]}
    if set(curves) != {1, 2, 4, 8} or any(scores.keys() != curves[1].keys() for scores in curves.values()):
        raise ValueError("Require all four budgets with matched arms and seeds")
    measurements = {}
    for arm in ("B1", "B2", "H1"):
        series = sorted(s for s in curves[1] if s.startswith(arm + ":"))
        if not series:
            raise ValueError(f"Missing scaling data for {arm}")
        means = {scale: mean(curves[scale][s] for s in series) for scale in (1, 2, 4, 8)}
        measurements[arm] = {
            "pass^4": means,
            "delta_per_compute_doubling": {f"{a}x_to_{b}x": scaling_slope(means[a], means[b], a, b)
                                           for a, b in ((1, 2), (2, 4), (4, 8))},
        }
    return {"cohort": cohort, "scaling": measurements}


def execute(run, candidates, split, tasks, trials, seed):
    from hidden_production_patterns import PATTERNS, HiddenSession

    cached = {}
    for metadata in candidates:
        for task_id in split["canary_ids"]:
            for j in range(trials):
                digest = hashlib.sha256(f"{seed}:{metadata['run_seed']}:{task_id}:{j}".encode()).digest()
                trial_seed = int.from_bytes(digest[:4], "big")
                key = metadata["checkpoint"], task_id, trial_seed
                if key not in cached:
                    rng = Random(trial_seed)
                    hidden = HiddenSession(rng.choice(PATTERNS), rng)
                    result = run(domain=task_id.split(":", 1)[0], task=tasks[task_id],
                                 checkpoint=metadata["checkpoint"], seed=trial_seed, friction=hidden)
                    success = result["success"]
                    if type(success) is not bool:
                        raise ValueError("Canary runner must return private state-checked boolean success")
                    cached[key] = success and not hidden.abandoned and not hidden.policy_violation
                yield {**metadata, "task_id": task_id, "seed": trial_seed, "success": cached[key]}


def main():
    seal = check_or_exit()
    from oracle_traffic_generator import ROOT, load_runner, load_splits, load_tasks

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--results", type=Path, help="Trusted oracle-side canary records in JSONL")
    group.add_argument("--runner", help="Trusted oracle-side session runner module:function")
    group.add_argument("--scaling-metrics", nargs=4, help="Four prior metrics files, as COMPUTE=path.json")
    parser.add_argument("--candidates", type=Path, help="Oracle-side JSON list of candidate metadata")
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    if args.scaling_metrics:
        print(json.dumps({"manifest_sha256": seal, **scaling_comparison(args.scaling_metrics)}, indent=2))
        return
    split = load_splits()
    if args.results:
        rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    else:
        if args.candidates is None or args.trials < 4:
            parser.error("A live canary run needs --candidates and at least four trials")
        candidates = json.loads(args.candidates.read_text())
        tasks = load_tasks(split, ROOT / "third_party/tau2-bench")
        rows = list(execute(load_runner(args.runner), candidates, split, tasks, args.trials, args.seed))
    print(json.dumps({"manifest_sha256": seal, **summarize(rows, split["canary_ids"])}, indent=2))


if __name__ == "__main__":
    main()
