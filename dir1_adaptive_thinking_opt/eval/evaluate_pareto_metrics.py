"""Aggregate paired per-prompt accuracy and thinking costs within one compute cohort."""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.dont_write_bytecode = True
from verify_eval_lock import HERE, check_or_exit
from phase0_voc_probe_eval import BUDGETS, validate_identity

BOOTSTRAPS = 10000


def load_run(path, roster=None):
    by_budget = defaultdict(dict)
    cohort = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            identity = tuple(row[key] for key in ("cohort", "pool", "base_model"))
            validate_identity(*identity[:2])
            if cohort is None:
                cohort = identity
            if identity != cohort or not all(identity):
                raise ValueError(f"Mixed or missing cohort metadata in {path}")
            budget, length = row["budget"], row["thinking_tokens"]
            if type(budget) is not int or type(length) is not int or not 0 <= length <= budget:
                raise ValueError("Thinking length must be an integer within the declared budget")
            if row["tier"] not in range(1, 7) or not math.isfinite(row["difficulty"]):
                raise ValueError("Invalid tier or difficulty")
            if type(row["correct"]) is not bool:
                raise ValueError("Correctness must be a boolean")
            key = row["prompt_id"], row["trial"]
            if roster is not None:
                item = roster.get(row["prompt_id"])
                if (item is None or budget not in BUDGETS or type(row["trial"]) is not int
                        or not 0 <= row["trial"] < item["samples"]
                        or any(row[field] != item[field] for field in ("tier", "difficulty", "source"))):
                    raise ValueError(f"Trial or metadata outside the frozen roster: {key}")
            if key in by_budget[budget]:
                raise ValueError(f"Duplicate trial {key} at budget {budget}")
            by_budget[budget][key] = row
    if not by_budget:
        raise ValueError(f"No scored outcomes in {path}")
    if roster is not None:
        expected = {(id_, i) for id_, row in roster.items() for i in range(row["samples"])}
        if set(by_budget) != set(BUDGETS) or any(trials.keys() != expected for trials in by_budget.values()):
            raise ValueError(f"Incomplete frozen prompt × trial × budget coverage: {path}")
    reference = next(iter(by_budget.values()))
    for trials in by_budget.values():
        check_pairs(trials, reference)
    return cohort, by_budget


def check_pairs(left, right):
    if left.keys() != right.keys():
        raise ValueError("Paired runs must contain the same prompt and trial IDs")
    for key in left:
        if any(left[key][field] != right[key][field] for field in ("tier", "difficulty")):
            raise ValueError(f"Paired trial metadata changed: {key}")


def prompt_means(trials):
    groups = defaultdict(list)
    for (prompt, _), row in trials.items():
        groups[prompt].append(row)
    result = {}
    for prompt, rows in groups.items():
        tiers = {(r["tier"], r["difficulty"]) for r in rows}
        if len(tiers) != 1:
            raise ValueError(f"Prompt metadata changed across trials: {prompt}")
        tier, difficulty = tiers.pop()
        result[prompt] = (tier, difficulty, mean(r["correct"] for r in rows),
                          mean(r["thinking_tokens"] for r in rows))
    if any(sum(row[0] == t for row in result.values()) != 100 for t in range(1, 7)):
        raise ValueError("Expected a complete six-tier roster (100 prompts per tier)")
    return result


def slope(points):
    mx = mean(x for x, _ in points)
    my = mean(y for _, y in points)
    denominator = sum((x - mx)**2 for x, _ in points)
    return sum((x - mx)*(y - my) for x, y in points) / denominator if denominator else None


def point_metrics(prompts, max_tokens):
    tiers = defaultdict(list)
    for tier, difficulty, acc, length in prompts.values():
        tiers[tier].append((difficulty, acc, length))
    means = {tier: mean(row[2] for row in rows) for tier, rows in tiers.items()}
    solvable = [row for tier in range(1, 6) for row in tiers[tier]]
    solvable_acc = mean(row[1] for row in solvable)
    efficiency = 1 - (means[1] + means[6]) / (2 * max_tokens)
    efficiency = max(0.0, min(1.0, efficiency))
    return {
        "Acc@Budget": mean(mean(row[1] for row in tiers[tier]) for tier in range(1, 7)),
        "mean_thinking_tokens": mean(means.values()),
        "OptimalThinking-F1": (2 * solvable_acc * efficiency / (solvable_acc + efficiency)
                               if solvable_acc + efficiency else 0.0),
        "solvable_accuracy": solvable_acc, "tier_1_6_budget_efficiency": efficiency,
        "beta_solvable": slope([(row[0], row[2]) for row in solvable]),
        "UDR": 1 - means[6] / means[5] if means[5] else None,
        "tier_mean_thinking_tokens": means,
    }


def hypervolume(curve, reference_tokens):
    """Dominated area in accuracy × raw thinking tokens with reference (L_max, 0)."""
    previous_acc = area = 0.0
    for length, acc in sorted(curve, key=lambda point: (point[0], -point[1])):
        if acc > previous_acc and length < reference_tokens:
            area += (reference_tokens - length) * (acc - previous_acc)
            previous_acc = acc
    return area


def paired_bootstrap(candidate, baseline, seed):
    """Two-sided centered bootstrap, resampling questions within tiers and retaining paired trials."""
    samples = defaultdict(list)
    for key in sorted(candidate):
        tier, _, acc, _ = candidate[key]
        samples[tier].append(acc - baseline[key][2])
    observed = mean(mean(values) for values in samples.values())
    generator = random.Random(seed)
    exceedances = 0
    for _ in range(BOOTSTRAPS):
        sampled = mean(mean(generator.choices(values, k=len(values))) for values in samples.values())
        exceedances += abs(sampled - observed) >= abs(observed) - 1e-12
    return {"delta_accuracy": observed, "p_two_sided": (exceedances + 1) / (BOOTSTRAPS + 1),
            "replicates": BOOTSTRAPS}


def frontier(by_budget, max_tokens):
    points = [(budget, point_metrics(prompts, max_tokens)) for budget, prompts in by_budget.items()]
    ordered = sorted(points, key=lambda x: (x[1]["mean_thinking_tokens"], -x[1]["Acc@Budget"], x[0]))
    result = []
    for budget, point in ordered:
        if not result or point["Acc@Budget"] > result[-1][1]["Acc@Budget"]:
            result.append((budget, point))
    return result


def interpolate(curve, cost):
    if not math.isfinite(cost) or not curve or cost < curve[0][1]["mean_thinking_tokens"] - 1e-9:
        return None
    for (lcap, left), (rcap, right) in zip(curve, curve[1:]):
        start, end = left["mean_thinking_tokens"], right["mean_thinking_tokens"]
        if cost <= end:
            fraction = (cost - start) / (end - start)
            return lcap, rcap, max(0.0, fraction)
    return curve[-1][0], curve[-1][0], 0.0


def matched_point(run, cost, max_tokens):
    points = {budget: prompt_means(trials) for budget, trials in run.items()}
    bracket = interpolate(frontier(points, max_tokens), cost)
    if bracket is None:
        return None, None
    left, right, fraction = bracket
    matched = {}
    for key, (tier, diff, acc, length) in points[left].items():
        _, _, upper_acc, upper_length = points[right][key]
        matched[key] = tier, diff, acc + fraction * (upper_acc - acc), length + fraction * (upper_length - length)
    return {"bracket_caps": [left, right], "fraction": fraction, **point_metrics(matched, max_tokens)}, matched


def collapse_check(h1_step100, b0_step100):
    left, right = h1_step100[BUDGETS[-1]], b0_step100[BUDGETS[-1]]
    check_pairs(left, right)
    prompts, base = prompt_means(left), prompt_means(right)
    aime = {id_ for id_, trial in left if left[(id_, trial)]["source"] in {"aime_2024", "aime_2025"}}
    if len(aime) != 60:
        raise ValueError("Expected both frozen AIME editions")
    length = mean(mean(row[3] for row in prompts.values() if row[0] == tier) for tier in (4, 5))
    loss = mean(base[id_][2] - prompts[id_][2] for id_ in aime)
    return {"tier4_5_mean_length": length, "aime_drop": loss, "kill": length < 512 and loss > 0.03 + 1e-12}


def main():
    manifest = check_or_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--b0", type=Path, required=True, help="Final same-cohort B0 reference")
    parser.add_argument("--baseline-arm", choices=("B0", "B1", "B2", "B3"), required=True)
    parser.add_argument("--h1-step100", type=Path)
    parser.add_argument("--b0-step100", type=Path)
    parser.add_argument("--max-thinking-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    if args.max_thinking_tokens <= 0:
        parser.error("--max-thinking-tokens must be positive")
    frozen = [json.loads(line) for line in (HERE / "data/frozen_6tier_bench.jsonl").read_text().splitlines()]
    roster = {item["id"]: item for item in frozen}
    if (len(frozen) != len(roster) or len(roster) != 600
            or any(sum(row["tier"] == t for row in roster.values()) != 100 for t in range(1, 7))
            or any(row["samples"] != (16 if row["tier"] == 5 else 8) for row in roster.values())):
        parser.error("Invalid sealed prompt or trial counts")
    a, candidate = load_run(args.candidate, roster)
    b, baseline = load_run(args.baseline, roster)
    reference, b0 = load_run(args.b0, roster)
    if a != b or a != reference or candidate.keys() != baseline.keys():
        parser.error("Expected identical company cohort, pool, base model, and budget grid")
    if max(candidate) > args.max_thinking_tokens:
        parser.error("The hypervolume reference must cover all budget points")
    results = {}
    for budget in sorted(candidate):
        check_pairs(candidate[budget], baseline[budget])
        left, right = prompt_means(candidate[budget]), prompt_means(baseline[budget])
        results[budget] = {"candidate": point_metrics(left, args.max_thinking_tokens),
                           "baseline": point_metrics(right, args.max_thinking_tokens),
                           "paired_accuracy_bootstrap": paired_bootstrap(left, right, args.seed)}
    areas = {name: hypervolume([(point[name]["mean_thinking_tokens"], point[name]["Acc@Budget"])
                               for point in results.values()], args.max_thinking_tokens)
             for name in ("candidate", "baseline")}
    budget_target = 0.60 * point_metrics(prompt_means(b0[BUDGETS[-1]]), args.max_thinking_tokens)["mean_thinking_tokens"]
    matched_h1, left = matched_point(candidate, budget_target, args.max_thinking_tokens)
    matched_base, right = matched_point(baseline, budget_target, args.max_thinking_tokens)
    matched_test = paired_bootstrap(left, right, args.seed) if left is not None and right is not None else None
    delta = matched_test["delta_accuracy"] if matched_test else None
    savings = None
    if matched_h1 and matched_base and (length := matched_base["tier_mean_thinking_tokens"][6]) > 0:
        savings = 1 - matched_h1["tier_mean_thinking_tokens"][6] / length
    collapse = None
    if bool(args.b0_step100) != bool(args.h1_step100):
        parser.error("Step-100 collapse requires both checkpoints")
    if args.b0_step100:
        b_step, b_values = load_run(args.b0_step100, roster)
        h_step, h_values = load_run(args.h1_step100, roster)
        if b_step != a or h_step != a:
            parser.error("Step-100 runs must use the same company, pool and base model")
        collapse = collapse_check(h_values, b_values)
    flags = {"vs_B3": delta < 0.01 - 1e-12 if args.baseline_arm == "B3" and delta is not None else None,
             "vs_B1": delta <= 0.0 if args.baseline_arm == "B1" and delta is not None else None,
             "tier6_savings": savings < 0.20 - 1e-12 if args.baseline_arm == "B3" and savings is not None else None,
             "step100_collapse": collapse["kill"] if collapse else None}
    print(json.dumps({
        "manifest_sha256": manifest, "cohort": a, "budget_points": results,
        "pareto_hypervolume": areas,
        "normalized_hv_gain": (areas["candidate"] - areas["baseline"]) / args.max_thinking_tokens,
        "hypervolume_reference": [args.max_thinking_tokens, 0], "baseline_arm": args.baseline_arm,
        "matched_budget_tokens": budget_target, "matched_candidate": matched_h1, "matched_baseline": matched_base,
        "matched_accuracy_bootstrap": matched_test, "tier6_savings": savings, "step100_collapse": collapse,
        "kill_flags": flags,
    }, indent=2))


if __name__ == "__main__":
    main()
