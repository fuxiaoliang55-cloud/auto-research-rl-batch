"""Constrained multi-bench validation checkpoint selector and multi-seed significance aggregator.

Rule enforced (Chief-Scientist & User Mandate):
1. Select checkpoint c* maximizing equal-weight mean across validation benches V_1..V_M,
   subject to Score(c; V_m) >= floor_m for EVERY bench m in 1..M.
2. Never inspect test-set ('eval/') metrics during checkpoint selection.
3. Aggregate formal test metrics across S >= 3 independent training seeds and R repeated
   test inference passes per selected c*, reporting Mean +/- SD, 95% hierarchical paired
   bootstrap CI, and two-sided p-value.
"""
import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, pstdev, stdev


def select_constrained_val_best(
    candidates: list[dict],
    floors: dict[str, float],
    tol: float = 1e-9,
) -> dict:
    """Select best checkpoint from candidates=[{'checkpoint': str, 'step': int, 'scores': {bench: float}}]."""
    if not candidates:
        raise ValueError("Candidate checkpoint list must be non-empty")
    if not floors:
        raise ValueError("Validation bench floors must be non-empty")
    benches = sorted(floors.keys())

    evaluated = []
    for item in candidates:
        scores = item.get("scores") or {}
        missing = [b for b in benches if b not in scores or not math.isfinite(float(scores[b]))]
        if missing:
            raise ValueError(f"Checkpoint {item.get('checkpoint')} missing finite scores for {missing}")
        vals = {b: float(scores[b]) for b in benches}
        margins = {b: vals[b] - float(floors[b]) for b in benches}
        min_margin = min(margins.values())
        feasible = min_margin >= -tol
        avg_score = mean(vals.values())
        evaluated.append({
            "checkpoint": str(item["checkpoint"]),
            "step": int(item.get("step", 0)),
            "scores": vals,
            "mean_val_score": avg_score,
            "min_floor_margin": min_margin,
            "feasible": feasible,
        })

    feasible_pool = [row for row in evaluated if row["feasible"]]
    if feasible_pool:
        winner = max(feasible_pool, key=lambda r: (r["mean_val_score"], r["min_floor_margin"], r["step"]))
        return {
            "selected": winner,
            "floor_violated": False,
            "num_candidates": len(evaluated),
            "num_feasible": len(feasible_pool),
            "floors": {b: float(floors[b]) for b in benches},
            "all_candidates": evaluated,
        }

    fallback = max(evaluated, key=lambda r: (r["min_floor_margin"], r["mean_val_score"], r["step"]))
    return {
        "selected": fallback,
        "floor_violated": True,
        "num_candidates": len(evaluated),
        "num_feasible": 0,
        "floors": {b: float(floors[b]) for b in benches},
        "all_candidates": evaluated,
    }


def hierarchical_multiseed_significance(
    candidate_seed_items: list[list[float]],
    baseline_seed_items: list[list[float]],
    min_seeds: int = 3,
    n_boot: int = 10000,
    seed: int = 20261224,
) -> dict:
    """Hierarchical paired bootstrap across training seeds (level 1) and test items (level 2).

    Each element of candidate_seed_items is a list of N per-item mean scores (averaged over R
    repeated test inference passes on that seed's selected val-best checkpoint c*_s).
    """
    s_count = len(candidate_seed_items)
    if s_count != len(baseline_seed_items) or s_count < min_seeds:
        raise ValueError(f"Formal comparison requires >= {min_seeds} matched training seeds (got {s_count})")
    n_items = len(candidate_seed_items[0])
    if n_items == 0 or any(len(row) != n_items for row in candidate_seed_items + baseline_seed_items):
        raise ValueError("All seed runs must evaluate the exact same N test items in aligned order")

    cand_seed_means = [mean(row) for row in candidate_seed_items]
    base_seed_means = [mean(row) for row in baseline_seed_items]
    diff_seed_means = [c - b for c, b in zip(cand_seed_means, base_seed_means)]

    obs_cand = mean(cand_seed_means)
    obs_base = mean(base_seed_means)
    obs_diff = mean(diff_seed_means)
    cand_sd = stdev(cand_seed_means) if s_count > 1 else 0.0
    base_sd = stdev(base_seed_means) if s_count > 1 else 0.0
    diff_sd = stdev(diff_seed_means) if s_count > 1 else pstdev(diff_seed_means)

    rng = Random(seed)
    boot_diffs = []
    for _ in range(n_boot):
        sampled_seeds = [rng.randrange(s_count) for _ in range(s_count)]
        sampled_items = [rng.randrange(n_items) for _ in range(n_items)]
        acc = 0.0
        for s_idx in sampled_seeds:
            c_row = candidate_seed_items[s_idx]
            b_row = baseline_seed_items[s_idx]
            acc += sum(c_row[i] - b_row[i] for i in sampled_items) / n_items
        boot_diffs.append(acc / s_count)

    boot_diffs.sort()
    ci_low = boot_diffs[int(0.025 * n_boot)]
    ci_high = boot_diffs[int(0.975 * n_boot)]
    neg_frac = sum(1 for d in boot_diffs if d <= 0.0) / n_boot
    pos_frac = sum(1 for d in boot_diffs if d >= 0.0) / n_boot
    p_two_sided = min(1.0, 2.0 * min(neg_frac, pos_frac))

    return {
        "num_seeds": s_count,
        "num_test_items": n_items,
        "candidate_mean": obs_cand,
        "candidate_seed_sd": cand_sd,
        "baseline_mean": obs_base,
        "baseline_seed_sd": base_sd,
        "mean_diff": obs_diff,
        "diff_seed_sd": diff_sd,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value_two_sided": p_two_sided,
        "significant_at_0_05": bool(p_two_sided < 0.05 and (ci_low > 0.0 or ci_high < 0.0)),
    }


def _self_test() -> None:
    cands = [
        {"checkpoint": "step_50", "step": 50, "scores": {"b1": 0.72, "b2": 0.68, "b3": 0.61}},
        # Higher average (0.733), but violates b3 floor 0.60! Must be rejected!
        {"checkpoint": "step_150", "step": 150, "scores": {"b1": 0.85, "b2": 0.80, "b3": 0.55}},
        # Highest feasible average (0.713 >= all floors)
        {"checkpoint": "step_100", "step": 100, "scores": {"b1": 0.75, "b2": 0.74, "b3": 0.65}},
    ]
    res = select_constrained_val_best(cands, {"b1": 0.70, "b2": 0.65, "b3": 0.60})
    assert not res["floor_violated"] and res["selected"]["checkpoint"] == "step_100", res

    cand_seeds = [[0.65 + 0.01 * s + (i % 5) * 0.02 for i in range(100)] for s in range(3)]
    base_seeds = [[0.55 + 0.01 * s + (i % 5) * 0.02 for i in range(100)] for s in range(3)]
    sig = hierarchical_multiseed_significance(cand_seeds, base_seeds, min_seeds=3, n_boot=2000)
    assert sig["significant_at_0_05"] and abs(sig["mean_diff"] - 0.10) < 1e-9, sig
    print("select_val_best_ckpt self-test OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--candidates-json", type=Path)
    parser.add_argument("--floors-json", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.candidates_json or not args.floors_json:
        parser.error("Provide --candidates-json and --floors-json (or --self-test)")
    result = select_constrained_val_best(
        json.loads(args.candidates_json.read_text(encoding="utf-8")),
        json.loads(args.floors_json.read_text(encoding="utf-8")),
    )
    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
