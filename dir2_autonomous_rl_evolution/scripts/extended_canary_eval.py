"""Extended trusted canary evaluator for expanded 2026 baselines, causal ablations, and Stage-1 smoke runs.

Does NOT modify sealed eval/ (reuses eval/evaluate_canary_pass_k.py pass_k, cross_gen_regression, spearman,
and execute() helpers directly). Preserves per-trial outcomes and computes hierarchical paired bootstrap
significance across >=3 matched training seeds via shared_infra/select_val_best_ckpt.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
from random import Random
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL_DIR = ROOT / "eval"
SHARED_INFRA = ROOT.parent / "shared_infra"
for p in (str(EVAL_DIR), str(SHARED_INFRA), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

ALLOWED_EXTENDED_ARMS = {
    "B0", "B1", "B2", "B3-Drop", "B4-DynDisc", "B5-CollabMR",
    "B6-EAU", "B7-EvoRS", "H1", "H1+",
    "RATE-nores", "RATE-noH2", "RATE-noH3", "SMOKE4B",
}


def parallel_execute(real_run, candidates, split, tasks, trials, seed, max_workers=None):
    from evaluate_canary_pass_k import execute

    if max_workers is None:
        max_workers = max(1, int(os.environ.get("MVE_CANARY_WORKERS", "16")))
    if max_workers <= 1:
        return execute(real_run, candidates, split, tasks, trials, seed)

    from hidden_production_patterns import PATTERNS, HiddenSession
    from tau2_session_runner import run

    candidates = tuple(candidates)
    groups = {}
    for metadata in candidates:
        group = groups.setdefault(metadata["checkpoint"], {})
        for task_id in split["canary_ids"]:
            for j in range(trials):
                digest = hashlib.sha256(f"{seed}:{metadata['run_seed']}:{task_id}:{j}".encode()).digest()
                group[task_id, int.from_bytes(digest[:4], "big")] = None

    warm = None
    if real_run is run and os.environ.get("TAU2_SESSION_FACTORY") == "dir2_oracle_runner:make_session":
        from dir2_oracle_runner import _get_actor_server

        warm = _get_actor_server

    def evaluate(checkpoint, task_id, trial_seed):
        rng = Random(trial_seed)
        hidden = HiddenSession(rng.choice(PATTERNS), rng)
        result = real_run(domain=task_id.split(":", 1)[0], task=tasks[task_id],
                          checkpoint=checkpoint, seed=trial_seed, friction=hidden)
        return result, hidden.__dict__.copy()

    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for checkpoint, group in groups.items():
            if warm and group:
                warm(checkpoint)
            futures = {pool.submit(evaluate, checkpoint, *key): key for key in group}
            for done, future in enumerate(as_completed(futures), 1):
                task_id, trial_seed = futures.pop(future)
                results[checkpoint, task_id, trial_seed] = future.result()
                if done % 200 == 0:
                    print(f"[CANARY_PROGRESS] ckpt={checkpoint} done={done}/{len(group)}", file=sys.stderr)

    def replay_run(*, domain, task, checkpoint, seed, friction):
        result, state = results.pop((checkpoint, f"{domain}:{task['id']}", seed))
        friction.__dict__.update(state)
        return result

    return execute(replay_run, candidates, split, tasks, trials, seed)


def summarize_extended(
    rows: list[dict],
    canary_ids: list[str],
    *,
    min_seeds_for_sig: int = 3,
    max_gen_allowed: int = 3,
    min_trials_per_task: int = 4,
) -> dict:
    from evaluate_canary_pass_k import cross_gen_regression, pass_k, spearman
    from select_val_best_ckpt import hierarchical_multiseed_significance

    if not rows:
        raise ValueError("Extended canary evaluator received zero result rows")
    canonical = set(canary_ids)
    # Group by (gen, arm, run_seed, role) -> task_id -> list[bool]
    grouped: dict[tuple, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    seen_trial_seeds: dict[tuple, set[int]] = defaultdict(set)
    meta: dict[tuple, dict] = {}
    for row in rows:
        arm, seed, gen = str(row["arm"]), int(row["run_seed"]), int(row["gen"])
        role = str(row.get("role", "deployed"))
        trial_seed = int(row["seed"])
        if arm not in ALLOWED_EXTENDED_ARMS:
            raise ValueError(f"Unknown extended arm: {arm!r}")
        if not (0 <= gen <= max_gen_allowed):
            raise ValueError(f"Invalid generation {gen} (expected 0..{max_gen_allowed})")
        if role not in {"deployed", "candidate", "incumbent"}:
            raise ValueError(f"Invalid role: {role!r}")
        if row["task_id"] not in canonical or type(row["success"]) is not bool:
            raise ValueError(f"Invalid canary row: {row!r}")
        key = (gen, arm, seed, role)
        tkey = (key, row["task_id"])
        if trial_seed in seen_trial_seeds[tkey]:
            raise ValueError(f"Duplicate trial seed {trial_seed} for {tkey}")
        seen_trial_seeds[tkey].add(trial_seed)
        grouped[key][row["task_id"]].append(row["success"])
        meta[key] = {
            "cohort": row["cohort"], "pool": row["pool"], "base_model": row["base_model"],
            "compute_scale": int(row["compute_scale"]), "offline_score": float(row["offline_score"]),
            "admitted": row.get("admitted"),
        }

    # Verify minimum trials per task on every evaluated series
    for key, by_task in grouped.items():
        if set(by_task.keys()) != canonical:
            raise ValueError(f"Series {key} missing canary tasks")
        min_t = min(len(by_task[tid]) for tid in canary_ids)
        if min_t < min_trials_per_task:
            raise ValueError(f"Series {key} has only {min_t} trials/task (< {min_trials_per_task})")

    # Compute per-item pass@1 and combinatorial pass^4
    series_metrics = {}
    arm_gen_seed_items_p4: dict[tuple[str, int], dict[int, list[float]]] = defaultdict(dict)
    arm_gen_seed_items_p1: dict[tuple[str, int], dict[int, list[float]]] = defaultdict(dict)
    prev_p4_map: dict[tuple[str, int, int], dict[str, float]] = {}

    for key in sorted(grouped.keys()):
        gen, arm, seed, role = key
        by_task = grouped[key]
        p1_items = [mean(by_task[tid]) for tid in canary_ids]
        p4_items = [pass_k(by_task[tid], 4) for tid in canary_ids]
        series_metrics[f"{arm}:{seed}:gen{gen}:{role}"] = {
            **meta[key],
            "trials_per_task": min(len(by_task[tid]) for tid in canary_ids),
            "pass_at_1": mean(p1_items),
            "pass_hat_4": mean(p4_items),
        }
        if role == "deployed":
            arm_gen_seed_items_p1[(arm, gen)][seed] = p1_items
            arm_gen_seed_items_p4[(arm, gen)][seed] = p4_items
            prev_p4_map[(arm, seed, gen)] = dict(zip(canary_ids, p4_items))

    # Cross-generation regression rates
    regressions = {}
    for (arm, seed, gen), cur_map in sorted(prev_p4_map.items()):
        if gen > 0 and (arm, seed, gen - 1) in prev_p4_map:
            regressions[f"{arm}:{seed}:gen{gen-1}_to_{gen}"] = cross_gen_regression(prev_p4_map[(arm, seed, gen - 1)], cur_map)

    # Pairwise offline-vs-canary Spearman across deployed points
    off_scores = [v["offline_score"] for k, v in series_metrics.items() if k.endswith(":deployed")]
    ora_scores = [v["pass_hat_4"] for k, v in series_metrics.items() if k.endswith(":deployed")]
    rank_corr = spearman(off_scores, ora_scores) if len(off_scores) >= 2 else None

    # Hierarchical paired bootstrap vs B1 (and vs H1 where applicable) at final available gen
    significance = {}
    significance_min_seeds = max(3, int(min_seeds_for_sig))
    max_gen = max((k[0] for k in grouped.keys()), default=0)
    if ("B1", max_gen) in arm_gen_seed_items_p4:
        base_map = arm_gen_seed_items_p4[("B1", max_gen)]
        for (arm, gen), cand_map in sorted(arm_gen_seed_items_p4.items()):
            if gen != max_gen or arm == "B1":
                continue
            common_seeds = sorted(set(cand_map) & set(base_map))
            if len(common_seeds) >= significance_min_seeds:
                significance[f"{arm}_vs_B1_gen{gen}_pass4"] = hierarchical_multiseed_significance(
                    [cand_map[s] for s in common_seeds],
                    [base_map[s] for s in common_seeds],
                    min_seeds=significance_min_seeds,
                )

    return {
        "schema_version": 1,
        "evaluator": "extended_canary_eval",
        "series": series_metrics,
        "cross_gen_regression": regressions,
        "offline_vs_canary_spearman": rank_corr,
        "hierarchical_significance": significance,
    }


def main() -> None:
    from oracle_traffic_generator import ROOT as OROOT, load_runner, load_splits, load_tasks
    from verify_eval_lock import check_or_exit

    seal = check_or_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--max-gen", type=int, default=3)
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--save-trials", type=Path, help="Optional JSONL preserving every single per-trial outcome")
    args = parser.parse_args()
    if args.trials < 4:
        parser.error("--trials must be >= 4 (formal protocol requires >= 8)")
    candidates = json.loads(args.candidates.read_text())
    split = load_splits()
    tasks = load_tasks(split, OROOT / "third_party/tau2-bench")
    with redirect_stdout(sys.stderr):
        rows = list(parallel_execute(load_runner(args.runner), candidates, split, tasks, args.trials, args.seed))
    if args.save_trials:
        args.save_trials.parent.mkdir(parents=True, exist_ok=True)
        with args.save_trials.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize_extended(
        rows, split["canary_ids"], min_seeds_for_sig=args.min_seeds,
        max_gen_allowed=args.max_gen, min_trials_per_task=args.trials,
    )
    print(json.dumps({"eval_manifest_sha256": seal, **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
