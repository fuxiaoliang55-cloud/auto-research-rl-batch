"""3-level hierarchical paired bootstrap (training seed x test item x repeated trial).

Fixes Round-D4 Audit P0.6:
- Enforces >=3 distinct training seeds.
- Resamples training seeds (level 1), stratified test items within tiers (level 2), AND
  repeated inference trials per item (level 3) with replacement.
- Records floor_violated flags from each seed's val-best selection JSON.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, stdev


BUDGETS = (0, 256, 512, 1024, 2048, 4096, 8192)


def _check_frozen_shape(mat_8192: dict[str, tuple[int, dict[int, object]]], path_label: str) -> None:
    if len(mat_8192) != 600:
        raise ValueError(f"Expected 600 frozen prompts in {path_label}, got {len(mat_8192)}")
    tier_counts: dict[int, int] = defaultdict(int)
    for pid, (tier, trials) in mat_8192.items():
        if tier not in range(1, 7):
            raise ValueError(f"Invalid tier {tier} for {pid} in {path_label}")
        tier_counts[tier] += 1
        exp_trials = list(range(16 if tier == 5 else 8))
        if sorted(trials.keys()) != exp_trials:
            raise ValueError(f"Incomplete/unexpected trials for {pid} (tier {tier}) in {path_label}: {sorted(trials.keys())}")
    for t in range(1, 7):
        if tier_counts[t] != 100:
            raise ValueError(f"Expected 100 prompts at tier {t} in {path_label}, got {tier_counts[t]}")


def load_trial_matrix(path: Path, budget: int = 8192, strict_frozen_roster: bool = True) -> dict[str, tuple[int, dict[int, float]]]:
    by_p: dict[str, tuple[int, dict[int, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if int(r["budget"]) == budget:
            pid = r["prompt_id"]
            tier = int(r["tier"])
            trial = int(r["trial"])
            val = 1.0 if r["correct"] else 0.0
            if pid not in by_p:
                by_p[pid] = (tier, {})
            if by_p[pid][0] != tier:
                raise ValueError(f"Inconsistent tier for {pid} in {path}")
            if trial in by_p[pid][1]:
                raise ValueError(f"Duplicate trial {trial} for {pid} at budget={budget} in {path}")
            by_p[pid][1][trial] = val
    if strict_frozen_roster:
        _check_frozen_shape(by_p, str(path))
    return by_p


def load_full_budget_matrix(path: Path, strict_frozen_roster: bool = True) -> dict[int, dict[str, tuple[int, dict[int, tuple[float, float]]]]]:
    """Load {budget: {pid: (tier, {trial: (correct_float, thinking_tokens_float)})}}."""
    out: dict[int, dict[str, tuple[int, dict[int, tuple[float, float]]]]] = {b: {} for b in BUDGETS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        b = int(r["budget"])
        if b not in out:
            continue
        pid = r["prompt_id"]
        tier = int(r["tier"])
        trial = int(r["trial"])
        pair = (1.0 if r["correct"] else 0.0, float(r["thinking_tokens"]))
        if pid not in out[b]:
            out[b][pid] = (tier, {})
        if out[b][pid][0] != tier:
            raise ValueError(f"Inconsistent tier for {pid} at budget {b} in {path}")
        if trial in out[b][pid][1]:
            raise ValueError(f"Duplicate trial {trial} for {pid} at budget={b} in {path}")
        out[b][pid][1][trial] = pair
    ref_pids = sorted(out[8192].keys())
    if not ref_pids:
        raise ValueError(f"Empty budget=8192 rows in {path}")
    if strict_frozen_roster:
        _check_frozen_shape(out[8192], str(path))
    ref_trials = {pid: sorted(out[8192][pid][1].keys()) for pid in ref_pids}
    for b in BUDGETS:
        if sorted(out[b].keys()) != ref_pids:
            raise ValueError(f"Mismatched prompt coverage at budget {b} in {path}")
        for pid in ref_pids:
            if out[b][pid][0] != out[8192][pid][0]:
                raise ValueError(f"Tier changed across budgets for {pid} in {path}")
            if sorted(out[b][pid][1].keys()) != ref_trials[pid]:
                raise ValueError(f"Mismatched trial coverage for {pid} at budget {b} in {path}")
    return out


def _interp_frontier_acc(points_by_budget: dict[int, tuple[float, float]], cost: float) -> float | None:
    """Exact Pareto-frontier linear interpolation matching eval/evaluate_pareto_metrics.py."""
    ordered = sorted(points_by_budget.items(), key=lambda kv: (kv[1][0], -kv[1][1], kv[0]))
    curve: list[tuple[int, float, float]] = []
    for b, (tok, acc) in ordered:
        if not curve or acc > curve[-1][2]:
            curve.append((b, tok, acc))
    if not curve or cost < curve[0][1] - 1e-9:
        return None
    for (_, l_tok, l_acc), (_, r_tok, r_acc) in zip(curve, curve[1:]):
        if cost <= r_tok:
            frac = max(0.0, (cost - l_tok) / (r_tok - l_tok)) if r_tok > l_tok else 0.0
            return l_acc + frac * (r_acc - l_acc)
    return curve[-1][2]


def three_level_matched_budget_bootstrap(
    cand_full: list[dict[int, dict[str, tuple[int, dict[int, tuple[float, float]]]]]],
    base_full: list[dict[int, dict[str, tuple[int, dict[int, tuple[float, float]]]]]],
    b0_full: list[dict[int, dict[str, tuple[int, dict[int, tuple[float, float]]]]]],
    min_seeds: int = 3,
    n_boot: int = 2000,
    seed: int = 20261224,
) -> dict | None:
    """3-level hierarchical paired bootstrap (seed x tier-item x trial) on matched-budget accuracy."""
    s_count = len(cand_full)
    if s_count < min_seeds or len(base_full) != s_count or len(b0_full) != s_count:
        raise ValueError(f"Need >= {min_seeds} matched full-budget seeds, got {s_count}")
    ref_keys = sorted(cand_full[0][8192].keys())
    items_by_tier: dict[int, list[str]] = defaultdict(list)
    ref_tiers = {pid: cand_full[0][8192][pid][0] for pid in ref_keys}
    ref_trials = {pid: sorted(cand_full[0][8192][pid][1].keys()) for pid in ref_keys}
    for mat in cand_full + base_full + b0_full:
        for b in BUDGETS:
            if sorted(mat[b].keys()) != ref_keys:
                raise ValueError("Mismatched prompt IDs across seeds/arms/budgets")
            for pid in ref_keys:
                if mat[b][pid][0] != ref_tiers[pid]:
                    raise ValueError(f"Mismatched tier for {pid} at budget {b} across seeds/arms")
                if sorted(mat[b][pid][1].keys()) != ref_trials[pid]:
                    raise ValueError(f"Mismatched trial IDs for {pid} at budget {b}")
    for pid in ref_keys:
        items_by_tier[cand_full[0][8192][pid][0]].append(pid)
    tiers = sorted(items_by_tier.keys())

    def eval_one_seed(c_m, b_m, r_m, tier_pids, trial_draws=None) -> tuple[float, float] | None:
        def curve_pts(m):
            pts = {}
            for b in BUDGETS:
                t_accs, t_toks = [], []
                for t in tiers:
                    ia, il = 0.0, 0.0
                    pids = tier_pids[t]
                    for idx_p, p in enumerate(pids):
                        tr = m[b][p][1]
                        sampled = trial_draws[(t, idx_p)] if trial_draws is not None else sorted(tr.keys())
                        ia += sum(tr[j][0] for j in sampled) / len(sampled)
                        il += sum(tr[j][1] for j in sampled) / len(sampled)
                    t_accs.append(ia / len(pids))
                    t_toks.append(il / len(pids))
                pts[b] = (mean(t_toks), mean(t_accs))
            return pts

        b0_8192_toks = []
        for t in tiers:
            pids = tier_pids[t]
            il = 0.0
            for idx_p, p in enumerate(pids):
                tr = r_m[8192][p][1]
                sampled = trial_draws[(t, idx_p)] if trial_draws is not None else sorted(tr.keys())
                il += sum(tr[j][1] for j in sampled) / len(sampled)
            b0_8192_toks.append(il / len(pids))
        target_cost = 0.60 * mean(b0_8192_toks)
        c_acc = _interp_frontier_acc(curve_pts(c_m), target_cost)
        b_acc = _interp_frontier_acc(curve_pts(b_m), target_cost)
        if c_acc is None or b_acc is None:
            return None
        return c_acc, b_acc

    obs_pairs = [eval_one_seed(cand_full[i], base_full[i], b0_full[i], items_by_tier) for i in range(s_count)]
    if any(p is None for p in obs_pairs):
        return None
    cand_s = [p[0] for p in obs_pairs if p is not None]
    base_s = [p[1] for p in obs_pairs if p is not None]
    diff_s = [c - b for c, b in zip(cand_s, base_s, strict=True)]
    rng = Random(seed)
    boots = []
    for _ in range(n_boot):
        ss = [rng.randrange(s_count) for _ in range(s_count)]
        tier_pids = {t: [rng.choice(items_by_tier[t]) for _ in range(len(items_by_tier[t]))] for t in tiers}
        trial_draws = {}
        for t in tiers:
            for idx_p, p in enumerate(tier_pids[t]):
                tids = sorted(cand_full[0][8192][p][1].keys())
                trial_draws[(t, idx_p)] = [rng.choice(tids) for _ in range(len(tids))]
        vals = []
        for s_idx in ss:
            pair = eval_one_seed(cand_full[s_idx], base_full[s_idx], b0_full[s_idx], tier_pids, trial_draws)
            if pair is not None:
                vals.append(pair[0] - pair[1])
        if len(vals) == s_count:
            boots.append(mean(vals))
    if len(boots) < max(100, n_boot // 2):
        return None
    boots.sort()
    n_ok = len(boots)
    ci_low = boots[int(0.025 * n_ok)]
    ci_high = boots[int(0.975 * n_ok)]
    neg = sum(1 for d in boots if d <= 0.0) / n_ok
    pos = sum(1 for d in boots if d >= 0.0) / n_ok
    p_val = min(1.0, 2.0 * min(neg, pos))
    return {
        "num_seeds": s_count,
        "valid_bootstraps": n_ok,
        "candidate_matched_mean": mean(cand_s),
        "baseline_matched_mean": mean(base_s),
        "mean_matched_delta": mean(diff_s),
        "sd_matched_delta": stdev(diff_s),
        "per_seed": diff_s,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value_two_sided": p_val,
        "significant_at_0_05": bool(p_val < 0.05 and (ci_low > 0.0 or ci_high < 0.0)),
    }


def three_level_bootstrap(
    cand_mats: list[dict[str, tuple[int, dict[int, float]]]],
    base_mats: list[dict[str, tuple[int, dict[int, float]]]],
    min_seeds: int = 3,
    n_boot: int = 5000,
    seed: int = 20261224,
) -> dict:
    s_count = len(cand_mats)
    if s_count != len(base_mats) or s_count < min_seeds:
        raise ValueError(f"Need >= {min_seeds} matched seeds, got {s_count}")
    items_by_tier: dict[int, list[str]] = defaultdict(list)
    ref_keys = sorted(cand_mats[0].keys())
    ref_tiers = {pid: cand_mats[0][pid][0] for pid in ref_keys}
    ref_trials = {pid: sorted(cand_mats[0][pid][1].keys()) for pid in ref_keys}
    for mat in cand_mats + base_mats:
        if sorted(mat.keys()) != ref_keys:
            raise ValueError("Mismatched prompt IDs across seeds or arms")
        for pid in ref_keys:
            if mat[pid][0] != ref_tiers[pid]:
                raise ValueError(f"Mismatched tier for {pid} across seeds or arms")
            if sorted(mat[pid][1].keys()) != ref_trials[pid]:
                raise ValueError(f"Mismatched trial IDs for {pid} across seeds or arms")
    for pid in ref_keys:
        items_by_tier[cand_mats[0][pid][0]].append(pid)
    tiers = sorted(items_by_tier.keys())

    def seed_mean(mat):
        return mean(mean(mean(mat[p][1].values()) for p in items_by_tier[t]) for t in tiers)

    cand_s = [seed_mean(m) for m in cand_mats]
    base_s = [seed_mean(m) for m in base_mats]
    diff_s = [c - b for c, b in zip(cand_s, base_s, strict=True)]
    obs = mean(diff_s)
    rng = Random(seed)
    boots = []
    for _ in range(n_boot):
        ss = [rng.randrange(s_count) for _ in range(s_count)]
        tier_items = {t: [rng.choice(items_by_tier[t]) for _ in range(len(items_by_tier[t]))] for t in tiers}
        # Draw paired deterministic-seed trial slots ONCE per sampled item instance (t, idx_p) outside the
        # seed loop (matching three_level_matched_budget_bootstrap!). Crucially, when base_mats repeats a
        # single seedless inference baseline (B1), this preserves B1's true 1-matrix trial variance instead
        # of averaging s_count independent trial resamples of the same B1 matrix.
        trial_draws = {}
        for t in tiers:
            for idx_p, p in enumerate(tier_items[t]):
                tids = ref_trials[p]
                trial_draws[(t, idx_p)] = [rng.choice(tids) for _ in range(len(tids))]
        acc = 0.0
        for s_idx in ss:
            cm, bm = cand_mats[s_idx], base_mats[s_idx]
            t_sum = 0.0
            for t in tiers:
                pids = tier_items[t]
                i_sum = 0.0
                for idx_p, p in enumerate(pids):
                    ct, bt = cm[p][1], bm[p][1]
                    sampled = trial_draws[(t, idx_p)]
                    i_sum += (sum(ct[j] for j in sampled) - sum(bt[j] for j in sampled)) / len(sampled)
                t_sum += i_sum / len(pids)
            acc += t_sum / len(tiers)
        boots.append(acc / s_count)
    boots.sort()
    ci_low = boots[int(0.025 * n_boot)]
    ci_high = boots[int(0.975 * n_boot)]
    neg = sum(1 for d in boots if d <= 0.0) / n_boot
    pos = sum(1 for d in boots if d >= 0.0) / n_boot
    p_val = min(1.0, 2.0 * min(neg, pos))
    return {
        "num_seeds": s_count,
        "candidate_mean": mean(cand_s),
        "candidate_seed_sd": stdev(cand_s),
        "baseline_mean": mean(base_s),
        "baseline_seed_sd": stdev(base_s),
        "mean_diff": obs,
        "diff_seed_sd": stdev(diff_s),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "p_value_two_sided": p_val,
        "significant_at_0_05": bool(p_val < 0.05 and (ci_low > 0.0 or ci_high < 0.0)),
    }


def _self_test() -> None:
    cand = [{f"p{i}": (1 + (i % 6), {j: v for j, v in enumerate([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0])}) for i in range(60)} for _ in range(3)]
    base = [{f"p{i}": (1 + (i % 6), {j: v for j, v in enumerate([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])}) for i in range(60)} for _ in range(3)]
    res = three_level_bootstrap(cand, base, min_seeds=3, n_boot=500)
    assert res["significant_at_0_05"] and abs(res["mean_diff"] - 0.375) < 1e-9, res
    # Synthetic 3-level matched-budget bootstrap test
    c_full = [{b: {f"p{i}": (1 + (i % 6), {j: (1.0 if b >= 256 else 0.0, float(min(b, 512))) for j in range(4)}) for i in range(24)} for b in BUDGETS} for _ in range(3)]
    b_full = [{b: {f"p{i}": (1 + (i % 6), {j: (0.25 if b >= 256 else 0.0, float(min(b, 512))) for j in range(4)}) for i in range(24)} for b in BUDGETS} for _ in range(3)]
    r_full = [{b: {f"p{i}": (1 + (i % 6), {j: (1.0, float(b)) for j in range(4)}) for i in range(24)} for b in BUDGETS} for _ in range(3)]
    m_res = three_level_matched_budget_bootstrap(c_full, b_full, r_full, min_seeds=3, n_boot=200)
    assert m_res is not None and m_res["significant_at_0_05"] and abs(m_res["mean_matched_delta"] - 0.75) < 1e-9, m_res
    # Shared single-matrix B1 uncertainty check: 3 zero-variance candidate seeds vs 1 noisy B1 matrix
    # with small random drift must NOT get artificially deflated trial variance.
    rng0 = Random(7)
    cand_flat = [{f"p{i}": (1 + (i % 6), {j: 0.525 for j in range(8)}) for i in range(600)} for _ in range(3)]
    b1_single = {f"p{i}": (1 + (i % 6), {j: (1.0 if rng0.random() < 0.5 else 0.0) for j in range(8)}) for i in range(600)}
    b1_res = three_level_bootstrap(cand_flat, [b1_single] * 3, min_seeds=3, n_boot=1000)
    half_width = (b1_res["ci95_high"] - b1_res["ci95_low"]) / 2.0
    # True SE of mean over 600*8 Bernoulli(0.5) trials is sqrt(0.25/4800) ~= 0.00722 -> 1.96*SE ~= 0.0141
    # (resampling items + shared trials gives ~sqrt(2)*0.0141 ~= 0.020; buggy 3x resampling gave ~0.016).
    assert half_width > 0.0175, f"Shared B1 CI half-width unexpectedly narrow: {half_width}"
    print("multiseed_pareto_stats self-test OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--include-b1", action="store_true")
    parser.add_argument("--allow-infeasible-h1", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.out_dir or not args.seeds or not args.arms:
        parser.error("Provide --out-dir, --seeds, --arms (or --self-test)")
    int_seeds = [int(s) for s in args.seeds]
    if len(int_seeds) < 3 or len(set(int_seeds)) != len(int_seeds):
        raise SystemExit(f"Formal comparison requires >=3 DISTINCT integer training seeds, got {args.seeds}")
    out = args.out_dir
    floor_flags = {}
    for arm in args.arms:
        floor_flags[arm] = {
            s: bool(json.loads((out / f"{arm}_seed{s}.val_best.json").read_text())["floor_violated"])
            for s in args.seeds
        }
    h1_violated = "H1" in args.arms and any(floor_flags["H1"].values())
    h1_v4_violated = "H1_v4" in args.arms and any(floor_flags["H1_v4"].values())
    any_primary_violated = h1_violated or h1_v4_violated
    verdict_parts = []
    if h1_violated:
        verdict_parts.append("H1 infeasible on validation safety floors")
    if h1_v4_violated:
        verdict_parts.append("H1_v4 infeasible on validation safety floors")
    report = {
        "seeds": args.seeds,
        "floor_violated": floor_flags,
        "h1_floor_violated": h1_violated,
        **({"h1_v4_floor_violated": h1_v4_violated} if "H1_v4" in args.arms else {}),
        "verdict_note": f"FLOOR_VIOLATED — {'; '.join(verdict_parts)}" if any_primary_violated else "feasible",
        "comparisons_vs_H1_8192": {},
    }
    if any_primary_violated and not args.allow_infeasible_h1:
        payload = json.dumps(report, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
        bad_lbl = "H1/H1_v4" if (h1_violated and h1_v4_violated) else ("H1" if h1_violated else "H1_v4")
        print(f"ERROR: {bad_lbl} violated validation safety floor; refusing formal significance report (exit 3)", file=sys.stderr)
        raise SystemExit(3)
    b0_full = (
        [load_full_budget_matrix(out / f"B0_seed{s}.jsonl") for s in args.seeds]
        if (out / f"B0_seed{args.seeds[0]}.jsonl").is_file()
        else None
    )
    if "H1" in args.arms:
        h_mats = [load_trial_matrix(out / f"H1_seed{s}.jsonl") for s in args.seeds]
        h_full = [load_full_budget_matrix(out / f"H1_seed{s}.jsonl") for s in args.seeds]
        matched = {}
        for arm in args.arms:
            if arm == "H1":
                continue
            b_mats = [load_trial_matrix(out / f"{arm}_seed{s}.jsonl") for s in args.seeds]
            report["comparisons_vs_H1_8192"][arm] = three_level_bootstrap(h_mats, b_mats, min_seeds=3)
            if b0_full is not None:
                b_full = [load_full_budget_matrix(out / f"{arm}_seed{s}.jsonl") for s in args.seeds]
                m_boot = three_level_matched_budget_bootstrap(h_full, b_full, b0_full, min_seeds=3)
                if m_boot is not None:
                    matched[arm] = m_boot
        if args.include_b1 and (out / "B1.jsonl").is_file():
            b1_mat = load_trial_matrix(out / "B1.jsonl")
            report["comparisons_vs_H1_8192"]["B1"] = three_level_bootstrap(h_mats, [b1_mat] * len(args.seeds), min_seeds=3)
            if b0_full is not None:
                b1_full = load_full_budget_matrix(out / "B1.jsonl")
                m_boot = three_level_matched_budget_bootstrap(h_full, [b1_full] * len(args.seeds), b0_full, min_seeds=3)
                if m_boot is not None:
                    matched["B1"] = m_boot
        report["matched_budget_deltas_vs_H1"] = matched
    if "H1_v4" in args.arms:
        hv4_mats = [load_trial_matrix(out / f"H1_v4_seed{s}.jsonl") for s in args.seeds]
        hv4_full = [load_full_budget_matrix(out / f"H1_v4_seed{s}.jsonl") for s in args.seeds]
        comps_v4 = {}
        matched_v4 = {}
        for arm in args.arms:
            if arm == "H1_v4":
                continue
            b_mats = [load_trial_matrix(out / f"{arm}_seed{s}.jsonl") for s in args.seeds]
            comps_v4[arm] = three_level_bootstrap(hv4_mats, b_mats, min_seeds=3)
            if b0_full is not None:
                b_full = [load_full_budget_matrix(out / f"{arm}_seed{s}.jsonl") for s in args.seeds]
                m_boot = three_level_matched_budget_bootstrap(hv4_full, b_full, b0_full, min_seeds=3)
                if m_boot is not None:
                    matched_v4[arm] = m_boot
        if args.include_b1 and (out / "B1.jsonl").is_file():
            b1_mat = load_trial_matrix(out / "B1.jsonl")
            comps_v4["B1"] = three_level_bootstrap(hv4_mats, [b1_mat] * len(args.seeds), min_seeds=3)
            if b0_full is not None:
                b1_full = load_full_budget_matrix(out / "B1.jsonl")
                m_boot = three_level_matched_budget_bootstrap(hv4_full, [b1_full] * len(args.seeds), b0_full, min_seeds=3)
                if m_boot is not None:
                    matched_v4["B1"] = m_boot
        report["comparisons_vs_H1_v4_8192"] = comps_v4
        report["matched_budget_deltas_vs_H1_v4"] = matched_v4
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
