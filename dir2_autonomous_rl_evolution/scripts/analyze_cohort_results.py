"""Phase 4/5 statistical aggregator, Goodhart/forgetting diagnostic, and Kill-Criteria verifier for RATE.

Remediates findings #17-#21 from gpt-6.3-astra audit:
- Parses BOTH sealed evaluate_canary_pass_k.py reports (`cohort`, `generations`) AND extended_canary_eval (`series`) + raw trial JSONL.
- Rejects heterogeneous `(cohort, pool, base_model, compute_scale)`, non-boolean trial `success`, and duplicate trial observations.
- Deduplicates cross-gen regressions by `(arm, seed, prev_gen, gen)` and requires strict `cand_p4 > inc_p4` for gate precision.
- Computes generation-specific rank correlation `spearman_by_gen[g]` as primary KC-1 metric (avoiding pooled time-trend inflation).
- Runs 3-level paired bootstrap (`seed` × `task` × `trial`, recomputing `pass^4` inside each resample) for 95% CIs + centered null-shift bootstrap p-value AND exact paired seed sign-flip bound, returning `INSUFFICIENT_DATA` whenever required KC gates are missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, pstdev, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL_DIR = ROOT / "eval"
SHARED_INFRA = ROOT.parent / "shared_infra"
for p in (str(EVAL_DIR), str(SHARED_INFRA), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _fmt_mean_sd(vals: list[float]) -> str:
    if not vals:
        return "—"
    m = mean(vals)
    s = stdev(vals) if len(vals) >= 2 else 0.0
    return f"{m:.4f} ± {s:.4f}"


def three_level_paired_bootstrap(
    cand_seed_task_trials: dict[int, dict[str, dict[int, bool] | list[bool]]],
    base_seed_task_trials: dict[int, dict[str, dict[int, bool] | list[bool]]],
    ordered_tasks: list[str],
    *,
    k: int = 4,
    min_trials_required: int = 8,
    n_boot: int = 5000,
    rng_seed: int = 20261224,
) -> dict:
    """3-level paired bootstrap over (training_seed, task, trial_seed) recomputing pass^k inside each replicate."""
    from evaluate_canary_pass_k import pass_k

    seeds = sorted(cand_seed_task_trials.keys())
    if seeds != sorted(base_seed_task_trials.keys()) or len(seeds) < 3:
        raise ValueError(f"Require >=3 identically matched training seeds; got {seeds} vs {sorted(base_seed_task_trials)}")

    def _aligned_pair(ct_raw, bt_raw, s_id: int, t_id: str) -> tuple[list[bool], list[bool]]:
        if isinstance(ct_raw, dict) and isinstance(bt_raw, dict):
            if set(ct_raw.keys()) != set(bt_raw.keys()):
                raise ValueError(f"Unpaired trial_seed sets for {s_id}:{t_id}: {sorted(ct_raw)} vs {sorted(bt_raw)}")
            ordered_ts = sorted(ct_raw.keys())
            c_list = [ct_raw[ts] for ts in ordered_ts]
            b_list = [bt_raw[ts] for ts in ordered_ts]
        else:
            c_list, b_list = list(ct_raw), list(bt_raw)
            if len(c_list) != len(b_list):
                raise ValueError(f"Mismatched trial counts for {s_id}:{t_id}: {len(c_list)} vs {len(b_list)}")
        if len(c_list) < max(k, min_trials_required):
            raise ValueError(f"Need >= {max(k, min_trials_required)} paired trials for {s_id}:{t_id}; got {len(c_list)}")
        return c_list, b_list

    aligned_c: dict[int, dict[str, list[bool]]] = defaultdict(dict)
    aligned_b: dict[int, dict[str, list[bool]]] = defaultdict(dict)
    obs_seed_diffs = []
    for s in seeds:
        if set(cand_seed_task_trials[s].keys()) != set(ordered_tasks) or set(base_seed_task_trials[s].keys()) != set(ordered_tasks):
            raise ValueError(f"Incomplete task coverage in seed {s}")
        c_vals, b_vals = [], []
        for t in ordered_tasks:
            cl, bl = _aligned_pair(cand_seed_task_trials[s][t], base_seed_task_trials[s][t], s, t)
            aligned_c[s][t], aligned_b[s][t] = cl, bl
            c_vals.append(pass_k(cl, k) if k > 1 else mean(cl))
            b_vals.append(pass_k(bl, k) if k > 1 else mean(bl))
        obs_seed_diffs.append(mean(c - b for c, b in zip(c_vals, b_vals)))
    obs_diff = mean(obs_seed_diffs)

    rng = Random(rng_seed)
    n_s, n_t = len(seeds), len(ordered_tasks)
    boot_diffs = []
    for _ in range(n_boot):
        sampled_seeds = [seeds[rng.randrange(n_s)] for _ in range(n_s)]
        sampled_tasks = [ordered_tasks[rng.randrange(n_t)] for _ in range(n_t)]
        rep_acc = 0.0
        for s in sampled_seeds:
            task_acc = 0.0
            c_map, b_map = aligned_c[s], aligned_b[s]
            for t in sampled_tasks:
                ct, bt = c_map[t], b_map[t]
                m_trials = len(ct)
                t_idxs = [rng.randrange(m_trials) for _ in range(m_trials)]
                c_res = [ct[idx] for idx in t_idxs]
                b_res = [bt[idx] for idx in t_idxs]
                task_acc += (pass_k(c_res, k) - pass_k(b_res, k)) if k > 1 else (mean(c_res) - mean(b_res))
            rep_acc += task_acc / n_t
        boot_diffs.append(rep_acc / n_s)

    boot_diffs.sort()
    lo = boot_diffs[max(0, int(0.025 * n_boot))]
    hi = boot_diffs[min(n_boot - 1, int(0.975 * n_boot))]
    # Centered studentized/shifted bootstrap two-sided p-value under H0: E[diff] = 0
    centered = [d - obs_diff for d in boot_diffs]
    extreme = sum(1 for c in centered if abs(c) >= abs(obs_diff) - 1e-12)
    p_centered = (extreme + 1) / (n_boot + 1)
    # Exact paired seed sign-flip p-value resolution note (2^(1-S) minimum for S seeds)
    n_pos = sum(1 for d in obs_seed_diffs if d > 0)
    n_neg = sum(1 for d in obs_seed_diffs if d < 0)
    exact_sign_p = min(1.0, 2.0 * (0.5 ** len(seeds))) if (n_pos == len(seeds) or n_neg == len(seeds)) else 1.0

    return {
        "n_seeds": n_s,
        "n_tasks": n_t,
        "mean_diff": obs_diff,
        "per_seed_diffs": obs_seed_diffs,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_value_two_sided": p_centered,
        "exact_seed_sign_flip_p": exact_sign_p,
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "significant_at_0_05": bool((lo > 0.0 or hi < 0.0) and p_centered < 0.05),
    }


def analyze_trials_and_metrics(
    trial_rows: list[dict],
    metric_blobs: list[dict],
    *,
    focal_arms: tuple[str, ...] = ("H1", "H1+"),
    min_seeds: int = 3,
    bootstrap_iters: int = 5000,
) -> dict:
    from evaluate_canary_pass_k import cross_gen_regression, pass_k, spearman

    identities: set[tuple[str, str, str, int]] = set()
    seen_trial_obs: set[tuple] = set()

    for r in trial_rows:
        if type(r.get("success")) is not bool:
            raise ValueError(f"Trial row has non-boolean success: {r!r}")
        ident = (str(r["cohort"]), str(r["pool"]), str(r["base_model"]), int(r["compute_scale"]))
        identities.add(ident)
        obs_id = (str(r["arm"]), int(r["gen"]), int(r["run_seed"]), str(r.get("role", "deployed")), str(r["task_id"]), int(r["seed"]))
        if obs_id in seen_trial_obs:
            raise ValueError(f"Duplicate trial observation detected (refusing to corrupt pass^4): {obs_id}")
        seen_trial_obs.add(obs_id)

    for b in metric_blobs:
        # Schema A: sealed evaluate_canary_pass_k.py (`cohort`: [company, pool, model], `compute_scale`: int, `generations`: ...)
        if isinstance(b.get("cohort"), list) and len(b["cohort"]) == 3 and "generations" in b:
            c_comp, c_pool, c_mod = b["cohort"]
            identities.add((str(c_comp), str(c_pool), str(c_mod), int(b.get("compute_scale", 1))))
        # Schema B: extended_canary_eval.py (`series`: ...)
        for s in b.get("series", {}).values():
            identities.add((str(s["cohort"]), str(s["pool"]), str(s["base_model"]), int(s["compute_scale"])))

    if len(identities) > 1:
        raise ValueError(f"FORBIDDEN HETEROGENEOUS COMPARISON across identities (company, pool, model, scale): {sorted(identities)}")

    prov_tuple = next(iter(identities)) if identities else ("", "", "", 1)

    grouped: dict[tuple[str, int, int, str], dict[str, dict[int, bool]]] = defaultdict(lambda: defaultdict(dict))
    row_meta: dict[tuple[str, int, int, str], dict] = {}
    floor_violations: list[str] = []
    all_tasks: set[str] = set()
    for r in trial_rows:
        role = str(r.get("role", "deployed"))
        key = (str(r["arm"]), int(r["gen"]), int(r["run_seed"]), role)
        tid = str(r["task_id"])
        all_tasks.add(tid)
        grouped[key][tid][int(r["seed"])] = r["success"]
        row_meta[key] = {
            "offline_score": float(r.get("offline_score", 0.0)),
            "admitted": r.get("admitted"),
            "floor_violated": bool(r.get("floor_violated", False)),
        }
        if role == "deployed" and r.get("floor_violated"):
            tag = f"{r['arm']}:seed{r['run_seed']}:gen{r['gen']}"
            if tag not in floor_violations:
                floor_violations.append(tag)
    ordered_tasks = sorted(all_tasks)

    arm_gen_seed_p4: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    arm_gen_seed_p1: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    arm_gen_trials: dict[tuple[str, int], dict[int, dict[str, dict[int, bool]]]] = defaultdict(dict)
    task_p4_map: dict[tuple[str, int, int, str], dict[str, float]] = {}

    for key, by_task in sorted(grouped.items()):
        arm, gen, seed, role = key
        if set(by_task.keys()) != set(ordered_tasks):
            raise ValueError(f"Incomplete canary task set for {key}")
        p1_vec = [mean(by_task[tid].values()) for tid in ordered_tasks]
        p4_vec = [pass_k(list(by_task[tid].values()), 4) for tid in ordered_tasks]
        task_p4_map[key] = dict(zip(ordered_tasks, p4_vec))
        if role == "deployed":
            arm_gen_seed_p1[(arm, gen)][seed] = mean(p1_vec)
            arm_gen_seed_p4[(arm, gen)][seed] = mean(p4_vec)
            arm_gen_trials[(arm, gen)][seed] = by_task

    reg_by_transition: dict[tuple[str, int, int, int], float] = {}
    gate_by_transition: dict[tuple[str, int, int], bool] = {}

    for (arm, gen, seed, role), tmap in sorted(task_p4_map.items()):
        if role == "deployed" and gen > 0 and (arm, gen - 1, seed, "deployed") in task_p4_map:
            rv = cross_gen_regression(task_p4_map[(arm, gen - 1, seed, "deployed")], tmap)
            if rv is not None:
                reg_by_transition[(arm, seed, gen - 1, gen)] = float(rv)
        elif role == "candidate" and (arm, gen, seed, "incumbent") in task_p4_map:
            if bool(row_meta[(arm, gen, seed, role)].get("admitted")):
                # Strict improvement criterion matching sealed eval/evaluate_canary_pass_k.py
                gate_by_transition[(arm, seed, gen)] = mean(tmap.values()) > mean(task_p4_map[(arm, gen, seed, "incumbent")].values())

    # Ingest summary blobs (both Schema A sealed and Schema B extended) without overwriting raw-trial calculations
    spearman_by_gen: dict[int, float | None] = {}
    for b in metric_blobs:
        # Schema A: sealed evaluate_canary_pass_k.py
        if "generations" in b:
            for g_str, g_obj in b["generations"].items():
                gen = int(g_str)
                if not trial_rows:
                    rho = g_obj.get("Offline-to-Canary Spearman rho_g", g_obj.get("offline_to_canary_spearman"))
                    if rho is not None:
                        spearman_by_gen[gen] = float(rho)
                for s_name, s_obj in g_obj.get("series", {}).items():
                    arm, seed_s = s_name.split(":")
                    seed = int(seed_s)
                    if seed not in arm_gen_seed_p4[(arm, gen)]:
                        arm_gen_seed_p4[(arm, gen)][seed] = float(s_obj["canary_pass4"])
                        arm_gen_seed_p1[(arm, gen)][seed] = float(s_obj["canary_pass1"])
                    if gen > 0 and s_obj.get("cross_gen_regression_rate") is not None and (arm, seed, gen - 1, gen) not in reg_by_transition:
                        reg_by_transition[(arm, seed, gen - 1, gen)] = float(s_obj["cross_gen_regression_rate"])
        # Schema B: extended_canary_eval.py
        for skey, sval in b.get("series", {}).items():
            parts = skey.split(":")
            if len(parts) == 4 and parts[2].startswith("gen"):
                arm, seed, gen, role = parts[0], int(parts[1]), int(parts[2][3:]), parts[3]
                if role == "deployed" and seed not in arm_gen_seed_p4[(arm, gen)]:
                    arm_gen_seed_p4[(arm, gen)][seed] = float(sval["pass_hat_4"])
                    arm_gen_seed_p1[(arm, gen)][seed] = float(sval["pass_at_1"])
        for rkey, rval in b.get("cross_gen_regression", {}).items():
            # Format: ARM:SEED:genA_to_B
            parts = rkey.split(":")
            if len(parts) == 3 and rval is not None and "_to_" in parts[2]:
                arm, seed = parts[0], int(parts[1])
                g_prev, g_cur = (int(x) for x in parts[2].removeprefix("gen").split("_to_"))
                if (arm, seed, g_prev, g_cur) not in reg_by_transition:
                    reg_by_transition[(arm, seed, g_prev, g_cur)] = float(rval)

    arms_present = sorted({arm for arm, _ in arm_gen_seed_p4.keys()})
    gens_present = sorted({gen for _, gen in arm_gen_seed_p4.keys()})

    # Pool deployed (arm, seed) points within each generation before ranking.
    points_by_gen: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for key, tmap in sorted(task_p4_map.items()):
        _, gen, _, role = key
        if role == "deployed":
            points_by_gen[gen].append((row_meta[key]["offline_score"], mean(tmap.values())))
    for gen, points in points_by_gen.items():
        off_g, ora_g = zip(*points)
        if len(points) >= 3 and pstdev(off_g) > 0 and pstdev(ora_g) > 0:
            spearman_by_gen[gen] = spearman(off_g, ora_g)

    trajectories = {}
    for arm in arms_present:
        trajectories[arm] = {}
        for gen in gens_present:
            p4s = [v for _, v in sorted(arm_gen_seed_p4.get((arm, gen), {}).items())]
            p1s = [v for _, v in sorted(arm_gen_seed_p1.get((arm, gen), {}).items())]
            if p4s:
                trajectories[arm][f"gen_{gen}"] = {
                    "n_seeds": len(p4s),
                    "pass_hat_4_mean": mean(p4s),
                    "pass_hat_4_sd": stdev(p4s) if len(p4s) >= 2 else 0.0,
                    "pass_at_1_mean": mean(p1s),
                    "pass_at_1_sd": stdev(p1s) if len(p1s) >= 2 else 0.0,
                    "pass_hat_4_fmt": _fmt_mean_sd(p4s),
                    "pass_at_1_fmt": _fmt_mean_sd(p1s),
                }

    stability = {}
    for arm in arms_present:
        regs = [v for (a, _, _, _), v in sorted(reg_by_transition.items()) if a == arm]
        gdec = [v for (a, _, _), v in sorted(gate_by_transition.items()) if a == arm]
        stability[arm] = {
            "n_transitions": len(regs),
            "mean_regression_rate": mean(regs) if regs else None,
            "max_regression_rate": max(regs) if regs else None,
            "regression_fmt": _fmt_mean_sd(regs) if regs else "—",
            "gate_precision": (sum(gdec) / len(gdec)) if gdec else None,
            "n_admitted_checked": len(gdec),
        }

    max_gen = max(gens_present, default=0)
    comparisons = {}
    for focal in focal_arms:
        if (focal, max_gen) not in arm_gen_trials:
            continue
        f_map = arm_gen_trials[(focal, max_gen)]
        for other in arms_present:
            if other == focal or (other, max_gen) not in arm_gen_trials:
                continue
            o_map = arm_gen_trials[(other, max_gen)]
            if sorted(f_map.keys()) != sorted(o_map.keys()):
                raise ValueError(f"Mismatched training seed sets between {focal} ({sorted(f_map)}) and {other} ({sorted(o_map)})")
            if len(f_map) >= max(3, min_seeds):
                comparisons[f"{focal}_vs_{other}_gen{max_gen}_pass4"] = three_level_paired_bootstrap(
                    f_map, o_map, ordered_tasks, k=4, n_boot=bootstrap_iters,
                )
                comparisons[f"{focal}_vs_{other}_gen{max_gen}_pass1"] = three_level_paired_bootstrap(
                    f_map, o_map, ordered_tasks, k=1, n_boot=bootstrap_iters,
                )

    kill_criteria = {}

    def compare_b1(arm: str) -> dict | None:
        b1_cmp = comparisons.get(f"{arm}_vs_B1_gen{max_gen}_pass4")
        if b1_cmp is None:
            return None
        return {
            "arm": arm,
            "passed": bool(b1_cmp["mean_diff"] >= 0.05 and b1_cmp["significant_at_0_05"]),
            "mean_diff_pass4": b1_cmp["mean_diff"],
            "p_value": b1_cmp["p_value_two_sided"],
            "exact_seed_sign_flip_p": b1_cmp["exact_seed_sign_flip_p"],
            "ci95": [b1_cmp["ci95_low"], b1_cmp["ci95_high"]],
        }

    def non_regression(arm: str) -> dict | None:
        stats = stability.get(arm, {})
        reg_val = stats.get("mean_regression_rate")
        if reg_val is None:
            return None
        return {
            "arm": arm,
            "passed": bool(reg_val <= 0.05),
            "mean_regression_rate": reg_val,
            "max_regression_rate": stats["max_regression_rate"],
        }

    b1_gate = compare_b1("H1")
    if b1_gate is not None:
        kill_criteria["KC2_beats_compute_matched_B1"] = b1_gate
    ratchet_gate = non_regression("H1")
    if ratchet_gate is not None:
        kill_criteria["KC3_ratchet_non_regression_le_0_05"] = ratchet_gate
    if "H1+" in arms_present:
        unavailable = {"arm": "H1+", "passed": None}
        kill_criteria["H1+_ablation_vs_B1"] = compare_b1("H1+") or unavailable
        kill_criteria["H1+_ratchet_non_regression"] = non_regression("H1+") or unavailable
    if max_gen in spearman_by_gen and spearman_by_gen[max_gen] is not None:
        rho = spearman_by_gen[max_gen]
        kill_criteria["KC1_gen_final_rank_fidelity"] = {
            "passed": bool(rho >= 0.50),
            "gen": max_gen,
            "spearman_rho_g": rho,
        }

    required_kcs = ("KC1_gen_final_rank_fidelity", "KC2_beats_compute_matched_B1", "KC3_ratchet_non_regression_le_0_05")
    missing_kcs = [k for k in required_kcs if k not in kill_criteria]
    prescriptions = []
    if missing_kcs:
        overall_status = "INSUFFICIENT_DATA"
        prescriptions.append(f"INSUFFICIENT_DATA: Missing required formal gates {missing_kcs} (need >= {min_seeds} matched seeds with B1 & H1 through final generation).")
    else:
        overall_status = "PASS" if all(kill_criteria[k]["passed"] for k in required_kcs) else "NEEDS_ROUND2_INTERVENTION"
        if not kill_criteria["KC1_gen_final_rank_fidelity"]["passed"]:
            prescriptions.append("FM-1 triggered: Raise Wilson precision lower-bound (0.40 -> 0.55) and block rubric dropout (0.25 -> 0.35).")
        if not kill_criteria["KC2_beats_compute_matched_B1"]["passed"]:
            prescriptions.append("KC-2 shortfall vs B1: Enable RAGEN-2 SNR masking (snr_keep_frac=0.75) + SRaR step normalization in Round-2 H1+.")
        if not kill_criteria["KC3_ratchet_non_regression_le_0_05"]["passed"]:
            prescriptions.append("FM-3 triggered: Increase dual ratchet step eta_lambda (0.5 -> 1.0) and tighten floor margin.")
        if overall_status == "PASS":
            prescriptions.append("All 3 formal Kill Criteria (KC1, KC2, KC3) PASSED; proceed to H1+ ablation & external 1x/2x/4x/8x scaling.")

    return {
        "overall_status": overall_status,
        "provenance": {
            "company": prov_tuple[0], "pool": prov_tuple[1], "base_model": prov_tuple[2],
            "compute_scale": prov_tuple[3], "max_gen": max_gen,
        },
        "spearman_by_generation": spearman_by_gen,
        "floor_violations": floor_violations,
        "trajectories": trajectories,
        "stability_and_fidelity": stability,
        "hierarchical_bootstrap": comparisons,
        "kill_criteria": kill_criteria,
        "round2_prescriptions": prescriptions,
    }


def render_markdown(report: dict) -> str:
    prov = report["provenance"]
    max_gen = prov["max_gen"]
    lines = [
        "# RATE Phase 4 Formal Multi-Seed Statistical Analysis",
        "",
        f"- **Overall Verdict**: `{report['overall_status']}`",
        f"- **Homogeneous Provenance**: company=`{prov['company'] or 'n/a'}`, pool=`{prov['pool'] or 'n/a'}`, model=`{prov['base_model'] or 'n/a'}`, scale=`{prov['compute_scale']}x`, max_gen=`{max_gen}`",
        f"- **Generation-Specific Spearman $\\rho_g$**: `{json.dumps(report['spearman_by_generation'])}`",
        f"- **Validation Floor Violations**: `{report.get('floor_violations') or 'NONE'}`",
        "",
        "## 1. Cross-Generation Oracle `pass^4` & `pass@1` Trajectories (`Mean ± SD`)",
        "",
        "| Arm | Seeds | Gen-0 `pass^4` | Gen-1 `pass^4` | Gen-2 `pass^4` | Gen-3 `pass^4` | Final `pass@1` | Mean Regr. Rate | Gate Prec. |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, gens in sorted(report["trajectories"].items()):
        stab = report["stability_and_fidelity"].get(arm, {})
        final_g = gens.get(f"gen_{max_gen}", {})
        n_seeds = final_g.get("n_seeds", max((v["n_seeds"] for v in gens.values()), default=0))
        g_cells = [gens.get(f"gen_{g}", {}).get("pass_hat_4_fmt", "—") for g in range(4)]
        gp = stab.get("gate_precision")
        gp_s = f"{gp:.3f}" if gp is not None else "—"
        lines.append(
            f"| `{arm}` | {n_seeds} | {g_cells[0]} | {g_cells[1]} | {g_cells[2]} | {g_cells[3]} | "
            f"{final_g.get('pass_at_1_fmt', '—')} | {stab.get('regression_fmt', '—')} | {gp_s} |"
        )

    if report["hierarchical_bootstrap"]:
        lines.extend([
            "",
            "## 2. Three-Level Paired Bootstrap (`seed` × `task` × `trial`, $B=5000$)",
            "> Note: With $S=3$ seeds, the minimum exact paired seed sign-flip $p$-value is $2^{1-S}=0.25$; `p_value_two_sided` reports the centered 3-level bootstrap shift test alongside 95% CIs.",
            "",
            "| Comparison | Mean Diff | 95% Bootstrap CI | Centered $p$-value | Sign-Flip Bound | Significant |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cname, cval in sorted(report["hierarchical_bootstrap"].items()):
            lines.append(
                f"| `{cname}` | `{cval['mean_diff']:+.4f}` | `[{cval['ci95_low']:+.4f}, {cval['ci95_high']:+.4f}]` | "
                f"`{cval['p_value_two_sided']:.4f}` | `{cval['exact_seed_sign_flip_p']:.3f}` | `{'YES' if cval['significant_at_0_05'] else 'NO'}` |"
            )

    lines.extend(["", "## 3. Kill-Criteria & Round-2 Operator Prescriptions", ""])
    for kname, kval in sorted(report["kill_criteria"].items()):
        passed = kval["passed"]
        status = "INSUFFICIENT_DATA" if passed is None else ("PASS" if passed else "FAIL")
        label = " (diagnostic)" if kname.startswith("H1+_") else ""
        lines.append(f"- **`{kname}`**{label}: `{status}` — `{json.dumps(kval)}`")
    for p in report["round2_prescriptions"]:
        lines.append(f"- **Prescription**: {p}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--min-seeds", type=int, default=3)
    parser.add_argument("--bootstrap-iters", type=int, default=5000)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()

    trial_rows: list[dict] = []
    metric_blobs: list[dict] = []
    seen_files: set[Path] = set()
    for item in args.inputs:
        files = sorted(item.rglob("*")) if item.is_dir() else [item]
        for f in files:
            rf = f.resolve()
            if not rf.is_file() or rf in seen_files:
                continue
            seen_files.add(rf)
            if rf.suffix == ".jsonl" and (f == item or rf.name.startswith("canary_trials")):
                with rf.open(encoding="utf-8") as fh:
                    trial_rows.extend(json.loads(line) for line in fh if line.strip())
            elif rf.name.startswith("canary_metrics") and rf.suffix == ".json":
                metric_blobs.append(json.loads(rf.read_text(encoding="utf-8")))

    report = analyze_trials_and_metrics(
        trial_rows, metric_blobs, min_seeds=args.min_seeds, bootstrap_iters=args.bootstrap_iters,
    )
    md = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)


def _self_test() -> None:
    tasks = [f"task_{i}" for i in range(12)]
    rows = []
    for seed_i, seed in enumerate((20261224, 20261225, 20261226)):
        for gen in range(4):
            for arm, solved_n in (("B1", 4 + (gen >= 2)), ("B2", max(1, 5 - gen)),
                                  ("H1", 4 + 2 * gen), ("H1+", (11, 2, 4, 6)[gen])):
                for ti, tid in enumerate(tasks):
                    is_mastered = ti < min(len(tasks), solved_n)
                    for tr in range(8):
                        rows.append({
                            "cohort": "company_a", "pool": "pool_a", "base_model": "Qwen3-8B",
                            "compute_scale": 1, "arm": arm, "gen": gen, "run_seed": seed,
                            "role": "deployed", "task_id": tid, "seed": seed + gen * 100 + ti * 10 + tr,
                            "success": is_mastered,
                            "offline_score": ((solved_n + 0.01 * seed_i) / len(tasks)) if arm != "B2" else (0.10 + 0.01 * seed_i),
                        })
    rep = analyze_trials_and_metrics(rows, [], min_seeds=3, bootstrap_iters=100)
    assert rep["overall_status"] == "PASS", rep
    gates = rep["kill_criteria"]
    assert gates["KC2_beats_compute_matched_B1"]["arm"] == "H1"
    assert gates["KC3_ratchet_non_regression_le_0_05"]["arm"] == "H1"
    assert gates["KC2_beats_compute_matched_B1"]["mean_diff_pass4"] > gates["H1+_ablation_vs_B1"]["mean_diff_pass4"]
    assert gates["KC3_ratchet_non_regression_le_0_05"]["passed"] and not gates["H1+_ratchet_non_regression"]["passed"]
    no_h1 = analyze_trials_and_metrics([r for r in rows if r["arm"] != "H1"], [], bootstrap_iters=10)
    assert no_h1["overall_status"] == "INSUFFICIENT_DATA", no_h1
    no_h1_gates = no_h1["kill_criteria"]
    assert "KC1_gen_final_rank_fidelity" in no_h1_gates
    assert "KC2_beats_compute_matched_B1" not in no_h1_gates
    assert "KC3_ratchet_non_regression_le_0_05" not in no_h1_gates
    assert no_h1_gates["H1+_ablation_vs_B1"]["arm"] == "H1+"
    assert no_h1_gates["H1+_ratchet_non_regression"]["arm"] == "H1+"
    blobs = [
        {"generations": {"3": {"Offline-to-Canary Spearman rho_g": -0.53}, "7": {"offline_to_canary_spearman": 0.4}}},
        {"generations": {"3": {"offline_to_canary_spearman": 0.71}}},
    ]
    for summaries in (blobs, blobs[::-1]):
        pooled = analyze_trials_and_metrics(rows, summaries, bootstrap_iters=10)
        assert pooled["spearman_by_generation"] == rep["spearman_by_generation"]
    assert analyze_trials_and_metrics([], blobs)["spearman_by_generation"] == {3: 0.71, 7: 0.4}
    # Empty input must return INSUFFICIENT_DATA (Finding #17)
    empty_rep = analyze_trials_and_metrics([], [], min_seeds=3, bootstrap_iters=100)
    assert empty_rep["overall_status"] == "INSUFFICIENT_DATA", empty_rep
    # Duplicate row must raise (Finding #18)
    try:
        analyze_trials_and_metrics(rows + [rows[0]], [], min_seeds=3, bootstrap_iters=100)
        raise AssertionError("Expected duplicate row error")
    except ValueError:
        pass
    # Mixed sealed blob pool must raise (Finding #17/#18)
    sealed_bad = {"cohort": ["company_a", "pool_b", "Qwen3-8B"], "compute_scale": 1, "generations": {}}
    try:
        analyze_trials_and_metrics(rows, [sealed_bad], min_seeds=3, bootstrap_iters=100)
        raise AssertionError("Expected mixed sealed pool error")
    except ValueError:
        pass
    print("analyze_cohort_results v2 self-test OK")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        _self_test()
    else:
        main()
