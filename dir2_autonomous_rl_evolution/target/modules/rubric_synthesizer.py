"""Dynamic Rubric synthesis, group-fold ratification gate, and 2026 anti-Goodhart RL primitives.

Hardened post-6.3-Astra audit:
1. Strict boolean JSON parsing (`parse_strict_bool`) — rejects string "false" / missing keys.
2. Cache keys bind full `(model_name, transcript_id, clause_digest)` — zero stale collisions.
3. Ratification enforces minimum support (`min_positives >= 5`, `min_negatives >= 5`) + Wilson 95% LB.
4. `propose_max_discriminability` operates on SAME-PROMPT rollout groups (no rollback leakage!).
5. Batched single-call multi-clause trajectory judge (`judge_clauses_batched`) eliminates N*K overhead.
6. Block Rubric Dropout (arXiv:2608.11669), SRaR step norm (arXiv:2605.17291),
   RAGEN-2 SNR filtering (arXiv:2604.06268), and Dual-Variable Lagrange slice weights.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from random import Random
from typing import Any

from modules.pattern_miner import _format_transcript, features, transcript_id, weak_failure
from modules.strong_llm_client import parse_strict_bool


def _clause_digest(clause: dict[str, Any]) -> str:
    payload = {
        "kind": clause.get("kind", "structural"),
        "feature": clause.get("feature"),
        "binary_question": clause.get("binary_question"),
        "description": clause.get("description"),
        "minimum": clause.get("minimum"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def held_out(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train, holdout = [], []
    for row in records:
        key = row["group_fold_id"]
        (holdout if int(key[:8], 16) % 5 == 0 else train).append(row)
    return train, holdout


def predict_failure(transcript: list[dict[str, Any]], clauses: list[dict[str, Any]]) -> bool:
    if not clauses:
        return False
    values = features(transcript)
    return any(
        values[rule["feature"]] >= rule["minimum"]
        for rule in clauses
        if rule.get("kind", "structural") == "structural" and rule.get("feature") in values
    )


def evaluate_semantic_clause(
    transcript: list[dict[str, Any]],
    clause: dict[str, Any],
    strong_judge: Any,
    cache: dict[tuple[str, str, str], bool] | None = None,
    seed: int = 20261224,
) -> bool:
    cid = str(clause.get("feature") or clause.get("id") or "clause")
    tid = transcript_id(transcript)
    model_id = str(getattr(strong_judge, "model_name", "structural"))
    key = (model_id, tid, _clause_digest(clause))
    if cache is not None and key in cache:
        return cache[key]
    if clause.get("kind", "structural") == "structural":
        verdict = predict_failure(transcript, [clause])
    else:
        if strong_judge is None:
            raise ValueError(f"Semantic clause {cid!r} requires a verified strong local judge LLM")
        prompt = (
            "Judge whether the specified assistant failure occurred in this customer-support transcript.\n"
            f"CRITERION: {clause['binary_question']}\n"
            f"DESCRIPTION: {clause.get('description', '')}\n\n"
            f"TRANSCRIPT:\n{_format_transcript(transcript, max_chars=2400)}\n\n"
            'Respond ONLY with strict JSON boolean: {"triggered": true} or {"triggered": false}.'
        )
        res = strong_judge.chat_json(
            [
                {"role": "system", "content": "You are a strict, calibrated binary transcript auditor."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=128,
            seed=seed,
            validator=lambda d: parse_strict_bool(d, "triggered"),
        )
        verdict = parse_strict_bool(res, "triggered")
    if cache is not None:
        cache[key] = verdict
    return verdict


def judge_clauses_batched(
    transcript: list[dict[str, Any]],
    clauses: list[dict[str, Any]],
    strong_judge: Any,
    cache: dict[tuple[str, str, str], bool] | None = None,
    seed: int = 20261224,
) -> list[bool]:
    """Single batched LLM call returning exact boolean failure vector aligned with clauses."""
    if not clauses:
        return []
    model_id = str(getattr(strong_judge, "model_name", "structural"))
    tid = transcript_id(transcript)
    results: list[bool | None] = [None] * len(clauses)
    missing_indices = []
    for i, c in enumerate(clauses):
        key = (model_id, tid, _clause_digest(c))
        if cache is not None and key in cache:
            results[i] = cache[key]
        elif c.get("kind", "structural") == "structural":
            v = predict_failure(transcript, [c])
            results[i] = v
            if cache is not None:
                cache[key] = v
        else:
            missing_indices.append(i)
    if missing_indices:
        if strong_judge is None:
            raise ValueError("Batched semantic rubric judging requires a verified strong local judge LLM")
        items_text = "\n".join(
            f'"{idx}": {clauses[idx]["binary_question"]} ({clauses[idx].get("description", "")})'
            for idx in missing_indices
        )
        ex_obj = json.dumps({"verdicts": {str(idx): (pos % 2 == 1) for pos, idx in enumerate(missing_indices[:2])}})
        prompt = (
            "Evaluate ALL numbered binary failure criteria below on the transcript.\n"
            "Return ONLY a JSON object mapping each exact index key shown below to a strict JSON boolean "
            "(true = failure occurred, false = did not occur).\n\n"
            f"CRITERIA:\n{items_text}\n\n"
            f"TRANSCRIPT:\n{_format_transcript(transcript, max_chars=2600)}\n\n"
            f"Example format: {ex_obj}"
        )

        def _validate_verdicts(p: dict[str, Any]) -> None:
            vo = p.get("verdicts")
            if not isinstance(vo, dict):
                raise ValueError("Missing 'verdicts' object")
            for req_idx in missing_indices:
                parse_strict_bool(vo, str(req_idx))

        try:
            payload = strong_judge.chat_json(
                [
                    {"role": "system", "content": "You are a strict, calibrated multi-criterion transcript auditor."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=384,
                seed=seed,
                validator=_validate_verdicts,
            )
            verdicts_obj = payload["verdicts"]
            for idx in missing_indices:
                v = parse_strict_bool(verdicts_obj, str(idx))
                results[idx] = v
                if cache is not None:
                    cache[(model_id, tid, _clause_digest(clauses[idx]))] = v
        except ValueError:
            for idx in missing_indices:
                results[idx] = evaluate_semantic_clause(
                    transcript, clauses[idx], strong_judge, cache=cache, seed=seed + idx + 1
                )
    return [bool(x) for x in results]


def predict_failure_any(
    transcript: list[dict[str, Any]],
    clauses: list[dict[str, Any]],
    strong_judge: Any = None,
    cache: dict[tuple[str, str, str], bool] | None = None,
    seed: int = 20261224,
) -> bool:
    return bool(clauses and any(judge_clauses_batched(transcript, clauses, strong_judge, cache=cache, seed=seed)))


def clause_verdict_vector(
    transcript: list[dict[str, Any]],
    clauses: list[dict[str, Any]],
    strong_judge: Any = None,
    cache: dict[tuple[str, str, str], bool] | None = None,
    seed: int = 20261224,
) -> list[bool]:
    return judge_clauses_batched(transcript, clauses, strong_judge, cache=cache, seed=seed)


def failure_metrics(labels: Any, predictions: Any) -> dict[str, Any]:
    tp = fp = fn = negatives = 0
    for label, prediction in zip(labels, predictions, strict=True):
        tp += bool(label and prediction)
        fp += bool(not label and prediction)
        fn += bool(label and not prediction)
        negatives += bool(not label)
    precision_denominator = 2 * tp + fp + fn
    positives = tp + fn
    prec_denom = tp + fp
    return {
        "f1": 2 * tp / precision_denominator if precision_denominator else 0.0,
        "precision": tp / prec_denom if prec_denom else 0.0,
        "precision_wilson_lb": wilson_lower_bound(tp, prec_denom),
        "fnr": fn / positives if positives else None,
        "clean_fpr": fp / negatives if negatives else None,
        "positives": positives,
        "negatives": negatives,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def measured(
    records: list[dict[str, Any]],
    clauses: list[dict[str, Any]],
    strong_judge: Any = None,
    cache: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    return failure_metrics(
        [weak_failure(r) for r in records],
        [predict_failure_any(r["transcript"], clauses, strong_judge, cache=cache) for r in records],
    )


def propose(
    patterns: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    discovery: list[dict[str, Any]],
    strong_judge: Any = None,
    cache: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any] | None:
    if not patterns:
        return None
    known_struct = {(r["feature"], r.get("minimum")) for r in existing if r.get("kind", "structural") == "structural"}
    known_sem = {r.get("binary_question", "").strip().lower() for r in existing if r.get("kind") == "semantic"}
    known_names = {r["feature"] for r in existing}
    candidates = []
    for pattern in patterns:
        if pattern.get("kind") == "semantic":
            q = pattern["binary_question"].strip().lower()
            if q not in known_sem and pattern["feature"] not in known_names:
                candidates.append({
                    "kind": "semantic",
                    "feature": pattern["feature"],
                    "name": pattern.get("name", pattern["feature"]),
                    "semantic_block": pattern.get("semantic_block", pattern["feature"]),
                    "target_behavior_tag": pattern.get("target_behavior_tag", "general"),
                    "binary_question": pattern["binary_question"],
                    "description": pattern.get("description", ""),
                    "supporting_trace_ids": list(pattern.get("supporting_trace_ids") or []),
                    "protected": False,
                    "weight": float(pattern.get("weight", 1.0)),
                })
        else:
            for minimum in sorted({r["value"] for r in pattern["residuals"]}):
                if (pattern["feature"], minimum) not in known_struct:
                    candidates.append({
                        "kind": "structural",
                        "feature": pattern["feature"],
                        "semantic_block": pattern.get("semantic_block", pattern["feature"]),
                        "target_behavior_tag": "general",
                        "minimum": minimum,
                        "supporting_trace_ids": list(pattern.get("supporting_trace_ids") or []),
                        "protected": False,
                        "weight": 1.0,
                    })
    if not candidates:
        return None
    return max(candidates, key=lambda rule: measured(discovery, [*existing, rule], strong_judge, cache=cache)["f1"])


def ratify(
    heldout: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    candidate: dict[str, Any] | None,
    threshold: float = 0.15,
    min_f1: float = 0.55,
    max_fpr: float = 0.10,
    min_positives: int = 5,
    min_negatives: int = 5,
    min_precision_wilson_lb: float = 0.40,
    strong_judge: Any = None,
    cache: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    """Triple-gated admission with source-group support check + Wilson 95% lower-bound precision gate."""
    before = measured(heldout, existing, strong_judge, cache=cache)
    after = measured(heldout, [*existing, candidate], strong_judge, cache=cache) if candidate else before
    delta = after["f1"] - before["f1"]
    redundant = False
    if candidate and existing:
        prev_preds = [predict_failure_any(r["transcript"], existing, strong_judge, cache=cache) for r in heldout]
        new_preds = [evaluate_semantic_clause(r["transcript"], candidate, strong_judge, cache=cache) for r in heldout]
        if all(n == p for n, p in zip(new_preds, prev_preds)):
            redundant = True
    pos_groups = {r.get("group_fold_id", i) for i, r in enumerate(heldout) if weak_failure(r)}
    neg_groups = {r.get("group_fold_id", i) for i, r in enumerate(heldout) if not weak_failure(r)}
    enough_support = len(pos_groups) >= min_positives and len(neg_groups) >= min_negatives
    admitted = bool(
        candidate
        and not redundant
        and enough_support
        and after["f1"] >= min_f1
        and delta + 1e-12 >= threshold
        and after["precision_wilson_lb"] >= min_precision_wilson_lb
        and (after["clean_fpr"] is not None and after["clean_fpr"] <= max_fpr)
    )
    return {
        "accepted": admitted,
        "redundant": redundant,
        "enough_support": enough_support,
        "pos_source_groups": len(pos_groups),
        "neg_source_groups": len(neg_groups),
        "val_f1": after["f1"],
        "delta_f1": delta,
        "f1_gain": delta,
        "clean_fpr": after["clean_fpr"],
        "precision_wilson_lb": after["precision_wilson_lb"],
        "before": before,
        "after": after,
    }


def propose_max_discriminability(
    same_prompt_rollout_groups: list[list[list[dict[str, Any]]]],
    existing: list[dict[str, Any]],
    strong_judge: Any,
    *,
    seed: int = 20261224,
) -> dict[str, Any] | None:
    """B4-DynamicDisc (DynamicRubric/EvoRubrics-style): maximizes WITHIN-PROMPT rollout variance
    WITHOUT touching external online rollback residuals E_t."""
    if strong_judge is None or not same_prompt_rollout_groups:
        return None
    valid_groups = [g for g in same_prompt_rollout_groups if len(g) >= 2]
    if not valid_groups:
        return None
    sample_blocks = []
    for gi, grp in enumerate(valid_groups[:3]):
        rendered = "\n".join(
            f"  [Resp {ri}] {_format_transcript(t, max_chars=500)}"
            for ri, t in enumerate(grp[:4])
        )
        sample_blocks.append(f"=== PROMPT_GROUP #{gi} ===\n{rendered}")
    def _validate_disc_clauses(p: dict[str, Any]) -> None:
        cl = p.get("clauses")
        if not isinstance(cl, list) or any(not isinstance(x, dict) for x in cl):
            raise ValueError("Expected 'clauses' to be a JSON list of clause dicts")

    payload = strong_judge.chat_json(
        [
            {
                "role": "system",
                "content": (
                    "Inspect these SAME-PROMPT candidate response groups and propose 3 binary CheckEval criteria "
                    "that maximize response discrimination (variance) within each prompt group. "
                    'Output JSON: {"clauses": [{"id": "...", "semantic_block": "...", '
                    '"binary_question": "...", "description": "..."}]}'
                ),
            },
            {"role": "user", "content": "\n\n".join(sample_blocks)},
        ],
        temperature=0.0,
        max_tokens=768,
        seed=seed,
        validator=_validate_disc_clauses,
    )
    known = {r["feature"] for r in existing}
    best_clause, best_mean_var = None, -1.0
    for item in (payload.get("clauses") or [])[:3]:
        q = str(item.get("binary_question") or "").strip()
        cid = str(item.get("id") or "dyn_clause").strip()[:48]
        if not q or cid in known:
            continue
        clause = {
            "kind": "semantic",
            "feature": cid,
            "semantic_block": str(item.get("semantic_block") or cid)[:32],
            "target_behavior_tag": "general",
            "binary_question": q,
            "description": str(item.get("description") or "")[:300],
            "protected": False,
            "weight": 1.0,
        }
        gvars = []
        for grp in valid_groups[:3]:
            vals = [float(evaluate_semantic_clause(t, clause, strong_judge, seed=seed)) for t in grp[:4]]
            mu = sum(vals) / len(vals)
            gvars.append(sum((v - mu) ** 2 for v in vals) / len(vals))
        mean_var = sum(gvars) / len(gvars)
        if mean_var > best_mean_var:
            best_mean_var = mean_var
            best_clause = clause
    return best_clause


def sample_block_dropout_mask(
    clauses: list[dict[str, Any]],
    *,
    dropout_rate: float = 0.4,
    step: int = 0,
    prompt_group_key: str = "default",
    min_kept: int = 3,
    seed: int = 20261224,
) -> list[int]:
    """Block Rubric Dropout (arXiv:2608.11669, adapted with explicit local safety-protection flag)."""
    k = len(clauses)
    if k == 0 or dropout_rate <= 0.0:
        return [1] * k
    digest = hashlib.sha256(f"{seed}:{step}:{prompt_group_key}".encode("utf-8")).digest()
    rng = Random(int.from_bytes(digest[:8], "big"))

    blocks: dict[str, list[int]] = defaultdict(list)
    protected_idx = set()
    for idx, c in enumerate(clauses):
        if c.get("protected", False):
            protected_idx.add(idx)
        else:
            b = str(c.get("semantic_block") or c.get("feature") or f"b_{idx}")
            blocks[b].append(idx)

    block_names = sorted(blocks.keys())
    rng.shuffle(block_names)
    mask = [1 if i in protected_idx else 0 for i in range(k)]
    keep_blocks = max(1, round(len(block_names) * (1.0 - dropout_rate))) if block_names else 0
    for b in block_names[:keep_blocks]:
        for i in blocks[b]:
            mask[i] = 1
    target_min = min(min_kept, k)
    dropped = [i for i in range(k) if mask[i] == 0]
    rng.shuffle(dropped)
    for i in dropped:
        if sum(mask) >= target_min:
            break
        mask[i] = 1
    return mask


def compute_rubric_dropout_reward(
    verdicts_passed: list[float],
    clauses: list[dict[str, Any]],
    *,
    dropout_rate: float = 0.0,
    eval_mode: bool = False,
    step: int = 0,
    prompt_group_key: str = "default",
    min_kept: int = 3,
    seed: int = 20261224,
) -> float:
    if len(verdicts_passed) != len(clauses):
        raise ValueError("verdicts_passed and clauses must have equal length")
    if not clauses:
        return 1.0
    mask = (
        [1] * len(clauses)
        if (eval_mode or dropout_rate <= 0.0)
        else sample_block_dropout_mask(
            clauses, dropout_rate=dropout_rate, step=step,
            prompt_group_key=prompt_group_key, min_kept=min_kept, seed=seed,
        )
    )
    num = sum(m * float(c.get("weight", 1.0)) * float(v) for m, c, v in zip(mask, clauses, verdicts_passed))
    den = sum(m * float(c.get("weight", 1.0)) for m, c in zip(mask, clauses))
    return num / den if den > 0 else 1.0


def update_dual_weights(
    dual_lambdas: dict[str, float],
    best_scores: dict[str, float],
    current_scores: dict[str, float],
    *,
    epsilon: float = 0.015,
    eta: float = 2.0,
    cap: float = 5.0,
) -> dict[str, float]:
    """Primal-dual Lagrange multiplier update over historical slices (H3-ParetoRatchet)."""
    updated = {}
    for k, best_v in best_scores.items():
        cur_v = float(current_scores.get(k, 0.0))
        prev_lam = float(dual_lambdas.get(k, 0.0))
        violation = (float(best_v) - epsilon) - cur_v
        updated[k] = min(cap, max(0.0, prev_lam + eta * violation))
    return updated


def compute_decoupled_step_advantages(
    outcome_rewards: list[float],
    step_rubric_scores: list[list[float]],
    group_ids: list[str | int],
    *,
    alpha_step: float = 0.2,
    eps: float = 1e-6,
) -> list[list[float]]:
    """SRaR-style cross-rollout step normalization decoupled from outcome advantage (arXiv:2605.17291)."""
    b = len(outcome_rewards)
    if not (b == len(step_rubric_scores) == len(group_ids)):
        raise ValueError("Input lengths must match")
    g2idx: dict[str | int, list[int]] = defaultdict(list)
    for i, g in enumerate(group_ids):
        g2idx[g].append(i)

    out_adv = [0.0] * b
    step_adv: list[list[float]] = [[0.0] * len(step_rubric_scores[i]) for i in range(b)]
    for _, idxs in g2idx.items():
        vals = [float(outcome_rewards[i]) for i in idxs]
        if len(vals) > 1:
            mu = sum(vals) / len(vals)
            var = sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)
            sd = math.sqrt(var)
            for i in idxs:
                out_adv[i] = (outcome_rewards[i] - mu) / (sd + eps) if sd > eps else 0.0
        max_k = max((len(step_rubric_scores[i]) for i in idxs), default=0)
        for k in range(max_k):
            owners = [i for i in idxs if k < len(step_rubric_scores[i])]
            if len(owners) <= 1:
                continue
            svals = [float(step_rubric_scores[i][k]) for i in owners]
            smu = sum(svals) / len(svals)
            svar = sum((v - smu) ** 2 for v in svals) / (len(svals) - 1)
            ssd = math.sqrt(svar)
            for i in owners:
                step_adv[i][k] = ((step_rubric_scores[i][k] - smu) / (ssd + eps)) if ssd > eps else 0.0
    return [[out_adv[i] + alpha_step * s for s in step_adv[i]] if step_adv[i] else [] for i in range(b)]


def snr_filter_groups(
    group_rewards: dict[str, list[float]],
    *,
    keep_frac: float = 0.75,
    min_var: float = 1e-6,
) -> list[str]:
    """RAGEN-2 SNR-aware filtering (arXiv:2604.06268): keep top-p prompt groups ranked by Var(R|x)."""
    scored = []
    for gid, vals in group_rewards.items():
        if len(vals) < 2:
            continue
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        if var >= min_var:
            scored.append((var, gid))
    if not scored:
        return []
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [gid for _, gid in scored[: max(1, math.ceil(len(scored) * keep_frac))]]


def _self_test() -> None:
    # 1) Verify tiny-sample (1 pos + 1 neg) CANNOT pass ratify()!
    tiny_holdout = [
        {"transcript": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "q?"}, {"role": "assistant", "content": "q?"}],
         "user_abandoned": True, "tool_error_count": 0, "post_session_thumbs_down": False},
        {"transcript": [{"role": "user", "content": "hi 1234"}, {"role": "assistant", "content": "done"}],
         "user_abandoned": False, "tool_error_count": 0, "post_session_thumbs_down": False},
    ]
    r_tiny = ratify(tiny_holdout, [], {"kind": "structural", "feature": "repeated_questions", "minimum": 1})
    assert not r_tiny["accepted"] and not r_tiny["enough_support"], r_tiny

    # 2) Verify Block Rubric Dropout ACTUALLY drops blocks on 8-clause rubric!
    clauses = [
        {"feature": "s1", "semantic_block": "safety", "protected": True, "weight": 2.0},
        {"feature": "s2", "semantic_block": "safety", "protected": True, "weight": 1.5},
        {"feature": "g1", "semantic_block": "grounding", "protected": False, "weight": 1.0},
        {"feature": "g2", "semantic_block": "grounding", "protected": False, "weight": 1.0},
        {"feature": "c1", "semantic_block": "clarification", "protected": False, "weight": 1.0},
        {"feature": "c2", "semantic_block": "clarification", "protected": False, "weight": 1.0},
        {"feature": "e1", "semantic_block": "efficiency", "protected": False, "weight": 1.0},
        {"feature": "e2", "semantic_block": "efficiency", "protected": False, "weight": 1.0},
    ]
    dropped_any = False
    for step in range(30):
        m = sample_block_dropout_mask(clauses, dropout_rate=0.40, step=step, prompt_group_key=f"p{step}", seed=42)
        assert m[0] == 1 and m[1] == 1 and sum(m) >= 3
        assert m[2] == m[3] and m[4] == m[5] and m[6] == m[7]
        if sum(m) < len(clauses):
            dropped_any = True
    assert dropped_any, "Block Rubric Dropout failed to drop any block!"

    # 3) Dual update check
    lam = update_dual_weights({"retail": 0.0, "airline": 0.2}, {"retail": 0.80, "airline": 0.70}, {"retail": 0.75, "airline": 0.75})
    assert lam["retail"] > 0.0 and lam["airline"] < 0.2, lam

    # 4) SRaR & SNR check
    adv = compute_decoupled_step_advantages([1.0, 0.0], [[1.0, 1.0], [1.0, 0.0]], ["g1", "g1"], alpha_step=0.2)
    assert adv[0][1] > adv[0][0], adv
    assert snr_filter_groups({"dead": [1, 1], "live": [1, 0]}, keep_frac=0.5) == ["live"]
    print("rubric_synthesizer self-test OK")


if __name__ == "__main__":
    _self_test()
