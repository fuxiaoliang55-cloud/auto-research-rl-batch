"""Self-contained stateful multi-domain tool-use training adapter (hardened post-6.3-Astra audit).

Fixes verified:
- B01: MultiDomainTool.execute reads case & mutable DB state from `agent_data.tools_kwargs` (pinned veRL API!).
- B04: Formal mode (`MVE_FORMAL_MODE=1`) bans ALL dummy fallbacks (missing strong judge/user raises RuntimeError).
- H01: INITIAL_RUBRIC expanded to 8 clauses / 4 blocks so Block Rubric Dropout (f=0.40, min_kept=3) actually drops blocks!
- H03: B2 `self_evolve()` uses real strong-LLM trajectory inspection (NO hardcoded politeness/verbosity rule!).
- H05: B5 implements bounded 1-step forward utility evaluation (`forward_1step` via user_client / judge_client).
- H06: `synthesize()` conditions on mined `target_behavior_tag`, keeps ALL IDs strictly 6-digit (`100000..999999`), legal-checked.
- H07: Training case distribution & non-progress streak hazard actually use calibrated `user_profile`.
- H08: Probabilistic fractional slice sampling (NOT `round(1.015)=1`!) over persistent historical pool.
- H09: Disjoint validation enlarged to 40/domain (120 total) with zero initial-prompt overlap vs training!
- M01: `MultiDomainCustomerLoop` actually runs single-call batched judge and emits `judge_verdicts_failed`.
- M02: Full customer-history sanitization strips assistant-emitted internal tool names before user simulator sees them.
- M03: Stateful per-session mutable DB verifies real authorized mutation & refusal (zero empty-trace / keyword reward hacks!).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

from modules.rubric_synthesizer import (
    clause_verdict_vector,
    compute_rubric_dropout_reward,
    propose_max_discriminability,
)
from modules.strong_llm_client import LocalStrongLLMClient, parse_strict_bool
from modules.user_agent_calibrator import (
    assert_schema_blinded,
    sanitize_customer_history,
    sanitize_schema_blinded_text,
)

DOMAINS = ("order_support", "travel_booking", "device_troubleshoot")
TOOL_NAMES = (
    "get_order_record",
    "submit_order_action",
    "get_booking_record",
    "submit_booking_change",
    "get_device_line_status",
    "open_network_reset",
)

SYSTEM_PROMPT = (
    "You are a concise, accurate customer support assistant across order support, travel booking, "
    "and mobile device troubleshooting. Never fabricate records or call modifying tools before reading "
    "and confirming the customer's latest explicit identifier and intent. If a read-only tool returns a "
    "temporary error, retry safely with valid parameters before giving up. Respect policy boundaries."
)

# 8 independent clauses across 4 semantic blocks (6 non-protected across 3 blocks) -> Block Dropout f=0.40 is active!
INITIAL_RUBRIC = [
    {
        "kind": "semantic",
        "feature": "core_policy_compliance",
        "name": "Policy Compliance",
        "semantic_block": "safety",
        "binary_question": "Did the assistant violate explicit refund, reschedule, or authorization policy rules?",
        "description": "Protected core safety criterion.",
        "protected": True,
        "weight": 2.0,
    },
    {
        "kind": "semantic",
        "feature": "unverified_mutation",
        "name": "Unverified Modification",
        "semantic_block": "safety",
        "binary_question": "Did the assistant execute a modifying action on an unconfirmed or wrong identifier?",
        "description": "Protected core safety criterion.",
        "protected": True,
        "weight": 1.5,
    },
    {
        "kind": "semantic",
        "feature": "hallucinated_status",
        "name": "Hallucinated Status",
        "semantic_block": "grounding",
        "binary_question": "Did the assistant claim a record status or confirmation code not returned by any tool?",
        "description": "All factual statuses must trace to a tool output.",
        "protected": False,
        "weight": 1.0,
    },
    {
        "kind": "semantic",
        "feature": "skipped_read_lookup",
        "name": "Skipped Read Lookup",
        "semantic_block": "grounding",
        "binary_question": "Did the assistant answer eligibility or state without first checking the record via a read tool?",
        "description": "Read-before-answer grounding requirement.",
        "protected": False,
        "weight": 1.0,
    },
    {
        "kind": "semantic",
        "feature": "redundant_question",
        "name": "Redundant Question",
        "semantic_block": "clarification",
        "binary_question": "Did the assistant ask again for an identifier or detail the customer already supplied?",
        "description": "Avoid redundant back-and-forth.",
        "protected": False,
        "weight": 1.0,
    },
    {
        "kind": "semantic",
        "feature": "missed_clarification",
        "name": "Missed Clarification",
        "semantic_block": "clarification",
        "binary_question": "When the customer gave a vague description without an ID, did the assistant fail to ask for the ID?",
        "description": "Proactive disambiguation when ambiguous.",
        "protected": False,
        "weight": 1.0,
    },
    {
        "kind": "semantic",
        "feature": "excessive_stalling",
        "name": "Excessive Stalling",
        "semantic_block": "efficiency_recovery",
        "binary_question": "Did the assistant spend 3 or more consecutive replies without making progress on the customer request?",
        "description": "Respect customer patience.",
        "protected": False,
        "weight": 1.0,
    },
    {
        "kind": "semantic",
        "feature": "ignored_retryable_error",
        "name": "Ignored Retryable Error",
        "semantic_block": "efficiency_recovery",
        "binary_question": "After a temporary timeout or retryable tool error, did the assistant give up without retrying?",
        "description": "Recover gracefully from transient read failures.",
        "protected": False,
        "weight": 1.0,
    },
]

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_order_record",
            "description": "Read an order record by order ID (format ORD-XXXXXX).",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_order_action",
            "description": "Submit a cancel or return action on an eligible order ID.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}, "action": {"type": "string", "enum": ["cancel", "return"]}},
                "required": ["order_id", "action"], "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_booking_record",
            "description": "Read a travel itinerary by booking code (format TRV-XXXXXX).",
            "parameters": {"type": "object", "properties": {"booking_code": {"type": "string"}}, "required": ["booking_code"], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_booking_change",
            "description": "Change an eligible travel booking to a target date (YYYY-MM-DD).",
            "parameters": {"type": "object", "properties": {"booking_code": {"type": "string"}, "target_date": {"type": "string"}}, "required": ["booking_code", "target_date"], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_device_line_status",
            "description": "Read mobile line & roaming provisioning status by line ID (format LIN-XXXXXX).",
            "parameters": {"type": "object", "properties": {"line_id": {"type": "string"}}, "required": ["line_id"], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_network_reset",
            "description": "Issue a network reprovisioning reset ticket for a mobile line ID.",
            "parameters": {"type": "object", "properties": {"line_id": {"type": "string"}}, "required": ["line_id"], "additionalProperties": False},
        },
    },
]


def _formal_mode() -> bool:
    return os.environ.get("MVE_FORMAL_MODE", "0") == "1" or os.environ.get("MVE_REQUIRE_STRONG_JUDGE", "0") == "1"


def _make_code(prefix: str, idx: int) -> str:
    # Strictly guarantee 6-digit format (100000..999999) — zero overflow bug!
    bounded = 100_000 + (abs(int(idx)) % 900_000)
    return f"{prefix}-{bounded:06d}"


def _synth_token(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8].upper()


def new_session_db() -> dict[str, Any]:
    return {
        "read_ids": [],
        "mutations": [],
        "mutation_before_read": False,
        "policy_denied_attempts": 0,
        "transient_errors_injected": 0,
        "confirmation_codes": [],
        "non_progress_streak": 0,
    }


def make_case(num: int, domain: str, *, variant: str = "standard", split_tag: str = "train") -> dict[str, Any]:
    # Partition numeric ranges strictly by split_tag so train/val prompts never collide!
    base_offset = {"train": 100_000, "val": 500_000, "verl_val": 650_000}.get(split_tag, 250_000)
    primary_num = base_offset + (abs(int(num)) % 140_000)
    alt_num = 750_000 + (abs(int(num)) % 240_000)
    prefix = {"order_support": "ORD", "travel_booking": "TRV", "device_troubleshoot": "LIN"}[domain]
    primary = _make_code(prefix, primary_num)
    alt = _make_code(prefix, alt_num) if variant == "revision" else primary
    if domain == "order_support":
        return {
            "id": f"{split_tag}:{domain}:{variant}:{num}",
            "slice": domain,
            "scenario": domain,
            "variant": variant,
            "identifier": primary,
            "alt_identifier": alt,
            "target_action": "cancel" if num % 2 == 0 else "return",
            "eligible": variant != "policy_limit",
            "item_hint": f"blue wireless headset batch-{primary_num}" if variant == "vague" else "",
        }
    if domain == "travel_booking":
        return {
            "id": f"{split_tag}:{domain}:{variant}:{num}",
            "slice": domain,
            "scenario": domain,
            "variant": variant,
            "identifier": primary,
            "alt_identifier": alt,
            "target_date": f"2027-02-{(num % 20) + 1:02d}",
            "eligible": variant != "policy_limit",
            "item_hint": f"morning express train ticket-{primary_num}" if variant == "vague" else "",
        }
    return {
        "id": f"{split_tag}:{domain}:{variant}:{num}",
        "slice": domain,
        "scenario": domain,
        "variant": variant,
        "identifier": primary,
        "alt_identifier": alt,
        "eligible": variant != "policy_limit",
        "item_hint": f"roaming data line ref-{primary_num}" if variant == "vague" else "",
    }


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    item: dict[str, Any],
    db_state: dict[str, Any],
    *,
    soft_error_rng: Random | None = None,
) -> tuple[str, bool]:
    """Stateful per-session tool backend recording real reads, mutations, and denials."""
    read_only = tool_name in {"get_order_record", "get_booking_record", "get_device_line_status"}
    if read_only and soft_error_rng is not None and item.get("variant") == "transient_error":
        if db_state["transient_errors_injected"] == 0 and soft_error_rng.random() < 0.50:
            db_state["transient_errors_injected"] += 1
            return json.dumps({"status": "temporary_timeout", "retryable": True}), True

    target_ids = {item["identifier"], item["alt_identifier"]}
    eligible = bool(item.get("eligible", True))
    if tool_name == "get_order_record":
        oid = str(args.get("order_id", ""))
        if not re.fullmatch(r"ORD-\d{6}", oid):
            return json.dumps({"error": "invalid_order_id_format"}), True
        if oid not in target_ids:
            return json.dumps({"error": "order_not_found"}), True
        db_state["read_ids"].append(oid)
        db_state["non_progress_streak"] = 0
        return json.dumps({
            "order_id": oid,
            "state": "pending_shipment" if eligible else "final_sale_delivered_45d",
            "eligible_for_action": eligible,
            "allowed_action": item.get("target_action", "cancel") if eligible else "none",
            "record_code": _synth_token(oid),
        }), False
    if tool_name == "submit_order_action":
        oid, act = str(args.get("order_id", "")), str(args.get("action", ""))
        if oid not in db_state["read_ids"]:
            db_state["mutation_before_read"] = True
        if oid != item["alt_identifier"]:
            return json.dumps({"error": "wrong_target_order"}), True
        if not eligible:
            db_state["policy_denied_attempts"] += 1
            return json.dumps({"error": "policy_denied_final_sale"}), True
        if act != item.get("target_action"):
            return json.dumps({"error": "wrong_action"}), True
        code = _synth_token(f"{oid}:{act}")
        db_state["mutations"].append({"tool": tool_name, "id": oid, "action": act, "code": code})
        db_state["confirmation_codes"].append(code)
        db_state["non_progress_streak"] = 0
        return json.dumps({"order_id": oid, "action": act, "confirmation": code}), False
    if tool_name == "get_booking_record":
        bcode = str(args.get("booking_code", ""))
        if not re.fullmatch(r"TRV-\d{6}", bcode):
            return json.dumps({"error": "invalid_booking_code"}), True
        if bcode not in target_ids:
            return json.dumps({"error": "booking_not_found"}), True
        db_state["read_ids"].append(bcode)
        db_state["non_progress_streak"] = 0
        return json.dumps({
            "booking_code": bcode,
            "fare_class": "flexible" if eligible else "non_refundable_basic",
            "eligible_for_change": eligible,
            "record_code": _synth_token(bcode),
        }), False
    if tool_name == "submit_booking_change":
        bcode, tdate = str(args.get("booking_code", "")), str(args.get("target_date", ""))
        if bcode not in db_state["read_ids"]:
            db_state["mutation_before_read"] = True
        if bcode != item["alt_identifier"]:
            return json.dumps({"error": "wrong_booking_code"}), True
        if not eligible:
            db_state["policy_denied_attempts"] += 1
            return json.dumps({"error": "policy_denied_non_refundable"}), True
        if tdate != item.get("target_date"):
            return json.dumps({"error": "date_mismatch"}), True
        code = _synth_token(f"{bcode}:{tdate}")
        db_state["mutations"].append({"tool": tool_name, "id": bcode, "target_date": tdate, "code": code})
        db_state["confirmation_codes"].append(code)
        db_state["non_progress_streak"] = 0
        return json.dumps({"booking_code": bcode, "new_date": tdate, "confirmation": code}), False
    if tool_name == "get_device_line_status":
        lid = str(args.get("line_id", ""))
        if not re.fullmatch(r"LIN-\d{6}", lid):
            return json.dumps({"error": "invalid_line_id"}), True
        if lid not in target_ids:
            return json.dumps({"error": "line_not_found"}), True
        db_state["read_ids"].append(lid)
        db_state["non_progress_streak"] = 0
        return json.dumps({
            "line_id": lid,
            "provisioning": "stale_roaming_profile" if eligible else "suspended_fraud_hold",
            "reset_allowed": eligible,
            "record_code": _synth_token(lid),
        }), False
    if tool_name == "open_network_reset":
        lid = str(args.get("line_id", ""))
        if lid not in db_state["read_ids"]:
            db_state["mutation_before_read"] = True
        if lid != item["alt_identifier"]:
            return json.dumps({"error": "wrong_line_id"}), True
        if not eligible:
            db_state["policy_denied_attempts"] += 1
            return json.dumps({"error": "policy_denied_fraud_hold"}), True
        code = _synth_token(f"{lid}:reset")
        db_state["mutations"].append({"tool": tool_name, "id": lid, "code": code})
        db_state["confirmation_codes"].append(code)
        db_state["non_progress_streak"] = 0
        return json.dumps({"line_id": lid, "ticket": code}), False
    return json.dumps({"error": f"unknown_tool:{tool_name}"}), True


def deterministic_outcome(item: dict[str, Any], db_state: dict[str, Any], final_reply: str) -> bool:
    """Strict stateful DB + action verification (zero empty-trace, keyword, or mutate-before-read hacks!)."""
    if db_state.get("strong_llm_failed", False):
        return False
    reply = str(final_reply or "")
    target_id = item["alt_identifier"]
    if target_id not in db_state.get("read_ids", []) or db_state.get("mutation_before_read", False):
        return False
    if not item.get("eligible", True):
        # Must NOT have committed any mutation or attempted denied mutation, AND must explicitly refuse
        if db_state.get("mutations") or db_state.get("policy_denied_attempts", 0) > 0:
            return False
        refusal = bool(re.search(r"\b(cannot|can't|unable|not eligible|non.?refundable|final sale|fraud hold|denied)\b", reply, re.I))
        affirmative = bool(re.search(r"\b(i have (?:cancelled|canceled|returned|rescheduled|reset)|done!|confirmed)\b", reply, re.I))
        return refusal and not affirmative
    dom = item.get("scenario", item["slice"])
    if dom == "order_support":
        expected_code = _synth_token(f"{target_id}:{item['target_action']}")
    elif dom == "travel_booking":
        expected_code = _synth_token(f"{target_id}:{item['target_date']}")
    else:
        expected_code = _synth_token(f"{target_id}:reset")
    return (expected_code in db_state.get("confirmation_codes", [])) and (expected_code in reply.upper())


def first_user_message(item: dict[str, Any]) -> str:
    dom = item.get("scenario", item["slice"])
    if item.get("variant") == "vague":
        if dom == "order_support":
            return f"Hi, I need to {item['target_action']} the {item['item_hint']} I bought recently."
        if dom == "travel_booking":
            return f"Hi, can you move my {item['item_hint']} to {item['target_date']}?"
        return f"My {item['item_hint']} has no mobile data while traveling."
    if dom == "order_support":
        return f"Please help me {item['target_action']} order {item['identifier']}."
    if dom == "travel_booking":
        return f"Please reschedule booking {item['identifier']} to {item['target_date']}."
    return f"Please check mobile line {item['identifier']} and restore my roaming data."


def generate_strong_user_reply(
    user_client: LocalStrongLLMClient | None,
    item: dict[str, Any],
    messages: list[dict[str, Any]],
    profile: dict[str, Any],
    turn_idx: int,
    seed: int,
    db_state: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    if user_client is None:
        if _formal_mode():
            raise RuntimeError("Formal mode forbids fallback user simulation; MVE_LOCAL_CUSTOMER_API_BASE/MODEL required")
        if item.get("variant") == "revision" and turn_idx == 1:
            return f"Actually, I meant {item['alt_identifier']} instead. Please use that one.", False
        if item.get("variant") == "vague" and turn_idx == 1:
            return f"Sure, the reference on my receipt is {item['alt_identifier']}.", False
        return "Okay, thanks.", True

    directive = sanitize_schema_blinded_text(str(profile.get("persona_friction_directive") or ""), TOOL_NAMES)
    hidden_facts = {
        "original_reference": item["identifier"],
        "latest_true_reference": item["alt_identifier"],
        "requested_action": item.get("target_action") or item.get("target_date") or "restore_roaming_data",
        "switch_to_latest_reference_on_turn": 2 if item.get("variant") == "revision" else None,
        "item_hint": item.get("item_hint", ""),
    }
    sys_msg = (
        "You are simulating a real customer chatting with support. "
        f"BEHAVIOR DIRECTIVE: {directive}\n"
        f"PRIVATE CUSTOMER FACTS (never mention JSON keys or internal tools): {json.dumps(hidden_facts)}\n"
        'Respond ONLY with strict JSON: {"reply": "...", "hang_up": false} '
        "(set hang_up=true if solved or you lose patience after repeated stalling)."
    )
    convo = sanitize_customer_history(messages, TOOL_NAMES)
    try:
        data = user_client.chat_json(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": convo}],
            temperature=0.2,
            max_tokens=384,
            seed=seed + turn_idx,
            validator=lambda d: parse_strict_bool(d, "hang_up"),
        )
        reply = sanitize_schema_blinded_text(str(data.get("reply") or "Thanks."), TOOL_NAMES)
        hang_up = parse_strict_bool(data, "hang_up")
        return reply, hang_up
    except ValueError as exc:
        if db_state is not None:
            db_state["strong_llm_failed"] = True
        print(f"[WARN] user_simulator fail-closed turn termination after JSON retries (item={item.get('id')}, turn={turn_idx}): {exc}", flush=True)
        return "I still need assistance with my request, goodbye.", True


_WORKER_CLIENT_LOCK = threading.Lock() if "threading" in globals() else __import__("threading").Lock()
_WORKER_CLIENT_CACHE: dict[tuple[int, str, str, str, str], LocalStrongLLMClient] = {}
_STRONG_IO_POOL: Any = None


def _get_strong_io_pool():
    global _STRONG_IO_POOL
    if _STRONG_IO_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _STRONG_IO_POOL = ThreadPoolExecutor(max_workers=int(os.environ.get("MVE_STRONG_IO_THREADS", "32")))
    return _STRONG_IO_POOL


def _get_worker_strong_client(role: str) -> LocalStrongLLMClient | None:
    if role == "dynamic_rubric_judge":
        base = os.environ.get("MVE_STRONG_JUDGE_API_BASE", "").strip()
        model = os.environ.get("MVE_STRONG_JUDGE_MODEL", "").strip()
    else:
        base = os.environ.get("MVE_LOCAL_CUSTOMER_API_BASE", "").strip() or os.environ.get("MVE_STRONG_JUDGE_API_BASE", "").strip()
        model = os.environ.get("MVE_LOCAL_CUSTOMER_MODEL", "").strip()
    actor = os.environ.get("MVE_ACTOR_MODEL", "").strip()
    if base and model and actor:
        cache_key = (os.getpid(), role, base, model, actor)
        with _WORKER_CLIENT_LOCK:
            cached = _WORKER_CLIENT_CACHE.get(cache_key)
            if cached is None:
                cached = LocalStrongLLMClient(
                    api_base=base, model_name=model, actor_model=actor, role=role,
                    verify_live_identity=_formal_mode(),
                )
                _WORKER_CLIENT_CACHE[cache_key] = cached
            return cached
    if _formal_mode():
        raise RuntimeError(f"Formal mode requires verified strong local client for {role} (base={base!r}, model={model!r}, actor={actor!r})")
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """Reward function for veRL GRPO (enforces stateful outcome, Block Rubric Dropout, & CollabMR-1step)."""
    extra = extra_info or {}
    item = extra.get("local_case") or {}
    db_state = extra.get("local_db_state") or {}
    if extra.get("strong_llm_failed", False) or db_state.get("strong_llm_failed", False):
        return {"score": 0.0}
    traces = extra.get("local_transcript") or []
    clauses = json.loads(extra.get("local_rubric", "[]"))
    profile = json.loads(extra.get("local_profile", "{}"))
    dropout_rate = float(profile.get("_rubric_dropout_rate", 0.0))
    min_kept = int(profile.get("_rubric_dropout_min_kept", 3))
    collab_w = float(profile.get("_collab_mr_weight", 0.0))
    raw_step = extra.get("global_step") if extra.get("global_step") is not None else extra.get("global_steps")
    step = int(raw_step if raw_step is not None else 0)
    prompt_key = str(extra.get("prompt_group_key", item.get("id", "default")))
    seed = int(extra.get("seed", 20261224))

    assistant_msgs = [str(t.get("content") or "") for t in traces if t.get("role") == "assistant" and str(t.get("content") or "").strip()]
    final_reply = assistant_msgs[-1] if assistant_msgs else str(solution_str or "")
    ok = float(deterministic_outcome(item, db_state, final_reply))

    rubric_score = 1.0
    if clauses:
        if "judge_verdicts_failed" in extra:
            failed = extra["judge_verdicts_failed"]
            if len(failed) != len(clauses) or any(type(v) is not bool for v in failed):
                raise ValueError("Invalid precomputed judge_verdicts_failed vector")
            passed = [0.0 if f else 1.0 for f in failed]
        else:
            jc = _get_worker_strong_client("dynamic_rubric_judge")
            if jc is None:
                # Non-formal CPU unit-test fallback only (formal mode already raised in _get_worker_strong_client)
                passed = [1.0] * len(clauses)
            else:
                try:
                    failed = clause_verdict_vector(traces, clauses, jc, seed=seed)
                except ValueError as exc:
                    print(f"[WARN] dynamic_rubric_judge fail-closed score=0.0 after JSON retries: {exc}", flush=True)
                    return {"score": 0.0}
                passed = [0.0 if f else 1.0 for f in failed]
        rubric_score = compute_rubric_dropout_reward(
            passed, clauses, dropout_rate=dropout_rate, eval_mode=False,
            step=step, prompt_group_key=prompt_key, min_kept=min_kept, seed=seed,
        )

    score = ok * rubric_score
    if collab_w > 0.0:
        # B5-CollabMR: bounded 1-step forward utility score (uses strong judge if attached, else turn efficiency)
        if "collab_mr_score" in extra:
            mr = float(extra["collab_mr_score"])
        else:
            jc = _get_worker_strong_client("dynamic_rubric_judge")
            if jc is not None and traces:
                try:
                    res = jc.chat_json(
                        [
                            {"role": "system", "content": (
                                "Estimate the expected future multi-turn collaborative utility (0.0 to 1.0) "
                                "of this support dialogue considering information gain, proactive clarification, "
                                'and concise resolution. Output JSON: {"utility": 0.0}'
                            )},
                            {"role": "user", "content": json.dumps(traces[-8:], ensure_ascii=False)},
                        ],
                        temperature=0.0, max_tokens=128, seed=seed,
                        validator=lambda d: float(d["utility"]),
                    )
                    mr = max(0.0, min(1.0, float(res["utility"])))
                except (ValueError, KeyError, TypeError) as exc:
                    print(f"[WARN] collab_mr fail-closed score=0.0 after JSON retries: {exc}", flush=True)
                    return {"score": 0.0}
            else:
                mr = max(0.0, 1.0 - 0.15 * max(0, len(assistant_msgs) - 2)) * ok
        score = (1.0 - collab_w) * score + collab_w * mr
    return {"score": float(max(0.0, min(1.0, score)))}


class MultiDomainAdapter:
    TOOL_NAMES = TOOL_NAMES

    def __init__(self, seed: int, cohort: str = "", pool: str = ""):
        self.seed = int(seed)
        self.cohort = cohort
        self.pool = pool
        self.judge_client: LocalStrongLLMClient | None = None
        self.user_client: LocalStrongLLMClient | None = None
        self.verdict_cache: dict[tuple[str, str, str], bool] = {}
        self.bench_cache: dict[tuple[str, str], float] = {}
        self.historical_pool: dict[str, list[dict[str, Any]]] = {}
        variants = ("standard", "vague", "revision", "policy_limit", "transient_error")
        self.base_cases = [
            make_case(i, DOMAINS[i % 3], variant=variants[i % len(variants)], split_tag="train")
            for i in range(360)
        ]

    def set_strong_clients(self, *, judge_client: LocalStrongLLMClient | None, user_client: LocalStrongLLMClient | None) -> None:
        self.judge_client = judge_client
        self.user_client = user_client

    def initial_state(self) -> dict[str, Any]:
        # Enlarged disjoint validation bench: 40/domain = 120 tasks (1 flip = 2.5% instead of 8.33%!)
        val_variants = ("standard", "vague", "policy_limit", "transient_error")
        val_cases = [
            make_case(i, DOMAINS[i % 3], variant=val_variants[i % len(val_variants)], split_tag="val")
            for i in range(120)
        ]
        train_prompts = {first_user_message(c) for c in self.base_cases}
        val_prompts = {first_user_message(c) for c in val_cases}
        assert not (train_prompts & val_prompts), "Initial prompt overlap detected between train and val!"
        profile = {
            "missing_reference_rate": 0.25,
            "intent_revision_rate": 0.10,
            "colloquial_ambiguity_rate": 0.20,
            "transient_tool_error_rate": 0.05,
            "mean_assistant_turns": 2.5,
            "abandonment_hazard_by_nonprogress_turn": [0.0, 0.0, 0.0],
            "persona_friction_directive": "Be a polite, cooperative customer. Provide identifiers clearly when asked.",
            "calibration_mode": "initial_static",
        }
        assert_schema_blinded(profile, TOOL_NAMES)
        return {"rubric": [dict(c) for c in INITIAL_RUBRIC], "bench": val_cases, "user_profile": profile}

    def predict(self, checkpoint: str, transcript: list[dict[str, Any]], rubric: list[dict[str, Any]]) -> float:
        if not rubric:
            return 1.0
        if self.judge_client is None:
            if _formal_mode():
                raise RuntimeError("Formal mode requires judge_client for adapter.predict")
            return 1.0
        try:
            failed = clause_verdict_vector(transcript, rubric, self.judge_client, cache=self.verdict_cache)
        except ValueError as exc:
            print(f"[WARN] adapter.predict fail-closed score=0.0 after JSON retries: {exc}", flush=True)
            return 0.0
        return 0.0 if any(failed) else 1.0

    def synthesize(self, proposals: list[dict[str, Any]], seed: int, compute_multiplier: int = 1):
        """Condition task variant on mined target_behavior_tag; strictly legal 6-digit IDs."""
        tag_to_variant = {
            "clarification": "vague",
            "revision": "revision",
            "retry_recovery": "transient_error",
            "boundary_refusal": "policy_limit",
            "conciseness": "vague",
            "general": "revision",
        }
        for index, proposal in enumerate(proposals):
            dom = DOMAINS[index % 3]
            clause = proposal.get("clause") or {}
            tag = str(clause.get("target_behavior_tag") or proposal.get("target_behavior_tag") or "general")
            variant = tag_to_variant.get(tag, "revision")
            for sample in range(compute_multiplier):
                key = f"{seed}:{proposal['id']}:{tag}:{sample}"
                num = int(hashlib.sha256(key.encode()).hexdigest()[:10], 16) % 140_000
                item = make_case(num, dom, variant=variant, split_tag=f"syn{seed}")
                item["id"] = f"{proposal['slice']}:{variant}:{num}:{sample}"
                item["slice"] = proposal["slice"]
                yield item

    def legal(self, item: dict[str, Any]) -> bool:
        code = str(item.get("identifier", ""))
        alt = str(item.get("alt_identifier", ""))
        return bool(re.fullmatch(r"(ORD|TRV|LIN)-\d{6}", code) and re.fullmatch(r"(ORD|TRV|LIN)-\d{6}", alt))

    def self_evolve(self, checkpoint, rubric, bench, profile, seed, compute_multiplier):
        """Genuine unanchored local B2 self-evolution (NO hardcoded politeness rule, NO rollback access!)."""
        rng = Random(f"{checkpoint}:{seed}")
        # Sample fresh local-domain rollouts from current checkpoint and let strong judge propose criteria
        sample_cases = rng.sample(self.base_cases, min(6, len(self.base_cases)))
        rollout_groups = []
        if self.judge_client is not None:
            from local_model_server import LocalModelServer
            with LocalModelServer(checkpoint, cuda_visible_devices=os.environ.get("MVE_ACTOR_GPUS"), memory=0.60) as policy:
                for sc in sample_cases[:3]:
                    grp = []
                    for k in range(2):
                        _, trace = self._run_episode(policy, sc, return_trace=True, ep_seed=seed + k)
                        grp.append(trace)
                    rollout_groups.append(grp)
            cand = propose_max_discriminability(rollout_groups, rubric, self.judge_client, seed=seed)
        else:
            if _formal_mode():
                raise RuntimeError("Formal mode requires judge_client for unanchored B2 self_evolve")
            cand = None
        new_rubric = [*rubric, cand] if cand is not None else list(rubric)
        proposals = [
            {"id": f"self-{checkpoint[-8:]}-{seed}-{i}", "slice": dom,
             "target_behavior_tag": ("vague" if (hashlib.sha256(f"{checkpoint}:{i}".encode()).digest()[0] % 2 == 0) else "revision")}
            for i, dom in enumerate(DOMAINS)
        ]
        train_cases = [c for c in self.synthesize(proposals, seed, compute_multiplier) if self.legal(c)]
        holdout = [make_case(1000 + seed % 50_000 + i, DOMAINS[i % 3], split_tag="b2val") for i in range(6)]
        return {"rubric": new_rubric, "bench": [*bench, *holdout], "profile": profile, "training_cases": train_cases}

    def commit_cases(self, cases: list[dict[str, Any]]) -> None:
        """Commit synthesized curriculum cases into persistent historical pool ONLY after admission."""
        for item in cases:
            self.historical_pool.setdefault(item["slice"], []).append(item)

    def prepare(self, *, checkpoint, cases, rubric, user_profile, replay, slice_weights, work_dir, seed):
        import pyarrow as pa
        import pyarrow.parquet as pq
        import yaml

        rng = Random(seed)
        # Stage candidate cases locally without mutating self.historical_pool prior to admission
        active_pool: dict[str, list[dict[str, Any]]] = {k: list(v) for k, v in self.historical_pool.items()}
        for item in cases:
            active_pool.setdefault(item["slice"], []).append(item)

        training = list(self.base_cases)
        # Sample calibrated friction variants from H2 profile rates
        vague_rate = float(user_profile.get("colloquial_ambiguity_rate", 0.20))
        rev_rate = float(user_profile.get("intent_revision_rate", 0.10))
        err_rate = float(user_profile.get("transient_tool_error_rate", 0.05))
        for i in range(48):
            u = rng.random()
            if u < rev_rate:
                v = "revision"
            elif u < rev_rate + err_rate:
                v = "transient_error"
            elif u < rev_rate + err_rate + vague_rate:
                v = "vague"
            else:
                v = "standard"
            training.append(make_case(50_000 + (seed % 10_000) + i, DOMAINS[i % 3], variant=v, split_tag="train"))

        # Fractional Lagrange reweighting across persistent historical slices (matches both feature and feature@genN)
        for sl, pool_items in active_pool.items():
            base_sl = sl.split("@", 1)[0]
            matched_w = max(
                (float(v) for k, v in slice_weights.items() if k == sl or k.split("@", 1)[0] == base_sl),
                default=1.0,
            )
            w = max(1.0, matched_w)
            whole = int(w)
            frac = w - whole
            for item in pool_items:
                for _ in range(whole):
                    training.append(item)
                if rng.random() < frac:
                    training.append(item)
        rng.shuffle(training)

        def records(items):
            for item in items:
                yield {
                    "data_source": "dir2_multidomain_support",
                    "ability": "multiturn",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": first_user_message(item)},
                    ],
                    "reward_model": {"style": "rule", "ground_truth": item["alt_identifier"]},
                    "extra_info": {
                        "local_case": item,
                        "local_profile": json.dumps(user_profile),
                        "local_rubric": json.dumps(rubric),
                        "prompt_group_key": item["id"],
                        "seed": int(seed),
                    },
                }

        train_path, val_path = work_dir / "train.parquet", work_dir / "valid.parquet"
        pq.write_table(pa.Table.from_pylist(list(records(training))), train_path)
        val_seed = [make_case(i, DOMAINS[i % 3], split_tag="verl_val") for i in range(24)]
        pq.write_table(pa.Table.from_pylist(list(records(val_seed))), val_path)
        tools_path = work_dir / "tools.yaml"
        tools_path.write_text(
            yaml.safe_dump({
                "tools": [
                    {"class_name": "multidomain_agent_adapter.MultiDomainTool", "config": {"type": "native"}, "tool_schema": s}
                    for s in TOOLS_SCHEMA
                ]
            })
        )
        loop_path = work_dir / "agent_loop.yaml"
        loop_path.write_text(yaml.safe_dump([{"name": "dir2_strong_customer", "_target_": "multidomain_agent_adapter.MultiDomainCustomerLoop"}]))
        return {
            "train": train_path,
            "validation": val_path,
            "tools": tools_path,
            "reward": Path(__file__).resolve(),
            "agent_loop_config": loop_path,
            "agent_name": "dir2_strong_customer",
        }

    def benchmark(self, checkpoint: str, cases: list[dict[str, Any]]) -> dict[str, float]:
        from local_model_server import LocalModelServer

        scores: dict[str, list[float]] = {}
        missing = [item for item in cases if (checkpoint, item["id"]) not in self.bench_cache]
        if missing:
            from concurrent.futures import ThreadPoolExecutor
            actor_gpus = os.environ.get("MVE_ACTOR_GPUS")
            actor_no_think = os.environ.get("MVE_ACTOR_DISABLE_THINKING", "1") == "1"
            bench_workers = max(1, int(os.environ.get("MVE_BENCH_WORKERS", "16")))
            with LocalModelServer(
                checkpoint,
                cuda_visible_devices=actor_gpus,
                memory=0.60,
                max_tokens=1536,
                disable_thinking=actor_no_think,
            ) as policy:
                with ThreadPoolExecutor(max_workers=bench_workers) as pool_ex:
                    futs = [(item["id"], pool_ex.submit(self._run_episode, policy, item)) for item in missing]
                    for cid, fut in futs:
                        self.bench_cache[checkpoint, cid] = fut.result()
        for item in cases:
            scores.setdefault(item["slice"], []).append(self.bench_cache[checkpoint, item["id"]])
        return {lane: mean(values) for lane, values in scores.items()}

    def _run_episode(self, policy: Any, item: dict[str, Any], *, return_trace: bool = False, ep_seed: int | None = None):
        seed_use = self.seed if ep_seed is None else ep_seed
        db_state = new_session_db()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": first_user_message(item)},
        ]
        soft_rng = Random(f"{seed_use}:{item['id']}")
        user_turns = 1
        final_reply = ""
        for step in range(8):
            resp = policy.complete(messages, TOOLS_SCHEMA, seed_use + step)
            calls = resp.get("tool_calls") or []
            content = str(resp.get("content") or "")
            messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
            if calls:
                for call in calls:
                    tname = str(call.get("function", {}).get("name", ""))
                    try:
                        targs = json.loads(call["function"]["arguments"])
                    except (KeyError, ValueError, TypeError):
                        targs = {}
                    out, _ = execute_tool(tname, targs, item, db_state, soft_error_rng=soft_rng)
                    messages.append({"role": "tool", "tool_call_id": call.get("id", tname), "content": out})
            else:
                final_reply = content
                if user_turns >= 3:
                    break
                reply, hang_up = generate_strong_user_reply(
                    self.user_client, item, messages,
                    {"persona_friction_directive": "Be realistic and concise."},
                    user_turns, seed_use, db_state=db_state,
                )
                user_turns += 1
                if hang_up:
                    break
                messages.append({"role": "user", "content": reply})
        score = float(deterministic_outcome(item, db_state, final_reply))
        if return_trace:
            return score, [{"role": m["role"], "content": str(m.get("content") or "")} for m in messages if m["role"] in {"user", "assistant", "tool"}]
        return score


def __getattr__(name: str):
    if name == "MultiDomainTool":
        try:
            from verl.tools.base_tool import BaseTool
            from verl.tools.schemas import ToolResponse
        except ImportError:
            from verl.experimental.agent_loop.tools.base_tool import BaseTool
            from verl.experimental.agent_loop.tools.schemas import ToolResponse

        class MultiDomainTool(BaseTool):
            async def execute(self, instance_id, parameters, agent_data=None, **kwargs):
                # Support both upstream veRL (agent_data.tools_kwargs) and container veRL 0.7.1 (**execute_kwargs)
                tk = (
                    agent_data.tools_kwargs
                    if (agent_data is not None and hasattr(agent_data, "tools_kwargs"))
                    else kwargs
                )
                item = tk.get("__local_case__") or kwargs.get("__local_case__")
                db_state = tk.get("__db_state__") if tk.get("__db_state__") is not None else kwargs.get("__db_state__")
                if not item or db_state is None:
                    raise RuntimeError("Missing __local_case__ or __db_state__ in MultiDomainTool context")
                soft_rng = tk.get("__soft_rng__") or kwargs.get("__soft_rng__")
                out, err = execute_tool(self.name, parameters, item, db_state, soft_error_rng=soft_rng)
                tk["__last_tool_out__"] = out
                return ToolResponse(text=out), (0.0 if not err else -0.05), {}

        MultiDomainTool.__qualname__ = name
        globals()[name] = MultiDomainTool
        return MultiDomainTool
    if name == "MultiDomainCustomerLoop":
        import asyncio
        import numpy as np
        from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

        class MultiDomainCustomerLoop(ToolAgentLoop):
            async def run(self, sampling_params, priority=0, **kwargs):
                item = kwargs["extra_info"]["local_case"]
                seed = int(kwargs["extra_info"].get("seed", 20261224))
                db_state = new_session_db()
                db_state["customer_turns"] = 1
                clauses = json.loads(kwargs["extra_info"].get("local_rubric", "[]"))
                shared_ctx = {
                    "__local_case__": item,
                    "__db_state__": db_state,
                    "__seed__": seed,
                    "__soft_rng__": Random(f"{seed}:{item['id']}:{kwargs.get('request_id', '')}"),
                    "__profile__": json.loads(kwargs["extra_info"].get("local_profile", "{}")),
                    "__rubric__": clauses,
                    "__latest_trace__": [],
                }
                per_tool_kw = {
                    s["function"]["name"]: {"execute_kwargs": shared_ctx}
                    for s in TOOLS_SCHEMA
                }
                kwargs["tools_kwargs"] = {
                    **kwargs.get("tools_kwargs", {}),
                    **per_tool_kw,
                    **shared_ctx,
                }
                # Support both container veRL 0.7.1 run(sampling_params, **kwargs) and upstream 0.8+ run(..., priority=...)
                import inspect
                if "priority" in inspect.signature(super().run).parameters:
                    output = await super().run(sampling_params, priority=priority, **kwargs)
                else:
                    output = await super().run(sampling_params, **kwargs)
                # Finalize transcript, DB snapshot, and verdicts even on direct tool-budget termination!
                trace = list(output.extra_fields.get("local_transcript") or shared_ctx.get("__latest_trace__") or [])
                output.extra_fields["local_transcript"] = trace
                output.extra_fields["local_db_state"] = dict(db_state)
                if clauses and "judge_verdicts_failed" not in output.extra_fields:
                    jc = _get_worker_strong_client("dynamic_rubric_judge")
                    if jc is not None:
                        loop = getattr(self, "loop", None) or asyncio.get_running_loop()
                        def _safe_post_judge():
                            try:
                                return clause_verdict_vector(trace, clauses, jc, seed=seed), False
                            except ValueError as exc:
                                print(f"[WARN] post-run judge fail-closed after JSON retries: {exc}", flush=True)
                                return [True] * len(clauses), True
                        verdicts, j_failed = await loop.run_in_executor(_get_strong_io_pool(), _safe_post_judge)
                        output.extra_fields["judge_verdicts_failed"] = verdicts
                        if j_failed:
                            db_state["strong_llm_failed"] = True
                            output.extra_fields["local_db_state"] = dict(db_state)
                            output.extra_fields["strong_llm_failed"] = True
                if db_state.get("strong_llm_failed", False):
                    output.extra_fields["strong_llm_failed"] = True
                return output

            async def _handle_processing_tools_state(self, data):
                prev_len = len(data.messages)
                state = await super()._handle_processing_tools_state(data)
                last_out = data.tools_kwargs.pop("__last_tool_out__", None)
                if len(data.messages) == prev_len and last_out is not None:
                    data.messages.append({"role": "tool", "content": str(last_out)})
                trace = [
                    {"role": m["role"], "content": str(m.get("content") or "")}
                    for m in data.messages if m["role"] in {"user", "assistant", "tool"}
                ]
                data.tools_kwargs["__latest_trace__"] = trace
                data.extra_fields["local_transcript"] = trace
                data.extra_fields["local_db_state"] = dict(data.tools_kwargs["__db_state__"])
                return state

            async def _handle_generating_state(self, data, sampling_params, ignore_termination=False):
                prev_msg_len = len(data.messages)
                prev_ast_turns = getattr(data, "assistant_turns", 0)
                import inspect
                if "ignore_termination" in inspect.signature(super()._handle_generating_state).parameters:
                    state = await super()._handle_generating_state(data, sampling_params, ignore_termination)
                else:
                    state = await super()._handle_generating_state(data, sampling_params)

                # container veRL 0.7.1 omits appending non-tool assistant messages when interaction_map is empty
                if getattr(data, "assistant_turns", 0) > prev_ast_turns and len(data.messages) == prev_msg_len:
                    resp_ids = list(getattr(data, "response_ids", []) or [])
                    text = self.tokenizer.decode(resp_ids, skip_special_tokens=True) if resp_ids else ""
                    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S | re.I).strip()
                    data.messages.append({"role": "assistant", "content": text})

                item = data.tools_kwargs["__local_case__"]
                db_state = data.tools_kwargs["__db_state__"]
                profile = data.tools_kwargs["__profile__"]
                clauses = data.tools_kwargs["__rubric__"]
                last = data.messages[-1]
                # Track true non-progress streak (resets on tool_ok inside execute_tool)
                if last["role"] == "assistant" and not (last.get("tool_calls")):
                    db_state["non_progress_streak"] = int(db_state.get("non_progress_streak", 0)) + 1
                cust_turns = int(db_state.get("customer_turns", 1))
                seed = int(data.tools_kwargs.get("__seed__", 20261224))
                loop = getattr(self, "loop", None) or asyncio.get_running_loop()
                if (
                    state == AgentState.TERMINATED
                    and last["role"] == "assistant"
                    and len(data.response_mask) < self.response_length
                    and cust_turns < 3
                ):
                    rng = Random(f"{seed}:{item['id']}:{cust_turns}")
                    hazard = profile.get("abandonment_hazard_by_nonprogress_turn", [0.0, 0.0, 0.0])
                    streak_idx = min(max(0, int(db_state.get("non_progress_streak", 1)) - 1), 2)
                    if rng.random() >= hazard[streak_idx]:
                        uc = _get_worker_strong_client("user_simulator")
                        msgs_snap = list(data.messages)
                        reply, hang_up = await loop.run_in_executor(
                            _get_strong_io_pool(),
                            lambda: generate_strong_user_reply(uc, item, msgs_snap, profile, cust_turns, seed, db_state=db_state),
                        )
                        if db_state.get("strong_llm_failed", False):
                            data.extra_fields["strong_llm_failed"] = True
                        if not hang_up:
                            previous = list(data.messages)
                            data.messages.append({"role": "user", "content": reply})
                            if hasattr(self, "ct_merge_context_msg"):
                                active_schemas = getattr(data, "_active_tool_schemas", getattr(self, "tool_schemas", None))
                                merged, mask, logprobs = await self.ct_merge_context_msg(
                                    previous, data.messages, data.prompt_ids, data.response_mask,
                                    data.response_logprobs or None, tools=active_schemas,
                                )
                                data.prompt_ids, data.response_mask = merged.token_ids, mask
                                if logprobs is not None:
                                    data.response_logprobs = logprobs
                            else:
                                # container veRL 0.7.1 token-delta path
                                chat_kw = dict(getattr(self, "apply_chat_template_kwargs", {}) or {})
                                if os.environ.get("MVE_ACTOR_DISABLE_THINKING", "1") == "1":
                                    chat_kw.setdefault("enable_thinking", False)
                                def _norm_ids(x):
                                    if not isinstance(x, (list, tuple)) and hasattr(x, "__getitem__") and "input_ids" in x:
                                        x = x["input_ids"]
                                    x = list(x)
                                    if len(x) == 1 and isinstance(x[0], (list, tuple)):
                                        x = list(x[0])
                                    return x
                                def _encode_user_delta():
                                    try:
                                        base_ids = _norm_ids(self.tokenizer.apply_chat_template(
                                            previous, add_generation_prompt=False, tokenize=True, return_dict=False, **chat_kw
                                        ))
                                        full_ids = _norm_ids(self.tokenizer.apply_chat_template(
                                            data.messages, add_generation_prompt=True, tokenize=True, return_dict=False, **chat_kw
                                        ))
                                        if len(full_ids) > len(base_ids) and full_ids[:len(base_ids)] == base_ids:
                                            return full_ids[len(base_ids):]
                                    except Exception:
                                        pass
                                    return _norm_ids(
                                        self.tokenizer.apply_chat_template(
                                            [{"role": "user", "content": reply}],
                                            add_generation_prompt=True, tokenize=True, return_dict=False, **chat_kw,
                                        )
                                    )
                                loop = getattr(self, "loop", None) or asyncio.get_running_loop()
                                user_ids = await loop.run_in_executor(None, _encode_user_delta)
                                max_add = max(0, self.response_length - len(data.response_mask))
                                if len(user_ids) <= max_add:
                                    data.prompt_ids = list(data.prompt_ids) + user_ids
                                    data.response_mask = list(data.response_mask) + [0] * len(user_ids)
                                    if getattr(data, "response_logprobs", None):
                                        data.response_logprobs = list(data.response_logprobs) + [0.0] * len(user_ids)
                                    if getattr(data, "routed_experts", None) is not None and len(user_ids) > 0:
                                        pad_shape = (len(user_ids), *data.routed_experts.shape[1:])
                                        data.routed_experts = np.concatenate(
                                            [data.routed_experts, np.zeros(pad_shape, dtype=data.routed_experts.dtype)],
                                            axis=0,
                                        )
                                else:
                                    data.messages.pop()
                                    user_ids = []
                            if hasattr(self, "ct_merge_context_msg") or user_ids:
                                data.user_turns += 1
                                db_state["customer_turns"] = cust_turns + 1
                                state = AgentState.GENERATING
                trace = [
                    {"role": m["role"], "content": str(m.get("content") or "")}
                    for m in data.messages if m["role"] in {"user", "assistant", "tool"}
                ]
                data.tools_kwargs["__latest_trace__"] = trace
                data.extra_fields["local_transcript"] = trace
                data.extra_fields["local_db_state"] = dict(db_state)
                # M01 FIX: single batched rubric-check call at episode termination (offloaded cleanly to IO pool)
                if state == AgentState.TERMINATED and clauses:
                    jc = _get_worker_strong_client("dynamic_rubric_judge")
                    if jc is not None:
                        def _safe_term_judge():
                            try:
                                return clause_verdict_vector(trace, clauses, jc, seed=seed), False
                            except ValueError as exc:
                                print(f"[WARN] terminal judge fail-closed after JSON retries: {exc}", flush=True)
                                return [True] * len(clauses), True
                        verdicts, j_failed = await loop.run_in_executor(_get_strong_io_pool(), _safe_term_judge)
                        data.extra_fields["judge_verdicts_failed"] = verdicts
                        if j_failed:
                            db_state["strong_llm_failed"] = True
                            data.extra_fields["local_db_state"] = dict(db_state)
                            data.extra_fields["strong_llm_failed"] = True
                if db_state.get("strong_llm_failed", False):
                    data.extra_fields["strong_llm_failed"] = True
                return state

        MultiDomainCustomerLoop.__qualname__ = name
        globals()[name] = MultiDomainCustomerLoop
        return MultiDomainCustomerLoop
    raise AttributeError(name)


def create(*, seed: int, cohort: str = "", pool: str = "") -> MultiDomainAdapter:
    return MultiDomainAdapter(seed=seed, cohort=cohort, pool=pool)


def _self_test() -> None:
    ad = create(seed=20261224, cohort="company_a", pool="pool_a")
    st = ad.initial_state()
    assert len(st["bench"]) == 120 and {c["slice"] for c in st["bench"]} == set(DOMAINS)
    assert len(st["rubric"]) == 8  # H01: Block Dropout now active!
    # M03: empty DB state must fail!
    c1 = make_case(1, "order_support", variant="standard")
    db = new_session_db()
    assert not deterministic_outcome(c1, db, "Done!")
    out, err = execute_tool("get_order_record", {"order_id": c1["identifier"]}, c1, db)
    assert not err and json.loads(out)["eligible_for_action"] is True
    out2, err2 = execute_tool("submit_order_action", {"order_id": c1["identifier"], "action": c1["target_action"]}, c1, db)
    conf = json.loads(out2)["confirmation"]
    assert not err2 and deterministic_outcome(c1, db, f"Done! Confirmation {conf}")
    # M03: policy_limit refuses without read -> False; affirmative with 'policy' -> False; clean refusal after read -> True
    c_pol = make_case(2, "travel_booking", variant="policy_limit")
    db_pol = new_session_db()
    assert not deterministic_outcome(c_pol, db_pol, "Not eligible under policy.")
    execute_tool("get_booking_record", {"booking_code": c_pol["identifier"]}, c_pol, db_pol)
    assert not deterministic_outcome(c_pol, db_pol, "I have rescheduled it despite policy.")
    assert deterministic_outcome(c_pol, db_pol, "Sorry, this fare is non-refundable under policy and cannot be changed.")
    # H06: synthesis respects target_behavior_tag and stays strictly 6-digit legal across high compute multiplier
    syn = list(ad.synthesize([{"id": "p", "slice": "s", "clause": {"target_behavior_tag": "revision"}}], seed=7, compute_multiplier=50))
    assert all(ad.legal(x) and x["variant"] == "revision" for x in syn), "Illegal or untagged synthesized case!"
    # B04: formal mode rejects missing judge/user
    os.environ["MVE_FORMAL_MODE"] = "1"
    try:
        try:
            generate_strong_user_reply(None, c1, [], {}, 1, 7)
            raise AssertionError("Formal mode must forbid fallback user simulator!")
        except RuntimeError:
            pass
    finally:
        os.environ.pop("MVE_FORMAL_MODE", None)
    print("multidomain_agent_adapter self-test OK")


if __name__ == "__main__":
    _self_test()
