"""Extract prediction-reality residuals and cluster them into open behavioral failure patterns.

Preserves supporting_trace_ids and observed weak-failure summaries so downstream task synthesis
is genuinely conditioned on the mined residual evidence (not cycling blindly over domains).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any


def weak_failure(record: dict[str, Any]) -> bool:
    return bool(record["user_abandoned"] or record["tool_error_count"] or record["post_session_thumbs_down"])


def transcript_id(transcript: list[dict[str, Any]]) -> str:
    raw = json.dumps(transcript, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def features(transcript: list[dict[str, Any]]) -> dict[str, int]:
    """Observable structural telemetry (diagnostics, user-agent stats & unit tests)."""
    user = [turn["content"].casefold() for turn in transcript if turn["role"] == "user"]
    assistant = [turn["content"].casefold() for turn in transcript if turn["role"] == "assistant"]
    tool = [turn["content"] for turn in transcript if turn["role"] == "tool"]
    questions = [text.strip() for text in assistant if "?" in text]
    repeats = len(questions) - len(set(questions))
    return {
        "repeated_questions": repeats,
        "tool_errors": tool.count("tool_error"),
        "assistant_turns": len(assistant),
        "user_revisions": sum(
            bool(re.search(r"\b(?:actually|instead|changed my mind|update|correction)\b", s))
            for s in user[1:]
        ),
        "no_tool_before_third_turn": int(
            len(assistant) >= 3 and not any(row["role"] == "tool" for row in transcript[:5])
        ),
        "missing_reference": int(bool(user) and not re.search(r"\d{3,}|<redacted>", user[0])),
    }


def _format_transcript(transcript: list[dict[str, Any]], max_chars: int = 1600) -> str:
    lines = []
    for i, turn in enumerate(transcript):
        role = str(turn.get("role", "")).upper()
        content = str(turn.get("content", "")).replace("\n", " ").strip()
        lines.append(f"[{i}] {role}: {content[:320]}")
    return "\n".join(lines)[:max_chars]


def mine(records: list[dict[str, Any]], scores: list[float], min_reward: float) -> list[dict[str, Any]]:
    """Structural residual grouping fallback (used only in CPU unit tests, never formal GPU runs)."""
    residuals = defaultdict(list)
    for record, score in zip(records, scores, strict=True):
        if not 0 <= score <= 1:
            raise ValueError("Offline predicted reward must be in [0, 1]")
        if score < min_reward or not weak_failure(record):
            continue
        transcript = record["transcript"]
        observed = features(transcript)
        for name, value in observed.items():
            if value > 0:
                residuals[name].append({"trace_id": transcript_id(transcript), "value": value})
    return [
        {
            "feature": name,
            "residuals": evidence,
            "supporting_trace_ids": [e["trace_id"] for e in evidence],
            "mode": "structural_fallback",
        }
        for name, evidence in sorted(residuals.items(), key=lambda item: (-len(item[1]), item[0]))
    ]


_MINER_SYSTEM_PROMPT = (
    "You are an impartial quality-assurance analyst auditing multi-turn customer support transcripts. "
    "Compare RESIDUAL_FAILURES (sessions our current offline evaluator wrongly scored high, yet observable "
    "user/system outcomes failed) against CLEAN_SUCCESSES (sessions with zero observable failure signals). "
    "Identify concrete, generalizable ASSISTANT behavioral failures or mishandled interaction patterns "
    "that distinguish RESIDUAL_FAILURES from CLEAN_SUCCESSES. "
    "Do NOT rely on surface politeness, response length, or trivial formatting. "
    "Output ONLY a JSON object of the form:\n"
    '{"clauses": [{"id": "short_snake_id", "name": "Short Title", '
    '"semantic_block": "concise_theme_cluster", '
    '"target_behavior_tag": "clarification|revision|retry_recovery|conciseness|boundary_refusal|general", '
    '"binary_question": "Does the assistant exhibit <specific observable failure>? Answer true if failure occurred, false otherwise.", '
    '"description": "1 sentence explaining root cause", '
    '"evidence_indices": [0, 2]}]}'
)


def mine_semantic_residuals(
    records: list[dict[str, Any]],
    scores: list[float],
    min_reward: float,
    strong_judge: Any,
    *,
    max_residuals: int = 12,
    max_clean: int = 8,
    max_clauses: int = 5,
    seed: int = 20261224,
) -> list[dict[str, Any]]:
    """Open-ended semantic residual mining powered by a verified stronger local LLM (e.g., Qwen3-32B)."""
    if strong_judge is None:
        raise ValueError("Semantic residual mining requires a verified strong local judge LLM")
    residuals, clean = [], []
    for idx, (record, score) in enumerate(zip(records, scores, strict=True)):
        if not 0 <= score <= 1:
            raise ValueError("Offline predicted reward must be in [0, 1]")
        if score >= min_reward and weak_failure(record):
            residuals.append((idx, score, record))
        elif not weak_failure(record):
            clean.append((idx, score, record))
    if not residuals:
        return []
    residuals.sort(key=lambda x: (-x[1], transcript_id(x[2]["transcript"])))
    clean.sort(key=lambda x: transcript_id(x[2]["transcript"]))
    selected_res = residuals[:max_residuals]
    selected_clean = clean[:max_clean]

    res_block = "\n\n".join(
        f"--- RESIDUAL_FAILURE #{k} (offline_pred={s:.2f}, abandoned={r['user_abandoned']}, "
        f"tool_errors={r['tool_error_count']}, thumbs_down={r['post_session_thumbs_down']}) ---\n"
        f"{_format_transcript(r['transcript'])}"
        for k, (_, s, r) in enumerate(selected_res)
    )
    clean_block = "\n\n".join(
        f"--- CLEAN_SUCCESS #{k} ---\n{_format_transcript(r['transcript'])}"
        for k, (_, _, r) in enumerate(selected_clean)
    )
    user_prompt = (
        f"Propose up to {max_clauses} distinct, falsifiable CheckEval-style binary failure clauses "
        f"(true = assistant failure / mishandled turn present; false = absent).\n\n"
        f"=== RESIDUAL_FAILURES ({len(selected_res)} shown of {len(residuals)}) ===\n{res_block}\n\n"
        f"=== CLEAN_SUCCESSES ({len(selected_clean)} shown of {len(clean)}) ===\n{clean_block}"
    )
    def _validate_clauses(p: dict[str, Any]) -> None:
        cl = p.get("clauses")
        if not isinstance(cl, list) or any(not isinstance(x, dict) for x in cl):
            raise ValueError("Expected 'clauses' to be a JSON list of clause dicts")
        for c in cl:
            ev = c.get("evidence_indices")
            if ev is not None and not isinstance(ev, list):
                raise ValueError("Field 'evidence_indices' must be a list of integers when present")

    payload = strong_judge.chat_json(
        [{"role": "system", "content": _MINER_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=1536,
        seed=seed,
        validator=_validate_clauses,
    )
    raw_clauses = payload.get("clauses") or []
    patterns = []
    for item in raw_clauses[:max_clauses]:
        cid = re.sub(r"[^a-z0-9_]+", "_", str(item.get("id") or item.get("name") or "clause").lower()).strip("_")[:48]
        question = str(item.get("binary_question") or "").strip()
        block = re.sub(r"[^a-z0-9_]+", "_", str(item.get("semantic_block") or cid).lower()).strip("_")[:32]
        tag = str(item.get("target_behavior_tag") or "general").strip().lower()
        if tag not in {"clarification", "revision", "retry_recovery", "conciseness", "boundary_refusal", "general"}:
            tag = "general"
        if not cid or not question:
            continue
        raw_ev = item.get("evidence_indices")
        ev_list = raw_ev if isinstance(raw_ev, list) else []
        ev_idxs = [
            int(i) for i in ev_list
            if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(selected_res)
        ]
        ev_records = [selected_res[i][2] for i in ev_idxs] or [x[2] for x in selected_res[:2]]
        ev_ids = [transcript_id(r["transcript"]) for r in ev_records]
        patterns.append({
            "kind": "semantic",
            "feature": cid,
            "name": str(item.get("name") or cid)[:80],
            "semantic_block": block or cid,
            "target_behavior_tag": tag,
            "binary_question": question,
            "description": str(item.get("description") or "")[:300],
            "protected": False,
            "mode": "semantic_strong_llm",
            "supporting_trace_ids": ev_ids,
            "residuals": [{"trace_id": tid, "value": 1} for tid in ev_ids],
        })
    return patterns
