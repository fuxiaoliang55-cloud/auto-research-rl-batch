"""Fit a strictly schema-blinded, friction-matched User-Agent profile from weak rollback observations.

Hardened post-6.3-Astra audit:
- Tracks true consecutive non-progress streak (resets on tool_ok, increments on assistant turn without progress).
- Sanitizes ALL customer-visible text (including assistant history!) to prevent internal tool/schema leakage.
"""
from __future__ import annotations

import re
from statistics import mean
from typing import Any

from modules.pattern_miner import _format_transcript, features

_SCHEMA_LEAK_RE = re.compile(
    r"(?:tool_call|function_call|json_schema|parameters|api_key|endpoint|sql|db_state|"
    r"select\s+\*|update\s+\w+\s+set|get_\w+\(|lookup\(|modify_\w+\(|cancel_\w+\(|reset_\w+\(|"
    r"open_network_reset|submit_order_action|submit_booking_change|"
    r"\{[^{}]*\"type\"\s*:\s*\"object\"[^{}]*\})",
    flags=re.I,
)


def sanitize_schema_blinded_text(text: str, forbidden_tokens: tuple[str, ...] = ()) -> str:
    cleaned = _SCHEMA_LEAK_RE.sub("[redacted-internal]", str(text or ""))
    for tok in forbidden_tokens:
        if tok:
            cleaned = re.sub(re.escape(tok), "[redacted-tool]", cleaned, flags=re.I)
    return cleaned.strip()[:600]


def sanitize_customer_history(messages: list[dict[str, Any]], forbidden_tokens: tuple[str, ...] = ()) -> str:
    """Render user/assistant history for the simulated user with EVERY internal tool/schema token stripped."""
    lines = []
    for m in messages[-8:]:
        role = m.get("role")
        if role in {"user", "assistant"}:
            safe = sanitize_schema_blinded_text(str(m.get("content") or "")[:300], forbidden_tokens)
            lines.append(f"{role.upper()}: {safe}")
    return "\n".join(lines)


def assert_schema_blinded(profile: dict[str, Any], forbidden_tokens: tuple[str, ...] = ()) -> None:
    directive = str(profile.get("persona_friction_directive") or "")
    if _SCHEMA_LEAK_RE.search(directive):
        raise ValueError(f"Schema leak detected in User-Agent profile directive: {directive!r}")
    low = directive.lower()
    for tok in forbidden_tokens:
        if tok and tok.lower() in low:
            raise ValueError(f"Forbidden tool/schema token {tok!r} leaked into User-Agent profile")


def calibrate(
    records: list[dict[str, Any]],
    *,
    strong_judge: Any = None,
    forbidden_tokens: tuple[str, ...] = (),
    seed: int = 20261224,
) -> dict[str, Any]:
    if not records:
        raise ValueError("User-agent calibration needs observable sessions")
    observed = [features(record["transcript"]) for record in records]
    exposures = [0] * 3
    abandoned = [0] * 3
    tool_err_sessions = 0
    for record in records:
        if record.get("tool_error_count", 0) > 0:
            tool_err_sessions += 1
        no_progress = 0
        last_exposure = None
        for turn in record["transcript"]:
            if turn["role"] == "tool" and turn["content"] == "tool_ok":
                no_progress = 0
                last_exposure = None
            elif turn["role"] == "assistant":
                no_progress += 1
                last_exposure = min(no_progress, 3) - 1
                exposures[last_exposure] += 1
        if record["user_abandoned"] and last_exposure is not None:
            abandoned[last_exposure] += 1

    ambiguous_cnt = 0
    for r, obs in zip(records, observed):
        user_turns = [t["content"] for t in r["transcript"] if t["role"] == "user"]
        first_u = user_turns[0] if user_turns else ""
        if obs["missing_reference"] or len(first_u.split()) <= 8:
            ambiguous_cnt += 1

    profile: dict[str, Any] = {
        "missing_reference_rate": mean(x["missing_reference"] for x in observed),
        "intent_revision_rate": mean(x["user_revisions"] > 0 for x in observed),
        "colloquial_ambiguity_rate": ambiguous_cnt / len(records),
        "transient_tool_error_rate": tool_err_sessions / len(records),
        "mean_assistant_turns": mean(x["assistant_turns"] for x in observed),
        "abandonment_hazard_by_nonprogress_turn": [
            losses / n if n else 0.0 for losses, n in zip(abandoned, exposures, strict=True)
        ],
        "persona_friction_directive": (
            "Speak naturally as a busy customer who does NOT know internal tools or system schemas. "
            "Do not volunteer exact IDs unless politely asked. If the assistant repeats questions or stalls "
            "without making progress, express impatience and end the chat."
        ),
        "calibration_mode": "statistical_only",
    }

    if strong_judge is not None:
        fail_examples = [r for r in records if r["user_abandoned"] or r["post_session_thumbs_down"]][:6]
        if fail_examples:
            snippet = "\n\n".join(
                f"--- USER_TRACE #{i} (abandoned={r['user_abandoned']}) ---\n"
                f"{sanitize_schema_blinded_text(_format_transcript(r['transcript'], max_chars=700), forbidden_tokens)}"
                for i, r in enumerate(fail_examples)
            )
            def _validate_directive(p: dict[str, Any]) -> None:
                if not isinstance(p.get("directive"), str) or not p["directive"].strip():
                    raise ValueError("Expected non-empty string field 'directive'")

            payload = strong_judge.chat_json(
                [
                    {
                        "role": "system",
                        "content": (
                            "Summarize realistic USER behavior patterns (patience level, speaking style, vagueness, "
                            "mid-conversation changes) observed below into ONE short simulator directive (max 80 words). "
                            "NEVER mention backend APIs, tool names, databases, or system schemas. "
                            'Output JSON: {"directive": "..."}'
                        ),
                    },
                    {"role": "user", "content": snippet},
                ],
                temperature=0.0,
                max_tokens=200,
                seed=seed,
                validator=_validate_directive,
            )
            directive = sanitize_schema_blinded_text(str(payload.get("directive") or ""), forbidden_tokens)
            if directive:
                profile["persona_friction_directive"] = directive
                profile["calibration_mode"] = "statistical_plus_strong_llm"

    assert_schema_blinded(profile, forbidden_tokens)
    return profile


def _self_test() -> None:
    sample = [
        {
            "transcript": [
                {"role": "user", "content": "Help me check my item please"},
                {"role": "assistant", "content": "Can you share your ID?"},
                {"role": "user", "content": "Actually I changed my mind"},
                {"role": "assistant", "content": "Can you share your ID?"},
            ],
            "user_abandoned": True,
            "tool_error_count": 1,
            "post_session_thumbs_down": False,
        }
    ]
    p = calibrate(sample)
    assert p["missing_reference_rate"] == 1.0 and p["intent_revision_rate"] == 1.0
    assert p["transient_tool_error_rate"] == 1.0
    hist = sanitize_customer_history([{"role": "assistant", "content": "Calling get_order_record() on db_state"}], ("get_order_record",))
    assert "get_order_record" not in hist and "db_state" not in hist, hist
    assert_schema_blinded(p, forbidden_tokens=("lookup_order",))
    print("user_agent_calibrator self-test OK")


if __name__ == "__main__":
    _self_test()
