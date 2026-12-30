"""Pre-drawn fixed-anchor counterfactual exit probe for CM-VoC-RL v3.

Stopping-action-consistent control variate rule (fixes Round-D4 Audit P0.1):
- Draw fixed anchor ell strictly BEFORE generation from (seed, prompt_id, rollout_tag).
- Probe whenever len(thinking_ids) >= anchor (INCLUDING exact stop len(thinking_ids) == anchor!).
- Apply the F_ell-measurable baseline b_ell = y_hat(ell) - lambda * ell UNIFORMLY to BOTH
  the stopping action (</think> at t = thinking_start + ell) AND every continuation token
  (t >= thinking_start + ell).
Note: Forced-exit accuracy y_hat(ell) is an F_ell-measurable control variate (NOT claimed to be
the exact conditional expectation / Rao-Blackwellized estimator). Variance reduction is measured
empirically rather than assumed.
"""
from dataclasses import dataclass
import asyncio
import hashlib
import inspect
from uuid import uuid4

FORCED_EXIT = "</think>\nConsidering the limited time, the final answer is \\boxed{"
ANSWER_TOKENS = 32
DEFAULT_ANCHORS = (256, 512, 1024, 2048, 4096)
DYADIC_ANCHORS_V4 = (64, 128, 256, 512, 1024, 2048, 4096)


@dataclass(frozen=True)
class Probe:
    length: int
    correct: bool
    answer_tokens: int


def choose_independent_anchor(anchors, seed: int, request_tag: str) -> int:
    """Deterministically draw a fixed anchor ell strictly independent of generation outcome/length."""
    ordered = tuple(sorted({int(a) for a in anchors}))
    if not ordered or ordered[0] <= 0:
        raise ValueError("Anchors must be a nonempty sequence of positive integers")
    digest = hashlib.sha256(f"cm_voc_anchor_v3:{seed}:{request_tag}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:8], "big") % len(ordered)
    return ordered[idx]


def cutoff_points(length: int, quantiles) -> tuple[int, int]:
    """Legacy v1 two-quantile helper retained only for diagnostics."""
    from math import floor

    if length < 0 or len(quantiles) != 2 or not 0 < quantiles[0] < quantiles[1] < 1:
        raise ValueError("Expected a nonnegative length and two increasing interior quantiles")
    points = tuple(floor(length * q) for q in quantiles)
    return points if points[0] < points[1] else ()


def marginal_voc(probes) -> float:
    """Finite-difference VoC estimate between two ordered probe points."""
    if len(probes) != 2 or probes[0].length >= probes[1].length:
        raise ValueError("VoC needs two distinct ordered cutoffs")
    left, right = probes
    return (int(right.correct) - int(left.correct)) / (right.length - left.length)


async def probe_single_anchor(
    generate, tokenizer, prompt_ids, thinking_ids, score, anchor: int, priority: int = 0,
    answer_tokens: int = ANSWER_TOKENS, request_id: str | None = None,
) -> Probe | None:
    """Run one greedy forced-exit continuation at fixed anchor ell when len(thinking_ids) >= ell.

    The inclusive >= condition is mandatory so stopping exactly at ell (</think>) shares the exact
    same F_ell-measurable baseline as continuing past ell (fixes Audit P0.1).
    """
    if anchor <= 0 or len(thinking_ids) < anchor:
        return None
    forced = tokenizer.encode(FORCED_EXIT, add_special_tokens=False)
    gen_kwargs = {
        "request_id": request_id or uuid4().hex,
        "prompt_ids": [*prompt_ids, *thinking_ids[:anchor], *forced],
        "sampling_params": {"temperature": 0.0, "max_new_tokens": int(answer_tokens)},
    }
    try:
        if "priority" in inspect.signature(generate).parameters:
            gen_kwargs["priority"] = priority
    except (TypeError, ValueError):
        pass
    answer = await generate(**gen_kwargs)
    text = tokenizer.decode(answer.token_ids, skip_special_tokens=True)
    return Probe(int(anchor), bool(score(FORCED_EXIT + text)), len(answer.token_ids))


async def probe_progressive_anchors(
    generate,
    tokenizer,
    prompt_ids,
    thinking_ids,
    score,
    anchors=DYADIC_ANCHORS_V4,
    priority: int = 0,
    answer_tokens: int = ANSWER_TOKENS,
) -> list[Probe]:
    """Concurrently probe all reached fixed anchors ell <= len(thinking_ids) (CM-VoC-RL v4).

    Uses the inclusive >= condition on every pre-fixed anchor ell so exact stop (</think> at
    len(thinking_ids) == ell) shares the exact same F_{t-1}-measurable baseline as continuation
    past ell, and slices thinking_ids[:ell] so each probe depends strictly on the prefix up to ell.
    """
    ordered = tuple(sorted({int(a) for a in anchors}))
    if not ordered or ordered[0] <= 0:
        raise ValueError("Anchors must be a nonempty sequence of positive integers")
    reached = [a for a in ordered if len(thinking_ids) >= a]
    if not reached:
        return []
    results = await asyncio.gather(
        *(
            probe_single_anchor(
                generate,
                tokenizer,
                prompt_ids,
                thinking_ids,
                score,
                a,
                priority=priority,
                answer_tokens=answer_tokens,
            )
            for a in reached
        )
    )
    return [p for p in results if p is not None]
