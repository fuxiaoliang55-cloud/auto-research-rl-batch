"""Process-isolated Math-Verify scorer safe for thread pools and asyncio event loops.

Fixes Round-D4 Audit P0.3: math_verify uses Unix signal.alarm() timeouts, which raise inside
ThreadPoolExecutor/asyncio worker threads. Matches verl's own ProcessPoolExecutor('spawn') pattern
(third_party/verl/verl/experimental/reward_loop/reward_score/math_verify.py).
"""
import multiprocessing
import re
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

_POOL = None
_POOL_LOCK = threading.Lock()


def _get_pool() -> ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"))
    return _POOL


def _last_boxed(text: str) -> str | None:
    ans = None
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if not depth:
                ans = text[start:end]
                break
    return ans


def _verify_in_subprocess(text: str, gold: str) -> bool:
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse

    gold_targets = (LatexExtractionConfig(),)
    pred_targets = (ExprExtractionConfig(), LatexExtractionConfig())
    expected = parse(gold, gold_targets)
    answer = parse(text, pred_targets)
    if not expected or not answer:
        return False
    return any(verify(g, p) for g in expected for p in answer)


def score_answer_safe(
    text: str,
    reference: str,
    timeout: float = 15.0,
    require_close: bool = True,
    has_closing_tag: bool | None = None,
) -> bool:
    """Fast exact boxed check with spawn-subprocess Math-Verify fallback.

    If require_close=True, unfinished traces without a closing </think> tag return False
    (prevents awarding credit to \\boxed{42} or \\boxed{INSUFFICIENT} inside incomplete thinking).
    """
    closed = (has_closing_tag if has_closing_tag is not None else ("</think>" in text))
    if require_close and not closed:
        return False
    tail = text.split("</think>", 1)[-1] if "</think>" in text else text
    gold = str(reference).strip()
    pred_box = _last_boxed(tail)
    if pred_box is None:
        return False
    gold_box = _last_boxed(gold)
    if gold_box is None:
        gold_box = gold.rsplit("####", 1)[-1].strip()
    clean = lambda s: re.sub(r"\s|\\left|\\right", "", s)
    if clean(pred_box) == clean(gold_box):
        return True
    if clean(gold_box) == "INSUFFICIENT" or "INSUFFICIENT" in clean(gold_box):
        return False
    wrapped_pred = rf"\boxed{{{pred_box}}}"
    wrapped_gold = rf"\boxed{{{gold_box}}}"
    try:
        future = _get_pool().submit(_verify_in_subprocess, wrapped_pred, wrapped_gold)
        return bool(future.result(timeout=timeout))
    except FuturesTimeoutError:
        return False
    except (ImportError, ModuleNotFoundError):
        raise
    except Exception:
        return False
