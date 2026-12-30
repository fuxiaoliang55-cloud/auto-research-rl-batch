"""Local-only strongly asymmetric LLM client for User-Agent simulation and Dynamic Rubric judging.

Hard invariants enforced (zero fail-open in formal mode):
1. ZERO external commercial API endpoints (loopback 127.0.0.1 / localhost / ::1 only).
2. Strict capability asymmetry: judge & user-simulator models MUST be >= 4.0x larger than
   the trained Actor model; unknown/unparseable parameter counts are REJECTED by default.
3. Live server identity verification (`GET /v1/models`) prevents alias spoofing.
4. Strict typed JSON boolean parsing (`parse_strict_bool`) rejects string "false" and missing keys.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
_FORBIDDEN_ENDPOINT_TOKENS = (
    "dashscope",
    "aliyuncs.com",
    "openai.com",
    "anthropic.com",
    "generativelanguage.googleapis.com",
    "azure.com",
    "deepseek.com",
    "moonshot.cn",
    "openrouter.ai",
)
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")
_ACTIVE_MOE_RE = re.compile(r"[aA](\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")


def parse_model_scale_b(model_id: str) -> float | None:
    """Parse total parameter count in billions from a model slug or local config.json path."""
    path = Path(str(model_id))
    cfg = path / "config.json"
    if cfg.is_file():
        # Attempt name first, fallback to checking parent name only (no guessing from hidden_size alone)
        model_name = path.name
    else:
        model_name = os.path.basename(str(model_id).rstrip("/")) or str(model_id)
    cleaned = _ACTIVE_MOE_RE.sub("", model_name)
    matches = [float(m.group(1)) for m in _SIZE_RE.finditer(cleaned)]
    if not matches:
        matches = [float(m.group(1)) for m in _SIZE_RE.finditer(str(model_id))]
    return max(matches) if matches else None


def parse_strict_bool(payload: dict[str, Any], key: str) -> bool:
    """Strictly extract a JSON boolean field; reject missing keys, strings ('false'), or ints."""
    if not isinstance(payload, dict) or key not in payload:
        raise ValueError(f"Missing required boolean field {key!r} in JSON payload: {payload!r}")
    val = payload[key]
    if type(val) is not bool:
        raise ValueError(f"Field {key!r} must be a strict JSON boolean, got {type(val).__name__}: {val!r}")
    return val


def assert_local_endpoint(api_base: str) -> None:
    """Reject any non-loopback or commercial external API endpoint."""
    lower = str(api_base or "").lower()
    if any(tok in lower for tok in _FORBIDDEN_ENDPOINT_TOKENS):
        raise ValueError(f"External commercial API endpoint forbidden in zero-API protocol: {api_base}")
    parsed = urlparse(api_base)
    if parsed.scheme not in {"http", "https"} or (parsed.hostname or "").lower() not in _ALLOWED_HOSTS:
        raise ValueError(
            f"Only local loopback SGLang endpoints ({sorted(_ALLOWED_HOSTS)}) are allowed; got {api_base!r}"
        )


def assert_capability_asymmetry(
    actor_model: str,
    strong_model: str,
    role: str,
    min_param_ratio: float = 4.0,
    *,
    allow_unknown_scale: bool = False,
) -> dict[str, Any]:
    """Enforce strict capability gap: strong_model >= min_param_ratio * actor_model (default 4.0x)."""
    actor_norm = os.path.basename(str(actor_model).rstrip("/")).lower()
    strong_norm = os.path.basename(str(strong_model).rstrip("/")).lower()
    if not actor_norm or not strong_norm:
        raise ValueError(f"Missing model identifier for {role}: actor={actor_model!r}, strong={strong_model!r}")
    if actor_norm == strong_norm or str(actor_model).rstrip("/") == str(strong_model).rstrip("/"):
        raise ValueError(
            f"Capability asymmetry violation for {role}: actor ({actor_model}) == {role} ({strong_model})"
        )
    actor_b = parse_model_scale_b(actor_model)
    strong_b = parse_model_scale_b(strong_model)
    if (actor_b is None or strong_b is None or actor_b <= 0) and not allow_unknown_scale:
        raise ValueError(
            f"Capability asymmetry cannot be verified for {role}: unparseable model scale "
            f"(actor={actor_model!r} -> {actor_b}, strong={strong_model!r} -> {strong_b})"
        )
    ratio = (strong_b / actor_b) if (actor_b and strong_b) else None
    if ratio is not None and ratio + 1e-6 < min_param_ratio:
        raise ValueError(
            f"Capability asymmetry violation for {role}: {strong_model} ({strong_b}B) is only "
            f"{ratio:.2f}x larger than actor {actor_model} ({actor_b}B); require >= {min_param_ratio:.1f}x"
        )
    return {
        "role": role,
        "actor_model": actor_model,
        "strong_model": strong_model,
        "actor_params_b": actor_b,
        "strong_params_b": strong_b,
        "param_ratio": ratio,
    }


def _query_native_model_path(api_base: str, timeout_sec: float = 5.0) -> str:
    base = api_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    for suffix in ("/get_model_info", "/model_info"):
        try:
            with urlopen(f"{base}{suffix}", timeout=timeout_sec) as resp:
                payload = json.load(resp)
            if isinstance(payload, dict) and payload.get("model_path"):
                return str(payload["model_path"]).strip()
        except Exception:
            continue
    return ""


def verify_server_identity(
    api_base: str,
    expected_model: str,
    served_name: str,
    timeout_sec: float = 5.0,
    *,
    require_root: bool = False,
) -> dict[str, Any]:
    """Query loopback /v1/models + SGLang /get_model_info to confirm true served weights match expected_model."""
    assert_local_endpoint(api_base)
    url = f"{api_base.rstrip('/')}/models"
    with urlopen(url, timeout=timeout_sec) as resp:
        data = json.load(resp)
    entries = data.get("data") or []
    if not entries:
        raise RuntimeError(f"Server at {url} reported zero served models")
    expected_norm = os.path.basename(str(expected_model).rstrip("/")).lower()
    matched = None
    for entry in entries:
        eid = str(entry.get("id", ""))
        root = str(entry.get("root", "")).strip()
        if eid == served_name or eid.lower() == expected_norm:
            # SGLang 0.5.6 sets /v1/models root = served_model_name; resolve canonical weights via /get_model_info
            canonical = _query_native_model_path(api_base, timeout_sec=timeout_sec)
            if not canonical and root and root != served_name:
                canonical = root
            if require_root and not canonical:
                raise ValueError(
                    f"Server at {url} omitted canonical model_path (root={root!r}); cannot verify weights for {expected_model!r}"
                )
            if canonical:
                got_norm = os.path.basename(canonical.rstrip("/")).lower()
                if got_norm != expected_norm:
                    raise ValueError(
                        f"Served model path mismatch at {url}: model_path={canonical!r} ({got_norm!r}), expected={expected_norm!r}"
                    )
            matched = dict(entry, verified_model_path=canonical or root)
            break
    if matched is None:
        raise ValueError(f"Expected served model {served_name!r}/{expected_model!r} not found in {entries!r}")
    return matched


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.S | re.I)


def strip_thinking_blocks(raw_text: str) -> str:
    """Strip both closed <think>...</think> blocks and any truncated trailing <think>... segment."""
    return _THINK_RE.sub("", str(raw_text or "")).strip()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (handles ```json fences, Qwen3 <think> tags, and stray braces)."""
    text = strip_thinking_blocks(raw_text)
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                candidates.append(obj)
                pos = end_idx
                continue
        except json.JSONDecodeError:
            pass
        pos = idx + 1
    if candidates:
        return candidates[-1]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Could not extract JSON object from response: {text[:240]!r}")


@dataclass
class UsageLedger:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, usage: dict[str, Any] | None, *, error: bool = False) -> None:
        with self._lock:
            self.calls += 1
            if error:
                self.errors += 1
            if usage:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "errors": self.errors,
            }


class LocalStrongLLMClient:
    """Thread-safe OpenAI-compatible client targeting a verified local SGLang server hosting a strong model."""

    def __init__(
        self,
        *,
        api_base: str,
        model_name: str,
        actor_model: str,
        role: str,
        served_name: str | None = None,
        min_param_ratio: float = 4.0,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        disable_thinking: bool = True,
        verify_live_identity: bool = False,
    ) -> None:
        assert_local_endpoint(api_base)
        self.asymmetry_report = assert_capability_asymmetry(
            actor_model=actor_model,
            strong_model=model_name,
            role=role,
            min_param_ratio=min_param_ratio,
        )
        self.api_base = api_base.rstrip("/")
        self.model_name = model_name
        self.served_name = served_name or os.environ.get("MVE_STRONG_SERVED_NAME", "mve-strong")
        self.role = role
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking
        self._chat_template_kwargs_supported = True
        self._response_format_supported = True
        self.usage = UsageLedger()
        if verify_live_identity:
            self.verified_identity = verify_server_identity(
                self.api_base, self.model_name, self.served_name, require_root=True
            )
        else:
            self.verified_identity = None

    @staticmethod
    def _with_no_think_hint(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = [dict(m) for m in messages]
        for idx in range(len(out) - 1, -1, -1):
            if out[idx].get("role") in {"user", "system"} and isinstance(out[idx].get("content"), str):
                if "/no_think" not in out[idx]["content"]:
                    out[idx]["content"] = out[idx]["content"].rstrip() + " /no_think"
                break
        return out

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 20261224,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.api_base}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            use_ct_kw = self.disable_thinking and self._chat_template_kwargs_supported
            use_rf = (response_format is not None) and (not tools) and self._response_format_supported
            req_messages = (
                self._with_no_think_hint(messages)
                if (self.disable_thinking and not use_ct_kw)
                else messages
            )
            payload: dict[str, Any] = {
                "model": self.served_name,
                "messages": req_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if seed is not None:
                payload["seed"] = int(seed)
            if tools:
                payload["tools"] = tools
            if use_rf:
                payload["response_format"] = response_format
            if use_ct_kw:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            body = json.dumps(payload).encode("utf-8")
            req = Request(url, data=body, headers={"Content-Type": "application/json"})
            try:
                with urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.load(resp)
                self.usage.record(data.get("usage"))
                msg = data["choices"][0]["message"]
                content = strip_thinking_blocks(str(msg.get("content") or ""))
                return {**msg, "content": content}
            except HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:1000]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {exc.code} {exc.reason}: {err_body}")
                self.usage.record(None, error=True)
                if exc.code in (400, 422) and use_ct_kw and "chat_template_kwargs" in err_body:
                    self._chat_template_kwargs_supported = False
                    continue
                if exc.code in (400, 422) and use_rf and ("response_format" in err_body or "grammar" in err_body):
                    self._response_format_supported = False
                    continue
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
            except (URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
                last_err = exc
                self.usage.record(None, error=True)
                if attempt + 1 < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"LocalStrongLLMClient({self.role}) failed after {self.max_retries} attempts: {last_err}")

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 20261224,
        validator: Any = None,
    ) -> dict[str, Any]:
        last_err: Exception | None = None
        cur_messages = list(messages)
        for attempt in range(5):
            eff_max_tokens = max_tokens if attempt == 0 else min(4096, max(max_tokens * 2, 512))
            eff_temp = temperature if attempt == 0 else min(0.6, max(0.15, temperature + 0.1 * attempt))
            resp = self.chat(
                cur_messages,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                seed=(seed + attempt * 997) if seed is not None else None,
                response_format={"type": "json_object"},
            )
            try:
                obj = extract_json_object(resp.get("content", ""))
                if validator is not None:
                    validator(obj)
                return obj
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                cur_messages = [
                    *messages,
                    {"role": "assistant", "content": str(resp.get("content", ""))[:600]},
                    {
                        "role": "user",
                        "content": f"Validation failed ({exc}). Return ONLY a single compact valid JSON object strictly matching the required schema and types. No prose.",
                    },
                ]
        raise ValueError(f"Strong model ({self.role}) returned invalid JSON/schema: {last_err}")


def _self_test() -> None:
    rep = assert_capability_asymmetry("Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "judge")
    assert rep["param_ratio"] == 4.0, rep
    rep2 = assert_capability_asymmetry("Qwen/Qwen3-4B", "Qwen/Qwen2.5-72B-Instruct", "user_sim")
    assert rep2["param_ratio"] == 18.0, rep2
    assert parse_model_scale_b("Qwen/Qwen3-235B-A22B") == 235.0
    # Strict rejections: same-size, <4x, AND unknown/unparseable alias!
    for bad in [
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B"),
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-14B"),
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-24B"),
        ("Qwen/Qwen3-8B", "/models/mystery_alias"),
    ]:
        try:
            assert_capability_asymmetry(bad[0], bad[1], "judge")
            raise AssertionError(f"Expected rejection for {bad}")
        except ValueError:
            pass
    for bad_bool in [{"triggered": "false"}, {"triggered": 1}, {"other": True}]:
        try:
            parse_strict_bool(bad_bool, "triggered")
            raise AssertionError(f"Expected rejection for {bad_bool}")
        except ValueError:
            pass
    assert parse_strict_bool({"triggered": False}, "triggered") is False
    assert parse_strict_bool({"triggered": True}, "triggered") is True
    for bad_url in ["https://dashscope.aliyuncs.com/compatible-mode/v1", "https://api.openai.com/v1"]:
        try:
            assert_local_endpoint(bad_url)
            raise AssertionError(f"Expected rejection for {bad_url}")
        except ValueError:
            pass
    assert_local_endpoint("http://127.0.0.1:30001/v1")
    print("strong_llm_client self-test OK")


if __name__ == "__main__":
    _self_test()
