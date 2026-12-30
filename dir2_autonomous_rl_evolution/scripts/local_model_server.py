"""Own loopback SGLang servers with served-identity verification, port retries, and clean process-group teardown."""
from __future__ import annotations

import atexit
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.S | re.I)


def _pick_tool_call_parser(model: str) -> str:
    override = os.environ.get("MVE_TOOL_CALL_PARSER", "").strip()
    if override:
        return override
    # Verified in SGLang v0.5.6 server_args.py: qwen25 maps to qwen parser for Qwen2.5/Qwen3 XML tools
    return "qwen25"


def _fetch_sglang_model_path(api_base: str, timeout: float = 5.0) -> str:
    root_url = api_base.rstrip("/")
    if root_url.endswith("/v1"):
        root_url = root_url[:-3]
    for path in ("/get_model_info", "/model_info"):
        try:
            with urlopen(f"{root_url}{path}", timeout=timeout) as resp:
                info = json.load(resp)
            if isinstance(info, dict) and info.get("model_path"):
                return str(info["model_path"]).strip()
        except Exception:
            continue
    return ""


def _verify_served_model(api_base: str, expected_model: str, served_name: str) -> None:
    with urlopen(f"{api_base}/models", timeout=5) as resp:
        data = json.load(resp)
    entries = data.get("data") or []
    if not entries:
        raise RuntimeError(f"SGLang {api_base} reported zero served models")
    expected_base = os.path.basename(str(expected_model).rstrip("/")).lower()
    for entry in entries:
        if entry.get("id") == served_name:
            root = str(entry.get("root") or "").strip()
            # SGLang 0.5.6 sets /v1/models root=served_model_name; resolve true weights path via /get_model_info
            canonical = _fetch_sglang_model_path(api_base) or (root if root and root != served_name else "")
            if not canonical:
                raise ValueError(
                    f"SGLang {api_base} did not expose canonical model_path via /get_model_info (root={root!r})"
                )
            got_base = os.path.basename(canonical.rstrip("/")).lower()
            if got_base != expected_base:
                raise ValueError(
                    f"SGLang served model_path mismatch: got {canonical!r} ({got_base!r}), expected {expected_base!r}"
                )
            return
    raise ValueError(f"SGLang served alias {served_name!r} missing from {entries!r}")


class LocalModelServer:
    def __init__(
        self,
        model: str,
        *,
        served_model_name: str = "mve-local",
        tp_size: int | None = None,
        memory: float = 0.40,
        cuda_visible_devices: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 768,
        disable_thinking: bool = False,
        startup_timeout: int = 600,
        max_port_retries: int = 3,
    ):
        self.model = str(model)
        self.served_model_name = served_model_name
        self.tp_size = int(tp_size if tp_size is not None else os.environ.get("MVE_LOCAL_TP", "2"))
        self.memory = float(memory)
        self.cuda_visible_devices = cuda_visible_devices
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.disable_thinking = bool(disable_thinking)
        self._chat_template_kwargs_supported = True
        self.startup_timeout = int(startup_timeout)
        self.max_port_retries = int(max_port_retries)
        self.process = None
        self.log = None
        self._prev_sigterm = None

    def _handle_signal(self, signum, frame):
        self.close()
        raise SystemExit(128 + signum)

    def __enter__(self):
        last_diag = ""
        for attempt in range(self.max_port_retries):
            with socket.socket() as reserved:
                reserved.bind(("127.0.0.1", 0))
                self.port = reserved.getsockname()[1]
            self.api_base = f"http://127.0.0.1:{self.port}/v1"
            self.log = tempfile.TemporaryFile(mode="w+b")
            env = dict(os.environ)
            if self.cuda_visible_devices is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
            cmd = [
                sys.executable, "-m", "sglang.launch_server",
                "--model-path", self.model,
                "--served-model-name", self.served_model_name,
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--tool-call-parser", _pick_tool_call_parser(self.model),
                "--tp-size", str(self.tp_size),
                "--mem-fraction-static", str(self.memory),
            ]
            self.process = subprocess.Popen(
                cmd,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
                cwd=tempfile.gettempdir(),
            )
            atexit.register(self.close)
            try:
                self._prev_sigterm = signal.signal(signal.SIGTERM, self._handle_signal)
            except ValueError:
                self._prev_sigterm = None
            deadline = time.monotonic() + self.startup_timeout
            identity_err = None
            while self.process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as response:
                        if response.status == 200:
                            _verify_served_model(self.api_base, self.model, self.served_model_name)
                            return self
                except ValueError as exc:
                    identity_err = exc
                    break
                except (OSError, URLError, RuntimeError):
                    time.sleep(1)
            if identity_err is not None:
                self.close()
                raise identity_err
            self.log.seek(max(0, self.log.seek(0, 2) - 4096))
            last_diag = self.log.read().decode(errors="replace")
            self.close()
            if "Address already in use" not in last_diag or attempt + 1 >= self.max_port_retries:
                break
        raise RuntimeError(f"Local SGLang startup failed for {self.model}: {last_diag}")

    def complete(self, messages, tools=None, seed=20261224, *, temperature=None, max_tokens=None):
        for attempt in range(2):
            use_ct_kw = self.disable_thinking and self._chat_template_kwargs_supported
            req_messages = messages
            if self.disable_thinking and not use_ct_kw:
                req_messages = [dict(m) for m in messages]
                for idx in range(len(req_messages) - 1, -1, -1):
                    if req_messages[idx].get("role") in {"user", "system"} and isinstance(req_messages[idx].get("content"), str):
                        if "/no_think" not in req_messages[idx]["content"]:
                            req_messages[idx]["content"] = req_messages[idx]["content"].rstrip() + " /no_think"
                        break
            payload = {
                "model": self.served_model_name,
                "messages": req_messages,
                "temperature": self.temperature if temperature is None else float(temperature),
                "seed": int(seed),
                "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
            }
            if tools:
                payload["tools"] = tools
            if use_ct_kw:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            body = json.dumps(payload).encode()
            request = Request(self.api_base + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
            try:
                with urlopen(request, timeout=180) as response:
                    msg = json.load(response)["choices"][0]["message"]
                break
            except HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:1000]
                except Exception:
                    pass
                if exc.code in (400, 422) and use_ct_kw and "chat_template_kwargs" in err_body and attempt == 0:
                    self._chat_template_kwargs_supported = False
                    continue
                raise RuntimeError(f"SGLang {self.served_model_name} HTTP {exc.code} {exc.reason}: {err_body}") from exc
        if msg.get("content"):
            msg["content"] = _THINK_RE.sub("", str(msg["content"])).strip()
        return msg

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    self.process.wait(timeout=15)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
        if self._prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
            except ValueError:
                pass
            self._prev_sigterm = None
        atexit.unregister(self.close)

    def __exit__(self, exc_type, *_):
        if exc_type is not None and self.log is not None:
            try:
                self.log.flush()
                self.log.seek(max(0, self.log.seek(0, 2) - 4096))
                tail = self.log.read().decode("utf-8", errors="replace")
                print(f"[SGLang server log tail ({self.served_model_name})]:\n{tail}", file=sys.stderr, flush=True)
            except Exception:
                pass
        self.close()


class StrongEnvJudgeServer(LocalModelServer):
    """Dedicated local SGLang server for the strictly stronger User-Simulator & Dynamic Rubric Judge."""

    def __init__(self, model: str, *, tp_size: int | None = None, memory: float = 0.80, cuda_visible_devices: str | None = None):
        super().__init__(
            model=model,
            served_model_name=os.environ.get("MVE_STRONG_SERVED_NAME", "mve-strong"),
            tp_size=int(tp_size if tp_size is not None else os.environ.get("MVE_STRONG_TP", "4")),
            memory=memory,
            cuda_visible_devices=cuda_visible_devices or os.environ.get("MVE_STRONG_GPUS"),
            temperature=0.0,
            max_tokens=1536,
            disable_thinking=True,
            startup_timeout=900,
        )
