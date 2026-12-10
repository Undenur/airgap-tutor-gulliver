"""Клиент к llama-server + управление процессом сервера.

Один процесс сервера, модель грузится один раз. Только stdlib (urllib).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C


@dataclass
class GenResult:
    text: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    cached_tokens: int | None = None
    prompt_n: int | None = None          # сколько токенов промпта реально посчитано (без кэша)
    finish_reason: str | None = None
    raw: dict = field(default_factory=dict)


def base_url(host: str = C.SERVER_HOST, port: int = C.SERVER_PORT) -> str:
    return f"http://{host}:{port}"


def _http(method: str, url: str, payload: dict | None = None, timeout: float = 5.0) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (localhost)
        body = r.read().decode("utf-8")
        return r.status, (json.loads(body) if body else {})


def is_healthy(url: str | None = None) -> bool:
    try:
        code, body = _http("GET", (url or base_url()) + "/health", timeout=2.0)
        return code == 200 and body.get("status", "ok") == "ok"
    except Exception:
        return False


def chat(messages: list[dict], url: str | None = None, lang: str | None = None,
         **overrides) -> GenResult:
    payload = {
        "messages": messages,
        "max_tokens": C.GEN_MAX_TOKENS,
        "temperature": C.GEN_TEMPERATURE,
        "top_p": C.GEN_TOP_P,
        "top_k": C.GEN_TOP_K,
        "repeat_penalty": C.GEN_REPEAT_PENALTY,
        "seed": C.GEN_SEED,
        "stop": C.GEN_STOP,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": C.GEN_ENABLE_THINKING},
    }
    if C.GEN_USE_GRAMMAR and lang:
        from .prompt import grammar
        payload["grammar"] = grammar(lang)
    timeout = overrides.pop("timeout_s", None) or C.REQUEST_TIMEOUT_S   # остаток единого бюджета записи
    payload.update(overrides)
    t0 = time.perf_counter()
    _, body = _http("POST", (url or base_url()) + "/v1/chat/completions", payload,
                    timeout=max(float(timeout), 0.5))
    dt = time.perf_counter() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    # если сервер всё-таки выделил рассуждения — не теряем их из виду (метрика «остатки thinking»)
    if msg.get("reasoning_content"):
        text = "<think>" + msg["reasoning_content"] + "</think>\n" + text
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}
    return GenResult(
        text=text, latency_s=dt,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        prompt_ms=timings.get("prompt_ms"), predicted_ms=timings.get("predicted_ms"),
        cached_tokens=timings.get("cache_n"), prompt_n=timings.get("prompt_n"),
        finish_reason=choice.get("finish_reason"), raw=body,
    )


# ----------------------------------------------------------------------------
# Процесс сервера
# ----------------------------------------------------------------------------
def find_server_bin() -> str:
    cand = C.LLAMA_SERVER_BIN
    if os.path.isfile(cand):
        return os.path.abspath(cand)
    found = shutil.which(cand)
    if found:
        return found
    for p in (C.ROOT / "vendor" / "llama-win" / "llama-server.exe",
              C.ROOT / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server",
              Path("/usr/local/bin/llama-server"), Path("/app/bin/llama-server")):
        if p.is_file():
            return str(p)
    raise FileNotFoundError(
        "llama-server не найден: задайте LLAMA_SERVER=/путь/к/llama-server (см. README)")


def server_args(model: str | None = None, host: str = C.SERVER_HOST, port: int = C.SERVER_PORT,
                threads: int = C.SERVER_THREADS, ctx: int = C.SERVER_CTX,
                parallel: int = C.SERVER_PARALLEL, extra: list[str] | None = None) -> list[str]:
    return [
        find_server_bin(),
        "-m", model or C.model_path(),
        "--host", host, "--port", str(port),
        "--threads", str(threads), "--threads-batch", str(C.SERVER_THREADS_BATCH),
        "--ctx-size", str(ctx), "--parallel", str(parallel),
        "--batch-size", str(C.SERVER_BATCH),
        *C.SERVER_EXTRA_ARGS, *(extra or []),
    ]


def serves_model(url: str, model_path: str) -> bool:
    """/props: на порту наш llama-server с нашей моделью?"""
    try:
        code, body = _http("GET", url + "/props", timeout=2.0)
    except Exception:
        return False
    if code != 200 or not isinstance(body, dict):
        return False
    name = os.path.basename(str(body.get("model_path") or body.get("model") or ""))
    return bool(name) and name == os.path.basename(model_path)


def free_port(start: int) -> int:
    import socket
    for p in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((C.SERVER_HOST, p)) != 0:
                return p
    return start


class LlamaServer:
    """Контекстный менеджер: поднимает сервер, если тот не запущен, и гасит в конце.

    Если сервер уже был запущен кем-то снаружи — используем его и НЕ гасим.
    """

    def __init__(self, model: str | None = None, port: int = C.SERVER_PORT, log_path: str | None = None,
                 extra: list[str] | None = None, **kw):
        self.model, self.port, self.extra, self.kw = model, port, extra, kw
        self.url = base_url(port=port)
        self.proc: subprocess.Popen | None = None
        self.owned = False
        self.log_path = log_path
        self._log = None
        self.cold_start_s: float | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def start(self) -> "LlamaServer":
        model = self.model or C.model_path()
        if is_healthy(self.url):
            if serves_model(self.url, model):
                return self
            # на порту чужой сервер (или другая модель) — поднимаем свой на свободном порту
            self.port = free_port(self.port + 1)
            self.url = base_url(port=self.port)
        if not os.path.isfile(model):
            raise FileNotFoundError(f"Нет файла модели {model}: bash scripts/download_model.sh")
        args = server_args(model=model, port=self.port, extra=self.extra, **self.kw)
        self._log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        t0 = time.perf_counter()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(args, stdout=self._log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)
        self.owned = True
        deadline = time.time() + C.SERVER_STARTUP_TIMEOUT_S
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server завершился с кодом {self.proc.returncode}; "
                                   f"лог: {self.log_path or '(отключён)'}")
            if is_healthy(self.url):
                self.cold_start_s = time.perf_counter() - t0
                return self
            time.sleep(C.SERVER_HEALTH_INTERVAL_S)
        self.stop()
        raise TimeoutError("llama-server не прошёл health-check вовремя")

    def stop(self) -> None:
        if self.proc and self.owned and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
        self.proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False
