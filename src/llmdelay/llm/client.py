"""OpenAI-SDK chat client for any OpenAI-compatible backend (vLLM on Great Lakes or the OpenAI API).

- Backends come from configs/llm.yaml (${VAR:-default} expanded from the environment).
- Every reply is cached on disk (llm/cache.py); identical requests never cost twice.
- LLM_CACHE_ONLY=1 replays from the cache and raises CacheMiss instead of calling the server.
- API backends (price > 0) have a global budget guard: llm_cache/spend.json under a file lock.
- Retries with exponential backoff on connection errors, timeouts, 429 and 5xx, for up to
  generation.max_wait_s (the vLLM server may still be starting).
"""
from __future__ import annotations

import fcntl
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from llmdelay.llm.cache import REPO_ROOT, LLMCache, cache_key

CONFIG_PATH = Path(os.environ.get("LLM_CONFIG", REPO_ROOT / "configs" / "llm.yaml"))


class BudgetExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    pass


_ENV_RE = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand(v):
    if isinstance(v, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_config(path: str | Path | None = None) -> dict:
    with open(path or CONFIG_PATH) as f:
        return _expand(yaml.safe_load(f))


@dataclass
class ChatResult:
    text: str
    reasoning: str
    tokens_in: int
    tokens_out: int
    latency_s: float       # measured when the call was made (also for cache hits)
    cost: float            # USD actually spent by this call (0 on a cache hit)
    cached: bool
    finish_reason: str
    backend: str


class _Spend:
    """Process-safe running total of API spend (USD)."""

    def __init__(self, path: Path, budget: float):
        self.path, self.budget = path, budget
        path.parent.mkdir(parents=True, exist_ok=True)

    def _locked(self, fn):
        with open(str(self.path) + ".lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                d = json.loads(self.path.read_text()) if self.path.exists() else {"total_usd": 0.0, "by_backend": {}}
                out = fn(d)
                self.path.write_text(json.dumps(d, indent=1))
                return out
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    def check(self):
        total = self._locked(lambda d: d["total_usd"])
        if total >= self.budget:
            raise BudgetExceeded(f"API spend ${total:.2f} >= budget ${self.budget:.2f}")

    def add(self, backend: str, usd: float):
        def f(d):
            d["total_usd"] += usd
            d["by_backend"][backend] = d["by_backend"].get(backend, 0.0) + usd
        self._locked(f)

    def total(self) -> float:
        return self._locked(lambda d: d["total_usd"])


class LLMClient:
    def __init__(self, backend: str | None = None, config: dict | None = None, cache: LLMCache | None = None):
        self.cfg = config or load_config()
        self.backend = backend or self.cfg["default"]
        if self.backend not in self.cfg["backends"]:
            raise KeyError(f"unknown LLM backend {self.backend!r}; have {list(self.cfg['backends'])}")
        self.b = self.cfg["backends"][self.backend]
        self.gen = self.cfg.get("generation", {})
        self.cache = cache if cache is not None else LLMCache(readonly=_cache_only())
        self.is_api = float(self.b.get("price_in", 0)) > 0 or float(self.b.get("price_out", 0)) > 0
        spend_path = Path(os.environ.get("LLM_SPEND_PATH", REPO_ROOT / "llm_cache" / "spend.json"))
        self.spend = _Spend(spend_path, float(self.cfg.get("budget_usd", 10))) if self.is_api else None
        self._client = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.b["model"]

    def _sdk(self):
        with self._lock:
            if self._client is None:
                from openai import OpenAI  # its default HTTP pool allows 1000 connections
                key_env = self.b.get("api_key_env")
                api_key = os.environ.get(key_env) if key_env else "EMPTY"
                if key_env and not api_key:
                    raise RuntimeError(f"{key_env} is not set")
                self._client = OpenAI(base_url=self.b["base_url"], api_key=api_key, max_retries=0,
                                      timeout=float(self.gen.get("timeout_s", 300)))
            return self._client

    def params(self, max_tokens: int | None = None) -> dict:
        return {"temperature": float(self.gen.get("temperature", 0)),
                "max_tokens": int(max_tokens or self.b.get("max_tokens") or self.gen.get("max_tokens", 2000))}

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> ChatResult:
        params = self.params(max_tokens)
        extra = self.b.get("extra_body") or {}
        key = cache_key(self.backend, self.model, messages, extra, params)
        hit = self.cache.get(key)
        if hit is not None:
            return ChatResult(text=hit["text"], reasoning=hit.get("reasoning", ""), tokens_in=hit["tokens_in"],
                              tokens_out=hit["tokens_out"], latency_s=hit["latency_s"], cost=0.0, cached=True,
                              finish_reason=hit.get("finish_reason", ""), backend=self.backend)
        if _cache_only():
            raise CacheMiss(f"{self.backend}: not in cache ({key[:12]})")
        if self.spend:
            self.spend.check()
        r, latency = self._call_with_retries(messages, params, extra)
        ch = r.choices[0]
        msg = ch.message
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) \
            or (msg.model_extra or {}).get("reasoning_content") or (msg.model_extra or {}).get("reasoning") or ""
        u = r.usage
        tin, tout = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        cost = (tin * float(self.b.get("price_in", 0)) + tout * float(self.b.get("price_out", 0))) / 1e6
        if self.spend and cost:
            self.spend.add(self.backend, cost)
        res = ChatResult(text=msg.content or "", reasoning=reasoning, tokens_in=tin, tokens_out=tout,
                         latency_s=latency, cost=cost, cached=False, finish_reason=ch.finish_reason or "",
                         backend=self.backend)
        self.cache.put(key, self.backend, self.model,
                       {"text": res.text, "reasoning": res.reasoning, "tokens_in": tin, "tokens_out": tout,
                        "latency_s": latency, "finish_reason": res.finish_reason, "cost": cost})
        return res

    def _call_with_retries(self, messages, params, extra):
        import openai
        sdk = self._sdk()
        deadline = time.monotonic() + float(self.gen.get("max_wait_s", 900))
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                kw = dict(model=self.model, messages=messages, temperature=params["temperature"])
                if self.is_api:
                    kw["max_completion_tokens"] = params["max_tokens"]
                else:
                    kw["max_tokens"] = params["max_tokens"]
                if extra:
                    kw["extra_body"] = extra
                r = sdk.chat.completions.create(**kw)
                return r, time.perf_counter() - t0
            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                    openai.InternalServerError) as e:
                err = e
            except openai.APIStatusError as e:
                if e.status_code < 500 and e.status_code not in (408, 409, 429):
                    raise
                err = e
            attempt += 1
            wait = min(30.0, 2.0 ** min(attempt, 5)) * (0.5 + random.random())
            if time.monotonic() + wait > deadline:
                raise RuntimeError(f"{self.backend}: giving up after {attempt} attempts: {err!r}") from err
            time.sleep(wait)


def _cache_only() -> bool:
    return os.environ.get("LLM_CACHE_ONLY", "") not in ("", "0", "false", "False")


_clients: dict[str, LLMClient] = {}
_clients_lock = threading.Lock()


def get_client(backend: str | None = None) -> LLMClient:
    """Process-wide client per backend (thread-safe; the HTTP pool is shared by all episodes)."""
    cfg = load_config()
    key = backend or cfg["default"]
    with _clients_lock:
        if key not in _clients:
            _clients[key] = LLMClient(key, cfg)
        return _clients[key]
