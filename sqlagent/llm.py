"""Thin, dependency-free LLM clients (stdlib urllib). One interface: chat(system, messages) -> LLMResponse.

Providers: gemini (free tier), openai-compatible (Groq, OpenRouter, OpenAI...), anthropic, plus FakeLLM for tests.
"""
import json
import os
import random
import time
import urllib.error
import sys
import threading
import urllib.request
from dataclasses import dataclass, field

@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    retries: int = 0
    usage_raw: dict = field(default_factory=dict)
    http_retries: int = 0     # 429/5xx/network retries inside _post_json
    empty_retries: int = 0    # empty/malformed model replies that were resent


class LLMError(RuntimeError):
    pass


_throttle_lock = threading.Lock()
_last_call = [0.0]


def _throttle():
    """Global pacing across all threads: at most one request per LLM_MIN_INTERVAL seconds (0 = off).
    Set it from your provider's requests-per-minute limit, e.g. 10 RPM -> LLM_MIN_INTERVAL=6."""
    gap = float(os.environ.get("LLM_MIN_INTERVAL", "0") or 0)
    if gap <= 0:
        return
    with _throttle_lock:
        wait = _last_call[0] + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()


def _post_json(url, headers, body, timeout=90, max_retries=5, deadline=None):
    """POST with exponential backoff on 429/5xx, honouring Retry-After. Returns (json, retries)."""
    data = json.dumps(body).encode()
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        _throttle()
        # a request may never outlive the call budget: cap its timeout at the time left (at least 1 s)
        t_req = timeout if not deadline else max(1.0, min(timeout, deadline - time.monotonic()))
        try:
            with urllib.request.urlopen(req, timeout=t_req) as r:
                return json.loads(r.read()), attempt
        except urllib.error.HTTPError as e:
            retryable = e.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == max_retries:
                raise LLMError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
            ra = e.headers.get("Retry-After")
            delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(60, 2 ** attempt * 2)
            if deadline and time.monotonic() + delay > deadline:
                raise LLMError(f"HTTP {e.code}: time budget exhausted before retry {attempt + 1}") from None
            print(f"[llm] HTTP {e.code}, waiting {delay:.0f}s (retry {attempt + 1}/{max_retries})", file=sys.stderr, flush=True)
            time.sleep(delay + random.random())
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == max_retries or (deadline and time.monotonic() > deadline):
                raise LLMError(f"Network error: {e}") from None
            time.sleep(min(30, 2 ** attempt) + random.random())
    raise LLMError("unreachable")


class GeminiLLM:
    def __init__(self, model=None, api_key=None):
        self.model = model or "gemini-3.5-flash-lite"
        self.key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.key:
            raise LLMError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)")

    def chat(self, system, messages):
        t0 = time.perf_counter()
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]} for m in messages],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        http_retries, empty_retries, reason = 0, 0, ""
        deadline = time.monotonic() + float(os.environ.get("LLM_CALL_BUDGET_S", "45"))   # cap per model call
        # An empty reply (MALFORMED_RESPONSE / MALFORMED_FUNCTION_CALL) is deterministic at temperature 0, so
        # resending the identical request fails identically. Vary the request on each attempt:
        #   1) as-is  2) temperature 0.5  3) temperature 0.5 and no JSON-mode (our parser tolerates plain text)
        for attempt in range(3):
            b = json.loads(json.dumps(body))
            if attempt >= 1:
                b["generationConfig"]["temperature"] = 0.5
            if attempt >= 2:
                b["generationConfig"].pop("responseMimeType", None)
            if attempt and time.monotonic() >= deadline:
                raise LLMError(f"Gemini call time budget exhausted after {attempt} empty attempt(s) (finishReason={reason})")
            j, r = _post_json(url, {"x-goog-api-key": self.key}, b, deadline=deadline)
            http_retries += r
            cand = (j.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
            if text:
                break
            reason += (cand.get("finishReason") or str(j.get("promptFeedback", "no candidates"))) + \
                      (f" ({cand['finishMessage'][:200]})" if cand.get("finishMessage") else "") + ";"
            empty_retries += 1
        else:
            raise LLMError(f"Gemini returned no content after 3 varied attempts (finishReason={reason})")
        u = dict(j.get("usageMetadata", {}))
        pin = u.get("promptTokenCount", 0)
        out = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        if not out:                           # metadata omitted output tokens: estimate (~4 chars/token) and say so
            out = max(1, len(text) // 4)
            u["output_tokens_estimated"] = True
        return LLMResponse(text, pin, out, int((time.perf_counter() - t0) * 1000), http_retries + empty_retries, u,
                           http_retries, empty_retries)


class OpenAICompatLLM:
    """Works with Groq (free tier), OpenRouter, OpenAI, Ollama, ... via OPENAI_BASE_URL."""
    def __init__(self, model=None, api_key=None, base_url=None):
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY", "")
        self.model = model or "llama-3.3-70b-versatile"
        if not self.key:
            raise LLMError("Set GROQ_API_KEY or OPENAI_API_KEY (and OPENAI_BASE_URL for non-Groq providers)")

    def chat(self, system, messages):
        t0 = time.perf_counter()
        body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}] + messages}
        j, retries = _post_json(f"{self.base}/chat/completions", {"Authorization": f"Bearer {self.key}"}, body)
        u = j.get("usage", {})
        return LLMResponse(j["choices"][0]["message"]["content"], u.get("prompt_tokens", 0),
                           u.get("completion_tokens", 0), int((time.perf_counter() - t0) * 1000), retries)


class AnthropicLLM:
    def __init__(self, model=None, api_key=None):
        self.model = model or "claude-haiku-5-5"
        self.key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.key:
            raise LLMError("Set ANTHROPIC_API_KEY")

    def chat(self, system, messages):
        t0 = time.perf_counter()
        body = {"model": self.model, "max_tokens": 1500, "temperature": 0, "system": system, "messages": messages}
        j, retries = _post_json("https://api.anthropic.com/v1/messages",
                                {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, body)
        u = j.get("usage", {})
        return LLMResponse("".join(b.get("text", "") for b in j["content"]), u.get("input_tokens", 0),
                           u.get("output_tokens", 0), int((time.perf_counter() - t0) * 1000), retries)


@dataclass
class FakeLLM:
    """Scripted responses for tests (no network)."""
    script: list = field(default_factory=list)
    model: str = "fake"
    calls: int = 0

    def chat(self, system, messages):
        r = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        text = r(messages) if callable(r) else r
        return LLMResponse(text if isinstance(text, str) else json.dumps(text), 100, 20, 1, 0)


def make_llm(provider=None, model=None):
    provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").lower()
    model = model or os.environ.get("LLM_MODEL") or None
    if provider == "gemini":
        return GeminiLLM(model)
    if provider in ("groq", "openai", "openai-compat"):
        return OpenAICompatLLM(model)
    if provider == "anthropic":
        return AnthropicLLM(model)
    raise LLMError(f"Unknown provider '{provider}' (gemini | groq | openai | anthropic)")