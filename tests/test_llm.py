import pytest
from sqlagent import llm
from sqlagent.llm import GeminiLLM, LLMError

EMPTY = {"candidates": [{"content": {}, "finishReason": "MALFORMED_RESPONSE", "index": 0}],
         "usageMetadata": {"promptTokenCount": 494, "totalTokenCount": 494}}
GOOD = {"candidates": [{"content": {"parts": [{"text": '{"final": {"cannot_answer": "x"}}'}]}}],
        "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 10}}


def patch(monkeypatch, replies):
    it = iter(replies)
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: (next(it), 0))


def test_malformed_response_is_retried(monkeypatch):
    patch(monkeypatch, [EMPTY, GOOD])
    r = GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])
    assert "cannot_answer" in r.text and r.retries == 1


def test_gives_up_after_three_empty_replies(monkeypatch):
    patch(monkeypatch, [EMPTY, EMPTY, EMPTY])
    with pytest.raises(LLMError, match="MALFORMED_RESPONSE"):
        GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])


def test_missing_output_tokens_are_estimated_and_flagged(monkeypatch):
    patch(monkeypatch, [GOOD])
    r = GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])
    assert r.tokens_out > 0 and r.usage_raw["output_tokens_estimated"]


def test_retries_vary_the_request(monkeypatch):
    seen = []
    replies = iter([EMPTY, EMPTY, GOOD])
    def fake(url, headers, body, **k):
        seen.append(body["generationConfig"].copy()); return next(replies), 0
    monkeypatch.setattr(llm, "_post_json", fake)
    GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])
    assert seen[0]["temperature"] == 0 and "responseMimeType" in seen[0]
    assert seen[1]["temperature"] == 0.5 and "responseMimeType" in seen[1]
    assert "responseMimeType" not in seen[2]


def test_throttle_spaces_requests(monkeypatch):
    import time
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0.3")
    llm._last_call[0] = 0.0
    t0 = time.monotonic(); llm._throttle(); llm._throttle(); llm._throttle()
    assert time.monotonic() - t0 >= 0.55


def test_http_and_empty_retries_are_counted_separately(monkeypatch):
    replies = iter([(EMPTY, 2), (GOOD, 1)])      # (reply, http_retries inside _post_json)
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: next(replies))
    r = GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])
    assert (r.http_retries, r.empty_retries, r.retries) == (3, 1, 4)


def test_call_budget_stops_endless_waiting(monkeypatch):
    monkeypatch.setenv("LLM_CALL_BUDGET_S", "-1")
    monkeypatch.setattr(llm, "_post_json", lambda *a, **k: (EMPTY, 0))
    with pytest.raises(LLMError, match="budget"):
        GeminiLLM(api_key="k").chat("s", [{"role": "user", "content": "q"}])

def test_request_timeout_is_capped_by_remaining_budget(monkeypatch):
    import time
    seen = {}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"

    def fake(req, timeout=None):
        seen["t"] = timeout
        return R()

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    llm._post_json("http://x", {}, {}, timeout=90, deadline=time.monotonic() + 5)
    assert seen["t"] <= 5
    llm._post_json("http://x", {}, {}, timeout=90)
    assert seen["t"] == 90