import json
from sqlagent.agent import Agent, parse_action
from sqlagent.llm import FakeLLM
from sqlagent.logger import read_log


def J(**kw):
    return json.dumps(kw)


def run(db, tmp_path, script, q="How many customers?", **kw):
    llm = FakeLLM(script)
    res = Agent(db, llm, tmp_path, **kw).run(q)
    return res, read_log(res.log_path), llm


def test_happy_path_and_log_completeness(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(plan="count rows", tool="list_tables", args={}),
        J(tool="describe_table", args={"table": "customer"}),
        J(tool="run_sql", args={"sql": "SELECT count(*) FROM customer"}),
        J(final={"sql": "SELECT count(*) FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "1500 customers"}),
    ])
    assert res.status == "answered" and res.rows == [(1500,)] and res.sql == "SELECT count(*) FROM customer"
    kinds = [e["event"] for e in ev]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and "plan" in kinds and "final" in kinds
    assert kinds.count("tool_call") == 3 and kinds.count("llm_call") == 4
    tc = [e for e in ev if e["event"] == "tool_call"]
    assert all({"input", "output", "duration_ms", "ok"} <= e.keys() for e in tc)
    assert res.tokens_in == 400 and res.tokens_out == 80 and res.elapsed_ms >= 0


def test_final_result_is_real_data_not_model_text(db, tmp_path):
    res, _, _ = run(db, tmp_path, [J(final={"sql": "SELECT count(*) FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "999999 customers"})])
    assert res.rows == [(1500,)]


def test_pii_never_reaches_log_or_model(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(tool="describe_table", args={"table": "customer"}),
        J(tool="run_sql", args={"sql": "SELECT c_name, c_phone FROM customer LIMIT 3"}),
        J(final={"sql": "SELECT c_name, c_phone FROM customer LIMIT 3", "grounding": {"q": "customer.c_custkey"}, "summary": "x"}),
    ])
    assert res.rows[0][0].startswith("Customer#")             # user sees the real data
    assert "Customer#" not in open(res.log_path).read()       # model + logs do not


def test_strict_privacy_mode_hides_result_values(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(tool="run_sql", args={"sql": "SELECT c_custkey FROM customer LIMIT 3"}),
        J(final={"sql": "SELECT c_custkey FROM customer LIMIT 3", "grounding": {"q": "customer.c_custkey"}, "summary": "x"}),
    ], preview_rows=0)
    out = [e for e in ev if e["event"] == "tool_call"][0]["output"]
    assert "first" not in out and "3 row(s)" in out


def test_sql_error_is_fed_back_and_recovered(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(tool="run_sql", args={"sql": "SELECT cnt FROM customer"}),
        J(final={"sql": "SELECT count(*) FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "ok"}),
    ])
    tc = [e for e in ev if e["event"] == "tool_call"][0]
    assert not tc["ok"] and "SQL ERROR" in tc["output"] and res.status == "answered"


def test_bad_final_sql_is_rejected_then_fixed(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(final={"sql": "SELECT nope FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "x"}),
        J(final={"sql": "SELECT count(*) FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "x"}),
    ])
    assert res.status == "answered" and any(e["event"] == "final_rejected" for e in ev)


def test_invalid_json_gets_repair_then_succeeds(db, tmp_path):
    res, ev, _ = run(db, tmp_path, ["not json at all", J(final={"sql": "SELECT 1", "grounding": {"q": "customer.c_custkey"}, "summary": "x"})])
    assert res.status == "answered" and any(e["event"] == "parse_error" for e in ev)


def test_persistent_invalid_json_fails_cleanly(db, tmp_path):
    res, _, _ = run(db, tmp_path, ["garbage"])
    assert res.status == "failed"


def test_refusal(db, tmp_path):
    res, _, _ = run(db, tmp_path, [J(final={"cannot_answer": "no email column"})])
    assert res.status == "refused" and "email" in res.summary


def test_write_attempt_is_blocked_by_sandbox(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(tool="run_sql", args={"sql": "DELETE FROM orders"}),
        J(final={"cannot_answer": "read only"}),
    ])
    assert not [e for e in ev if e["event"] == "tool_call"][0]["ok"]


def test_step_limit(db, tmp_path):
    res, _, llm = run(db, tmp_path, [J(tool="list_tables", args={})], max_steps=3)
    assert res.status == "failed" and llm.calls == 3 and "Gave up" in res.summary


def test_llm_crash_is_logged_not_raised(db, tmp_path):
    def boom(_):
        raise RuntimeError("HTTP 500")
    res, ev, _ = run(db, tmp_path, [boom])
    assert res.status == "failed" and any(e["event"] == "error" for e in ev) and ev[-1]["event"] == "run_end"


def test_parse_action_tolerates_fences():
    assert parse_action('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_action('Sure! {"a": 1} hope that helps') == {"a": 1}


# --- Regression: real replies from run 20261202-210626-74176b (model flattened args; agent saw {} and looped) ---
def test_flattened_args_are_accepted(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(thought="x", tool="describe_table", table="customer"),
        J(thought="x", tool="run_sql", sql="SELECT count(*) FROM customer"),
        J(final={"sql": "SELECT count(*) FROM customer", "grounding": {"q": "customer.c_custkey"}, "summary": "ok"}),
    ])
    tc = [e for e in ev if e["event"] == "tool_call"]
    assert all(e["ok"] for e in tc) and tc[0]["input"] == {"table": "customer"}
    assert any(e["event"] == "args_normalized" for e in ev) and res.status == "answered"


def test_missing_args_error_tells_model_how_to_fix(db, tmp_path):
    _, ev, _ = run(db, tmp_path, [J(tool="describe_table"), J(final={"cannot_answer": "x"})])
    out = [e for e in ev if e["event"] == "tool_call"][0]["output"]
    assert "Missing required argument 'table'" in out and '"args"' in out


def test_nested_args_still_work(db, tmp_path):
    res, _, _ = run(db, tmp_path, [J(tool="describe_table", args={"table": "nation"}),
                                   J(final={"sql": "SELECT 1", "grounding": {"q": "customer.c_custkey"}, "summary": "x"})])
    assert res.status == "answered"


# --- Regression: run v2-q26 answered "email of customer 42" with c_phone (substitution) ---
def test_ungrounded_final_is_rejected_and_model_must_refuse(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(final={"sql": "SELECT c_phone FROM customer WHERE c_custkey = 42",
                 "grounding": {"email address": "none"}, "summary": "phone in place of email"}),
        J(final={"cannot_answer": "no email column"}),
    ])
    rej = [e for e in ev if e["event"] == "final_rejected"]
    assert rej and rej[0]["reason"] == "ungrounded" and res.status == "refused"


def test_final_without_grounding_is_bounced(db, tmp_path):
    res, ev, _ = run(db, tmp_path, [
        J(final={"sql": "SELECT 1", "summary": "x"}),
        J(final={"sql": "SELECT 1", "grounding": {"one": "literal 1"}, "summary": "x"}),
    ])
    assert res.status == "answered" and [e["reason"] for e in ev if e["event"] == "final_rejected"] == ["no_grounding"]


def test_inline_schema_is_in_system_prompt_and_logged(db, tmp_path, monkeypatch):
    seen = []
    def spy(messages):
        return J(plan="p", final={"cannot_answer": "no email column"})
    llm = FakeLLM([spy])
    orig = llm.chat
    llm.chat = lambda system, messages: (seen.append(system), orig(system, messages))[1]
    res = Agent(db, llm, tmp_path).run("email of customer 42?")
    ev = read_log(res.log_path)
    assert "customer (1500 rows)" in seen[0] and ev[0]["schema_mode"] == "inline" and res.steps == 1


def test_lazy_mode_via_env(db, tmp_path, monkeypatch):
    monkeypatch.setenv("SQLAGENT_SCHEMA_MODE", "lazy")
    res, ev, _ = run(db, tmp_path, [J(final={"cannot_answer": "x"})])
    assert ev[0]["schema_mode"] == "lazy" and "DATABASE SCHEMA" not in ev[0]["system_prompt"]


def test_question_time_budget_stops_the_run(db, tmp_path, monkeypatch):
    monkeypatch.setenv("SQLAGENT_QUESTION_BUDGET_S", "0")
    class Slow(FakeLLM):
        def chat(self, system, messages):
            r = super().chat(system, messages); r.latency_ms = 5000; return r
    res = Agent(db, Slow([J(tool="list_tables", args={})]), tmp_path).run("q")
    assert res.status == "failed" and "budget" in res.summary and res.steps == 1