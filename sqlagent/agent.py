"""The agent loop: question -> (plan) -> tool calls (schema, samples, SQL) -> final SQL + real result.

Design notes (see the engineering doc):
 * The model never sees full data. It sees schema, 3 redacted sample rows, and a small redacted preview of results.
 * The answer the user gets is the DuckDB result of the model's final SQL, not text the model wrote.
 * Every step is appended to a JSONL log.
"""
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field

from .db import Database, normalize_sql
from .logger import RunLog
from .privacy import redact_rows
from .prompts import INLINE_SCHEMA, SYSTEM

MAX_STEPS = 8
MAX_PARSE_RETRIES = 2
NO_MATCH = {"", "none", "null", "n/a", "na", "missing", "unknown", "no column", "not available", "not found"}
RESERVED_KEYS = {"thought", "plan", "tool", "args", "final"}
REQUIRED_ARGS = {"describe_table": "table", "run_sql": "sql"}
USAGE = {
    "describe_table": '{"tool": "describe_table", "args": {"table": "<name>"}}',
    "run_sql": '{"tool": "run_sql", "args": {"sql": "<SELECT ...>"}}',
}


def extract_args(action: dict):
    """Tool arguments from a model reply. Models often flatten them ({"tool": "x", "table": "t"}) instead of
    nesting under "args"; accept both. Returns (args, was_flattened)."""
    args = action.get("args")
    if isinstance(args, dict) and args:
        return args, False
    flat = {k: v for k, v in action.items() if k not in RESERVED_KEYS}
    return flat, bool(flat)


@dataclass
class Result:
    status: str                      # answered | refused | failed
    question: str
    run_id: str
    sql: str = None
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    summary: str = ""
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    elapsed_ms: int = 0
    log_path: str = ""
    truncated: bool = False


def parse_action(text: str):
    """Extract the single JSON object from a model reply (tolerates code fences / chatter)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i != -1 and j > i:
            return json.loads(t[i:j + 1])
        raise


def _fmt_table(columns, rows):
    lines = [" | ".join(columns)] + [" | ".join(str(v) for v in r) for r in rows]
    return "\n".join(lines)


class Agent:
    def __init__(self, db: Database, llm, log_dir="runs", max_steps=MAX_STEPS, preview_rows=5):
        self.db, self.llm, self.log_dir = db, llm, log_dir
        self.max_steps, self.preview_rows = max_steps, preview_rows

    # ------------------------------------------------------------------
    def run(self, question: str, run_id: str = None) -> Result:
        run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        log = RunLog(self.log_dir, run_id)
        sess = self.db.session()
        t0 = time.perf_counter()
        res = Result(status="failed", question=question, run_id=run_id, log_path=str(log.path))
        system, schema_mode = SYSTEM, "lazy"
        if os.environ.get("SQLAGENT_SCHEMA_MODE", "inline") == "inline":
            overview = self.db.schema_overview(int(os.environ.get("SQLAGENT_SCHEMA_TOKENS", "1500")))
            if overview:
                system, schema_mode = SYSTEM + INLINE_SCHEMA.replace("{schema}", overview), "inline"
        budget_s = float(os.environ.get("SQLAGENT_QUESTION_BUDGET_S", "180"))
        llm_ms = 0
        log.event("run_start", question=question, model=getattr(self.llm, "model", "?"), schema_mode=schema_mode,
                  config={"max_steps": self.max_steps, "preview_rows": self.preview_rows, "question_budget_s": budget_s},
                  system_prompt=system)
        messages = [{"role": "user", "content": f"Question: {question}"}]
        executed = {}                # normalized sql -> run_sql result (this run only)
        parse_errors = 0
        try:
            for step in range(1, self.max_steps + 1):
                if llm_ms / 1000 > budget_s:
                    res.summary = f"Stopped: model time budget of {budget_s:.0f}s per question exceeded."
                    log.event("error", error=res.summary)
                    break
                resp = self.llm.chat(system, messages)
                llm_ms += resp.latency_ms
                res.steps = step
                res.tokens_in += resp.tokens_in
                res.tokens_out += resp.tokens_out
                log.event("llm_call", step=step, tokens_in=resp.tokens_in, tokens_out=resp.tokens_out,
                          latency_ms=resp.latency_ms, retries=resp.retries,
                          http_retries=getattr(resp, 'http_retries', 0), empty_retries=getattr(resp, 'empty_retries', 0),
                          response=resp.text,
                          usage_raw=getattr(resp, 'usage_raw', None))
                try:
                    action = parse_action(resp.text)
                    if not isinstance(action, dict):
                        raise ValueError("reply is not a JSON object")
                except (json.JSONDecodeError, ValueError) as e:
                    parse_errors += 1
                    log.event("parse_error", step=step, error=str(e))
                    if parse_errors > MAX_PARSE_RETRIES:
                        res.summary = "Model kept returning invalid JSON."
                        break
                    messages += [{"role": "assistant", "content": resp.text},
                                 {"role": "user", "content": "Invalid reply. Respond with exactly one JSON object as specified."}]
                    continue

                if step == 1 and action.get("plan"):
                    log.event("plan", text=action["plan"])
                messages.append({"role": "assistant", "content": resp.text})

                if "final" in action:
                    done = self._finish(action["final"], sess, executed, res, log)
                    if done:
                        break
                    messages.append({"role": "user", "content": res._retry_msg})
                    continue

                obs = self._call_tool(action, sess, executed, log, step)
                messages.append({"role": "user", "content": f"TOOL RESULT:\n{obs}"})
            else:
                res.summary = f"Gave up after {self.max_steps} steps without a final answer."
        except Exception as e:                      # LLM/network failure etc.
            res.summary = f"{type(e).__name__}: {e}"
            log.event("error", error=res.summary)
        res.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        log.event("run_end", status=res.status, elapsed_ms=res.elapsed_ms,
                  tokens_in=res.tokens_in, tokens_out=res.tokens_out, sql=res.sql)
        log.close()
        return res

    # ------------------------------------------------------------------
    def _call_tool(self, action, sess, executed, log, step):
        tool = action.get("tool")
        args, flattened = extract_args(action)
        if flattened:
            log.event("args_normalized", step=step, tool=tool, args=args)
        t0 = time.perf_counter()
        ok, out = True, ""
        try:
            need = REQUIRED_ARGS.get(tool)
            if need and not args.get(need):
                raise ValueError(f"Missing required argument '{need}'. Call it exactly like {USAGE[tool]}. "
                                 f"You sent keys: {sorted(k for k in action if k not in ('thought', 'plan'))}")
            if tool == "list_tables":
                out = "\n".join(f"{t['table']} ({t['rows']} rows)" for t in sess.list_tables())
            elif tool == "describe_table":
                d = sess.describe(str(args.get("table", "")))
                cols = ", ".join(f"{c['name']} {c['type']}" for c in d["columns"])
                out = f"table {d['table']}\ncolumns: {cols}\nsample rows:\n" + \
                      _fmt_table([c["name"] for c in d["columns"]], d["sample_rows"])
            elif tool == "run_sql":
                r = self._exec(sess, str(args.get("sql", "")), executed)
                ok = r["ok"]
                out = self._observe(r)
            else:
                ok, out = False, f"Unknown tool '{tool}'. Use list_tables, describe_table, run_sql or final."
        except Exception as e:
            ok, out = False, f"{type(e).__name__}: {e}"
        log.event("tool_call", step=step, tool=tool, input=args, ok=ok, output=out,
                  duration_ms=int((time.perf_counter() - t0) * 1000),
                  thought=action.get("thought"))
        return out

    def _exec(self, sess, sql, executed):
        key = normalize_sql(sql)
        if key not in executed:
            executed[key] = sess.run_sql(sql)
        return executed[key]

    def _observe(self, r):
        """What the model gets back from run_sql: never the full result."""
        if not r["ok"]:
            return f"SQL ERROR: {r['error']}"
        head = f"OK: {r['row_count']} row(s){'+ (truncated)' if r['truncated'] else ''}; columns: " + \
               ", ".join(f"{c} {t}" for c, t in zip(r["columns"], r["types"]))
        if self.preview_rows <= 0:
            return head
        prev = redact_rows(r["columns"], r["rows"][: self.preview_rows])
        return head + f"\nfirst {len(prev)} row(s):\n" + _fmt_table(r["columns"], prev)

    def _finish(self, final, sess, executed, res, log):
        """Return True when the run is finished; otherwise set res._retry_msg for the model."""
        if not isinstance(final, dict):
            res._retry_msg = 'The "final" value must be an object with "sql" and "summary", or "cannot_answer".'
            return False
        if final.get("cannot_answer"):
            res.status, res.summary = "refused", str(final["cannot_answer"])
            log.event("final", status="refused", reason=res.summary)
            return True
        sql = final.get("sql")
        if not sql:
            res._retry_msg = 'Final answer needs "sql" (or "cannot_answer").'
            return False
        grounding = final.get("grounding")
        if not isinstance(grounding, dict) or not grounding:
            log.event("final_rejected", reason="no_grounding", sql=sql)
            res._retry_msg = ('Final answer needs "grounding": {"<thing asked for>": "<table.column or expression used>"}. '
                              'Add it and finish again, or use cannot_answer if the data does not exist.')
            return False
        missing = [k for k, v in grounding.items() if str(v).strip().lower() in NO_MATCH]
        if missing:
            log.event("final_rejected", reason="ungrounded", missing=missing, grounding=grounding, sql=sql)
            res._retry_msg = (f"Your grounding says there is no column for: {missing}. Do NOT substitute a different column. "
                              "If the data does not exist, finish with cannot_answer explaining what is missing.")
            return False
        r = self._exec(sess, sql, executed)
        if not r["ok"]:
            res._retry_msg = f"Your final SQL failed: {r['error']}. Fix it and finish again."
            log.event("final_rejected", sql=sql, error=r["error"])
            return False
        res.status, res.sql, res.summary = "answered", sql.strip().rstrip(";"), str(final.get("summary", ""))
        res.columns, res.rows, res.truncated = r["columns"], r["rows"], r["truncated"]
        log.event("final", status="answered", sql=res.sql, summary=res.summary, grounding=grounding, row_count=r["row_count"],
                  columns=r["columns"], preview=redact_rows(r["columns"], r["rows"][:5]))
        return True