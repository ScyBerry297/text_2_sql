"""Read run logs and surface patterns worth investigating (this is the Phase 2 starting point, not the diagnosis).

    python -m sqlagent.analyze runs --prefix 20261202-2100

Detectors: repeated identical tool calls, repeated schema lookups, SQL errors by type, runs that hit the step
limit, where tokens go (per step type), slowest steps.
"""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from .logger import read_log


def error_kind(msg):
    m = re.match(r"SQL ERROR: (\w+ Error)", msg or "")
    return m.group(1) if m else "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="?", default="runs"); p.add_argument("--prefix", default="")
    a = p.parse_args()
    files = sorted(Path(a.logs).glob(f"{a.prefix}*.jsonl"))
    if not files:
        raise SystemExit("no logs found")
    runs = []
    for f in files:
        ev = read_log(f)
        runs.append((f.stem, ev))

    n = len(runs)
    repeats, schema_repeats, errors = [], [], Counter()
    err_runs, step_limit, tok_by_tool = [], [], defaultdict(int)
    slow = []
    llm_errors, llm_retries, slow_llm = Counter(), 0, []
    http_r = empty_r = calls = 0
    statuses = Counter()
    total_tok = total_ms = 0
    for rid, ev in runs:
        end = next((e for e in ev if e["event"] == "run_end"), {})
        statuses[end.get("status", "crashed")] += 1
        total_tok += end.get("tokens_in", 0) + end.get("tokens_out", 0)
        total_ms += end.get("elapsed_ms", 0)
        seen, tool_seq = Counter(), []
        last_tool = None
        for e in ev:
            if e["event"] == "tool_call":
                key = (e["tool"], str(sorted((e["input"] or {}).items())))
                seen[key] += 1
                last_tool = e["tool"]
                if not e["ok"]:
                    errors[error_kind(e["output"])] += 1
                    err_runs.append(rid)
                slow.append((e["duration_ms"], rid, e["tool"]))
            elif e["event"] == "error":
                llm_errors[re.sub(r"\s+", " ", e["error"])[:110]] += 1
            elif e["event"] == "llm_call":
                llm_retries += e.get("retries", 0)
                http_r += e.get("http_retries", 0); empty_r += e.get("empty_retries", 0); calls += 1
                slow_llm.append((e["latency_ms"], rid, e["step"], e.get("retries", 0)))
                # tokens are attributed to the tool that was called just before this model turn
                tok_by_tool[last_tool or "initial"] += e["tokens_in"] + e["tokens_out"]
        for (tool, args), c in seen.items():
            if c > 1:
                (schema_repeats if tool in ("describe_table", "list_tables") else repeats).append((rid, tool, args, c))
        if end.get("status") == "failed":
            step_limit.append(rid)

    print(f"{n} runs | status: {dict(statuses)} | avg tokens {total_tok // n} | avg time {total_ms / n / 1000:.1f}s\n")
    print(f"Repeated schema lookups (same table described/listed more than once in a run): {len(schema_repeats)}")
    for r in schema_repeats[:10]:
        print("   ", r)
    print(f"\nRepeated identical run_sql calls: {len(repeats)}")
    for r in repeats[:10]:
        print("   ", r)
    print(f"\nTool errors by kind: {dict(errors)}  (in {len(set(err_runs))} runs)")
    print(f"Failed runs (gave up / crashed): {step_limit}")
    print(f"\nModel-call errors that ended a run: {sum(llm_errors.values())}")
    for k, v in llm_errors.most_common(5):
        print(f"    {v}x {k}")
    print(f"Model calls: {calls} ({calls / n:.1f} per question) | retries total {llm_retries} = "
          f"HTTP/network {http_r} + empty replies {empty_r}  (older logs only have the total)")
    print("Slowest model calls (ms, run, step, retries):")
    for ms, rid, st, rt in sorted(slow_llm, reverse=True)[:6]:
        print(f"    {ms:>6}  {rid}  step={st}  retries={rt}")
    print("\nTokens by preceding step type (what the model was reacting to):")
    for k, v in sorted(tok_by_tool.items(), key=lambda kv: -kv[1]):
        print(f"    {str(k):16}{v:>9}  ({100 * v / max(total_tok, 1):.0f}%)")
    print("\nSlowest tool calls:")
    for ms, rid, tool in sorted(slow, reverse=True)[:5]:
        print(f"    {ms:>6}ms  {tool:14} {rid}")
    print("\nNext: open the logs behind each pattern with  python -m sqlagent.show runs/<id>.jsonl")


if __name__ == "__main__":
    main()