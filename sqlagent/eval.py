"""Run the agent over eval/questions.jsonl in parallel and grade against hand-written gold SQL.

    python -m sqlagent.eval --workers 2

Grading compares result *values*, not SQL text: extra columns and column order are tolerated, row order only
matters when the gold query has ORDER BY. Numbers are compared to 2 decimals.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from .agent import Agent
from .db import Database
from .llm import make_llm


def norm(v):
    if isinstance(v, (Decimal, float)):
        return round(float(v), 2)
    if isinstance(v, int) and not isinstance(v, bool):
        return round(float(v), 2)
    if isinstance(v, (date, datetime)):
        return str(v)
    return v


def _key(v):
    return (v is None, str(v))


def results_match(gold_cols, gold_rows, cols, rows, ordered):
    """True if the model result contains the gold columns (any order, extra columns allowed) with equal rows."""
    if len(gold_rows) != len(rows):
        return False, f"row count {len(rows)} != gold {len(gold_rows)}"
    g = [[norm(r[i]) for r in gold_rows] for i in range(len(gold_cols))]
    m = [[norm(r[i]) for r in rows] for i in range(len(cols))]
    chosen = []
    for gi, gcol in enumerate(g):
        cand = [j for j, mcol in enumerate(m) if sorted(map(_key, mcol)) == sorted(map(_key, gcol)) and j not in chosen]
        if not cand:
            return False, f"no model column matches gold column {gi}"
        chosen.append(cand[0])
    proj = [tuple(m[j][i] for j in chosen) for i in range(len(rows))]
    gold = [tuple(g[j][i] for j in range(len(g))) for i in range(len(gold_rows))]
    if ordered:
        return (proj == gold), "row order/values differ" if proj != gold else ""
    ok = sorted(map(lambda r: tuple(map(_key, r)), proj)) == sorted(map(lambda r: tuple(map(_key, r)), gold))
    return ok, "" if ok else "rows differ (columns matched individually but not jointly)"


def grade(q, res, gold_sess):
    if q.get("expect") == "refuse":
        return (res.status == "refused"), ("" if res.status == "refused" else f"expected refusal, got {res.status}")
    if res.status != "answered":
        return False, f"status={res.status}: {res.summary[:120]}"
    g = gold_sess.run_sql(q["gold_sql"])
    if not g["ok"]:
        return False, f"GOLD SQL BROKEN: {g['error']}"
    ordered = "order by" in q["gold_sql"].lower()
    return results_match(g["columns"], g["rows"], res.columns, res.rows, ordered)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tpch"); p.add_argument("--logs", default="runs")
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--workers", type=int, default=2, help="parallel runs (keep low on free-tier rate limits)")
    p.add_argument("--provider"); p.add_argument("--model")
    p.add_argument("--only", help="comma-separated question ids")
    p.add_argument("--tag", default="", help="label for this eval run, e.g. v1 / v2")
    a = p.parse_args()

    qs = [json.loads(l) for l in open(a.questions) if l.strip()]
    if a.only:
        qs = [q for q in qs if q["id"] in set(a.only.split(","))]
    db = Database(a.data)
    agent = Agent(db, make_llm(a.provider, a.model), a.logs)
    gold_sess = db.session()
    stamp = time.strftime("%Y%m%d-%H%M%S")

    def one(q):
        res = agent.run(q["question"], run_id=f"{stamp}{'-' + a.tag if a.tag else ''}-{q['id']}")
        return q, res

    t0 = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:      # runs are independent; steps within a run are not
        for q, res in ex.map(one, qs):
            ok, why = grade(q, res, gold_sess)
            rows.append({"id": q["id"], "pass": ok, "why": why, "status": res.status, "steps": res.steps,
                         "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "ms": res.elapsed_ms,
                         "sql": res.sql, "log": res.log_path})
            print(f"{'PASS' if ok else 'FAIL'} {q['id']} steps={res.steps} tok={res.tokens_in + res.tokens_out} {res.elapsed_ms/1000:.1f}s {why}")
    n = len(rows); passed = sum(r["pass"] for r in rows)
    print(f"\n{passed}/{n} passed | wall {time.perf_counter() - t0:.0f}s | tokens {sum(r['tokens_in'] + r['tokens_out'] for r in rows)}")
    out = Path("eval") / f"results-{stamp}{'-' + a.tag if a.tag else ''}.json"
    out.write_text(json.dumps(rows, indent=2, default=str))
    print(f"results: {out}\nnext: python -m sqlagent.analyze {a.logs} --prefix {stamp}")


if __name__ == "__main__":
    main()
