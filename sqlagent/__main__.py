import argparse
import sys

from .agent import Agent
from .db import Database
from .llm import LLMError, make_llm


def print_table(columns, rows, limit=25):
    shown = [[str(v) for v in r] for r in rows[:limit]]
    widths = [max(len(c), *(len(r[i]) for r in shown)) if shown else len(c) for i, c in enumerate(columns)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths))
    print(line(columns)); print(line(["-" * w for w in widths]))
    for r in shown:
        print(line(r))
    if len(rows) > limit:
        print(f"... {len(rows) - limit} more row(s)")


def main():
    p = argparse.ArgumentParser(prog="sqlagent", description="Ask a plain-English question about a local dataset.")
    p.add_argument("question")
    p.add_argument("--data", default="data/tpch")
    p.add_argument("--logs", default="runs")
    p.add_argument("--provider"); p.add_argument("--model")
    p.add_argument("--preview-rows", type=int, default=5, help="result rows the model may see (0 = none)")
    a = p.parse_args()
    try:
        agent = Agent(Database(a.data), make_llm(a.provider, a.model), a.logs, preview_rows=a.preview_rows)
    except (LLMError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")
    r = agent.run(a.question)
    print(f"\nQuestion: {r.question}\nStatus:   {r.status}")
    if r.status == "answered":
        print(f"\nSQL:\n{r.sql}\n")
        print_table(r.columns, r.rows)
        print(f"\n{r.summary}")
    else:
        print(f"\n{r.summary}")
    print(f"\n[{r.steps} model call(s), {r.tokens_in} in / {r.tokens_out} out tokens, {r.elapsed_ms/1000:.1f}s]  log: {r.log_path}")
    sys.exit(0 if r.status != "failed" else 1)


if __name__ == "__main__":
    main()
