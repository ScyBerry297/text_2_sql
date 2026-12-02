"""Pretty-print a run log so a stranger can follow it: python -m sqlagent.show runs/<id>.jsonl"""
import sys
import textwrap

from .logger import read_log


def main():
    for ev in read_log(sys.argv[1]):
        k, t = ev["event"], f"{ev['t_ms']:>6}ms"
        if k == "run_start":
            print(f"{t} RUN     question={ev['question']!r} model={ev['model']}")
        elif k == "plan":
            print(f"{t} PLAN    {ev['text']}")
        elif k == "llm_call":
            print(f"{t} LLM     step={ev['step']} in={ev['tokens_in']} out={ev['tokens_out']} latency={ev['latency_ms']}ms retries={ev['retries']}")
        elif k == "tool_call":
            print(f"{t} TOOL    {ev['tool']} {ev['input']} -> {'ok' if ev['ok'] else 'ERROR'} ({ev['duration_ms']}ms)")
            print(textwrap.indent(ev["output"], " " * 17))
        elif k in ("final", "final_rejected", "parse_error", "error"):
            print(f"{t} {k.upper():8}{ {x: v for x, v in ev.items() if x not in ('t_ms', 'event', 'run_id')} }")
        elif k == "run_end":
            print(f"{t} END     status={ev['status']} total={ev['elapsed_ms']}ms tokens={ev['tokens_in']}+{ev['tokens_out']}")


if __name__ == "__main__":
    main()
