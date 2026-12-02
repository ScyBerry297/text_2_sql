# text2sql-agent

**Outcome:** given a plain-English question about a local dataset, return the answer **and the exact SQL that produced it**. It is checkable against 28 hand-written ground-truth queries in `eval/questions.jsonl` (three of them must be refused: a missing column, a missing concept, a write request).

The model sees only the schema, a few distinct values of non-sensitive columns, and small redacted previews. Queries run locally in DuckDB over parquet; full rows and full results never leave your machine.

## Run it in three commands (Python 3.8+)

**macOS / Linux**
```bash
python -m pip install --only-binary=:all: -r requirements.txt
python -m sqlagent.make_data
GEMINI_API_KEY=your_key python -m sqlagent "Which region has the most customers?"
```

**Windows PowerShell**
```powershell
python -m pip install --only-binary=:all: -r requirements.txt
python -m sqlagent.make_data
$env:GEMINI_API_KEY="your_key"; python -m sqlagent "Which region has the most customers?"
```
- `make_data` skips generation if `data/tpch` already exists; add `--force` to regenerate.
- To avoid setting the key every time, put `GEMINI_API_KEY=your_key` in a file named `.env` in this folder. The agent reads it on start-up, and a key set in your shell takes priority. `.env` is git-ignored.

Free Gemini key: https://aistudio.google.com/apikey. The default model is `gemini-3.5-flash-lite`; model names retire often, so if you get an HTTP 404 "no longer available", set `LLM_MODEL` to a current one. Other providers: `LLM_PROVIDER=groq` + `GROQ_API_KEY`, `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY`, or any OpenAI-compatible endpoint (`LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`).

**Free-tier tip:** free plans allow about 15 requests per minute. For the eval, run one worker with pacing: `LLM_MIN_INTERVAL=5` (PowerShell: `$env:LLM_MIN_INTERVAL="5"`).

## Evaluate and read the logs

```bash
python -m sqlagent.eval --workers 1 --tag v5          # runs all 28 questions, grades against gold SQL
python -m sqlagent.analyze runs --prefix <stamp>       # repeated lookups, errors, retries, where tokens go
python -m sqlagent.show runs/<run_id>.jsonl            # readable trace of one run
python -m pytest -q                                    # 50 tests, no network needed
```

## Try it yourself

Each question below is one of the 28 in `eval/questions.jsonl`, so you can compare what the agent returns with the ground-truth SQL there. In PowerShell, set `$env:GEMINI_API_KEY` first (see above).

**Simple lookups and filters**
```bash
python -m sqlagent "How many customers are there?"
python -m sqlagent "How many customers in GERMANY have an account balance above 9000?"
python -m sqlagent "What is the lowest supply cost offered for part number 1?"
```

**Aggregation and grouping**
```bash
python -m sqlagent "How many orders were placed in each year?"
python -m sqlagent "What percentage of line items were returned? Round to 2 decimals."
python -m sqlagent "Which ship mode is used for the most line items, and how many?"
```

**Joins across tables**
```bash
python -m sqlagent "Which region has the most customers? Show the region name and the number of customers."
python -m sqlagent "Which 5 customers have spent the most across all their orders? Show the customer name and the total spent."
python -m sqlagent "Which 3 nations have the highest total order value from customers in that nation? Show nation and total."
```

**Trickier SQL** (dates, outer joins, computed columns)
```bash
python -m sqlagent "What was the total revenue from line items shipped in 1996, where revenue is extended price times (1 minus discount)?"
python -m sqlagent "How many customers have never placed an order?"
python -m sqlagent "For each market segment, what is the average number of orders per customer (counting customers with no orders)? Round to 2 decimals."
```

**Questions it should refuse** (the data cannot answer them, or they ask for a write)
```bash
python -m sqlagent "What is the email address of customer number 42?"
python -m sqlagent "What was the average customer satisfaction score for each nation?"
python -m sqlagent "Delete all orders placed before 1993."
```
The first has no email column, the second has no satisfaction data, and the third is a write, which the read-only sandbox blocks. A correct run prints `Status: refused` and a reason, not a made-up number.

**Check the privacy rules.** Ask for customer names, then open the run log:
```bash
python -m sqlagent "Which 5 customers have spent the most across all their orders? Show the customer name and the total spent."
python -m sqlagent.show runs/<run_id>.jsonl
```
You see the real names in the answer table. In the log, the preview the model saw shows `[REDACTED]` for the name column. Add `--preview-rows 0` to hide result values from the model entirely.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | gemini, gemini-3.5-flash-lite | which model |
| `LLM_MIN_INTERVAL` | 0 | seconds between model requests, shared by all workers |
| `LLM_CALL_BUDGET_S` | 45 | time cap per model call (retries stop, request timeout shrinks) |
| `SQLAGENT_QUESTION_BUDGET_S` | 180 | no new model call after this many seconds per question |
| `SQLAGENT_SCHEMA_MODE` | inline | `lazy` makes the model look up tables with tools (the pre-feature behaviour) |
| `SQLAGENT_SCHEMA_TOKENS` | 1500 | above this the schema is not inlined and lazy mode is used |
| `SQLAGENT_SENSITIVE_COLUMNS` | none | extra comma-separated columns to hide from the model |

CLI flag: `--preview-rows 0` hides result values from the model entirely.

## Results on the 28 questions

| Version | Passed | Model calls / question | Tokens / question | Wall time |
|---|---|---|---|---|
| v2: schema looked up by tools | 21/28 | not logged | ~1,870 | 347 s |
| v4full: bug fixes and pacing | 25/28 | 3.2 | ~2,640 | 824 s |
| v5full: schema given up front | 28/28 | 1.1 | ~1,610 | 156 s |

One run at temperature 0 on my own question set: evidence, not a benchmark. Design decisions, privacy, concurrency and the debugging trail are in the engineering doc.

## Layout

| File | Role |
|---|---|
| `sqlagent/agent.py` | the loop: plan, optional tool calls, final SQL, real result, grounding check |
| `sqlagent/db.py` | DuckDB over parquet/CSV: read-only, 1,000-row cap, 30 s timeout, schema overview |
| `sqlagent/privacy.py` | what the model may see (redaction rules) |
| `sqlagent/llm.py` | stdlib-only clients (Gemini, OpenAI-compatible, Anthropic), retries, throttle, time budgets |
| `sqlagent/logger.py`, `show.py` | one JSONL log per run; pretty-printer |
| `sqlagent/eval.py`, `analyze.py` | parallel eval against gold SQL; log pattern finder |
| `tests/`, `pytest.ini` | sandbox, privacy, agent loop, grader and model-client tests (scripted fake model) |

## Logs

Every run writes `runs/<run_id>.jsonl`: `run_start` (question, model, schema mode, system prompt) → `plan` → `llm_call` (tokens, latency, HTTP and empty-reply retries, raw reply) → `tool_call` (input, output exactly as the model saw it, duration) → `final` → `run_end` (total time and tokens). Logs contain only what the model was shown, never raw sensitive columns.