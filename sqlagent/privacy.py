"""What the model is allowed to see.

Rule: the model sees schema, a few sample rows and a small preview of query
results, with sensitive columns replaced by a placeholder. Full result sets are
computed and shown locally only. Logs contain only what the model saw.
"""
import os
import re

# Explicit denylist (TPC-H person-ish columns) + patterns that catch typical PII names.
SENSITIVE_EXACT = {"c_name", "s_name"}
SENSITIVE_PATTERN = re.compile(r"(comment|address|phone|email|e_mail|ssn|passport|iban|card_?no|password)", re.I)
REDACTED = "[REDACTED]"   # not <angle brackets>: they may be read as markup by some models
MAX_CELL_CHARS = 40


def is_sensitive(column: str) -> bool:
    extra = {c.strip().lower() for c in os.environ.get("SQLAGENT_SENSITIVE_COLUMNS", "").split(",") if c.strip()}
    c = column.lower()
    return c in SENSITIVE_EXACT or c in extra or bool(SENSITIVE_PATTERN.search(c))


def _cell(v):
    s = str(v)
    return s if len(s) <= MAX_CELL_CHARS else s[: MAX_CELL_CHARS - 1] + "…"


def redact_rows(columns, rows):
    """Return rows safe to show a model: sensitive columns masked, long cells cut."""
    mask = [is_sensitive(c) for c in columns]
    return [tuple(REDACTED if m else _cell(v) for m, v in zip(mask, r)) for r in rows]