"""DuckDB over local parquet/CSV, locked down so generated SQL can only read."""
import re
import threading
import time
from pathlib import Path

import duckdb

from .privacy import is_sensitive, redact_rows

MAX_ROWS = 1000          # hard cap on rows materialised per query
QUERY_TIMEOUT_S = 30


def _norm(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).strip()


class Database:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir).resolve()
        files = sorted(list(self.data_dir.glob("*.parquet")) + list(self.data_dir.glob("*.csv")))
        if not files:
            raise FileNotFoundError(f"No .parquet/.csv files in {self.data_dir}. Run: python -m sqlagent.make_data")
        self._con = duckdb.connect(":memory:")
        self._lock = threading.Lock()
        self._overview = None
        self.tables = {}
        for f in files:
            reader = "read_parquet" if f.suffix == ".parquet" else "read_csv_auto"
            self._con.execute(f'CREATE VIEW "{f.stem}" AS SELECT * FROM {reader}(\'{f.as_posix()}\')')
            self.tables[f.stem] = f
        # Lock down: only this directory is readable, nothing writable, config frozen.
        self._con.execute(f"SET allowed_directories=['{self.data_dir.as_posix()}']")
        self._con.execute("SET enable_external_access=false")
        self._con.execute("SET lock_configuration=true")

    def _build_overview(self):
        cur = self._con.cursor()
        lines = []
        for t in self.tables:
            n = cur.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            cols = []
            for name, typ, *_ in cur.execute(f'DESCRIBE "{t}"').fetchall():
                piece = f"{name} {typ}"
                if is_sensitive(name):
                    piece += " (sensitive)"
                elif typ == "VARCHAR":
                    vals = [r[0] for r in cur.execute(
                        f'SELECT DISTINCT "{name}" FROM "{t}" WHERE "{name}" IS NOT NULL LIMIT 9').fetchall()]
                    if 0 < len(vals) <= 8:
                        piece += " {" + "|".join(sorted(str(v)[:20] for v in vals)) + "}"
                cols.append(piece)
            lines.append(f"{t} ({n} rows): " + ", ".join(cols))
        return "\n".join(lines)

    def schema_overview(self, max_tokens=1500):
        """Compact schema (names, types, categorical values, no row data) for the prompt.
        Returns None when it would exceed max_tokens (~4 chars/token): the agent then falls back to lazy tools."""
        with self._lock:
            if self._overview is None:
                self._overview = self._build_overview()
        return self._overview if len(self._overview) // 4 <= max_tokens else None

    def session(self):
        """Independent cursor: one per agent run, so runs can execute in parallel."""
        return Session(self)


class Session:
    def __init__(self, db: Database):
        self.db = db
        self.cur = db._con.cursor()

    # -- schema tools -------------------------------------------------------
    def list_tables(self):
        out = []
        for t in self.db.tables:
            n = self.cur.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            out.append({"table": t, "rows": n})
        return out

    def describe(self, table: str, n_samples: int = 3):
        if table not in self.db.tables:
            raise ValueError(f"Unknown table '{table}'. Known tables: {', '.join(self.db.tables)}")
        cols = self.cur.execute(f'DESCRIBE "{table}"').fetchall()
        names = [c[0] for c in cols]
        cur = self.cur.execute(f'SELECT * FROM "{table}" LIMIT {int(n_samples)}')
        samples = redact_rows(names, cur.fetchall())
        return {"table": table, "columns": [{"name": c[0], "type": c[1]} for c in cols], "sample_rows": samples}

    # -- query tool ---------------------------------------------------------
    def run_sql(self, sql: str, timeout_s: int = QUERY_TIMEOUT_S):
        """Run one read-only statement. Never raises: returns {ok, ...}."""
        t0 = time.perf_counter()
        try:
            stmts = self.cur.extract_statements(sql)
        except Exception as e:
            return {"ok": False, "error": f"Parser Error: {e}", "elapsed_ms": 0}
        if len(stmts) != 1:
            return {"ok": False, "error": "Exactly one statement is allowed.", "elapsed_ms": 0}
        if stmts[0].type != duckdb.StatementType.SELECT:
            return {"ok": False, "error": f"Only SELECT queries are allowed (got {stmts[0].type.name}).", "elapsed_ms": 0}
        timer = threading.Timer(timeout_s, self.cur.interrupt)
        timer.start()
        try:
            res = self.cur.execute(sql)
            columns = [d[0] for d in res.description]
            types = [str(d[1]) for d in res.description]
            rows = res.fetchmany(MAX_ROWS + 1)
            truncated = len(rows) > MAX_ROWS
            rows = rows[:MAX_ROWS]
            return {"ok": True, "columns": columns, "types": types, "rows": rows,
                    "truncated": truncated, "row_count": len(rows),
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
        except duckdb.InterruptException:
            return {"ok": False, "error": f"Query exceeded {timeout_s}s and was cancelled.",
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
        except Exception as e:
            return {"ok": False, "error": str(e), "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
        finally:
            timer.cancel()


normalize_sql = _norm