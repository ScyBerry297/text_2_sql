"""One JSONL file per run. Each line is one event, flushed immediately so a crash still leaves a trail."""
import json
import time
from pathlib import Path


class RunLog:
    def __init__(self, log_dir, run_id):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(log_dir) / f"{run_id}.jsonl"
        self.run_id = run_id
        self._t0 = time.perf_counter()
        self._f = open(self.path, "w", encoding="utf-8")

    def event(self, kind, **fields):
        rec = {"t_ms": int((time.perf_counter() - self._t0) * 1000), "event": kind, "run_id": self.run_id, **fields}
        self._f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self):
        self._f.close()


def read_log(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
