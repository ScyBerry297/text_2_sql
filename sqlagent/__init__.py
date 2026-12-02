"""Text-to-SQL agent: plain-English question in, answer + exact SQL out."""
import os
from pathlib import Path


def _read_text_any(p):
    """Read a text file saved as UTF-8, UTF-8 with BOM (Notepad), or UTF-16 (PowerShell '>')."""
    raw = p.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig", errors="replace")


def _load_dotenv(path=".env"):
    """Read KEY=value lines from ./.env into the environment. Real environment variables win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in _read_text_any(p).splitlines():
        line = line.strip().lstrip("\ufeff")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()