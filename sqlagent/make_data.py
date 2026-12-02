"""Generate TPC-H as parquet into data/tpch (scale factor 0.1 by default, fast)."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def has_data(path):
    p = Path(path)
    return p.is_dir() and (any(p.glob("*.parquet")) or any(p.glob("*.csv")))


def generate(scale="0.1", out="data/tpch", force=False):
    if has_data(out) and not force:
        print(f"Data already in {out} (use --force to regenerate).")
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    # look next to the running Python first, so it works even if the venv is not activated
    search = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    exe = shutil.which("tpchgen-cli", path=search)
    if not exe:
        sys.exit("error: tpchgen-cli not found. Run: pip install -r requirements.txt")
    print(f"Generating TPC-H sample data (scale {scale}) ...")
    r = subprocess.run([exe, "parquet", "-s", str(scale), "--output-dir", out],
                       capture_output=True, text=True)   # quiet on success, full output on failure
    if r.returncode != 0:
        sys.exit(f"error: data generation failed:\n{r.stdout}{r.stderr}")
    print(f"Done: TPC-H data written to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", default="0.1", help="TPC-H scale factor (0.01 tiny, 0.1 default, 1 = 6M lineitem rows)")
    p.add_argument("--out", default="data/tpch")
    p.add_argument("--force", action="store_true", help="regenerate even if data already exists")
    a = p.parse_args()
    generate(a.scale, a.out, a.force)


if __name__ == "__main__":
    main()