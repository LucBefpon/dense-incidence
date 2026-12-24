"""Verify the archived files and reproduce all five finite test suites."""
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split("  ", 1)
        if sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch for {filename}")
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    for script in sorted((ROOT / 'checks').glob('*.py')):
        name = script.stem
        run = subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "checks" / f"{name}.py")],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, check=True,
        )
        expected = (ROOT / "expected" / f"{name}.txt").read_bytes()
        if run.stdout.splitlines() != expected.splitlines():
            sys.stdout.buffer.write(run.stdout)
            raise SystemExit(f"Output mismatch for {name}. Reference version is CPython 3.14.2.")
        print(f"PASS {name}", flush=True)


if __name__ == "__main__":
    main()
