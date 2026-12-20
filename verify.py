"""Check the archived inputs and optionally reproduce the Section 6 measurements."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reproduction" / "empirical"


def verify_inputs():
    entries = (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    if len(entries) != 10:
        raise ValueError("Expected ten archived inputs.")
    for line in entries:
        expected, name = line.split()
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch for {name}")
    print(f"Verified {len(entries)} archived inputs.", flush=True)


def run(script, *args):
    subprocess.run([sys.executable, "-B", DATA / script, *args], cwd=DATA, check=True)


def check_estimates(directory, prefix, n, saving, hit_change, improved):
    # Each dialogue has the same row index under the two field orders.
    def read(order):
        path = directory / f"{prefix}_{order}_first.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    left, right = read("type"), read("area")
    if len(left) != n or len(right) != n:
        raise ValueError(f"Unexpected sample size for {prefix}")

    def paired(key):
        return [(float(a[key]) + float(b[key])) / 2 for a, b in zip(left, right)]

    # The percentage uses the two means before rounding, not row-wise percentages.
    reduction = 100 * (1 - mean(paired("shared")) / mean(paired("fresh")))
    delta = mean(paired("delta_hit_pp"))
    wins = sum(r < p for r, p in zip(paired("roll"), paired("path")))
    if not (math.isclose(reduction, saving, abs_tol=1e-7)
            and math.isclose(delta, hit_change, abs_tol=1e-7) and wins == improved):
        raise ValueError(f"Unexpected {prefix} estimates: {reduction}, {delta}, {wins}")
    print(f"Checked {n} dialogues: {reduction:.2f}% fewer checks, "
          f"hit change {delta:+.3f} pp, Roll 1 improved on {wins}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Run both samples with NumPy.")
    args = parser.parse_args()
    verify_inputs()
    if not args.replay:
        return
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run the replay.")
    for prefix, n, reduction, delta, wins in [
        ("hotel", 103, 7.35345532, -0.28603341, 6),
        ("dev", 215, 6.75504043, -0.32980198, 9),
    ]:
        flags = ["--dev"] if prefix == "dev" else []
        with tempfile.TemporaryDirectory(prefix="lookahead-") as tmp:
            directory = Path(tmp).resolve()
            run("replay.py", "--out", directory, *flags)
            run("paired.py", directory, *flags)
            check_estimates(directory, prefix, n, reduction, delta, wins)


if __name__ == "__main__":
    main()
