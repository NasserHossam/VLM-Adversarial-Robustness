"""95% confidence intervals for every attack success rate, from the saved results (no model needed).

Each rate is k successes out of n clean-correct images. The Wilson score interval shows how far
it could move with a different draw of images. It does not cover other seeds, classes or datasets.
Usage: python intervals.py -> results/confidence_intervals.md
"""
import json
from math import sqrt

from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "confidence_intervals.md"
Z = 1.959964


def wilson(rate, n):
    centre = (rate + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * sqrt(rate * (1 - rate) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def cell(rate, n):
    if rate is None or not n:
        return "-"
    lo, hi = wilson(rate, n)
    return f"{100 * rate:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def rows(node, path=(), n=None):
    """Yield (label, n, column, rate) for every success rate anywhere in a results file."""
    n = node.get("n_clean_correct", n)
    for key, value in node.items():
        if isinstance(value, dict):
            yield from rows(value, path + (key,), n)
        elif "success" in key and n:
            yield " / ".join(path), n, key, value


def main():
    lines = ["# 95% confidence intervals", "",
             "Wilson score intervals for each attack success rate: rate [low, high], n = clean-correct images.",
             "Made by `src/intervals.py`. They cover the choice of images only, not seeds, classes or datasets."]
    files = sorted(RESULTS.glob("*.json")) + sorted(RESULTS.glob("qwen*/*.json"))
    for f in files:
        table = {}
        for label, n, column, rate in rows(json.loads(f.read_text())):
            table.setdefault((label, n), {})[column] = rate
        if not table:
            continue
        cols = list(dict.fromkeys(c for r in table.values() for c in r))
        lines += ["", f"## {f.relative_to(RESULTS).as_posix()}", "",
                  "| Setting | n | " + " | ".join(c.replace("_", " ") for c in cols) + " |",
                  "|---" * (len(cols) + 2) + "|"]
        for (label, n), r in table.items():
            lines.append(f"| {label or 'all'} | {n} | " + " | ".join(cell(r.get(c), n) for c in cols) + " |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT}: {sum(l.startswith('| ') for l in lines)} table lines")


if __name__ == "__main__":
    lo, hi = wilson(1.0, 40)
    assert abs(lo - 0.912) < 0.001 and hi == 1.0      # textbook value for 40/40
    main()
