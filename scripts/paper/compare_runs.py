#!/usr/bin/env python3
"""Compare fresh scored GPU runs with the paper, cell by cell.

  python scripts/paper/compare_runs.py <scored runs dir> [--out FILE] [--data DIR]

  stall_s            pause minus that method's own detection time (the paper's stall rule), standard stop
  tokens_recomputed  tokens the method recomputes after the failure
  long_ttft_s        TTFT of the long request the failure interrupted in prefill, mixed stop
Methods (the column prefixes of the tables): Mendset, B4F (reroute with KV transfer from host memory), B4K (reroute
with KV transfer from a file tier), B4 (reroute and recompute) and RB (reboot and restart).
--out FILE also writes the rows as CSV. Exit status: 0 when at least one cell was compared, 3 when no fresh cell has a
paper value (for example gpt-oss cells only), 1 on missing or ambiguous tables or an error.
"""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("Mendset", "B4F", "B4K", "B4", "RB")
NUM = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")


def value(s):
    """A number from a table cell: '8.37', '145.409 s (144.0 to 146.7, 2 of 2)', '67911 and 67399' (median), or None."""
    s = (s or "").split("(")[0].strip()
    parts = [p.split()[0] if p.split() else "" for p in s.split(" and ")]
    if not parts or not all(NUM.match(p) for p in parts):
        return None
    return statistics.median(float(p) for p in parts)


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def find(folder):
    """The three fresh tables under a scorer output folder or a results folder."""
    folder = Path(folder)
    for d in (folder / "pkg" / "results", folder / "results", folder):
        got = {k: sorted(d.glob("*_" + k + ".csv")) for k in ("table", "pause_breakdown", "kept_lost")}
        if all(got.values()):
            many = [k for k, v in got.items() if len(v) > 1]
            if many:
                sys.exit("compare_runs: more than one %s table in %s" % (" and ".join(many), d))
            return {k: v[0] for k, v in got.items()}
    sys.exit("compare_runs: no *_table.csv, *_pause_breakdown.csv and *_kept_lost.csv under %s" % folder)


def metrics(table, breakdown, kept):
    """{(model, dataset, load, context, stop, arm, metric): value or None}."""
    det = {(r["model"], r["dataset"], r["load"], r["context"], r["case"], r["arm"]): value(r["detection_s"]) for r in breakdown}
    out = {}
    for r in table:
        cell = (r["model"], r["dataset"], r["load"], r["context"], r["stop"])
        for a in ARMS:
            if r["stop"] == "standard":
                p, d = value(r.get(a + "_pause_s")), det.get(cell + (a,))
                out[cell + (a, "stall_s")] = p - d if p is not None and d is not None else None
            else:
                out[cell + (a, "long_ttft_s")] = value(r.get(a + "_long_ttft_s"))
    for r in kept:
        out[(r["model"], r["dataset"], r["load"], r["context"], r["case"], r["arm"], "tokens_recomputed")] = value(r["tokens_recomputed"])
    return out


def fmt(x):
    return "NA" if x is None else ("%d" % x if float(x).is_integer() and abs(x) >= 1000 else "%.3f" % x)


def main():
    ap = argparse.ArgumentParser(description="Compare fresh scored GPU runs with the paper, cell by cell.")
    ap.add_argument("runs", help="the score_runs.py output folder (or a folder with the result tables)")
    ap.add_argument("--out", help="also write the rows to this CSV file")
    ap.add_argument("--data", default=str(ROOT / "data" / "paper"), help="the paper's data (default: data/paper)")
    a = ap.parse_args()
    f = find(a.runs)
    fresh = metrics(read(f["table"]), read(f["pause_breakdown"]), read(f["kept_lost"]))
    res = Path(a.data) / "results"
    paper = metrics(read(res / "main_table.csv"), read(res / "pause_breakdown.csv"), read(res / "kept_lost.csv"))
    head = ("model", "dataset", "load", "context", "stop", "arm", "metric", "fresh", "paper", "fresh/paper")
    rows, ratios = [], []
    for k in sorted(fresh):
        x, y = fresh[k], paper.get(k)
        if x is None and y is None:
            continue
        if x is not None and y is not None and y != 0:
            q = "%.3f" % (x / y)
            ratios.append(x / y)
        else:
            q = "both 0" if x == 0 and y == 0 else "NA"
        rows.append(k + (fmt(x), fmt(y), q))
    print("fresh tables: %s" % ", ".join(str(p) for p in f.values()))
    print("%-18s %-12s %-6s %-5s %-8s %-7s %-17s %10s %10s %11s" % head)
    for r in rows:
        print("%-18s %-12s %-6s %-5s %-8s %-7s %-17s %10s %10s %11s" % ((r[0][:18],) + r[1:]))
    if ratios:
        print("compared %d values, fresh/paper from %.3f to %.3f (median %.3f)" % (
            len(ratios), min(ratios), max(ratios), statistics.median(ratios)))
    else:
        print("compared 0 values: no fresh cell matches a cell of the paper")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
    return 0 if ratios else 3


if __name__ == "__main__":
    sys.exit(main())
