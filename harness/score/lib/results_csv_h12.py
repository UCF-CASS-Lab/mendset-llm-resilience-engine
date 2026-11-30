#!/usr/bin/env python3
"""Write results/e39_results.csv from the score file: the paper's main numbers, one row per case.

Usage: results_csv_h12.py [--repo R] [--score F] [--out FILE]
"""
import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

MENDSET = ("M-C", "M-G", "M-V")
BASELINES = ("B4", "B4K", "RB")
COLS = ["model", "dataset", "band", "load", "context_tokens", "stop", "mendset_arm", "mendset_pause_s", "B4_pause_s",
        "B4K_pause_s", "RB_pause_s", "mendset_nofault_ratio", "B4K_nofault_ratio", "note"]
NA = "NA"
ORDER = {"band": ("1M", "512K", "256K", "128K", "64K", "32K"), "model": ("DeepSeek-V4-Flash", "Qwen3-30B-A3B-Instruct-2507",
         "Llama-3-70B-Instruct-Gradient-1048k"), "dataset": ("AgentX", "LongBench v2", "synthetic"),
         "level": ("low", "medium", "high", "one", "none")}


def chrono(r):
    m = re.match(r"V\d+_H(\d+).*_(\d+)$", r["draw_id"])
    return (int(m.group(1)), r["draw_id"]) if m else (99, r["draw_id"])


def arm_value(rs):
    """(pause or NA, recovered flag, note) of one arm's first 5 draws in time order."""
    rs = sorted(rs, key=chrono)[:5]
    ok = [r for r in rs if r.get("verdict") == "RECOVERED" and isinstance(r.get("pause_s"), (int, float))]
    if ok:
        p = [r["pause_s"] for r in ok]
        note = f"{len(ok)} of {len(rs)} recovered" + (f", range {min(p)} to {max(p)}" if len(p) > 1 else "")
        return round(statistics.median(p), 2), True, note
    r = rs[0]
    why = r.get("refused") or (r.get("pause_s") if isinstance(r.get("pause_s"), str) else "")
    return NA, False, f"{r.get('verdict')} ({r['draw_id']}{', ' + why if why else ''})"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--score", default="docs/E39/h12/score_h12.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep-h11", default="Qwen3-235B-A22B-Instruct-2507-FP8", help="comma list of older-campaign models to copy")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    out = Path(a.out) if a.out else repo / "results/e39_results.csv"
    res = json.loads((repo / a.score).read_text())
    ov = repo / "docs/E39/h12/b4k_overlap.json"
    ov = {d for d, v in (json.loads(ov.read_text()) if ov.exists() else {}).items() if v["overlapped_with"]}
    skipped = defaultdict(int)
    cases = defaultdict(lambda: defaultdict(list))
    unplaced, invalid = [], []
    for r in res["rows"]:
        c = r.get("case")
        if not c or r.get("verdict") in ("QUEUED", "RUNNING", None):
            unplaced.append(r["draw_id"])
            continue
        if "INVALID" in str(r.get("cause")):
            invalid.append(r["draw_id"])
            continue
        k = (c["model"], c["dataset"], c["band"], str(c["prompt_tokens"]), c["level"])
        if r["draw_id"] in ov:
            skipped[k] += 1
            continue
        cases[k][c["arm"]].append(r)
    nf = {}
    for n in res.get("nofault_pairs", []):
        c = n.get("case")
        if c and n.get("valid") and c["arm"].endswith("no-fault"):
            nf.setdefault((c["model"], c["dataset"], c["band"], c["level"], c["arm"].split()[0]), n["nofault_out_ratio"])

    def key(k):
        return tuple(ORDER[f].index(v) if v in ORDER[f] else 99 for f, v in zip(("model", "dataset", "band"), k[:3])) + (
            ORDER["level"].index(k[4]) if k[4] in ORDER["level"] else 99, k[3])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for k in sorted(cases, key=lambda k: (ORDER["band"].index(k[2]) if k[2] in ORDER["band"] else 99,) + key(k)):
            arms, notes = cases[k], []
            m_arm, m_val = NA, NA
            for arm in MENDSET:  # the first RECOVERED arm in this order
                if arms.get(arm):
                    v, ok, note = arm_value(arms[arm])
                    if m_arm == NA or ok:
                        m_arm, m_val = arm, v
                    notes.append(f"{arm} {note}")
                    if ok:
                        break
            vals = []
            for b in BASELINES:
                if not arms.get(b):
                    vals.append(NA)
                    continue
                v, ok, note = arm_value(arms[b])
                vals.append(v)
                notes.append(f"{b} {note}")
                cc = [r.get("copy_complete_at_stop") for r in arms[b] if b == "B4K"]
                if cc and cc[0] not in (True, "yes", "true", "True"):
                    notes.append(f"B4K copy complete at the stop: {cc[0]}")
                if b == "B4K" and any(r.get("tokens_restored") == 0 for r in arms[b]):
                    notes.append("B4K tier missed, a B4 repeat: 0 tokens restored, the stopped requests' pages were not in the tier at the stop")
            if skipped[k]:
                notes.append(f"B4K {skipped[k]} draw(s) overlapped another B4K draw on the shared tier, not counted")
            stops = sorted({str(r["case"]["stop"]) for rs in arms.values() for r in rs})
            ctx = sorted({r.get("context_at_stop") for rs in arms.values() for r in rs
                          if isinstance(r.get("context_at_stop"), (int, float))})
            if k[1] == "synthetic" and ctx:
                notes.append(f"context_at_stop {ctx[0]} to {ctx[-1]}")
            w.writerow([k[0], k[1], k[2], k[4], k[3], " and ".join(stops), m_arm, m_val] + vals + [
                nf.get(k[:3] + (k[4], "M-C"), NA), nf.get(k[:3] + (k[4], "B4K"), NA), ". ".join(notes)])
        if a.keep_h11:
            with tempfile.TemporaryDirectory() as t:
                h11 = repo / "scripts/e39/h11/results_csv_h11.py"
                subprocess.run([sys.executable, "-I", str(h11), "--repo", str(repo), "--out", f"{t}/h11.csv"],
                               check=True, stdout=subprocess.DEVNULL)
                for x in csv.DictReader(open(f"{t}/h11.csv")):
                    if x["model"] in a.keep_h11.split(","):
                        w.writerow([x["model"], x["dataset"], "", x["load"], x["context_tokens"], x["stop"] + " (older campaign)",
                                    x["mendset_arm"], x["mendset_pause_s"], x["B4_pause_s"], x["B4K_pause_s"],
                                    x["RB_pause_s"], x["mendset_nofault_ratio"], NA,
                                    ". ".join(v for v in (x["note"], "older-campaign row, not run in this campaign") if v)])
    text = out.read_text()
    bad = [ch for ch in (";", "\u2014") if ch in text]
    print(f"wrote {out} cases={len(cases)} unplaced={unplaced} invalid={invalid} forbidden={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
