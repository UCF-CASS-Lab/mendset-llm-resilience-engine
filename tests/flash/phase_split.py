#!/usr/bin/env python3
"""Parse the recovery instrumentation lines of server logs and print one JSON document.

A rank is keyed by the log prefix "TP<n>" when present, else by the line's own tp_rank field. Usage:
    phase_split.py LOG [LOG ...] [--n2-bound-ns 5000000]
"""
import argparse
import json
import re
import sys

_KV = re.compile(r"(\w+)=(\S+)")
_TP = re.compile(r"\bTP(\d+)\b")


def _fields(line: str, tag: str) -> dict:
    body = line.split(tag, 1)[1]
    return {k: v for k, v in _KV.findall(body)}


def _num(v):
    if v in (None, "None"):
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _rank_of(line: str, f: dict):
    m = _TP.search(line.split("]", 1)[0]) if line.startswith("[") else None
    if m:
        return int(m.group(1))
    return _num(f.get("tp_rank", f.get("rank")))


N2_LABELS = ("torch_abort", "revoke")  # the sample records, every other [E39_N2] line is a sampler status line


def parse(lines, n2_bound_ns: int = 20_000_000) -> dict:
    phases, n2, n2_status, mem, latch, verdict = {}, [], [], [], {}, {}
    for line in lines:
        if "[E39_PHASE]" in line:
            f = _fields(line, "[E39_PHASE]")
            key = f"{f.get('role')}:{_rank_of(line, f)}"
            phases.setdefault(key, []).append({"phase": f.get("phase"), "gen": _num(f.get("gen")),
                                               "t_ns": _num(f.get("t_ns")),
                                               "extra": {k: v for k, v in f.items()
                                                         if k not in ("phase", "role", "tp_rank", "gen", "t_ns")}})
        elif "[E39_N2]" in line:
            f = _fields(line, "[E39_N2]")
            f["_rank"] = _rank_of(line, f)
            # Only a record with a sample label is a sample. The sampler's status lines
            # ("samplers prepared at arm", "recapture fence", refusals) are kept apart and never judged as samples
            if f.get("label") in N2_LABELS:
                n2.append(f)
            else:
                n2_status.append({"rank": f["_rank"], "line": line.split("[E39_N2]", 1)[1].strip()[:300]})
        elif "[E39_MEM]" in line:
            f = _fields(line, "[E39_MEM]")
            mem.append({k: _num(v) for k, v in f.items()})
        elif "[E39_GRAPHS_RECOVER] latched" in line:
            f = _fields(line, "[E39_GRAPHS_RECOVER] latched")
            latch.setdefault(_rank_of(line, f), []).append({"gen": _int(f.get("gen")),
                                                            "replay_seq": _int(f.get("replay_seq")),
                                                            "t_latch_ns": _int(f.get("t_latch_ns"))})
        elif "[E37_REFORM] entry" in line:  # the survivor's reform entry names the verdict generation it consumed
            f = _fields(line, "[E37_REFORM] entry")
            verdict.setdefault(_rank_of(line, f), []).append(_int(f.get("gen")))
    out_ph = {}
    for key, marks in phases.items():
        marks = sorted((m for m in marks if isinstance(m["t_ns"], int)), key=lambda m: m["t_ns"])
        segs = [{"from": a["phase"], "to": b["phase"], "ms": round((b["t_ns"] - a["t_ns"]) / 1e6, 3)}
                for a, b in zip(marks, marks[1:])]
        span = round((marks[-1]["t_ns"] - marks[0]["t_ns"]) / 1e6, 3) if marks else None
        out_ph[key] = {"marks": marks, "segments": segs, "span_ms": span,
                       "segments_sum_ms": round(sum(s["ms"] for s in segs), 3)}
    out_n2 = [_n2_checks(f, latch, verdict, int(n2_bound_ns)) for f in n2]
    return {"phases": out_ph, "n2": out_n2, "n2_bound_ns": int(n2_bound_ns), "mem": mem,
            "n2_status": "diagnostic (the bank checker is the registered reader)", "n2_status_lines": n2_status,
            "latch": {str(k): v for k, v in latch.items()}, "verdict_gen": {str(k): v for k, v in verdict.items()}}


_N2_INT_FIELDS = ("seq", "latched_gen", "rc", "q0_ns", "q1_ns", "entry_ns")
_N2_REQUIRED = _N2_INT_FIELDS + ("label", "sample_error", "call_error", "pending", "complete_before_entry",
                                 "timeout")


def _int(v):
    """A plain decimal integer field, else None (never a float, never a rounded value)."""
    if isinstance(v, str) and (v.isdigit() or (v[:1] == "-" and v[1:].isdigit())):
        return int(v)
    return None


def _n2_checks(f: dict, latch: dict, verdict: dict, bound_ns: int) -> dict:
    """The direct-criterion inputs of one sample, every one recomputed from the raw
    integers of the line, missing or inconsistent evidence rejected: rank known, every field present, both errors None,
    rc == 600 (pending), q0_ns <= q1_ns <= entry_ns, entry_ns - q0_ns <= the bound in integer nanoseconds, the rank's
    verdict generation known and equal to latched_gen, and (latched_gen, seq) equal to one latch line of that rank.
    The logged pending and complete_before_entry fields must agree with the recomputation."""
    rank = f.get("_rank")
    v = {k: _int(f.get(k)) for k in _N2_INT_FIELDS}
    q0, q1, e = v["q0_ns"], v["q1_ns"], v["entry_ns"]
    vg = verdict.get(rank) or []
    ordered = None not in (q0, q1, e) and q0 <= q1 <= e
    mine = [x for x in latch.get(rank, []) if x["gen"] == v["latched_gen"] and x["replay_seq"] == v["seq"]]
    checks = {
        "rank_known": isinstance(rank, int),
        "fields_present": all(k in f for k in _N2_REQUIRED) and None not in v.values(),
        "error_free": f.get("sample_error") == "None" and f.get("call_error") == "None",
        "not_timed_out": f.get("timeout") == "False",  # the answer came within the wait budget
        "pending": v["rc"] == 600,
        "ordered": bool(ordered),
        "within_bound": bool(ordered) and e - q0 <= bound_ns,
        "logged_fields_consistent": (f.get("pending") == str(v["rc"] == 600)
                                     and f.get("complete_before_entry") == str(bool(q1 is not None and e is not None
                                                                                    and q1 <= e))),
        "verdict_generation": len(set(vg)) == 1 and v["latched_gen"] == vg[0],
        "on_latch_sequence": len(mine) == 1,
        # the observation follows the latch: pending then means pending when the release began
        "after_latch": (len(mine) == 1 and isinstance(mine[0]["t_latch_ns"], int) and q0 is not None
                        and q0 >= mine[0]["t_latch_ns"]),
    }
    td = _int(f.get("t_decision_ns"))
    return {"rank": rank, "label": f.get("label"), "seq": v["seq"], "latched_gen": v["latched_gen"],
            "sample_age_ns": (e - q0) if None not in (q0, e) else None,
            "precall_ns": (e - td) if None not in (td, e) else None, "timeout": f.get("timeout"),
            "checks": checks, "all": all(checks.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--n2-bound-ns", type=int, default=20_000_000,
                    help="sample-age bound entry_ns - q0_ns in integer nanoseconds (the recorded runs pass "
                         "--n2-bound-ns 5000000, a 5 ms bound, the looser default is kept for the unit tests)")
    a = ap.parse_args(argv)
    lines = []
    for p in a.logs:
        with open(p, errors="replace") as fh:
            lines += fh.read().splitlines()
    json.dump(parse(lines, a.n2_bound_ns), sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
