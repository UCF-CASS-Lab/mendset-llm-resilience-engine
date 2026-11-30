#!/usr/bin/env python3
"""idle-session AgentX client.
"""
import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentx_load as ax  # noqa: E402
import h11_longload as h11  # noqa: E402

SCHEMA = "e39.h14.agentx_idle_subset.v1"
IDLE_FIXED = dict(h11.AX12_FIXED, post_stop_s=120, hold_max_s=1800,
                  idle_hold="every turn after a session's first waits for the stamped stop plus post_stop_s, "
                            "or hold_max_s when no stop is stamped")
STATES = ("idle", "in_flight", "failed", "not_started")


def derive(obj, output_tokens):
    if obj.get("schema") != h11.AX12_SCHEMA:
        raise ValueError("the source must be an AgentX long-load subset")
    p = dict(obj["policy"])
    p = h11.h12_policy(IDLE_FIXED, p["min_input"], p["max_input"], output_tokens, p["reserve_tokens"], p["charge_tokens"])
    slots = [dict(sl, sessions=[dict(s, turns=[dict(t, out=output_tokens) for t in s["turns"]]) for s in sl["sessions"]])
             for sl in obj["slots"]]
    worst = max(t["in"] + t["out"] for sl in slots for s in sl["sessions"] for t in s["turns"])
    cap = h11.footprint_cap(obj["pool_tokens"] - p["reserve_tokens"], worst + p["charge_tokens"])
    if cap < 1:
        raise ValueError("no session fits the pool")
    return dict(obj, schema=SCHEMA, policy=p, slots=slots, worst_turn_tokens=worst,
                sessions_per_rank_max=min(cap, obj["sessions_per_rank_max"]))


def load(path, registered, slot, level):
    raw, digest = ax.check_registered(path, registered)
    obj = json.loads(raw)
    if obj.get("schema") != SCHEMA:
        raise ValueError("not an idle-session subset")
    p = obj["policy"]
    if p != h11.h12_policy(IDLE_FIXED, *(p.get(k) for k in h11.BAND_KEYS)):
        raise ValueError("subset policy differs from this client")
    if any(not p["min_input"] <= t["in"] <= p["max_input"] or t["out"] != p["output_tokens"]
           for sl in obj["slots"] for s in sl["sessions"] for t in s["turns"]):
        raise ValueError("a turn lies outside the band or decodes another output length")
    if [s["slot"] for s in obj["slots"]] != [1, 2, 3] or slot not in (1, 2, 3):
        raise ValueError("exactly three slots required")
    if not 1 <= level <= obj["sessions_per_rank_max"]:
        raise ValueError(f"level {level} outside 1 to {obj['sessions_per_rank_max']} sessions per rank")
    chosen = dict(obj["slots"][slot - 1])
    chosen["sessions"] = [s for s in chosen["sessions"] if s["session_index"] < level]
    if len(chosen["sessions"]) != level * len(obj["dp_ranks"]) or len({s["id"] for s in chosen["sessions"]}) != len(chosen["sessions"]):
        raise ValueError("sessions are missing or repeated")
    if any(t["in"] + t["out"] > obj["pool_tokens"] for s in chosen["sessions"] for t in s["turns"]):
        raise ValueError("turn exceeds the pool")
    return obj, chosen, digest


def ledger(path, lock=None):
    """starts and ends by request index. A concurrent writer may leave one incomplete final line (ax.inflight rule)."""
    if lock:
        with lock:
            lines = Path(path).read_text().splitlines(keepends=True)
    else:
        lines = Path(path).read_text().splitlines(keepends=True)
    starts, ends = {}, {}
    for n, line in enumerate(lines):
        try:
            r = json.loads(line)
        except ValueError:
            if n == len(lines) - 1 and not line.endswith("\n"):
                continue
            raise
        if r.get("ev") in ("start", "end"):
            (starts if r["ev"] == "start" else ends)[r["i"]] = r
    return starts, ends


def end_ns(e):
    if e is None:
        return math.inf
    return e["start_ns"] + round(e["latency_s"] * 1e9) if e.get("success") else e["t_ns"]


def states_at(starts, ends, at_ns):
    """Each session's state at at_ns. idle: its latest started turn ended with success at or before at_ns."""
    out = {}
    for i in sorted(starts, key=lambda i: starts[i]["t_ns"]):
        s = starts[i]
        if s["t_ns"] > at_ns:
            continue
        e = ends.get(i)
        st = "in_flight" if end_ns(e) > at_ns else "idle" if e.get("success") else "failed"
        out[(s["dp_rank"], s["session_index"])] = {"trace_id": s["trace_id"], "dp_rank": s["dp_rank"],
                                                  "session_index": s["session_index"], "state": st, "last_i": i,
                                                  "last_end_ns": None if st == "in_flight" else end_ns(e)}
    seen = {(s["dp_rank"], s["session_index"]): s for s in starts.values()}
    for k, s in seen.items():
        out.setdefault(k, {"trace_id": s["trace_id"], "dp_rank": s["dp_rank"], "session_index": s["session_index"],
                           "state": "not_started", "last_i": None, "last_end_ns": None})
    return [out[k] for k in sorted(out)]


def put(path, obj):
    """The sidecar, replaced whole (the stamp write, the release, the end), never a torn file."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)


def stop_send_ns(d):
    """login_t_send_ns of the draw's stamped stop, None while target_stop.json is absent or still being written."""
    try:
        v = json.loads((Path(d) / "target_stop.json").read_text())["login_t_send_ns"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return v if type(v) is int and v > 0 else None


class IdleReplay(h11.LongReplay):
    """LongReplay with the idle hold before every turn but a session's first. The hold sits in prompt(), which the
    worker calls right before it writes a start record, and the worker returns at once when arrivals end."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.p, self.release, self.sent, self.hold_timeouts = self.obj["policy"], threading.Event(), set(), 0
        self.idle_path = self.out.with_suffix(".idle.json")

    def prompt(self, session, turn, cycle, cache):
        if session["id"] in self.sent:
            t0 = time.monotonic()
            while not (self.stop.is_set() or self.release.is_set()):
                if time.monotonic() - t0 >= self.p["hold_max_s"]:
                    with self.lock:
                        self.hold_timeouts += 1
                    break
                self.release.wait(0.5)
        self.sent.add(session["id"])
        return super().prompt(session, turn, cycle, cache)

    def watch(self):
        send = None
        while send is None and not self.stop.wait(0.5):
            send = stop_send_ns(self.out.parent)
        if send is None:
            return
        starts, ends = ledger(self.out, self.lock)
        rec = {"schema": "e39.h14.idle_at_stop.v1", "stop_send_ns": send, "read_ns": time.time_ns(),
               "post_stop_s": self.p["post_stop_s"], "sessions": states_at(starts, ends, send)}
        put(self.idle_path, rec)
        while not self.stop.is_set() and time.time_ns() < send + self.p["post_stop_s"] * 10**9:
            self.stop.wait(0.2)
        self.release.set()
        put(self.idle_path, dict(rec, released_ns=time.time_ns()))

    def run(self):
        for p in (self.idle_path, self.out.parent / "target_stop.json"):
            if p.exists():
                raise ValueError(f"stale idle sidecar or stop stamp: {p}")
        w = threading.Thread(target=self.watch, daemon=True)
        w.start()
        rc = super().run()
        self.release.set()
        w.join(5)
        if self.idle_path.is_file():  # the first turn each idle session sent after the stop, from the closed ledger
            rec = json.loads(self.idle_path.read_text())
            starts, ends = ledger(self.out)
            rec.update(first_after_stop=first_after(starts, ends, rec), hold_timeouts=self.hold_timeouts)
            put(self.idle_path, rec)
        return rc


def first_after(starts, ends, rec):
    out = []
    for s in rec["sessions"]:
        if s["state"] != "idle":
            continue
        nxt = sorted((x for x in starts.values() if (x["dp_rank"], x["session_index"]) == (s["dp_rank"], s["session_index"])
                      and x["t_ns"] >= rec["stop_send_ns"]), key=lambda x: x["t_ns"])
        e = ends.get(nxt[0]["i"]) if nxt else None
        out.append({"dp_rank": s["dp_rank"], "session_index": s["session_index"], "trace_id": s["trace_id"],
                    "i": nxt[0]["i"] if nxt else None, "start_ns": nxt[0]["t_ns"] if nxt else None,
                    "ttft_s": e.get("ttft_s") if e else None, "success": bool(e and e.get("success"))})
    return out


def idle_evidence(d, rank, send_ns):
    """The driver's post-hoc placement of the idle kind: at least one session of the stopped rank idle at the stamp."""
    starts, ends = ledger(Path(d) / "background.jsonl")
    ss = states_at(starts, ends, send_ns)
    mine = [s for s in ss if s["dp_rank"] == rank]
    return {"rule": "idle kind (h14_idleload.py): a session of the stopped rank idle at the stamped stop", "rank": rank,
            "placement_valid": any(s["state"] == "idle" for s in mine), "sessions": ss,
            "ranks_with_idle": sorted({s["dp_rank"] for s in ss if s["state"] == "idle"}),
            "ranks": sorted({s["dp_rank"] for s in ss})}


def idle_ttft(d, resume_ns=None):
    """The idle-session TTFT of a draw: each session idle at the stamped stop, its first turn started after the stop,
    counted only when that turn started at or after the resume and succeeded. median, min, max and n of the counted."""
    d = Path(d)
    send = stop_send_ns(d)
    if send is None:
        return {"value": "NA (reason: no stamped stop, target_stop.json)", "sessions": []}
    starts, ends = ledger(d / "background.jsonl")
    rec = {"stop_send_ns": send, "sessions": states_at(starts, ends, send)}
    rows = first_after(starts, ends, rec)
    for r in rows:
        r["after_resume"] = None if resume_ns is None or r["start_ns"] is None else r["start_ns"] >= resume_ns
        r["counted"] = bool(r["after_resume"] and r["success"] and r["ttft_s"] is not None)
        r["why"] = ("counted" if r["counted"] else "no turn sent after the stop" if r["i"] is None
                    else "no resume read (bg_load.resume_ns)" if resume_ns is None
                    else "sent before the resume" if not r["after_resume"] else "the turn failed or has no TTFT")
    v = [r["ttft_s"] for r in rows if r["counted"]]
    idle_n = len(rows)
    value = (round(statistics.median(v), 3) if v else
             "NA (reason: no session idle at the stamped stop)" if not idle_n else
             "NA (reason: %s)" % "; ".join(sorted({r["why"] for r in rows})))
    return {"value": value, "n": len(v), "idle_sessions": idle_n, "min": round(min(v), 3) if v else None,
            "max": round(max(v), 3) if v else None, "stop_send_ns": send, "resume_ns": resume_ns, "sessions": rows}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else None
    if cmd == "build-idle":
        ap = argparse.ArgumentParser(prog="h14_idleload.py build-idle")
        ap.add_argument("--source", required=True)
        ap.add_argument("--registered", required=True, help="the source's registration (REGISTERED.sha256)")
        ap.add_argument("--output-tokens", type=int, required=True)
        ap.add_argument("--out", required=True)
        a = ap.parse_args(argv[1:])
        raw, digest = ax.check_registered(a.source, a.registered)
        obj = derive(json.loads(raw), a.output_tokens)
        obj["derived_from"] = {"subset": Path(a.source).name, "sha256": digest}
        with Path(a.out).open("x") as f:
            f.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        print(ax.canonical({"out": a.out, "sessions_per_rank_max": obj["sessions_per_rank_max"],
                            "worst_turn_tokens": obj["worst_turn_tokens"], "derived_from": obj["derived_from"]}))
        return 0
    if cmd == "idle":
        ap = argparse.ArgumentParser(prog="h14_idleload.py idle")
        ap.add_argument("ledger")
        ap.add_argument("--rank", type=int, choices=(0, 1, 2, 3), required=True)
        a = ap.parse_args(argv[1:])
        now = time.time_ns()
        starts, ends = ledger(a.ledger)
        mine = [s for s in states_at(starts, ends, now) if s["dp_rank"] == a.rank]
        idle = [s for s in mine if s["state"] == "idle"]
        print(ax.canonical({"rank": a.rank, "idle": idle, "sessions": mine, "checked_ns": now}))
        return 0 if idle else 1
    if cmd == "idle-ttft":
        import bg_load
        d = argv[1]
        try:
            res = bg_load.resume_ns(d)
        except (OSError, ValueError, KeyError, TypeError):
            res = None
        print(json.dumps(idle_ttft(d, res), sort_keys=True))
        return 0
    if cmd in ("run", "verify"):
        h11.load, h11.LongReplay = load, IdleReplay  # the CLI with this subset rule and this replay
    return h11.main(argv)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"h14_idleload: REFUSED: {exc}")
