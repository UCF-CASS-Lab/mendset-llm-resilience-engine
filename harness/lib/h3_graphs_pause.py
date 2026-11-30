#!/usr/bin/env python3
"""the pause split of ONE recovery draw with CUDA graphs kept on.
Read-only, from the archived draw directory.
  b0 stop       the stop ledger's death_interval_ns[0] (t_before_ns, taken right before the kill call)
  b1 verdict    t_verdict_ms if any line carries it (the coordinator's clock), otherwise the FIRST survivor latch
                `[E39_GRAPHS_RECOVER] latched ... t_latch_ms=` (the first member that saw the verdict)
  b2 destroyed  the LAST survivor's `[E39_GRAPHS_RECOVER] graphs destroyed tp_rank=R ... t_destroyed_ms=`
  b3 repaired   the LAST `[E37_REFORM] survivor tp_rank=R reform OK revoke= shrink= grow=` line
  b4 gate       the LAST member's `[E39_KV_GATE] PASS` line
  b5 fence go   rank 0's `[E39_RESUME] tag=0 device before the loop` line (logged right after rank 0 read its GO)
  b6 released   the LAST member's `[E39_GRAPHS_RECOVER] tag=K graphs installed and released ... t_released_ms=`
  b7 resumed    the first client token after the pause (streams.json arrivals, median over streams)
Intervals: detection b0-b1, quiesce b1-b2, repair b2-b3, rebuild b3-b4, adopt_fence b4-b5, recapture b5-b6,
resume b6-b7. The client pause is the median over streams of each stream's largest gap between arrivals. Residual =
pause minus the sum of the intervals present, named when its size is above 5 percent of the pause.

Usage: h3_graphs_pause.py <draw id> [--root REPO] [--json [OUT]]
"""
import argparse
import datetime
import glob
import json
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PREFIX = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?(?: DP(\d+))?(?: TP(\d+))?")
PAT = {
    "latched": re.compile(r"\[E39_GRAPHS_RECOVER\] latched gen=(\d+) replay_seq=(\d+) replay_in_flight=(.+?) "
                          r"t_latch_ms=(\d+)"),
    "destroyed": re.compile(r"\[E39_GRAPHS_RECOVER\] graphs destroyed tp_rank=(\d+) sizes=(\[[^\]]*\]) ms=([\d.]+) "
                            r"t_destroyed_ms=(\d+)"),
    "recaptured": re.compile(r"\[E39_GRAPHS_RECOVER\] tag=(\d+) recaptured sizes=(\[[^\]]*\]) ms=([\d.]+) "
                             r"pool_tensors_reset=(\S+) t_recaptured_ms=(\d+)"),
    "pool_check": re.compile(r"\[E39_GRAPHS_RECOVER\] tag=(\d+) pool check PASS records=(\d+)"),
    "released": re.compile(r"\[E39_GRAPHS_RECOVER\] tag=(\d+) graphs installed and released gen=(\d+) "
                           r"sizes=(\[[^\]]*\]) t_released_ms=(\d+)"),
    "first_step": re.compile(r"\[E39_GRAPHS_RECOVER\] first decode step of graphs_gen=(\d+) graph=(True|False) "
                             r"padded=(\d+) t_ms=(\d+)"),
    "steps": re.compile(r"\[E39_GRAPHS\] steps graph=(\d+) eager=(\d+) (?:idle=\d+ )?graphs_gen=(\d+) "
                        r"padded_last=(\d+)"),
    "t_verdict": re.compile(r"t_verdict_ms=([\d.]+)"),
    "verdict_lag": re.compile(r"\[E37_VERDICT\] gen=(\d+) dead_tp_rank=(\d+) .*detect_to_trigger_ms=(\d+)"),
    "reform_ok": re.compile(r"\[E37_REFORM\] (\w+) tp_rank=(\d+) reform OK revoke=([\d.]+)ms shrink=([\d.]+)ms "
                            r"grow=([\d.]+)ms"),
    "exchange": re.compile(r"\[E39_REBUILD\] exchange done role=(\w+) tag=(\d+) records=(\d+) bytes=(\d+) "
                           r"([\d.]+)s"),
    "gate": re.compile(r"\[E39_KV_GATE\] (\w+) role=(\w+) tag=(\d+)"),
    "fence_go": re.compile(r"\[E39_RESUME\] tag=(\d+) device before the loop"),
    "resume_ready": re.compile(r"\[E39_RESUME\] role=(\w+) tag=(\d+) gen=(\d+) all (\d+) members ready"),
}
FAILURES = ["FAIL-STOP site=", "recapture FAILED", "graphs NOT resumed", "recapture not installed",
            "backstop not armed", "E37_PARK] engine parked", "no size decision from rank 0",
            "capture failure key seen"]
NOTES = ["backstop armed"]
INTERVALS = [("detection", "stop", "verdict"), ("quiesce", "verdict", "destroyed"), ("repair", "destroyed", "repaired"),
             ("rebuild", "repaired", "gate"), ("adopt_fence", "gate", "fence_go"), ("recapture", "fence_go", "released"),
             ("resume", "released", "resumed")]


def _host(wm, role, tp):
    for m in (wm or {}).get("members", {}).values():
        if m.get("role") == role and m.get("tp_rank") == tp:
            return (m.get("hostname") or "?").split(".")[0]
    return None


def parse_logs(paths, wm, t_floor_s):
    """Every marker line at or after t_floor_s, as a record with its member, its stamps and its source."""
    ev = []
    for p in paths:
        role = "spare" if "_spare_" in os.path.basename(p) else "active"
        with open(p, "rb") as fh:  # binary, so line numbers match grep -n (a bare carriage return is not a line)
            for n, bline in enumerate(fh, 1):
                line = bline.decode("utf-8", errors="replace")
                if "[E39_" not in line and "[E37_" not in line and "t_verdict_ms" not in line:
                    continue
                m = PREFIX.match(line)
                if not m:
                    continue
                log_s = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
                res_ms = 1000 * (10 ** -(len(m.group(2)) - 1)) if m.group(2) else 1000
                log_s += float(m.group(2)) if m.group(2) else 0.0
                if log_s < t_floor_s:
                    continue
                tp = int(m.group(4)) if m.group(4) is not None else None
                base = {"role": role, "tp": tp, "host": _host(wm, role, tp), "log_ms": log_s * 1000.0,
                        "res_ms": res_ms, "src": f"{os.path.basename(p)}:{n}: {line.strip()[:300]}"}
                for kind, rx in PAT.items():
                    g = rx.search(line)
                    if g:
                        ev.append(dict(base, kind=kind, g=g.groups()))
                for f in FAILURES:
                    if f in line:
                        ev.append(dict(base, kind="failure", g=(f,)))
                for f in NOTES:
                    if f in line and "not armed" not in line:
                        ev.append(dict(base, kind="note", g=(f,)))
    return ev


def _stamp(e, ms_group=None, clock=None):
    """A boundary from one record: the ms field when the marker has one, else the 1 s log prefix with its bounds."""
    if ms_group is not None:
        t = float(e["g"][ms_group])
        return {"t_ms": t, "lo_ms": t, "hi_ms": t, "resolution_ms": 1, "host": e["host"],
                "clock": clock or f"{e['host']} wall clock (time.time ms field)", "source": e["src"]}
    t = e["log_ms"]
    return {"t_ms": t, "lo_ms": t, "hi_ms": t + e["res_ms"] - 1, "resolution_ms": e["res_ms"], "host": e["host"],
            "clock": f"{e['host']} local wall clock (log prefix, {e['res_ms']:g} ms resolution)", "source": e["src"]}


def _pick(ev, kind, pred=lambda e: True, key=None, last=True, ms_group=None, clock=None):
    xs = [e for e in ev if e["kind"] == kind and pred(e)]
    if not xs:
        return None
    k = key or (lambda e: float(e["g"][ms_group]) if ms_group is not None else e["log_ms"])
    return _stamp(max(xs, key=k) if last else min(xs, key=k), ms_group, clock)


def analyse(draw, root=ROOT):
    raw = os.path.join(root, "logs", "E39", "raw", f"draw_{draw}")
    led = os.path.join(root, "logs", "E39", f"draw_{draw}")

    def ledger(name):
        for d in (raw, led):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p, json.load(open(p))
        return None, None

    stop_p, stop = ledger("target_stop.json")
    streams_p, streams = ledger("streams.json")
    wm_p = os.path.join(raw, "world_map.json")
    wm = json.load(open(wm_p)) if os.path.exists(wm_p) else None
    logs = sorted(glob.glob(os.path.join(raw, "sglang_active_X*.log")) + glob.glob(os.path.join(raw, "sglang_spare_SX*.log")))
    out = {"draw": draw, "raw_dir": raw, "logs": [os.path.basename(p) for p in logs], "missing": [], "clocks": {}}
    if stop is None:
        out["missing"].append("stop ledger target_stop.json")
    victim_host = (stop or {}).get("host")
    t_stop_ms = stop["death_interval_ns"][0] / 1e6 if stop and stop.get("death_interval_ns") else None
    ev = parse_logs(logs, wm, (t_stop_ms / 1000.0 - 2.0) if t_stop_ms else 0.0)

    b = {}
    if t_stop_ms is not None:
        di = stop["death_interval_ns"]
        b["stop"] = {"t_ms": t_stop_ms, "lo_ms": t_stop_ms, "hi_ms": di[1] / 1e6, "resolution_ms": 0.001,
                     "host": victim_host, "clock": f"{victim_host} CLOCK_REALTIME (victim node, stop ledger)",
                     "source": f"target_stop.json death_interval_ns={di} (t_before_ns, the kill dispatch)"}
    # the verdict: the coordinator's t_verdict_ms when a line carries it, otherwise the first survivor latch
    coord_host = (((wm or {}).get("coordinator") or {}).get("host") or "coordinator").split(".")[0]
    b["verdict"] = _pick(ev, "t_verdict", last=False, ms_group=0,
                         clock=f"{coord_host} wall clock (coordinator t_verdict_ms)")
    verdict_via = "t_verdict_ms"
    if b["verdict"] is None:
        b["verdict"] = _pick(ev, "latched", pred=lambda e: e["role"] == "active", last=False, ms_group=3)
        verdict_via = "first survivor latch t_latch_ms (the coordinator's t_verdict_ms is not logged)"
    b["destroyed"] = _pick(ev, "destroyed", ms_group=3)
    b["repaired"] = _pick(ev, "reform_ok")
    b["gate"] = _pick(ev, "gate", pred=lambda e: e["g"][0] == "PASS")
    b["fence_go"] = _pick(ev, "fence_go", pred=lambda e: e["g"][0] == "0", last=False)
    b["released"] = _pick(ev, "released", ms_group=3)

    pause_ms = None
    per_stream = []
    if streams is None:
        out["missing"].append("client stream ledger streams.json")
    else:
        probe = (stop or {}).get("clock_probe") or {}
        off_s = probe.get("offset_est_ns", 0) / 1e9
        unc_ms = probe.get("offset_uncertainty_ns", 0) / 1e6
        out["clocks"]["login_to_victim"] = {"offset_est_ms": round(off_s * 1000, 1), "uncertainty_ms": round(unc_ms, 1),
                                            "offset_bounds_from_kill_ns": (stop or {}).get("offset_bounds_from_kill_ns")}
        for s in streams.get("streams", []):
            arr = s.get("arrivals") or []
            if len(arr) < 2:
                continue
            k = max(range(1, len(arr)), key=lambda j: arr[j][1] - arr[j - 1][1])
            per_stream.append({"stream": s.get("stream"), "rank_asked": s.get("rank_asked"),
                               "gap_ms": (arr[k][1] - arr[k - 1][1]) * 1000.0,
                               "last_before_ms": (arr[k - 1][1] + off_s) * 1000.0,
                               "first_after_ms": (arr[k][1] + off_s) * 1000.0, "after_token": arr[k - 1][0]})
        if per_stream:
            pause_ms = statistics.median(x["gap_ms"] for x in per_stream)
            t = statistics.median(x["first_after_ms"] for x in per_stream)
            b["resumed"] = {"t_ms": t, "lo_ms": t - unc_ms, "hi_ms": t + unc_ms, "resolution_ms": 1,
                            "host": victim_host, "clock": f"login clock moved onto {victim_host} with offset_est_ns "
                            f"(uncertainty {unc_ms:.0f} ms)",
                            "source": f"streams.json first arrival after the largest gap, median of {len(per_stream)} "
                                      f"streams"}
        else:
            out["missing"].append("stream arrivals")
    b.setdefault("resumed", None)
    for name in ("stop", "verdict", "destroyed", "repaired", "gate", "fence_go", "released", "resumed"):
        if b.get(name) is None:
            out["missing"].append(f"boundary {name}")
    out["boundaries"] = b
    out["verdict_via"] = verdict_via

    iv = []
    for name, a, z in INTERVALS:
        A, Z = b.get(a), b.get(z)
        if A is None or Z is None:
            iv.append({"interval": name, "ms": None, "status": "missing", "from": a, "to": z,
                       "missing": [x for x, y in ((a, A), (z, Z)) if y is None]})
            continue
        ms = Z["t_ms"] - A["t_ms"]
        iv.append({"interval": name, "ms": round(ms, 1), "status": "ok" if ms >= 0 else "negative",
                   "bounds_ms": [round(Z["lo_ms"] - A["hi_ms"], 1), round(Z["hi_ms"] - A["lo_ms"], 1)],
                   "from": a, "to": z, "cross_host": A["host"] != Z["host"],
                   "from_source": A["source"], "to_source": Z["source"]})
    out["intervals"] = iv
    out["client_pause_ms"] = round(pause_ms, 1) if pause_ms is not None else None
    present = [x["ms"] for x in iv if x["ms"] is not None]
    if pause_ms is not None:
        resid = pause_ms - sum(present)
        named = abs(resid) > 0.05 * pause_ms
        why = []
        if t_stop_ms is not None and per_stream:
            last = statistics.median(x["last_before_ms"] for x in per_stream)
            first = statistics.median(x["first_after_ms"] for x in per_stream)
            why.append(f"stop minus the last token before the pause {t_stop_ms - last:.0f} ms (negative: tokens "
                       f"already in flight arrived after the stop)")
            why.append(f"median pause minus (median first after minus median last before) "
                       f"{pause_ms - (first - last):.0f} ms")
        miss = [x["interval"] for x in iv if x["ms"] is None]
        if miss:
            why.append(f"missing intervals inside the residual: {miss}")
        out["residual"] = {"ms": round(resid, 1), "share": round(resid / pause_ms, 4) if pause_ms else None,
                           "above_5_percent": named, "named": why if named else []}
    else:
        out["residual"] = None
    out["per_stream"] = [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in x.items()} for x in per_stream]

    # per member evidence
    mem = {}

    def M(e):
        return mem.setdefault(f"{e['role']} tp{e['tp']} @{e['host']}", {})

    install_gen = {}
    for e in ev:
        if e["kind"] == "released":
            install_gen[(e["role"], e["tp"])] = int(e["g"][1])
    for e in ev:
        g = e["g"]
        if e["kind"] == "latched":
            M(e)["latch"] = {"gen": int(g[0]), "replay_seq": int(g[1]), "replay_in_flight": g[2],
                             "t_latch_ms": int(g[3]), "source": e["src"]}
        elif e["kind"] == "destroyed":
            M(e)["destroyed"] = {"sizes": g[1], "ms": float(g[2]), "t_destroyed_ms": int(g[3]), "source": e["src"]}
        elif e["kind"] == "reform_ok":
            M(e)["reform_ok"] = {"revoke_ms": float(g[2]), "shrink_ms": float(g[3]), "grow_ms": float(g[4]),
                                 "source": e["src"]}
        elif e["kind"] == "exchange":
            M(e)["rebuild_exchange"] = {"role": g[0], "records": int(g[2]), "bytes": int(g[3]), "s": float(g[4]),
                                        "source": e["src"]}
        elif e["kind"] == "gate":
            M(e)["gate"] = {"result": g[0], "source": e["src"]}
        elif e["kind"] == "recaptured":
            M(e)["recapture"] = {"sizes": g[1], "ms": float(g[2]), "pool_tensors_reset": g[3],
                                 "t_recaptured_ms": int(g[4]), "source": e["src"]}
        elif e["kind"] == "pool_check":
            M(e)["pool_check"] = {"records": int(g[1]), "source": e["src"]}
        elif e["kind"] == "released":
            M(e)["released"] = {"gen": int(g[1]), "sizes": g[2], "t_released_ms": int(g[3]), "source": e["src"]}
        elif e["kind"] == "first_step":
            M(e)["first_step"] = {"graphs_gen": int(g[0]), "mode": "graph" if g[1] == "True" else "eager",
                                  "padded": int(g[2]), "t_ms": int(g[3]), "source": e["src"]}
        elif e["kind"] == "steps":
            gen = install_gen.get((e["role"], e["tp"]))
            if gen is not None and int(g[2]) == gen:  # counters of the installed generation only
                a, z = int(g[0]), int(g[1])
                M(e)["graph_share"] = {"graph": a, "eager": z, "share": round(a / (a + z), 4) if a + z else None,
                                       "graphs_gen": gen, "source": e["src"]}
        elif e["kind"] == "verdict_lag":
            M(e)["detect_to_trigger_ms"] = int(g[2])
        elif e["kind"] == "failure":
            M(e).setdefault("failures", []).append(e["src"])
        elif e["kind"] == "note":
            M(e).setdefault("notes", []).append(e["src"])
    out["members"] = mem
    out["failures"] = [f for m in mem.values() for f in m.get("failures", [])]
    out["outcome"] = ("FAILED" if out["failures"] else
                      "COMPLETE" if not out["missing"] else "INCOMPLETE (missing markers)")
    out["clocks"]["note"] = ("t_*_ms fields: the logging host's time.time() in ms. Log prefixes: that host's local wall "
                             "clock truncated to the second, read in this machine's local time zone. Stop ledger: the "
                             "victim's CLOCK_REALTIME. Stream arrivals: login clock plus the stop ledger's offset_est_ns. "
                             "Compute nodes are not aligned by any probe, so cross_host intervals carry their skew.")
    out["clocks"]["victim_host"] = victim_host
    return out


def _fmt(v):
    return "missing" if v is None else f"{v:.0f}"


def render(o):
    L = [f"draw {o['draw']}  outcome {o['outcome']}  client pause {_fmt(o['client_pause_ms'])} ms  "
         f"verdict via {o['verdict_via']}"]
    L.append(f"clocks: {o['clocks']['note']}")
    if "login_to_victim" in o["clocks"]:
        L.append(f"login to victim: {o['clocks']['login_to_victim']}")
    L.append(f"{'interval':12s} {'ms':>9s}  {'bounds ms':>19s}  source")
    for x in o["intervals"]:
        if x["ms"] is None:
            L.append(f"{x['interval']:12s} {'missing':>9s}  {'':19s}  missing boundary {x['missing']}")
            continue
        flag = (" CROSS-HOST" if x["cross_host"] else "") + (" NEGATIVE" if x["status"] == "negative" else "")
        L.append(f"{x['interval']:12s} {x['ms']:9.1f}  {str(x['bounds_ms']):>19s} {flag}")
        L.append(f"{'':12s}   from {x['from']}: {x['from_source']}")
        L.append(f"{'':12s}   to   {x['to']}: {x['to_source']}")
    r = o["residual"]
    if r is None:
        L.append("residual     missing (no client pause)")
    else:
        L.append(f"residual     {r['ms']:9.1f}  share {r['share']}  above 5 percent: {r['above_5_percent']}")
        for w in r["named"]:
            L.append(f"{'':12s}   {w}")
    L.append("members:")
    for k, m in sorted(o["members"].items()):
        lat = m.get("latch", {})
        fs = m.get("first_step", {})
        gs = m.get("graph_share", {})
        L.append(f"  {k:28s} replay_in_flight={lat.get('replay_in_flight', 'missing')} "
                 f"first_step={fs.get('mode', 'missing')} padded={fs.get('padded', '-')} "
                 f"graph_share={gs.get('share', 'missing')} (graph={gs.get('graph', '-')} eager={gs.get('eager', '-')}) "
                 f"recapture_ms={m.get('recapture', {}).get('ms', 'missing')} "
                 f"pool_check={'PASS' if 'pool_check' in m else 'missing'}")
    if o["failures"]:
        L.append("failures:")
        L.extend(f"  {f}" for f in o["failures"])
    if o["missing"]:
        L.append(f"missing: {o['missing']}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("draw")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--json", nargs="?", const="-", default=None, help="JSON to stdout, or to OUT")
    a = ap.parse_args(argv)
    o = analyse(a.draw, a.root)
    if a.json == "-":
        print(json.dumps(o, indent=1))
    else:
        print(render(o))
        if a.json:
            json.dump(o, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
