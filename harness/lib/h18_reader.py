#!/usr/bin/env python3
"""isolation rows (CR-H18). READ ONLY: reads draw directories, writes only to stdout.

  h18_reader.py rows DRAW_DIR [DRAW_DIR ...]    one JSON object per draw
  h18_reader.py table DRAW_DIR [DRAW_DIR...] the same as the Markdown table
"""
import json
import re
import shlex
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from h18_io import read_bytes

IMA = "an illegal memory access was encountered"
DUMP = "Starting GPU coredump generation"
HIDDEN = 4096  # DeepSeek V4 Flash hidden_size
RANKS = range(4)  # the DP4 EP4 topology of this posture, a rank outside it refuses the draw
CDT = ZoneInfo("America/Chicago")  # the node and login clocks print Central time
LEDGER = Path(__file__).resolve().parents[2] / "runs" / "ledgers" / "draw_conditions.json"
DP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+\] ")
TORCH = re.compile(r"^\[rank(\d+)\]:")
NCCL = re.compile(r"^(?:\[[^\]]+\] )?[\w.-]+:(\d+):\d+ \[\d+\] ")
WD_TIME = re.compile(r"\[E(\d{1,2})(\d\d) (\d\d:\d\d:\d\d\.\d{6})\d*")


def _read(p):
    """The text of a file, "" when it does not exist. A file that exists but is not a bounded regular file stops the
    draw (no row), so a pipe never blocks and an unread record is never read as absent."""
    if not Path(p).exists():
        return ""
    try:
        return read_bytes(p).decode("utf-8", errors="replace")  # bytes, no newline translation: grep -n numbers
    except OSError as e:
        raise SystemExit(f"cannot read {p}: {e}, no row")


def _json(p):
    try:
        return json.loads(_read(p))
    except ValueError:
        return None


def pid_map(d):
    wm = _json(Path(d) / "world_map.json")
    ms = wm.get("members", {}) if isinstance(wm, dict) else {}
    return {(m.get("role"), m.get("pid")): (m.get("tp_rank"), m.get("hostname")) for m in ms.values()
            if isinstance(m, dict)}


def lines(d):
    """[(role, rank or None, line number, text)] of every member log, file by file in name order."""
    pids, out = pid_map(d), []
    for p in sorted(Path(d).glob("sglang_*.log")):
        role = "active" if p.name.startswith("sglang_active_") else "spare"
        for i, line in enumerate(_read(p).split("\n"), 1):
            cuts = sorted({0, len(line), *(x.start() for x in DP.finditer(line))})  # interleaved records, one each
            for s in (line[a:b] for a, b in zip(cuts, cuts[1:])) if line else [line]:
                m, t, n = DP.match(s), TORCH.match(s), NCCL.match(s)
                r = int(m[2]) if m else int(t[1]) if t else pids.get((role, int(n[1])), (None,))[0] if n else None
                out.append((role, r, i, s))
    return out


def posture(d):
    """(env of the draw's own posture records, source). The driver's posture.json and the topology it copies into
    the draw directory, else the archive ledger's levers."""
    d, env, src = Path(d), {}, []
    for p in sorted(d.glob("*.json")):
        cfg = _json(p)
        if isinstance(cfg, dict) and cfg.get("instances"):
            words = shlex.split(cfg["instances"][0].get("launch_cmd", ""))
            if "sglang" in words:
                env.update(w.split("=", 1) for w in words[1:words.index("sglang")] if "=" in w)
            src.append(p.name)
    pj = _json(d / "posture.json")
    if isinstance(pj, dict):
        env.update({k: str(v) for k, v in pj.items()})
        src.append("posture.json")
    if src:
        return env, "+".join(src)
    rows = _json(LEDGER) or []
    row = next((r for r in rows if isinstance(r, dict) and r.get("draw") == d.name.removeprefix("draw_")), None)
    if row is None:
        return {}, "none"
    lv = row.get("levers", {})
    env = {"GHOSTSERVE_DSV4_PARITY_FAST": str(lv.get("parity_fast", 0))}
    if "parity_lead" in lv:
        env["GHOSTSERVE_DSV4_PARITY_LEAD"] = str(lv["parity_lead"])
    return env, "ledgers/draw_conditions.json levers"


def cores(d):
    """{path: {"core": path, "exception": text, "kernel": text}} from the saved on-node cuda-gdb read. Keyed by the
    path /tmp/e39core_<host>_<pid>, because a pid is unique only on its host."""
    out, cur = {}, None
    for s in _read(Path(d) / "cores_cudagdb.txt").split("\n"):
        m = re.match(r"== (\S+_\d+)$", s)
        if m:
            cur = out.setdefault(m[1], {"core": m[1], "exception": None, "kernel": None})
        elif cur and s.startswith("CUDA Exception: ") and cur["exception"] is None:
            cur["exception"] = s.split(": ", 1)[1]
        elif cur and s.startswith("The exception was triggered at PC ") and cur["kernel"] is None:
            cur["kernel"] = s.split(None, 7)[-1].strip()  # the function after "... at PC 0x<pc>"
    return out


def _wd_seconds(s, stop_ns):
    m = WD_TIME.search(s)
    if not m or not stop_ns:
        return None
    year = datetime.fromtimestamp(stop_ns / 1e9, CDT).year
    t = datetime.strptime(f"{year}-{m[1]}-{m[2]} {m[3]}", "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=CDT)
    return round(t.timestamp() - stop_ns / 1e9, 3)


def row(d):
    d = Path(d)
    logs = list(d.glob("sglang_active_*.log"))
    if not logs or not all(_read(p) for p in logs):
        raise SystemExit(f"{d}: an active member log is missing, empty or unreadable, no row")
    ev = lines(d)
    stop = _json(d / "target_stop.json") or {}
    rank, stop_ns = stop.get("tp_rank"), stop.get("t_before_ns")
    if type(rank) is not int or rank not in RANKS:
        raise SystemExit(f"{d}: target_stop.json names no stopped rank in 0 to 3, no row")
    pids = {v[0]: (pid, v[1]) for (ro, pid), v in pid_map(d).items() if ro == "active"}
    if not {r for ro, r, _, _ in ev if ro == "active" and r is not None} | set(pids) <= set(RANKS):
        raise SystemExit(f"{d}: an active rank outside 0 to 3 (the DP4 topology), no row")
    env, src = posture(d)
    graphs = any("[E39_GRAPHS_RECOVER]" in s for _, _, _, s in ev)
    fast = env.get("GHOSTSERVE_DSV4_PARITY_FAST") == "1"
    lead = fast and env.get("GHOSTSERVE_DSV4_PARITY_LEAD", "1") == "1" if src != "none" else None
    if any("GHOSTSERVE_DSV4_PARITY_LEAD=0=ok" in s for _, _, _, s in ev):
        lead = False  # the graphs recovery contract line: the runtime itself checked the lead off
    tp = len(pids) or 1 + max((r for ro, r, _, _ in ev if ro == "active" and r is not None), default=0)
    gdb = cores(d)
    matched = set()
    rings = {tuple(m[1].split()) for ro, _, _, s in ev if ro == "active"
             for m in [re.search(r"NCCL INFO Channel 00/\d+ : ([\d ]+?)\s*$", s)] if m}
    ring = [int(x) for x in next(iter(rings))] if len(rings) == 1 else []  # one logged ring, else not read
    successor = ring[(ring.index(rank) + 1) % len(ring)] if rank in ring and len(set(ring)) == len(ring) else None
    ranks = []
    for r in range(tp):
        if r == rank:
            continue
        mine = [(i, s) for ro, rr, i, s in ev if ro == "active" and rr == r]
        ima = [i for i, s in mine if IMA in s]
        first = lambda pat: next(((i, m) for i, s in mine for m in [re.search(pat, s)] if m), (None, None))  # noqa: E731
        vline, _ = first(r"\[E37_WD\] verdict gen=\d+")
        _, frame = first(r"\[E39_STEP_FRAME\] torn forward raised in decoder layer (\d+)")
        _, pend = first(r"Collective WorkNCCL\(SeqNum=\d+, OpType=(\w+), NumelIn=(\d+), NumelOut=(\d+)")
        _, latch = first(r"latched gen=\d+ replay_seq=(\d+) replay_in_flight=(True|False)")
        _, raised = first(r"forward raised with a dead peer \((\w+)\(")
        wd = next((s for i, s in mine if "watchdog thread terminated with exception" in s and IMA in s), None)
        f = int(frame[1]) if frame else None
        if pend and pend[1] == "_ALLGATHER_BASE" and int(pend[2]) >= HIDDEN and int(pend[2]) % HIDDEN == 0:
            gather = "complete (inferred: pending activation gather)"
        elif not graphs and lead and f is not None and f >= 1:
            gather = "torn (inferred: frame 1)" if f == 1 else "complete (inferred: frame 2 or more)"
        else:
            gather = "not inferable"
        pid, host = pids.get(r, (None, None))
        path = f"/tmp/e39core_{host}_{pid}" if host and pid else None
        core = gdb.get(path, {})
        matched |= {path} & gdb.keys()
        ranks.append({
            "rank": r, "pid": pid, "poisoned": bool(ima or core.get("exception")), "ima_lines": len(ima), "first_ima_line": ima[0] if ima else None,
            "verdict_line": vline, "ima_after_verdict": bool(ima and vline and ima[0] > vline),
            "frame_layer": f, "pending": {"op": pend[1], "numel_in": int(pend[2])} if pend else None,
            "id_gather": gather, "watchdog_ima_s_after_stop": _wd_seconds(wd, stop_ns) if wd else None,
            "latch": {"replay_seq": int(latch[1]), "in_flight": latch[2] == "True"} if latch else None,
            "forward_raised": raised[1] if raised else None,
            "revoke_lead_line": any("pynccl revoke started" in s for _, s in mine),
            "stalled": any("still running after" in s for _, s in mine),
            "core_file": path,
            "core_exception": core.get("exception"), "core_kernel": core.get("kernel"),
        })
    surv = [(i, s) for ro, r, i, s in ev if ro == "active" and r != rank]
    ima_all = [(i, s) for i, s in surv if IMA in s]
    dumps = sum(DUMP in s for _, s in surv)
    core_ev = next((f"core {c['core']}: {c['exception']}" for k, c in gdb.items() if k in matched and c["exception"]),
                   None)
    cm = [s.rsplit(" ", 1)[1].rstrip(".") for _, _, _, s in ev if "NCCL_CUMEM_ENABLE set by environment to" in s]
    return {
        "draw": d.name, "stopped_rank": rank, "stop_ns": stop_ns, "posture_source": src,
        "f_e39_9": bool(ima_all or dumps or core_ev),
        "evidence": (f"line {ima_all[0][0]}: {ima_all[0][1][:160]}" if ima_all
                     else f"{dumps} '{DUMP}' lines" if dumps else core_ev),
        "other_ima_lines": sum(IMA in s for _, _, _, s in ev) - len(ima_all),  # spare or stopped rank, never
        "unmatched_cores": sorted(f"{k}: {c['exception']}" for k, c in gdb.items() if k not in matched),
        "graphs": graphs, "host_lead": lead, "clamp": env.get("GHOSTSERVE_DSV4_CLAMP_HASH_IDS"),
        "coredump_posture": (env.get("CUDA_ENABLE_COREDUMP_ON_EXCEPTION") == "1") if src != "none" else None,
        "coredump_start_lines": dumps, "cumem_env": sorted(set(cm)),
        "p2p_cumem": {ro: sum(r == ro and "via P2P/CUMEM" in s for r, _, _, s in ev) for ro in ("active", "spare")},
        "p2p_ipc": {ro: sum(r == ro and "via P2P/IPC" in s for r, _, _, s in ev) for ro in ("active", "spare")},
        "ring_successor": successor,
        "poisoned": [x["rank"] for x in ranks if x["poisoned"]],
        "cores_read": sorted(v["core"] for v in gdb.values()),
        "survivors": ranks,
    }


def table(rows):
    out = ["| draw | graphs | cuMem | host lead | core dump posture | stopped rank | poisoned ranks | frames (rank:layer) "
           "| id gather | ring successor (channel 0) | first IMA after verdict | faulting kernel per core | IMA after the stop |",
           "|" + "---|" * 13]
    for x in rows:
        s = x["survivors"]
        out.append("| " + " | ".join(str(v) for v in (
            x["draw"].removeprefix("draw_"), "graphs" if x["graphs"] else "eager",
            f"{','.join(x['cumem_env']) or '?'} (active {x['p2p_cumem']['active']} CUMEM {x['p2p_ipc']['active']} IPC)",
            {True: "on", False: "off", None: "unknown"}[x["host_lead"]],
            {True: "on", False: "off", None: "unknown"}[x["coredump_posture"]], x["stopped_rank"],
            ", ".join(map(str, x["poisoned"])) or ("none" if not x["f_e39_9"] else f"none by line, {x['coredump_start_lines']} dump starts"),
            ", ".join(f"{r['rank']}:{r['frame_layer']}" for r in s if r["frame_layer"] is not None) or "none",
            ", ".join(f"{r['rank']} {r['id_gather'].split(' (')[0]}" for r in s),
            x["ring_successor"],
            ", ".join(f"{r['rank']}:{r['ima_after_verdict']}" for r in s if r["poisoned"]) or "n/a",
            "; ".join(f"{r['rank']} {r['core_kernel']}" for r in s if r["core_kernel"]) or "no core read",
            "yes" if x["f_e39_9"] else "no",
        )) + " |")
    return "\n".join(out)


def main(argv):
    if argv[:1] == ["rows"] and len(argv) >= 2:
        print(json.dumps([row(x) for x in argv[1:]], indent=1, sort_keys=True))
    elif argv[:1] == ["table"] and len(argv) >= 2:
        print(table([row(x) for x in argv[1:]]))
    else:
        sys.stderr.write(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
