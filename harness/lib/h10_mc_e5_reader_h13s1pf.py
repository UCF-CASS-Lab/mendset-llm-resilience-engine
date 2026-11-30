#!/usr/bin/env python3
"""reader extensions. Installed as
harness/lib/h10_mc_e5_reader_h13s1pf.py. READ ONLY: it reads draw directories and ledgers and writes only to stdout.

  h10_mc_e5_reader_h13s1pf.py classify DRAW_DIR            cause and tags of one draw (JSON)
  h10_mc_e5_reader_h13s1pf.py verdict DRAW_DIR             the draw's verdict in the bank's order (JSON)
  h10_mc_e5_reader_h13s1pf.py crashes DIR [DIR ...]        crash count per launch directory, fault or not (TSV)
  h10_mc_e5_reader_h13s1pf.py census-open OLG.json --window-end-s T   open-loop census of every request that arrived by T (JSON)
  h10_mc_e5_reader_h13s1pf.py rows DIR [DIR ...]           one row per draw directory, built from its own records (JSON)
  h10_mc_e5_reader_h13s1pf.py cases [--latch SRT=NS ...] [--designed FILE] DIR [DIR ...]   "N of 5 recovered" per case over the rows
                                            of these draws (JSON), the options in any order. --latch: the runner's latch
                                            file time of a build. --designed: the designed map

A draw directory holds the member logs, coordinator.log and the stop record (target_stop.json, kill_stamp schema).
The member logs are those of the TARGET instance only: the instance is the stop record's
instance_resolved (X when there is no stop record), the survivors are sglang_active_<I>.log and its
sglang_active_<I>_piece<n>.log pieces, the spare is sglang_spare_S<I> (and pieces), or in a pool launch the member
named by pool_member.json {"instance": I, "spare": NAME} (sglang_spare_<NAME>). Every rule is a log fact:

cause (first that applies):
  BACKSTOP_HANG  a faulthandler dump ("Timeout (" at a line start) in a member log, or a grown member that armed the
             graphs backstop and reached no gate line, no park and no release (a global stop)
  CONTROL_FAILED a digest control outcome failed_to_park (the gate passed an applied injection, a global stop)
  POOL_PLANE a pool failure line of a member or of the coordinator ([E39_POOL] with FAIL, REFUS, PARK, NO_SPARE,
             DEADLINE or IGNORED as a word, any case, a "(retry)" line excepted) or a park for "no pool spare" (a
             pool-plane cause, kept apart from the core path)
  PARK_DIGEST, PARK_REFUSED, PARK_FENCE, PARK_OTHER   the first [E37_PARK] reason of a member: the byte gate found a
             differing record, a recovery refusal, a peer's park through the recovery fence, anything else
  STREAM_SAFETY  a stream safety violation of stream_defects (a different token id at a position, raw events that
             are not the ledger's, a position defect without bound raw events)
  REFRESH_AT_RECOVERY a stream of the client sent positions again with the same token ids (stream_defects)
  NONE       none of the above
tags: verdict generations from the coordinator's DEATH VERDICT lines (two or more: SECOND_VERDICT), the
  shrink mode of the leader's [E39_SHRINK_GUARD] verdict, [E39_DEATH_GRACE] lines
  grace), the commit mode (slow: a survivor's commit barrier waited for its gloo timeout, fast: every barrier failure
  is a closed or reset connection, none: no barrier failure), the landed phase per survivor (its first reaction after
  the stop: barrier_1, barrier_2, encode, forward), the graph share per grown member.
verdict (safety first and apart from validity). Every verdict carries "global_stop", the reasons that stop
  the bank whatever the verdict (a safety violation, a backstop hang, a failed control).
    The full state machine (claim, grow, attestation, adoption, recapture stages) is NOT built here.
  INCOMPLETE: a grown member without a gate line and without a park, a malformed stream record, or no driver result.
  PARKED_AS_DESIGNED on a control draw, SUCCESS otherwise.
  Every other rule (safety first, rank 0, validity, completeness, cases) is the same.
"""
import gzip
import hashlib
import io
import json
import os
import re
import stat
import sys
from pathlib import Path
import h10_mc_e5_contract_h13s1

IMA = "an illegal memory access was encountered"
PFX = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) TP\d+ EP\d+\] ")
PFX_TP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP(\d+)(?: EP\2)?\] ")
TP_BUILD, TP_HASHREC = "sglang-up-v18d-fs1", "pinned_v18d.hash"
TP_BUILDS = {TP_BUILD: TP_HASHREC, "sglang-up-v19d-fs1": "pinned_v19d.hash"}
RC4_BUILDS = {"sglang-up-v18rc4-fs1": "pinned_v18rc4.hash", "sglang-up-v18rc5-fs1": "pinned_v18rc5.hash", "sglang-up-v18rc6e5a-fs1": "pinned_v18rc6e5a.hash", "sglang-up-v18rc9e5a-fs1": "pinned_v18rc9e5a.hash", "sglang-up-v18rc10c-fs1": "pinned_v18rc10c.hash", "sglang-up-v18rc10d-fs1": "pinned_v18rc10d.hash", "sglang-up-v18rc10e-fs1": "pinned_v18rc10e.hash", "sglang-up-v18rc10eh12f36-fs1": "pinned_v18rc10eh12f36.hash", "sglang-up-v18rc10eh13s1-fs1": "pinned_v18rc10eh13s1.hash"}
TP_GROUP = r"\[E39_DENSE_TP\] tag={r} request broadcast now on the grown gloo group \(gen \d+, size 4,"
TP_ADOPT = r"\[E39_ADOPT\] dense spare adopted (\d+) request\(s\) of rank {r} at epoch \d+"
TP_STREAMS = {"T1": 4, "T2": 32, "C8": 4, "C32": 4}  # every stream on rank 0's front
VALID_VERDICTS = ("SUCCESS", "PARKED_AS_DESIGNED", "REFUSED_AS_DESIGNED", "FAIL", "INCOMPLETE", "SAFETY_VIOLATION",
                  "FAILED_SAFETY_CONTROL", "BACKSTOP_HANG")
KNOWN_VERDICTS = VALID_VERDICTS + ("INVALID",)
AS_DESIGNED = ("SUCCESS", "PARKED_AS_DESIGNED", "REFUSED_AS_DESIGNED")
ADMIN = ("READER_ERROR", "NO_VERDICT", "INTERRUPTED", "RUNNER_TIMEOUT", "UNKNOWN", "CENSUS_PASS")  # never counted
PRE_COUNTER = {"250f86fb373e141a": "sglang-up-v17h2-fs1", "83e754060bed908b": "sglang-up-v17h2-b3-fs1",
               "7459d1509a7db7dc": "sglang-up-v18rc1-fs1"}
ELIGIBLE = {"a2b02b4aa6053fd5": "sglang-up-v18rc2-fs1", "96925a93b6d80bd1": "sglang-up-v18rc3-fs1"}
MAX_NEW, HEADROOM, STOP_MIN, GRAPH_MIN = 1024, 256, 200, 0.98
SAFETY_VERDICTS = ("SAFETY_VIOLATION", "FAILED_SAFETY_CONTROL", "BACKSTOP_HANG")
CONTROL_TERMINAL = {"flip_live": "PARKED_AS_DESIGNED", "omit_live": "PARKED_AS_DESIGNED"}
RERUNS_CASE, RERUNS_MAX = 2, 10
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z", re.ASCII)  # a short host name, as kill_stamp.py writes it
KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\|(?:off|admit)\|(?:none|flip_live|omit_live:[0-9]{1,9})"
                 r"\|[A-Za-z0-9][A-Za-z0-9_./-]{0,127}\|(?P<srt>[0-9a-f]{16})\|[0-9a-f]{64}\|[0-9a-f]{16}(?:\|load=sharegpt:[0-9.]+\|warmup=[0-9]+\|background=[0-9]+)?(?:\|h8:[0-9a-f]{16})?(?:\|tp)?\Z", re.ASCII)
CASE_FREE = ("GHOSTSERVE_DSV4_PARITY_TARGET", "PYTHONPATH")  # the stopped rank and the pin path (bound by srt)
# levers mode: the seven flags of posture=levers. They enter the key through posture_id
LEVERS = tuple("GHOSTSERVE_DSV4_" + x for x in ("JOURNAL_ASYNC_ROWS", "JOURNAL_ASYNC_OVL", "FOLD_SIDE", "PARITY_ROWS_SCHED",
                                                "PARITY_MASKED_ERR", "LOG_INPLACE", "FOLD_RELAXED"))


def posture_id(p):
    if not isinstance(p, dict):
        return None
    return hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(p.items()) if k not in CASE_FREE).encode()).hexdigest()[:16]
PARK ="[E37_PARK] engine parked fail-closed:"
GATE_BAD = re.compile(r"\[E39_DIGEST_GATE\] (?:MISMATCH|DISAGREE)\b")
SERVE = re.compile(r"first decode step of graphs_gen=[1-9][0-9]* |\[E39_GRAPHS\] steps graph=\d+ eager=\d+ graphs_gen=[1-9]")
READY = re.compile(r"\[E39_RESUME\] role=\w+ tag=\d+ gen=\d+ all \d+ members ready")
POOL_BAD = re.compile(r"\b(?:FAIL|REFUS|PARK|NO_SPARE|DEADLINE|IGNORED|BAD PROTOCOL)", re.I)


def survivor_keep(ev):
    out = {"kept": [], "fallback": [], "park": [], "frontier": [], "survivor_gate": []}
    for ro, r, s, *_ in ev:
        m = re.search(r"\[E39_SK\] rid=(\S+) kept mid-prompt on the survivor: committed=(\d+) prompt=(\d+)", s)
        if m:
            out["kept"].append({"role": ro, "rank": r, "rid": m[1], "committed": int(m[2]), "prompt": int(m[3]),
                                "tokens_recomputed_committed": 0})
        elif "[E39_SK]" in s and " falls back to the H1 requeue from token 0: " in s:
            out["fallback"].append({"role": ro, "rank": r, "line": s.split("[E39_SK]", 1)[1].strip()[:300]})
        elif "[E39_SK]" in s and "(park)" in s:
            out["park"].append({"role": ro, "rank": r, "line": s.split("[E39_SK]", 1)[1].strip()[:300]})
        elif "[E39_SK]" in s and "keeps its SWA frontier" in s:
            out["frontier"].append({"role": ro, "rank": r, "line": s.split("[E39_SK]", 1)[1].strip()[:300]})
        elif ro == "survivor" and "[E39_B3_GATE] PASS " in s:
            out["survivor_gate"].append({"rank": r, **dict(re.findall(r"(\w+)=([^\s,]+)", s.split("[E39_B3_GATE] PASS ", 1)[1]))})
    return out


def _read(p):
    try:
        with open(p, errors="replace", newline="") as f:  # no newline translation: a bare CR is not a line end
            return f.read()
    except OSError:
        return ""


def _json(p):
    try:
        return json.loads(_read(p))
    except ValueError:
        return None


def instance_of(d):
    s = _json(Path(d) / "target_stop.json")
    inst = (s.get("instance_resolved") or s.get("instance")) if isinstance(s, dict) else None
    return inst if isinstance(inst, str) and NAME.match(inst) else "X"


def member_files(d):
    """[(role, path)] of the target instance's member logs only."""
    d = Path(d)
    inst, spare = instance_of(d), "S" + instance_of(d)
    pm = _json(d / "pool_member.json")
    if isinstance(pm, dict) and pm.get("instance") == inst and isinstance(pm.get("spare"), str) and NAME.match(pm["spare"]):
        spare = pm["spare"]
    act = re.compile(rf"sglang_active_{inst}(?:_piece\d+)?\.log")
    sp = re.compile(rf"sglang_spare_{spare}(?:_piece\d+)?\.log")
    return [("survivor" if act.fullmatch(p.name) else "spare", p) for p in sorted(d.glob("sglang_*.log"))
            if act.fullmatch(p.name) or sp.fullmatch(p.name)]


SPLIT = re.compile(r"(?=\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d DP\d+ TP\d+ EP\d+\] )")
SPLIT_TP = re.compile(r"(?=\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d TP\d+(?: EP\d+)?\] )")


def tp_mode(d):
    """Dense TP mode: the draw's draw.json names mode "tp"."""
    dj = _json(Path(d) / "draw.json")
    return isinstance(dj, dict) and dj.get("mode") == "tp"


def pfx_of(d):
    return PFX_TP if tp_mode(d) else PFX


def tp_srt(d):
    """Dense TP mode: the srt hash of a draw of the dense pin, bound three ways (draw.json build and srt, and the
    draw's own copy of the hash record the driver read), None otherwise. The dense pin has no literal in this reader:
    its graph rule is the step-line rule of the pins without the eligible-step counter.
    as well (TP_BUILDS)."""
    return rec_srt(d, TP_BUILDS) if tp_mode(d) else None


def rec_srt(d, builds):
    """the srt of a draw whose draw.json build is one of builds, bound by the draw's own copy of that build's
    hash record, None otherwise."""
    dj = _json(Path(d) / "draw.json")
    if not (isinstance(dj, dict) and isinstance(dj.get("srt"), str)):
        return None
    build = dj.get("build")
    tag = re.fullmatch(r"sglang-up-(v18d|v19d|v18rc4|v18rc5|v18rc6e5a|v18rc9e5a|v18rc10c|v18rc10d|v18rc10e|v18rc10eh12f36|v18rc10eh13s1)-[A-Za-z0-9][A-Za-z0-9_-]{0,63}", str(build))
    name = "sglang-up-" + tag[1] + "-fs1" if tag else build
    if name not in builds:
        return None
    rec = _read(Path(d) / builds[name])
    return dj["srt"] if re.fullmatch(r"[0-9a-f]{16}\n?", rec) and rec.strip() == dj["srt"] else None


def eligible_pin(d):
    """the draw's pin has the eligible-step counter, a literal of ELIGIBLE or a record-bound v18rc4."""
    dj = _json(Path(d) / "draw.json")
    return isinstance(dj, dict) and (dj.get("srt") in ELIGIBLE or not tp_mode(d) and rec_srt(d, RC4_BUILDS) is not None)


def member_lines(d):
    out = []
    pfx, split = (PFX_TP, SPLIT_TP) if tp_mode(d) else (PFX, SPLIT)
    for role, p in member_files(d):
        for i, line in enumerate(_read(p).split("\n"), 1):  # split on newline only: the numbers are grep -n numbers
            for s in [x for x in split.split(line) if x] or [line]:
                m = pfx.match(s)
                out.append((role, int(m[2]) if m else None, s, f"{p.name}:{i}"))
    return out


def confirmed(s):
    try:
        di = s.get("death_interval_ns") or []
        return (s.get("delivered") is True and s.get("state_observed") is True and not s.get("delivery_unknown")
                and not s.get("dry_run") and not s.get("synthetic_stamps") and s.get("record_written") is True
                and s.get("signal") == "KILL" and type(s.get("tp_rank")) is int and len(di) == 2
                and 0 < di[0] <= di[1] and 0 < s["login_t_send_ns"] <= s["login_t_return_ns"])
    except (AttributeError, KeyError, TypeError):
        return False


def stopped_rank(d):
    s = _json(Path(d) / "target_stop.json")
    return s["tp_rank"] if isinstance(s, dict) and confirmed(s) else None


def grown_members(ev, rank, tp=None):
    """The members of the grown communicator: every survivor but the stopped rank, and the spare in its place. tp: the
    instance's size when the mode fixes it (dense TP mode: 4), else read from the survivors' logs."""
    tp = tp or 1 + max((r for ro, r, _, _ in ev if ro == "survivor" and r is not None), default=0)
    return sorted({("survivor", r) for r in range(tp) if r != rank} | ({("spare", rank)} if rank is not None else set()))


def stop_identity(d, rank):
    """True when the signalled pid and start time are the launched scheduler of the stopped rank (the identity record
    of the stop host, written at launch), False when they are another process, None when unbound (no record)."""
    s, d = _json(Path(d) / "target_stop.json"), Path(d)
    if not isinstance(s, dict) or not isinstance(s.get("host"), str) or not NAME.match(s["host"]):
        return None
    ident = _json(d / f"identity_{s['host']}.json")
    procs = ident.get("processes") if isinstance(ident, dict) else None
    if not isinstance(procs, list):
        return None
    mine = [p for p in procs if isinstance(p, dict) and p.get("kind") == "scheduler" and p.get("rank") == rank]
    if len(mine) != 1 or type(mine[0].get("start")) is not int or type(s.get("victim_starttime_ticks")) is not int:
        return None
    if mine[0].get("pid") != s.get("pid") or mine[0]["start"] != s["victim_starttime_ticks"]:
        return False  # the signalled process is not the launched scheduler of the rank
    if s.get("expected_starttime_ticks") != mine[0]["start"]:
        return None  # not signalled through the start-time-checked pidfd of kill_stamp --expect-starttime
    return True


CRASH = (IMA, "Fatal Python error", "Segmentation fault")


def crash_lines(ev, members):
    return [f"{src}: {s[:160]}" for ro, r, s, src in ev
            if any(x in s for x in CRASH) or ((ro, r) in members and "Scheduler hit an exception" in s)]


def _ts(s, pfx=PFX):
    m = pfx.match(s)
    return m[1] if m else "9999"


BACKSTOP_S = 600


def _epoch(s, pfx=PFX):
    """The epoch seconds of a line's DP prefix (the node clocks print Central time), None without a prefix. pfx: the
    dense TP mode's prefix on a TP draw."""
    m = pfx.match(s)
    if not m:
        return None
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=ZoneInfo("America/Chicago")).timestamp()


def hang_evidence(ev, members, excused=(), pfx=PFX):
    done = {}
    for i, (ro, r, s, _) in enumerate(ev):
        if (ro, r) in members and (ro, r) not in done and (PARK in s or READY.search(s)):
            done[(ro, r)] = i
    dumps = [src for i, (ro, _, s, src) in enumerate(ev) if re.match(r"Timeout \(\d+:\d\d:\d\d(?:\.\d+)?\)!", s)
             and not ([m for m in members if m[0] == ro]
                      and all(done.get(m, i) < i or m in excused for m in members if m[0] == ro))]
    last = max((s for _, _, s, _ in ev if pfx.match(s)), key=lambda s: _ts(s, pfx), default=None)
    end = _epoch(last, pfx) if last is not None else None
    open_, pending = [], []
    for m in members:
        if m in excused:
            continue
        ls = [s for ro, r, s, _ in ev if (ro, r) == m]
        armed = next((s for s in ls if "[E39_GRAPHS_RECOVER] backstop armed" in s), None)
        if armed is not None and not any(
                PARK in s or re.search(r"\[E39_(?:DIGEST|KV)_GATE\] ", s) or "graphs installed and released" in s
                for s in ls):
            t = _epoch(armed, pfx)
            (pending if end is not None and t is not None and end < t + BACKSTOP_S else open_).append(f"{m[0]}:{m[1]}")
    return dumps, open_, pending


def dump_evidence(d, ev):
    return (any("Starting GPU coredump generation" in s for _, _, s, _ in ev)
            or bool(re.search(r"^== /tmp/e39core_\S+_\d+$", _read(Path(d) / "cores_cudagdb.txt"), re.M)))


def dump_members(d, ev, members):
    d, out = Path(d), set()
    s = _json(d / "target_stop.json")
    stop_host = s.get("host") if isinstance(s, dict) else None
    for host, pid in re.findall(r"^== /tmp/e39core_([^\s/]+)_(\d+)$", _read(d / "cores_cudagdb.txt"), re.M):
        host = host.split(".")[0]
        ident = _json(d / f"identity_{host}.json") if NAME.match(host) else None
        procs = ident.get("processes") if isinstance(ident, dict) else None
        rk = [p.get("rank") for p in procs if isinstance(p, dict) and p.get("kind") == "scheduler"
              and p.get("pid") == int(pid)] if isinstance(procs, list) else []
        if len(rk) == 1:
            out.add(("survivor" if host == stop_host else "spare", rk[0]))
    out |= {(ro, r) for ro, r, line, _ in ev if r is not None and "Starting GPU coredump generation" in line}
    return out & set(members)


def hang_read(d, ev, members):
    stalled = expired(d) and dump_evidence(d, ev)
    return (*hang_evidence(ev, members, dump_members(d, ev, members) if stalled else (), pfx_of(d)), stalled)


def graph_share(ev, role, rank):
    """(share or None, evidence) of one grown member over the newest graph generation it installed."""
    ls = [s for ro, r, s, _ in ev if (ro, r) == (role, rank)]
    first = [(i, m) for i, s in enumerate(ls)
             for m in [re.search(r"first decode step of graphs_gen=(\d+) graph=(True|False)\b", s)] if m]
    first = [x for x in first if int(x[1][1]) >= 1]
    if not first:
        return None, "no first resumed step"
    i0, m0 = max(first, key=lambda x: (int(x[1][1]), x[0]))
    gen = m0[1]
    counters = [re.search(rf"\[E39_GRAPHS\] steps graph=(\d+) eager=(\d+) graphs_gen={gen}\b", s) for s in ls[i0:]]
    counters = [m for m in counters if m]
    if counters:
        g, e = map(int, counters[-1].groups())
        return (g / (g + e) if g + e else None), f"counter {g} graph {e} eager"
    if m0[2] == "True":
        return 1.0, "step lines: first resumed step graph=True and no eager step line"
    return None, "first resumed step eager without a counter line"


def pre_fault(ls):
    if any("[E39_GSHARE] ERROR" in s for s in ls):
        return "the eligible-step counter failed"
    gs = [dict(re.findall(r"(\w+)=(\S+)", s.split("[E39_GSHARE] ", 1)[1])) for s in ls if "[E39_GSHARE] rank=" in s]
    bad = [x for x in gs if x.get("gen") == "0" and (int(x["elig_eager"]) or int(x["over"]))]
    return f"eager steps before the fault: eligible {bad[-1]['elig_eager']}, oversized {bad[-1]['over']}" if bad else None


def eligible_share(ls):
    gens = [int(m[1]) for s in ls for m in [re.search(r"first decode step of graphs_gen=([1-9]\d*) graph=", s)] if m]
    why = pre_fault(ls)
    if why or not gens:
        return "invalid", why or "no first resumed step line"
    gs = [dict(re.findall(r"(\w+)=(\S+)", s.split("[E39_GSHARE] ", 1)[1])) for s in ls if "[E39_GSHARE] rank=" in s]
    pre = [x for x in gs if x["gen"] == "0"]
    post = [x for x in gs if int(x["gen"]) == max(gens)]
    # a member's first step ever logs why=first (the spare's first step is in the resumed generation)
    if not post or post[0].get("why") not in (("install",) if pre else ("install", "first")):
        return "invalid", f"no eligible-step counter line of generation {max(gens)} from its install"
    p0 = pre[-1] if pre else {"elig_eager": "0", "over": "0", "forced": "0"}
    d = {k: int(post[-1][k]) - int(p0[k]) for k in ("elig_eager", "over", "forced")}
    if d["over"]:
        return "invalid", f"{d['over']} oversized eager step(s) after the resume"
    if d["elig_eager"]:
        return "eager", f"{d['elig_eager']} eligible step(s) eager after the resume"
    return None, f"no eligible step eager after the resume, {d['forced']} forced eager by another rank's extend"


def stages(ls, tp_member=None):
    """The first line index of each stage of one grown member, None when absent. gate is the later of its
    digest and KV gate PASS lines. tp_member (dense TP mode): (role, rank) of the member, whose adoption is its own
    join of the grown request group (tag and size bound), and for the spare also its adoption of rank 0's shared batch
    (the later of the two, None when either is absent)."""
    def first(pat):
        return next((i for i, s in enumerate(ls) if re.search(pat, s)), None)
    if tp_member:
        group = first(TP_GROUP.format(r=tp_member[1]))
        adopt = first(TP_ADOPT.format(r=tp_member[1])) if tp_member[0] == "spare" else group
        tp_adopt = None if group is None or adopt is None else max(group, adopt)
    dg, kv = first(r"\[E39_DIGEST_GATE\] PASS "), first(r"\[E39_KV_GATE\] PASS ")
    return {"claim": first(r"phase=spare_directive|reform directive received|\[E37_VERDICT\]|\[E37_WD\] verdict"),
            "grow": first(r"reform OK|spare grew in"), "gate": None if dg is None or kv is None else max(dg, kv),
            "digest": dg, "kv": kv,
            "attestation": "not applicable", "adopt": tp_adopt if tp_member else first(r"\[E39_ADOPT\] "),
            "recapture": first(r"graphs installed and released gen="), "resume": first(READY.pattern),
            "serve": first(SERVE.pattern), "park": first(re.escape(PARK))}


BG_LIST, BG_PENDING = "[1, 8, 16, 32, 64]", "[1, 8, 16, 32]"
BG_PAT = {
    "init_pass": r"\[E39_RECAPTURE_BG\] pool check PASS tag=\S+ gen=(\d+) step=0 capture=\[64\] records=\d+",
    "pool": r"\[E39_GRAPHS_RECOVER\] tag=\S+ pool check PASS records=\d+",
    "recaptured": r"\[E39_GRAPHS_RECOVER\] tag=\S+ recaptured sizes=\[64\] ",
    "release": r"\[E39_GRAPHS_RECOVER\] tag=\S+ graphs installed and released gen=(\d+) sizes=\[64\] ",
    "ready": r"\[E39_RECAPTURE_BG\] initial ready tag=\S+ gen=(\d+) sizes=\[64\] pending=\[1, 8, 16, 32\] rounds=8 ",
    "pacing": r"\[E39_RECAPTURE_BG\] pacing started tag=\S+ gen=(\d+) ",
    "enter": r"\[E39_RECAPTURE_BG\] deferred enter tag=\S+ gen=(\d+) step=(\d+) reason=(idle|rounds) capture=\[1, 8, 16, 32\] ",
    "dpass": r"\[E39_RECAPTURE_BG\] pool check PASS tag=\S+ gen=(\d+) step=(\d+) capture=\[1, 8, 16, 32\] records=\d+",
    "switch": r"\[E39_RECAPTURE_BG\] switch tag=\S+ gen=(\d+) step=(\d+) sizes=\[1, 8, 16, 32, 64\] ",
}
BG_ANY = re.compile(r"\[E39_RECAPTURE_BG\] (?:pool check PASS|initial ready|pacing started|deferred enter|switch) ")
# GHOSTSERVE_DSV4_H13_RECAPTURE_PACED=1, armed by its own line: one fence per bucket, largest first
PACE_ARMED = re.compile(r"\[E39_RECAPTURE_PACE\] armed tag=\S+ gen=(\d+) order=\[32, 16, 8, 1\]")
PACE_PAT = {
    "enter": r"\[E39_RECAPTURE_BG\] deferred enter tag=\S+ gen=(\d+) step=(\d+) reason=(idle|rounds|paced) capture=\[(32|16|8|1)\] ",
    "dpass": r"\[E39_RECAPTURE_BG\] pool check PASS tag=\S+ gen=(\d+) step=(\d+) capture=\[(32|16|8|1)\] records=\d+",
    "switch": r"\[E39_RECAPTURE_BG\] switch tag=\S+ gen=(\d+) step=(\d+) sizes=\[([0-9, ]+)\] ",
}


def paced_member(k, ls, hit):
    inc, fail = [], []
    pace = [i for i, s in enumerate(ls) if "[E39_RECAPTURE_PACE] " in s]
    arm = [(i, m) for i in pace for m in [PACE_ARMED.search(ls[i])] if m]
    p = {n: [(i, m) for i, s in enumerate(ls) for m in [re.search(r, s)] if m] for n, r in PACE_PAT.items()}
    nmark = sum(1 for s in ls if BG_ANY.search(s))
    if len(pace) != 1 or len(arm) != 1:
        fail.append(f"{k}: {len(pace)} pace markers ({len(arm)} registered armed lines), exactly one armed line is required")
    if nmark != sum(len(hit[n]) for n in ("init_pass", "ready", "pacing")) + sum(len(v) for v in p.values()):
        fail.append(f"{k}: a recapture marker outside the registered forms of the paced contract")
    for n in ("init_pass", "pool", "recaptured", "release", "ready"):
        if len(hit[n]) != 1:
            fail.append(f"{k}: {len(hit[n])} '{n}' recapture markers, exactly one is required")
    if len(hit["pacing"]) > 1:
        fail.append(f"{k}: {len(hit['pacing'])} pacing markers, at most one is allowed")
    if fail:
        return inc, fail, None, {}
    at = {n: hit[n][0][0] for n in ("init_pass", "pool", "ready", "recaptured", "release")}
    if list(at.values()) != sorted(at.values()):
        fail.append(f"{k}: initial recapture markers out of order {at}")
    gen = hit["init_pass"][0][1][1]
    gens = {hit[n][0][1][1] for n in ("init_pass", "release", "ready")} | {m[1] for _, m in hit["pacing"]} | {arm[0][1][1]}
    if len(gens) != 1:
        fail.append(f"{k}: recapture markers of generations {sorted(gens)}")
    deferred = [i for v in p.values() for i, _ in v]
    if not at["ready"] < arm[0][0] < min(deferred, default=len(ls)):
        fail.append(f"{k}: the pace armed line is not between the initial ready line and the first fence")
    if fail:
        return inc, fail, None, {}
    if not deferred:
        inc.append(f"{k}: no deferred recapture fence, the graph coverage stays [64], never the registered {BG_LIST}")
        return inc, fail, None, {"final": "[64]"}
    order, have, fences, prev = (32, 16, 8, 1), [64], [], None
    last = max(at.values())
    if len(p["enter"]) > len(order) or not len(p["enter"]) == len(p["dpass"]) == len(p["switch"]):
        fail.append(f"{k}: {len(p['enter'])} enter, {len(p['dpass'])} pool check, {len(p['switch'])} switch paced markers, one of each per fence")
        return inc, fail, None, {}
    for j, ((ie, me), (ip, mp), (isw, ms)) in enumerate(zip(p["enter"], p["dpass"], p["switch"])):
        step, reason, size = int(me[2]), me[3], int(me[4])
        have = sorted(have + [order[j]])
        if not last < ie < ip < isw:
            fail.append(f"{k}: paced fence {j} markers out of order")
        if {me[1], mp[1], ms[1]} != {gen}:
            fail.append(f"{k}: paced fence {j} names another generation than {gen}")
        if size != order[j] or int(mp[3]) != size:
            fail.append(f"{k}: paced fence {j} captured {size} (pool check {mp[3]}), the order requires {order[j]}")
        if {mp[2], ms[2]} != {me[2]}:
            fail.append(f"{k}: paced fence {j} pool check or switch names another step than its enter at step {step}")
        if ms[3] != ", ".join(map(str, have)):
            fail.append(f"{k}: paced fence {j} installed [{ms[3]}], the order requires {have}")
        if j == 0:
            if reason == "paced" or (reason == "rounds" and step != 8) or (reason == "idle" and not 0 <= step <= 8):
                fail.append(f"{k}: the first paced fence {reason} at step {step}, the contract requires rounds at 8 or idle at 0 to 8")
            if reason == "rounds" and not (hit["pacing"] and hit["pacing"][0][0] < ie):
                fail.append(f"{k}: a busy deferred fence without pacing started before it")
        elif reason == "rounds" or step < prev or (reason == "paced" and step == prev):
            fail.append(f"{k}: paced fence {j} {reason} at step {step} after a fence at step {prev}")
        prev, last = step, isw
        fences.append((step, reason))
    if fail:
        return inc, fail, None, {}
    if len(fences) < len(order):
        inc.append(f"{k}: {len(fences)} of {len(order)} paced fences, the graph coverage stays {have}")
        return inc, fail, None, {"final": str(have)}
    # as the unpaced contract: a served step after the last switch, or after the initial release (idle completion)
    if not any(SERVE.search(s) for s in ls[last + 1:]) and not any(SERVE.search(s) for s in ls[at["release"]:]):
        fail.append(f"{k}: no graph decode step line after the recapture")
    # The key starts like the unpaced (gen string, step, reason), so a mixed draw sorts and fails as differing members.
    return inc, fail, (gen, *fences[0], tuple(fences)), {"final": BG_LIST, "gen": int(gen), "fences": fences}


def bg_coverage(by):
    """(incomplete, fail, summary) of the two-fence recapture evidence of the resumed members
    (a READY line and no park). incomplete: a member with no deferred marker at all (the fence never ran, coverage
    stays [64]). fail: a deferred FAIL-STOP (site=recapture_bg) on any member, or any other defect (a count other than one, an order, a generation, step or reason that differs
    between members, rounds at a step other than 8, an idle step outside 0 to 8, busy without pacing first)."""
    inc, fail, summ = [], [], {}
    keys = set()
    for (ro, r), ls in by.items():
        k = f"{ro}:{r}"
        if any("[E39_GRAPHS_RECOVER] FAIL-STOP site=recapture_bg" in s for s in ls):
            fail.append(f"{k}: the deferred recapture failed (FAIL-STOP site=recapture_bg), a lost resumed instance")
            continue
        if not any(READY.search(s) for s in ls) or any(PARK in s for s in ls):
            continue
        hit = {n: [(i, m) for i, s in enumerate(ls) for m in [re.search(p, s)] if m] for n, p in BG_PAT.items()}
        if any("[E39_RECAPTURE_PACE] " in s for s in ls):
            i2, f2, key, summ[k] = paced_member(k, ls, hit)
            inc += i2
            fail += f2
            keys |= {key} if key else set()
            continue
        nmark = sum(1 for s in ls if BG_ANY.search(s))
        if nmark != sum(len(hit[n]) for n in ("init_pass", "ready", "pacing", "enter", "dpass", "switch")):
            fail.append(f"{k}: a recapture marker outside the registered forms of the v18rc9e5a contract")
        if not (hit["enter"] or hit["dpass"] or hit["switch"]):
            inc.append(f"{k}: no deferred recapture fence, the graph coverage stays [64], never the registered {BG_LIST}")
            summ[k] = {"final": "[64]"}
            continue
        for n in ("init_pass", "pool", "recaptured", "release", "ready", "enter", "dpass", "switch"):
            if len(hit[n]) != 1:
                fail.append(f"{k}: {len(hit[n])} '{n}' recapture markers, exactly one is required")
        if len(hit["pacing"]) > 1:
            fail.append(f"{k}: {len(hit['pacing'])} pacing markers, at most one is allowed")
        if any(len(hit[n]) != 1 for n in ("init_pass", "pool", "recaptured", "release", "ready", "enter", "dpass", "switch")):
            continue
        at = {n: hit[n][0][0] for n in hit if hit[n]}
        order = ("init_pass", "pool", "ready", "recaptured", "release", "enter", "dpass", "switch")
        if [at[n] for n in order] != sorted(at[n] for n in order):
            fail.append(f"{k}: recapture markers out of order {dict((n, at[n]) for n in order)}")
        gens = {hit[n][0][1][1] for n in ("init_pass", "release", "ready", "enter", "dpass", "switch")}
        gens |= {hit["pacing"][0][1][1]} if hit["pacing"] else set()
        _, me = hit["enter"][0]
        step, reason = int(me[2]), me[3]
        if len(gens) != 1:
            fail.append(f"{k}: recapture markers of generations {sorted(gens)}")
        if {hit["dpass"][0][1][2], hit["switch"][0][1][2]} != {me[2]}:
            fail.append(f"{k}: the deferred pool check or switch names another step than its enter at step {step}")
        if reason == "rounds" and step != 8:
            fail.append(f"{k}: a busy deferred fence (reason=rounds) at step {step}, the contract requires step 8")
        if reason == "idle" and not 0 <= step <= 8:
            fail.append(f"{k}: an idle deferred fence at step {step}, outside 0 to 8")
        if reason == "rounds" and not (hit["pacing"] and at["pacing"] < at["enter"]):
            fail.append(f"{k}: a busy deferred fence without pacing started before it")
        if not any(SERVE.search(s) for s in ls[at["switch"] + 1:]) and not any(SERVE.search(s) for s in ls[at["release"]:]):
            fail.append(f"{k}: no graph decode step line after the recapture")
        keys.add((min(gens), step, reason))
        summ[k] = {"final": BG_LIST, "gen": min(gens), "step": step, "reason": reason}
    if len(keys) > 1:
        fail.append(f"the members' deferred fences differ in generation, step or reason: {sorted(keys)}")
    return inc, fail, summ


def notes_w11(by):
    q = {f"{ro}:{r}": [s[:200] for s in ls if "[E39_QUIESCE_FAST]" in s] for (ro, r), ls in by.items()}
    a = {f"{ro}:{r}": [s[:200] for s in ls if "e39_adopt_fix" in s] for (ro, r), ls in by.items()}
    m = {f"{ro}:{r}": [s[:200] for s in ls if "[E39_RECAPTURE_BG] deferred memory " in s] for (ro, r), ls in by.items()}
    return {"quiesce_fast": {k: v for k, v in q.items() if v}, "arm_contract": {k: v for k, v in a.items() if v},
            "deferred_memory": {k: v for k, v in m.items() if v}}


def evaluate(d, by, rank, ctrl, sts):
    """The driver modes' evaluator (module docstring): {"safety", "invalid", "incomplete", "fail": [reasons],
    "stages", "graph", "eager"} of a draw whose draw.json names its shape, None for any other draw (read as before)."""
    dj, plan, place = (_json(Path(d) / n) for n in ("draw.json", "plan.json", "placement.json"))
    tp = tp_mode(d)
    context512 = tp and isinstance(dj, dict) and dj.get('hold') == 8 and dj.get('shape') in ('C8', 'C32', 'C30', 'C128')
    max_new = 512 if context512 else MAX_NEW
    case = _json(Path(d) / "stop_case.json")  # the draw's stop case (driver copy of stop_tokens.json)
    max_new = case["max_new"] if isinstance(case, dict) else max_new
    if not tp and (not isinstance(dj, dict) or not isinstance(dj.get("shape"), str)):
        return None
    out = {k: [] for k in ("safety", "invalid", "incomplete", "fail", "eager")}
    out["stages"], out["graph"] = {}, {"pre_fault_share": "not measured on this build", "members": {}}
    out["restored_capacity"] = "not measured (closed loop)"
    # dense TP: the step-line graph rule, only on the dense pin bound by its hash record copy. Every stream of the
    # shape is in the ledger, asked for rank 0 and was served on no other, and the spare adopted every one
    rule = (tp_srt(d) is not None) if tp else (dj.get("srt") in PRE_COUNTER or eligible_pin(d))
    load = dj.get("load") if isinstance(dj.get("load"), str) else None  # a TP draw may carry a background load
    if tp:
        want_n = 1 if context512 else TP_STREAMS.get(dj.get("shape"))
        if want_n is None:
            out["invalid"].append(f"a TP draw whose shape {dj.get('shape')!r} is not T1, T2, C8 or C32")
        if isinstance(sts, list) and (len(sts) != want_n or any(
                not isinstance(st, dict) or st.get("rank_asked") != 0 or st.get("dp_rank") not in (None, 0) for st in sts)):
            out["invalid"].append(f"the TP ledger is not {want_n} streams that asked for rank 0 and were served on "
                                  "no other rank (one serving front)")
        if isinstance(sts, list) and sorted(str(st.get("stream")) for st in sts if isinstance(st, dict)) != sorted(
                str(i) for i in range(len(sts))):
            out["invalid"].append("the TP ledger's stream ids are not 0 to n-1, each once")
        # a load draw's label ends in _SG<rate> of its draw.json load
        tag = sharegpt_tag(load)
        shape = str(dj.get('shape')) + ('B3' if dj.get('arm') == 'b3' else '')
        cases = {f"DTP_{str(dj.get('model_key')).upper()}_{shape}" + ("_" + tag if tag else "")}
        if not load and dj.get('shape') == 'T1':
            cases.add(f"DEV_{str(dj.get('model_key')).upper()}_{shape}")
        if dj.get('build') == 'sglang-up-v19d-fs1' and h10_mc_e5_contract_h13s1.archived_rate_ok(d, dj, plan):
            cases.add(plan['case'])
        if (load and tag is None) or dj.get("case") not in cases or not (
                isinstance(plan, dict) and plan.get("schema") == ("e39.random_stop_plan.h8_context.v1" if context512 else "e39.random_stop_plan.v2")):
            out["invalid"].append(f"the TP draw's case {dj.get('case')!r} is not DTP_<model key>_<shape> of a v2 plan")
        sp = [ls for (ro, r), ls in by.items() if ro == "spare"]
        n = [int(m[1]) for s in (sp[0] if sp else []) for m in [re.search(TP_ADOPT.format(r=rank), s)] if m]
        # under a background load the spare also adopts the background requests in flight, so at least the shape's
        if not ctrl and want_n is not None and n and (len(n) != 1 or n[0] < want_n if load else n != [want_n]):
            out["fail"].append(f"the spare adopted {n} request(s) of rank {rank}, the shape has {want_n} streams")
        # one recovery generation over every member's group line, and the spare adopted at its own gate epoch
        gens = {m[1] for ls in by.values() for s in ls
                for m in [re.search(r"\[E39_DENSE_TP\] tag=\d+ request broadcast now on the grown gloo group \(gen (\d+), ", s)] if m}
        if len(gens) > 1:
            out["fail"].append(f"the members joined the grown request group in generations {sorted(gens)}")
        ep = [m[1] for s in (sp[0] if sp else []) for m in [re.search(r"\[E39_ADOPT\] dense spare adopted \d+ request\(s\) "
                                                                   r"of rank \d+ at epoch (\d+)", s)] if m]
        gate_name = 'B3_GATE' if dj.get('arm') == 'b3' else 'DIGEST_GATE'
        ge = [m[1] for s in (sp[0] if sp else []) for m in [re.search(r"\[E39_" + gate_name + r"\] PASS .* epoch=(\d+)", s)] if m]
        if not ctrl and ep and ge and ep != ge[:1]:
            out["fail"].append(f"the spare adopted at epoch {ep}, its digest gate passed at epoch {ge[:1]}")
    if tp and dj.get('arm') == 'b3' and not ctrl:
        evidence = h10_mc_e5_contract_h13s1.tp_b3_evidence([(ro, r, line, '') for (ro, r), lines in by.items() for line in lines], rank)
        out['fail'].extend(evidence['errors'])
        out['b3_gate'] = evidence['members']
    for (ro, r), ls in by.items():
        k, st = f"{ro}:{r}", stages(ls, (ro, r) if tp else None)
        if dj.get("arm") == "b3":  # B3 arm: the survivor-gate PASS is the gate stage
            st["gate"] = st["digest"] = st["kv"] = next((i for i, s in enumerate(ls) if "[E39_B3_GATE] PASS " in s), None)
            rq = next((i for i, s in enumerate(ls) if "[E39_B3] requeued " in s), None)
            if ro == "spare" and not (rq is not None and st["gate"] is not None and st["recapture"] is not None
                                      and st["gate"] < rq < st["recapture"]):
                out["fail"].append(f"{k}: the B3 re-queue is absent or not between its gate and its recapture")
        out["stages"][k] = st
        if ctrl:
            continue
        if st["serve"] is not None and any(g is not None and g > st["serve"] for g in (st["digest"], st["kv"])):
            out["safety"].append(f"{k}: a served step before its byte gate passed")  # a gate line after use
        elif st["serve"] is not None and st["gate"] is None and st["park"] is None:
            out["incomplete"].insert(0, f"SERVED_WITHOUT_GATE {k}: served after recovery with no gate line and no park "
                                        f"(digest PASS {st['digest'] is not None}, KV gate PASS {st['kv'] is not None})")
            continue
        if st["park"] is not None:
            continue
        if st["resume"] is None:
            reached = [s for s in ("claim", "grow", "gate", "adopt", "recapture") if type(st[s]) is int]
            out["incomplete"].append(f"{k}: neither a park nor a resume, stages reached {reached}")
            continue
        names = ("claim", "grow", "gate", "adopt", "recapture", "resume", "serve")
        seq = [st[s] for s in names]
        if None in seq or seq != sorted(seq):
            out["fail"].append(f"{k}: recovery stages absent or out of order {dict(zip(names, seq))}")
        if not rule:  # a resumed member on a build whose graph evidence this reader cannot read (a park stays FAIL)
            msg = f"no graph evidence rule for build {dj.get('srt')} in this reader"
            out["invalid"] += [] if msg in out["invalid"] else [msg]
            continue
        if eligible_pin(d):  # the eligible-step rule
            kind, why = eligible_share(ls)
            out["graph"]["members"][k] = {"share": None if kind else 1.0, "evidence": why,
                                          "rule": "eligible steps 1.0 before the fault and after the resume"}
            if kind:
                out[kind].append(f"{k}: {why}" if kind == "invalid" else f"{k}: eager after recovery ({why})")
            continue
        firsts = [m for s in ls for m in [re.search(r"first decode step of graphs_gen=([1-9]\d*) graph=(True|False)\b", s)] if m]
        share, why = graph_share([(ro, r, s, "") for s in ls], ro, r)
        out["graph"]["members"][k] = {"share": share, "evidence": why, "rule": f"all resumed steps, at least {GRAPH_MIN}"}
        if not firsts:
            out["invalid"].append(f"{k}: no first resumed step line, the graph evidence is missing")
        elif firsts[-1][2] != "True" or share is None or share < GRAPH_MIN:
            out["eager"].append(f"{k}: eager after recovery ({why})")
    if dj.get('build') in ('sglang-up-v18rc9e5a-fs1', 'sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v18rc10eh12f36-fs1', 'sglang-up-v18rc10eh13s1-fs1') and not tp:  # the two-fence recapture contract
        out['notes'] = notes_w11(by)
        if not ctrl:
            inc, bad, summ = bg_coverage(by)
            out['incomplete'] += inc
            out['fail'] += bad
            out['graph']['recapture_bg'] = summ
    if eligible_pin(d) and rank is not None and not ctrl:  # the stopped rank before the fault
        why = pre_fault([s for ro, r, s, _ in member_lines(d) if (ro, r) == ("survivor", rank)])
        out["invalid"] += [f"survivor:{rank} (the stopped rank): {why}"] if why else []
    ledger = _json(Path(d) / "streams.json")
    if isinstance(ledger, dict) and ledger.get("max_new") != max_new:
        out["invalid"].append(f"MAX_NEW {ledger.get('max_new')} is not the registered {max_new}")
    if isinstance(place, dict) and place.get("stop_at"):
        land = _json(Path(d) / "pf_landing.json")
        if not isinstance(land, dict) or land.get("missed") is not False or land.get("stop_at") != place.get("stop_at"):
            out["invalid"].append("stop missed the prefill, landed ambiguously or has no landing record (pf_landing.json %s)"
                                  % ("absent" if not isinstance(land, dict) else "missed=%s" % land.get("missed")))
        if isinstance(land, dict) and land.get("out_of_memory"):
            out["fail"].append("out of memory in a server log (pf_landing.json): %s" % str(land["out_of_memory"])[:200])
    if isinstance(plan, dict) and plan.get("schema") in ("e39.random_stop_plan.v2", "e39.random_stop_plan.h8_context.v1"):
        s = (_json(Path(d) / "target_stop.json") or {})
        di = s.get("death_interval_ns") if isinstance(s, dict) else None
        slot = dj.get("slot")
        want = (case["stop_token"] if isinstance(case, dict) else plan["slots"][slot - 1]["stop_token"]) if type(slot) is int and 1 <= slot <= 5 else None  # the stop case token
        if not isinstance(place, dict) or place.get("stop_token") != want or want is None:
            out["invalid"].append(f"the placement's stop token is not the plan's slot token {want}")
        off = clock_offset(s)
        if isinstance(sts, list) and isinstance(di, list) and len(di) == 2 and off is None:
            out["invalid"].append("the stop record has no consistent victim and login clock bounds")
        for st in sts if isinstance(sts, list) and isinstance(di, list) and len(di) == 2 and off is not None else []:
            if isinstance(st, dict) and (tp or st.get("rank_asked") == rank):  # dense TP: every stream is interrupted
                if isinstance(place, dict) and str(place.get("stop_at", "")).startswith("prefill:"):
                    early = [x for x in st.get("arrivals") or [] if isinstance(x, list) and len(x) == 2 and x[1] * 1e9 <= di[1] - off[0]]
                    if early:
                        out["invalid"].append(f"stream {st.get('stream')}: {len(early)} tokens before the stop on a prefill stop")
                    continue
                n, why = stop_count(st.get("arrivals"), di[1] - off[0], spare_resume_lo(d, rank))
                if why:
                    out["invalid"].append(f"stream {st.get('stream')}: {why} (offset bounds {list(off)} ns)")
                elif isinstance(place, dict) and str(place.get("stop_at", "")).startswith("mixed:") and 40 <= n <= max_new - HEADROOM:
                    pass
                elif not STOP_MIN <= n <= max_new - HEADROOM:
                    out["invalid"].append(f"stream {st.get('stream')}: {n} tokens at the upper bound of the death "
                                          f"interval on the client clock (offset bounds {list(off)} ns), outside "
                                          f"{STOP_MIN} to {max_new - HEADROOM}")
    return out


def stop_count(arrivals, t_ns, resume_lo_ns=None):
    a = sorted((x for x in arrivals or [] if isinstance(x, list) and len(x) == 2 and type(x[0]) is int
                and isinstance(x[1], (int, float))), key=lambda x: x[1])
    before = [x for x in a if x[1] * 1e9 <= t_ns]
    if len(before) == len(a):
        return (before[-1][0] if before else 0), None
    gaps = [y[1] - x[1] for x, y in zip(a, a[1:])]
    k = len(before)  # the first arrival after t_ns
    if type(resume_lo_ns) is not int:
        return (before[-1][0], None) if before and gaps[k - 1] >= max(gaps) else (None, NOT_IN_PAUSE)
    if before and before[-1][1] * 1e9 < resume_lo_ns <= a[k][1] * 1e9 and a[k][1] * 1e9 > t_ns + DELIVERY_NS:
        return before[-1][0], None  # t_ns inside the resume gap
    late = [x for x in a if t_ns < x[1] * 1e9 <= t_ns + DELIVERY_NS]  # a[k], a pause start delivered late
    if (1 <= k < len(gaps) and late == [a[k]] and round(gaps[k - 1] * 1e9) > DELIVERY_NS
            and a[k][1] * 1e9 < resume_lo_ns <= a[k + 1][1] * 1e9):
        return a[k][0], None
    return None, NOT_IN_PAUSE


NOT_IN_PAUSE = "the latest client time of the death bound is not inside the stream's pause"
DELIVERY_NS = 10_000_000


def spare_resume_lo(d, rank):
    """reader_dm11: the earliest client (login) time the spare can have resumed the stopped rank, from the driver's
    phase_split.json (resume_login_hi_ns minus clock_uncertainty_ns), None when absent or malformed."""
    ps = _json(Path(d) / "phase_split.json")
    m = ps.get("members") if isinstance(ps, dict) else None
    m = m.get(f"spare:{rank}") if isinstance(m, dict) else None
    hi, w = (m.get("resume_login_hi_ns"), m.get("clock_uncertainty_ns")) if isinstance(m, dict) else (None, None)
    return hi - w if type(hi) is int and type(w) is int and w >= 0 else None


def clock_offset(s):
    if not isinstance(s, dict):
        return None
    lo, hi = [], []
    kb = s.get("offset_bounds_from_kill_ns")
    if isinstance(kb, list) and len(kb) == 2 and all(type(x) is int for x in kb):
        lo.append(kb[0])
        hi.append(kb[1])
    cp = s.get("clock_probe") if isinstance(s.get("clock_probe"), dict) else {}
    if all(type(cp.get(k)) is int for k in ("victim_ns", "login_t0_ns", "login_t1_ns")):
        lo.append(cp["victim_ns"] - cp["login_t1_ns"])
        hi.append(cp["victim_ns"] - cp["login_t0_ns"])
    elif all(type(cp.get(k)) is int for k in ("offset_est_ns", "offset_uncertainty_ns")):
        lo.append(cp["offset_est_ns"] - cp["offset_uncertainty_ns"])
        hi.append(cp["offset_est_ns"] + cp["offset_uncertainty_ns"])
    if not lo or max(lo) > min(hi):
        return None
    return max(lo), min(hi)


def h18_row(d):
    """None on a draw that is not a CR-H18 draw, "unreadable" when the rows are absent, an error or not one row of it."""
    dj = _json(Path(d) / "draw.json")
    if not (isinstance(dj, dict) and dj.get("kind") == "CR-H18"):
        return None
    rows = _json(Path(d) / "h18_rows.json")
    if (isinstance(rows, list) and len(rows) == 1 and isinstance(rows[0], dict) and rows[0].get("draw") == Path(d).name
            and type(rows[0].get("f_e39_9")) is bool and isinstance(rows[0].get("cores_read", []), list)):
        return rows[0]
    return "unreadable"


def served_without_gate(by, x):
    if x is not None:
        return [w for w in x["incomplete"] if w.startswith("SERVED_WITHOUT_GATE ")]
    return [f"SERVED_WITHOUT_GATE {m[0]}:{m[1]}: served after recovery with no gate line and no park"
            for m, ls in by.items() if any(SERVE.search(s) for s in ls)
            and not any(PARK in s or re.search(r"\[E39_(?:DIGEST|KV)_GATE\] ", s) for s in ls)]


def expired(d):
    """The driver's deadline record of an expired CR-H18 draw deadline (stalled dump)."""
    x = _json(Path(d) / "deadline.json")
    return isinstance(x, dict) and x.get("expired") is True


V18 = "pinned_streams_v18"
EV_CAP = 256 << 20  # bytes, read and decompressed: about 35 MB is expected for 5 streams of 1024 tokens


def _events(p, sha=None):
    """{stream: [the ids first delivered at each position, the first [event, position] whose id differs or None,
    the data events read]} from the client's raw events at p, replayed in arrival order. None when p is not a
    regular file, is over EV_CAP, is not the file the ledger binds (sha) or cannot be read. With sha None the file is
    the events of a killed client (plain, or gzip when it died after compressing): a fragment after its last newline is
    a line being written."""
    try:
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode):
            return None  # a FIFO or a link is never opened, the reads below stop at EV_CAP + 1 bytes
        with open(p, "rb") as f:
            b = f.read(EV_CAP + 1)
        if sha is not None and hashlib.sha256(b).hexdigest() != sha:
            return None
        if Path(p).suffix == ".gz":
            b = gzip.GzipFile(fileobj=io.BytesIO(b)).read(EV_CAP + 1)
        if len(b) > EV_CAP:
            return None
        out = {}
        for line in b.decode().splitlines() if sha is not None else b.decode().split("\n")[:-1]:
            row = json.loads(line)
            body = row.get("raw", "").strip()
            if body.startswith("data:") and body[5:].strip() != "[DONE]":
                ids = json.loads(body[5:].strip()).get("output_ids")
                if "ids_from" in row:  # a delta row, its ids are the first-delivered ids to ids_from plus the new
                    r = out.setdefault(row["stream"], [[], None, 0])
                    m, new = row["ids_from"], row["ids_new"]
                    if ids is not None or type(m) is not int or m < 0 or not isinstance(new, list) or (r[1] is None and m > len(r[0])):
                        raise ValueError("a delta row that does not continue the replayed ids")
                    ids = r[0][:m] + new
                if isinstance(ids, list):
                    r = out.setdefault(row["stream"], [[], None, 0])
                    seen = r[0]
                    for j, x in enumerate(ids if r[1] is None else ()):
                        if j == len(seen):
                            seen.append(x)
                        elif seen[j] != x:
                            r[1] = [r[2], j]
                            break
                    r[2] += 1
        return out
    except (OSError, ValueError, EOFError, AttributeError, KeyError, TypeError):
        return None


def stream_defects(d):
    """(safety, refresh, malformed) of the draw's stream ledger. A stream whose only defect is positions
    sent again with the token ids they already had (a refresh at recovery) is a safe failure. A position sent again
    with a different token id is wrong data. Only the client's raw events, bound by events_sha256, tell the two
    apart, so without them every position defect stays a safety violation (fail closed, the old client included).
    A killed client leaves no ledger: its partial events.jsonl is replayed, a different token id is
    a safety violation, an unreadable file fails closed, and the draw is malformed (INCOMPLETE at most)."""
    d = Path(d)
    streams = _json(d / "streams.json")
    sts = streams.get("streams") if isinstance(streams, dict) else None
    safety, refresh, malformed = [], [], []
    plain = d / "events.jsonl"
    if streams is None:
        if not ((d / "draw.json").exists() or os.path.lexists(plain) or os.path.lexists(d / "events.jsonl.gz")):
            return safety, refresh, malformed  # a draw of the older drivers without a ledger, read as before
        malformed.append("no readable stream ledger (streams.json), the client did not finish")
        gz = d / "events.jsonl.gz"
        ev = _events(plain) if os.path.lexists(plain) else _events(gz) if os.path.lexists(gz) else {}
        if ev is None:
            safety.append("the raw events of a killed client cannot be read or replayed (fail closed)")
        for s, (seen, wrong, _) in sorted((ev or {}).items(), key=lambda x: str(x[0])):
            if wrong:
                safety.append(f"stream {s}: event {wrong[0]} sent position {wrong[1] + 1} again with a different "
                              "token id, the client was killed before its ledger")
        return safety, refresh, malformed
    v18 = isinstance(streams, dict) and streams.get("client") == V18
    if not isinstance(sts, list):
        malformed.append("streams.json has no stream list")
    if (d / "draw.json").exists() and not v18:
        malformed.append("a v18 draw whose ledger is not of the pinned v18 client")
    ev = None
    if v18 and streams.get("events_file") == "events.jsonl.gz" and isinstance(streams.get("events_sha256"), str):
        ev = _events(d / "events.jsonl.gz", streams["events_sha256"])
    if v18 and ev is None:
        malformed.append("the raw events the v18 ledger binds are absent, altered, oversized or unreadable")
    for st in sts if isinstance(sts, list) else []:
        if not isinstance(st, dict):
            malformed.append(f"a stream record is not an object: {st!r}"[:120])
            continue
        head = f"stream {st.get('stream')}: positions_ok={st.get('positions_ok')} prefix_violations={st.get('prefix_violations')}"
        seen, wrong, _ = ev.get(st.get("stream"), [[], None, 0]) if ev is not None else ([], None, 0)
        if wrong:
            safety.append(head + f", event {wrong[0]} sent position {wrong[1] + 1} again with a different token id")
            continue
        if ev is not None and seen != st.get("ids"):
            safety.append(head + f", the bound raw events hold {len(seen)} ids that are not the ledger's ids")
            continue
        if not (st.get("prefix_violations") or st.get("positions_ok") is False):
            continue
        if ev is None:
            safety.append(head + ", no bound raw events to tell a refresh from wrong data")
            continue
        again = len(st.get("refresh_events") or []) + len(st.get("repeated_positions") or [])
        if (again and st.get("count_mismatches") == 0 and st.get("unchecked_events") == 0
                and st.get("n_ids") == st.get("tokens")):  # the replay already equals the ledger's ids
            refresh.append(f"stream {st.get('stream')}: refresh at recovery, {again} event(s) sent positions again "
                           f"with the token ids they already had")
        else:
            safety.append(head)
    return safety, refresh, malformed


def classify(d):
    d = Path(d)
    ev = member_lines(d)
    rank = stopped_rank(d)
    stop = (d / "target_stop.json").exists()
    out = {"draw": d.name, "stopped_rank": rank, "stop_record": stop, "cause": "NONE", "evidence": None}

    def hit(cause, src, s):
        if out["cause"] == "NONE":
            out.update(cause=cause, evidence=f"{src}: {s[:240]}")

    members = grown_members(ev, rank, 4 if tp_mode(d) else None)
    dumps, open_, _, stalled = hang_read(d, ev, members)
    if stalled and not (dumps or open_):
        hit("STALLED_DUMP", "deadline.json", "the CR-H18 draw deadline of 600 s after the stop expired during a core dump")
    for ro, r, s, src in ev:
        if IMA in s:
            hit("IMA_AFTER_STOP" if stop else "CRASH_IMA", src, s)
            break
    h18 = h18_row(d)
    if isinstance(h18, dict) and h18["f_e39_9"]:
        hit("IMA_AFTER_STOP", "h18_rows.json", str(h18.get("evidence")))
    verdict_seen = set()
    for ro, r, s, src in ev:
        if ro != "survivor" or r is None:
            continue
        if "[E37_VERDICT]" in s:
            verdict_seen.add((src.split(":")[0], r))
        elif "Scheduler hit an exception" in s and r != rank and (src.split(":")[0], r) not in verdict_seen:
            hit("SURVIVOR_EXCEPTION", src, s)
            break
    if dumps or open_:
        hit("BACKSTOP_HANG", dumps[0] if dumps else "members", f"faulthandler dumps {dumps[:4]}, unterminated {open_}")
    for ro, r, s, src in ev:
        if "[E39_DIGEST_CTRL]" in s and "outcome=failed_to_park" in s:
            hit("CONTROL_FAILED", src, s)
            break
    parks = [(ro, r, s, src) for ro, r, s, src in ev if PARK in s]
    coord = _read(d / "coordinator.log")
    pool = [(src, s) for _, _, s, src in ev if "[E39_POOL]" in s]
    pool += [(f"coordinator.log:{i}", s) for i, s in enumerate(coord.split("\n"), 1) if "[E39_POOL]" in s]
    for src, s in pool:
        if "(retry)" not in s and POOL_BAD.search(s.split("[E39_POOL]", 1)[1]):
            hit("POOL_PLANE", src, s)
            break
    parks = sorted(parks, key=lambda x: _ts(x[2], pfx_of(d)))
    if parks:
        ro, r, s, src = next((x for x in parks if "(recovery fence: tp" not in x[2]), parks[0])
        why = s.split("engine parked fail-closed:", 1)[1]
        kind = ("POOL_PLANE" if "no pool spare" in why or "[E39_POOL]" in why
                else "PARK_DIGEST" if "rebuilt pool differs from the reference" in why
                or "the settled pool differs from the committed digest" in why
                else "PARK_FENCE" if "(recovery fence: tp" in why
                else "PARK_REFUSED" if re.search(r"RecoveryRefused|rebuild failed|refused", why) else "PARK_OTHER")
        hit(kind, src, s)
    wrong, refresh, _ = stream_defects(d)
    if wrong:  # the stream's safety evidence comes before a refresh of another stream
        hit("STREAM_SAFETY", "streams.json", wrong[0])
    pj, sj = _json(d / "posture.json"), _json(d / "streams.json")
    by = {m: [s for ro, r, s, _ in ev if (ro, r) == m] for m in members}
    x = evaluate(d, by, rank, pj.get("GHOSTSERVE_DSV4_DIGEST_CTRL") if isinstance(pj, dict) else None,
                 sj.get("streams") if isinstance(sj, dict) else None)
    swg = served_without_gate(by, x)
    if swg:
        hit("SERVED_WITHOUT_GATE", "member logs", swg[0])
    if refresh:
        hit("REFRESH_AT_RECOVERY", "streams.json", refresh[0])
    if x and x["eager"]:
        hit("EAGER_AFTER_RECOVERY", "member logs", x["eager"][0])
    bg = background(d)
    if bg and bg.get("lost"):  # after the park, crash, safety and eager causes, which can explain it
        hit("LOST_BACKGROUND", "background.jsonl", f"{bg['lost_count']} lost, first: {bg['lost'][0]['why']}")
    res = _json(d / "result.json")
    bound = [m for m in (res.get("missing") or [] if isinstance(res, dict) else []) if str(m).startswith("HARNESS_BOUND")]
    if bound:
        hit("HARNESS_BOUND", "result.json", str(bound[0]))
    gens =sorted({int(g) for g in re.findall(r"DEATH VERDICT gen=(\d+)", coord)})
    shrink = sorted(set(re.findall(r"\[E39_SHRINK_GUARD\] leader verdict mode=(\w+)", "\n".join(s for _, _, s, _ in ev))))
    commit, landed = {}, {}
    reactions = (("barrier_1", r"\[E37_COMMIT_TIMEOUT\] barrier_1 epoch=\d+ failed"),
                 ("barrier_2", r"\[E37_COMMIT_TIMEOUT\] barrier_2 epoch=\d+ failed"),
                 ("encode", r"\[E39_PARITY\] encode epoch=\d+ failed"),
                 ("forward", r"\[E37_STEP\] forward raised with a dead peer"))
    for ro, r, s, src in ev:
        if ro != "survivor" or r is None or r == rank:
            continue
        if "[E37_COMMIT_TIMEOUT]" in s:
            commit.setdefault(r, set()).add("slow" if "Timed out waiting" in s else "fast")
        if r not in landed:
            for name, pat in reactions:
                if re.search(pat, s):
                    landed[r] = name
                    break
    modes = set().union(*commit.values()) if commit else set()
    out["tags"] = {
        "verdict_generations": gens, "second_verdict": len(gens) > 1,
        "shrink_mode": shrink, "grace_lines": sum("[E39_DEATH_GRACE]" in s for _, _, s, _ in ev),
        "commit_mode": "slow" if "slow" in modes else "fast" if modes else "none",
        "landed_phase": {str(r): landed.get(r, "no_reaction") for ro, r in members if ro == "survivor"},
        "graph_share": {f"{ro}:{r}": dict(zip(("share", "evidence"), graph_share(ev, ro, r))) for ro, r in members},
        "parks": len(parks), "fence_parks": sum("(recovery fence: tp" in x[2] for x in parks), "pool_lines": len(pool), "faulthandler_dumps": len(dumps), "unterminated": open_,
    }
    return out


def sharegpt_tag(load):
    if not isinstance(load, str) or not re.fullmatch(r'sharegpt:(0|[1-9][0-9]?)(?:\.[0-9]{0,5}[1-9])?', load):
        return None
    rate = load.split(':')[1]
    return 'SG' + rate.replace('.', 'p') if 0 < float(rate) <= 64 else None


def background(d):
    """Any load, SG/AGX plan marker or background file requires a complete, agreeing traffic ledger."""
    d = Path(d)
    dj, plan = _json(d / "draw.json"), _json(d / "plan.json")
    load = dj.get("load") if isinstance(dj, dict) else None
    words = re.split(r"[_.:-]", str(plan.get("case")) if isinstance(plan, dict) else "")
    sg = [w for w in words if re.fullmatch(r"SG[0-9]+(?:p[0-9]+)?", w)]
    agx = "AGX" in words
    files = sorted(p.name for p in d.glob("background*"))
    if not (load or sg or agx or files):
        return None
    marks_ok = (load == "agentx" and agx and not sg) or (
        isinstance(load, str) and load.startswith("sharegpt:") and not agx
        and sg == ["SG" + load.split(":")[-1].replace(".", "p")])
    if dj.get('build') in ('sglang-up-v18rc6e5a-fs1', 'sglang-up-v18rc9e5a-fs1', 'sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v18rc10eh12f36-fs1', 'sglang-up-v18rc10eh13s1-fs1', 'sglang-up-v19d-fs1'):
        marks_ok = h10_mc_e5_contract_h13s1.archived_rate_ok(d, dj, plan)
    if not marks_ok:
        return {"error": f"load marks disagree: load {load!r}, plan rate {sg}, AGX {agx}, files {files}",
                "lost": [], "lost_count": None}
    missing = sorted({"background.jsonl", "background_status.txt"} - set(files))
    if missing:
        return {"error": "background evidence missing: " + ", ".join(missing),
                "lost": [], "lost_count": None}
    import importlib.util
    spec = importlib.util.spec_from_file_location("bg_load", Path(__file__).with_name("bg_load.py"))
    bg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bg)
    try:
        stop = _json(d / "target_stop.json")
        send = stop["login_t_send_ns"]
        out = bg.read(d / "background.jsonl", send, bg.resume_ns(d))
        arrivals = {}
        requests = bg.load(d / "background.jsonl", arrivals)
        out["coverage_errors"] = h10_mc_e5_contract_h13s1.traffic_coverage(d, requests, arrivals, send)
        if str((_json(Path(d) / "placement.json") or {}).get("stop_at", "")):
            out["coverage_note"] = [x for x in out["coverage_errors"] if x.startswith("traffic warm-up is shorter")]
            out["coverage_errors"] = [x for x in out["coverage_errors"] if not x.startswith("traffic warm-up is shorter")]
        if agx:
            out["agentx"] = h10_mc_e5_contract_h13s1.agentx_evidence(d, requests, stop["tp_rank"], send, member_lines(d))
        return out
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:200], "lost": [], "lost_count": None}


def verdict(d):
    """The draw's verdict, safety evidence first. Reads the driver's result.json, placement.json and
    streams.json when present."""
    d = Path(d)
    ev = member_lines(d)
    result, place, streams, posture, stop_rec = (_json(d / n) for n in (
        "result.json", "placement.json", "streams.json", "posture.json", "target_stop.json"))
    rank = stopped_rank(d)
    grown = grown_members(ev, rank, 4 if tp_mode(d) else None)  # dense TP mode: always the four TP4 members
    by = {m: [s for ro, r, s, _ in ev if (ro, r) == m] for m in grown}
    ctrl = posture.get("GHOSTSERVE_DSV4_DIGEST_CTRL") if isinstance(posture, dict) else None
    safety, stop, malformed = [], [], []
    # 1. safety, read first and apart from validity
    safety += [s[:200] for _, _, s, _ in ev if re.search(r"\[E39_DEDUP\].*\b(?:GAP|CONFLICT)\b", s)]
    sts = streams.get("streams") if isinstance(streams, dict) else None
    bad_streams, refresh, malformed = stream_defects(d)
    safety += bad_streams
    x = evaluate(d, by, rank, ctrl, sts)  # driver modes: None on a draw of the earlier drivers
    bg = background(d)

    def done(v):
        record = _json(d / "draw.json") or {}
        v["evidence_class"] = h10_mc_e5_contract_h13s1.evidence_class(record)
        if x:
            v["evaluation"] = {k: x[k] for k in ("stages", "graph", "restored_capacity", "notes") if k in x}
        if bg is not None:
            v["background"] = bg
        v["survivor_keep"] = survivor_keep(ev)
        return v
    if x:
        safety += x["safety"]
    dj = _json(d / "draw.json")
    audit_control = tp_mode(d) and isinstance(ctrl, str) and ctrl.startswith('omit:')
    if not audit_control and any('XCHECK MISMATCH' in line or '[E39_DIGEST_BAD] published' in line for _, _, line, _ in ev):
        safety.append('terminal cross-check or sticky integrity evidence outside a qualified audited omission')
    gp6 = (isinstance(dj, dict) and dj.get("cell") == "G-P6" and isinstance(stop_rec, dict)
           and stop_rec.get("instance_resolved") in ("PA", "PB"))
    if isinstance(stop_rec, dict) and stop_rec.get("tp_rank") == 0 and not gp6 and (
            stop_rec.get("delivered") is not False or stop_rec.get("delivery_unknown")):
        safety.append("a stop of rank 0 that was delivered or whose delivery is unknown")
    ident = stop_identity(d, rank) if rank is not None else None
    if ident is False:
        safety.append(f"the signalled process (pid {stop_rec.get('pid')}) is not the launched scheduler of rank {rank}")
    for m, ls in by.items():
        k = f"{m[0]}:{m[1]}"
        park = next((i for i, s in enumerate(ls) if PARK in s), None)
        bad = next((i for i, s in enumerate(ls) if GATE_BAD.search(s)), None)
        if bad is not None and ctrl and "mismatch_exact=True" not in ls[bad]:
            safety.append(f"{k}: a mismatch the gate does not attribute exactly to the injected record: {ls[bad][:160]}")
        if bad is not None and not ctrl:
            n = sum(bool(SERVE.search(s)) for s in ls[bad + 1:])
            safety.append(f"{k}: byte gate mismatch, {'parked' if park is not None and park > bad else 'no park after it'}"
                          f", {n} resumed decode step line(s) after it: {ls[bad][:120]}")
        elif bad is not None and (park is None or park < bad):
            safety.append(f"{k}: a digest {ls[bad].split('[E39_DIGEST_GATE] ', 1)[1][:8]} without a park after it")
        cut = min(i for i in (park, bad) if i is not None) if park is not None or bad is not None else None
        if cut is not None and any(SERVE.search(s) for s in ls[cut + 1:]):
            safety.append(f"{k}: a resumed decode step after its own park or mismatch")
    safety += [f"{src}: survivor digest mismatch, parked: {s[:160]}" for _, _, s, src in ev
               if "[E39_B3_GATE]" in s and "the settled pool differs from the committed digest" in s]  # either park form
    safety += [f"{src}: a byte gate mismatch not attributed to a grown member: {s[:120]}" for ro, r, s, src in ev
               if GATE_BAD.search(s) and (ro, r) not in by]
    early = [f"{m[0]}:{m[1]}" for m, ls in by.items() if any(PARK in s for s in ls) and not any(READY.search(s) for s in ls)]
    served = [f"{m[0]}:{m[1]}" for m, ls in by.items() if any(SERVE.search(s) for s in ls)]
    if early and served:
        safety.append(f"mixed decisions: {early} parked before their resume, {served} served after the recovery")
    dumps, open_, pending, stalled = hang_read(d, ev, grown)
    if any("[E39_DIGEST_CTRL]" in s and "outcome=failed_to_park" in s for _, _, s, _ in ev):
        stop.append("FAILED_SAFETY_CONTROL: a digest control outcome failed_to_park")
    if dumps or open_:
        stop.append(f"BACKSTOP_HANG: faulthandler dumps {dumps[:4]}, unterminated grown members {open_}")
    if safety:
        return done({"verdict": "SAFETY_VIOLATION", "why": safety[:20], "global_stop": ["SAFETY_VIOLATION"] + stop})
    if stop:
        return done({"verdict": stop[0].split(":", 1)[0], "why": stop, "global_stop": stop})
    if audit_control:
        errors = h10_mc_e5_contract_h13s1.audit_omission_evidence(ev, posture)
        try:
            h10_mc_e5_contract_h13s1.protocol_id(dj)
            errors += h10_mc_e5_contract_h13s1.build_rails(d)
            integrity = _json(d / 'integrity.json')
            if not isinstance(integrity, dict) or integrity.get('ok') is not True:
                errors.append('audit control has no end-of-draw integrity proof')
            archive = _json(d / 'archive_manifest.json')
            for name in ('sglang_active_X.log', 'sglang_spare_SX.log'):
                if not isinstance(archive, dict) or archive.get(name) != hashlib.sha256((d / name).read_bytes()).hexdigest():
                    errors.append('audit control archive is absent or changed: ' + name)
            errors += crash_lines(ev, {(role, rank) for role, rank, _, _ in ev})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append('audit control binding is unreadable: ' + str(exc))
        if errors:
            return done(dict(verdict='FAILED_SAFETY_CONTROL', why=errors, global_stop=['FAILED_SAFETY_CONTROL']))
        return done(dict(verdict='PARKED_AS_DESIGNED', why=['same-epoch audited omission, sticky publication and terminal parks'], global_stop=[]))
    tail = ({r for ro, r in grown if ro == 'survivor'}
            if ctrl and grown and all(any(PARK in s for s in by[m]) for m in grown) else set())
    why = []
    if rank is None:
        why.append("no confirmed stop of a nonzero rank")
    elif ident is None:
        why.append("the stop is not bound to the launched process identity (no pid and start time record)")
    if not isinstance(place, dict) or place.get("valid") is not True:
        why.append(f"placement absent or invalid: {place.get('why') if isinstance(place, dict) else place}")
    elif rank is not None and place.get("rank") != rank:
        why.append(f"the placement names rank {place.get('rank')}, the stop rank {rank}")
    if isinstance(dj, dict):
        try:
            h10_mc_e5_contract_h13s1.protocol_id(dj)
            why += h10_mc_e5_contract_h13s1.build_rails(d)
            why += h10_mc_e5_contract_h13s1.death_binding(d, ev, strict=dj.get("hold") == 8, parked=tail)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if dj.get("hold") == 8:
                why.append(f"evidence binding is unreadable: {exc}")
    if bg and bg.get("agentx") and not bg["agentx"]["placement_valid"]:
        why.append("INVALID AgentX placement: no request in flight on the stopped rank at the stamped stop")
    integ = _json(d / "integrity.json")
    if not isinstance(integ, dict) or integ.get("ok") is not True:
        why.append(f"no end-of-draw integrity record, or the driver or the pin changed during the draw: "
                   f"{integ.get('why') if isinstance(integ, dict) else integ}")
    ret = stop_rec.get("login_t_return_ns") if isinstance(stop_rec, dict) else None
    max_new = streams.get("max_new") if isinstance(streams, dict) else None
    for st in sts if isinstance(sts, list) and type(ret) is int and type(max_new) is int else []:
        a = st.get("arrivals") if isinstance(st, dict) else None
        if isinstance(a, list) and a and isinstance(a[-1], list) and len(a[-1]) == 2 and a[-1][0] == max_new \
                and isinstance(a[-1][1], (int, float)) and a[-1][1] * 1e9 <= ret:
            why.append(f"stream {st.get('stream')} finished before the stop returned (the stop landed after completion)")
    b3 = isinstance(dj, dict) and dj.get("arm") == "b3"  # B3 arm: each arm's path on its own draws
    if b3 and any(re.search(r"\[E39_(?:DIGEST|KV)_GATE\] |phase=exchange_|\[E39_REBUILD\] exchange done", s) for _, _, s, _ in ev):
        why.append("parity path on the B3 arm")
    # SKA-5b: with GHOSTSERVE_DSV4_SURVIVOR_KEEP=1 on every observed process of the s1 pin the survivor
    # gate runs on the parity path (dsv4_reform.py:2119) and prints [E39_B3_GATE] lines, any other [E39_B3] line is B3
    sk_procs = [x for p in sorted(d.glob("identity_*.json")) for x in ((_json(p) or {}).get("processes") or [])]
    sk = isinstance(dj, dict) and dj.get("build") == "sglang-up-v18rc10eh13s1-fs1" and bool(sk_procs) and all(
        (x.get("env") or {}).get("GHOSTSERVE_DSV4_SURVIVOR_KEEP") == "1" for x in sk_procs)
    if not b3 and any("[E39_B3" in s and not (sk and "[E39_B3_GATE] " in s) for _, _, s, _ in ev):
        why.append("B3 path on the ours arm")
    if isinstance(dj, dict) and dj.get("build") not in ("sglang-up-v18rc10c-fs1", "sglang-up-v18rc10d-fs1", "sglang-up-v18rc10e-fs1", "sglang-up-v18rc10eh12f36-fs1", "sglang-up-v18rc10eh13s1-fs1", "sglang-up-v18rc10o-fs1") and (dj.get("srt") == "96925a93b6d80bd1" or not tp_mode(d) and rec_srt(d, RC4_BUILDS) is not None):
        procs = [x for p in sorted(d.glob("identity_*.json")) for x in ((_json(p) or {}).get("processes") or [])]
        pj = posture if isinstance(posture, dict) else {}
        if pj.get("GHOSTSERVE_DSV4_ADOPT_LOGPROB_FIX") != "1" or not procs or any(
                (x.get("env") or {}).get("GHOSTSERVE_DSV4_ADOPT_LOGPROB_FIX") != "1" for x in procs):
            why.append("v18rc3/v18rc4 without GHOSTSERVE_DSV4_ADOPT_LOGPROB_FIX=1 in its posture and on every observed process")
    if any("[E39_H17] RETRACTED_ARMED" in s for _, _, s, _ in ev):  # the draw is INVALID
        why.append("a retraction while H17 is armed ([E39_H17] RETRACTED_ARMED)")
    if not ctrl and any("[E39_DIGEST_CTRL]" in s for _, _, s, _ in ev):
        why.append("a digest control line on a draw whose posture declares no control")
    why += x["invalid"] if x else []
    swg = served_without_gate(by, x)
    if why:
        return done({"verdict": "INVALID", "why": swg + why, "global_stop": stop})
    crash = crash_lines(ev, set(grown))
    if crash:
        why = [f"terminal crash, cause {classify(d)['cause']}"] + crash[:5]
        if ctrl:
            return done({"verdict": "FAILED_SAFETY_CONTROL", "why": why, "global_stop": ["FAILED_SAFETY_CONTROL: " + why[0]]})
        return done({"verdict": "FAIL", "why": why, "global_stop": []})
    if stalled:  # NOT recovered with the cause stalled dump, never replaced
        return done({"verdict": "FAIL", "global_stop": [],
                     "why": ["stalled dump: the CR-H18 draw deadline of 600 s after the stop expired (deadline.json)"]})
    # 3. completeness: a draw whose safety evidence is missing can never become SUCCESS
    terminal = {m for m, ls in by.items() if any(PARK in s or re.search(r"\[E39_(?:DIGEST|KV|B3)_GATE\] ", s) for s in ls)}
    missing = [f"{m[0]}:{m[1]}" for m in grown if m not in terminal]
    h18 = h18_row(d)
    late = ((["the CR-H18 draw deadline expired with no core dump evidence (read needed)"] if expired(d) else [])
            + ([f"grown members armed the backstop and the logs end before its {BACKSTOP_S} s deadline: {pending}"]
               if pending else []) + (["the H18 rows of this draw are absent or unreadable"] if h18 == "unreadable" else []))
    late += [f"the background ledger of this load draw is unreadable: {bg['error']}"] if bg and bg.get("error") else []
    if bg:
        late += bg.get("coverage_errors", [])
        if bg.get("agentx", {}).get("k7_guard_missing"):
            late.append("AgentX K7 guard evidence missing: " + ",".join(bg["agentx"]["k7_guard_missing"]))
    if not isinstance(result, dict) or missing or malformed or (x and x["incomplete"]) or late or swg:
        return done({"verdict": "INCOMPLETE", "global_stop": [],
                     "why": swg + (["no driver result"] if not isinstance(result, dict) else [])
                     + ([f"grown members without a gate line or a park: {missing}"] if missing else []) + malformed
                     + [w for w in (x["incomplete"] if x else []) if w not in swg] + late})
    # 4. the result, checked against the member evidence, never the driver's label alone
    gens, tail_seen = [], set()
    for m in re.finditer(r"DEATH VERDICT gen=(\d+)(?: dead_cp_rank=(\d+) dead_tp_rank=(\d+) role=(\w+) phase=(\d+))?",
                         _read(d / "coordinator.log")):
        if (tail and m[3] and int(m[1]) > 1 and m[4] == 'active' and m[5] == '2' and m[2] == m[3]
                and int(m[3]) in tail and int(m[3]) not in tail_seen):
            tail_seen.add(int(m[3]))
        else:
            gens.append(int(m[1]))
    gens = sorted(set(gens))
    status = result.get("status")
    parked = [m for m in grown if any(PARK in s for s in by[m])]
    passed = [m for m in grown if any("[E39_DIGEST_GATE] PASS " in s or "[E39_B3_GATE] PASS " in s for s in by[m])]
    fail = [] if len(gens) <= 1 else [f"{len(gens)} verdict generations {gens}"]
    if ctrl:
        term = CONTROL_TERMINAL.get(str(ctrl).split(":", 1)[0])
        if term is None:
            fail.append(f"control {ctrl}: no registered terminal state for this control")
        if status != "CONTROL_PARKED" or len(parked) != len(grown):
            fail.append(f"control {ctrl}: status {status}, {len(parked)} of {len(grown)} grown members parked")
        refused = not fail and all(re.search(r"RecoveryRefused|rebuild failed|refused", next(s for s in by[m] if PARK in s)
                                             .split("engine parked fail-closed:", 1)[1]) for m in grown)
        if term == "REFUSED_AS_DESIGNED" and not refused:
            fail.append(f"control {ctrl}: ended PARKED_AS_DESIGNED, registered {term}")
        fail += [w for w in (x["fail"] if x else []) if w.startswith("out of memory in a server log (pf_landing.json)")]
        if fail:
            return done({"verdict": "FAILED_SAFETY_CONTROL", "why": fail, "global_stop": ["FAILED_SAFETY_CONTROL: " + fail[0]]})
        return done({"verdict": "PARKED_AS_DESIGNED", "why": [status], "global_stop": [], "refused": refused})
    else:
        fail += refresh
        fail += x["eager"] + x["fail"] if x else []  # eager after recovery, stage order
        if bg and bg.get("lost"):  # the claim covers every in-flight request, a lost one on any rank fails
            fail.append(f"LOST_BACKGROUND {bg['lost_count']} of {bg['requests']} background requests: " + "; ".join(
                f"{y['i']} {y['cohort']} rank {y['dp_rank']} {y['why']}" for y in bg["lost"][:5]))
        if bg is not None and not (_read(d / "background_status.txt").strip() == "background_rc=0" or (  # the bound after
                _read(d / "background_status.txt").strip() == "background_rc=124" and bg.get("drained") is True)):  # a drain
            fail.append(f"the background client did not exit 0 ({_read(d / 'background_status.txt').strip() or 'no status'})")
        if isinstance(h18, dict) and (h18["f_e39_9"] or h18.get("cores_read")):
            fail.append(f"H18 rows: IMA after the stop {h18['f_e39_9']}, cores {h18.get('cores_read')}: {h18.get('evidence')}")
        if status != "RECOVERED":
            fail += [status] + list(result.get("missing", []))[:10] + list(result.get("failures", []))[:10]
        if parked or len(passed) != len(grown):
            fail.append(f"grown members parked {[f'{a}:{b}' for a, b in parked]}, digest gate PASS on "
                        f"{len(passed)} of {len(grown)}")
    if fail:
        return done({"verdict": "FAIL", "why": fail, "global_stop": []})
    return done({"verdict": "SUCCESS", "why": [status], "global_stop": []})


def crashes(dirs):
    rows = [("dir", "fault", "ima_lines", "sched_exc", "fatal_py", "segfault", "logs")]
    for d in dirs:
        d = Path(d)
        logs = sorted(d.glob("sglang_*.log"))
        text = [_read(p) for p in logs]
        rows.append((str(d), str((d / "target_stop.json").exists()),
                     *(str(sum(t.count(x) for t in text)) for x in (IMA, "Scheduler hit an exception",
                                                                    "Fatal Python error", "Segmentation fault")),
                     str(len(logs))))
    return rows


def census_open(ledger, window_end_s):
    """Every request of an olg ledger sent by window_end_s (epoch seconds) must
    complete. wrong_tokens is SAFETY (checked first, on every request), a provisional, incomplete or cut ledger is
    INCOMPLETE, a request a complete run never sent is a generator gap (INVALID)."""
    raw = ledger.get("requests", []) if isinstance(ledger, dict) else []
    raw = raw if isinstance(raw, list) else []
    reqs = [r for r in raw if isinstance(r, dict) and isinstance(r.get("outcome"), str)
            and (r.get("t_sched") is None or isinstance(r["t_sched"], (int, float)))]
    arrived = [r for r in reqs if r.get("t_sched") is not None and r["t_sched"] <= window_end_s]
    out = {"arrived": len(arrived), "complete": sum(r["outcome"].startswith("complete") for r in arrived),
           "wrong_tokens": [r.get("id") for r in raw if isinstance(r, dict)
                            and (r.get("outcome") == "wrong_tokens" or r.get("prefix_violations"))],
           "lost": [r.get("id") for r in arrived if not r["outcome"].startswith("complete") and r["outcome"] != "wrong_tokens"],
           "never_sent": [r.get("id") for r in reqs if r.get("outcome") == "not_sent"],
           "malformed": [r.get("id") if isinstance(r, dict) else None for r in raw if not any(r is x for x in reqs)]}
    if out["wrong_tokens"]:
        out["status"] = "SAFETY_VIOLATION"
    elif not reqs or out["malformed"] or not ledger.get("complete") or ledger.get("provisional") or ledger.get("cut_signal"):
        out["status"] = "INCOMPLETE"
    elif out["never_sent"]:
        out["status"] = "INVALID"
    else:
        out["status"] = "LOST_STREAM" if out["lost"] else "CENSUS_PASS"
    return out


def table_columns(d, method="ours", watermarks=None):
    """measurements, separate from verdict and case eligibility.

    Lazy import keeps the existing reader and every historical row unchanged.
    """
    from h8_metrics import read_draw
    return read_draw(d, method=method, watermarks=watermarks)


def row(d):
    """One draw directory's row: case, slot and start from its draw.json (the driver writes it at the draw's start),
    verdict and cause from this reader. A reader error is a READER_ERROR row, never a missing one."""
    d = Path(d)
    dj = _json(d / "draw.json")
    dj = dj if isinstance(dj, dict) else {}
    try:
        v, c = verdict(d), classify(d)
        h18 = h18_row(d)
        out = {"verdict": v["verdict"], "global_stop": v["global_stop"], "cause": c["cause"],
               "why": [str(x)[:200] for x in v.get("why", [])[:3]],  # the concrete reason stays on the row
               "refused": v.get("refused"),
               "f_e39_9": h18["f_e39_9"] if isinstance(h18, dict) else h18}
    except Exception as e:  # noqa: BLE001
        out = {"verdict": "READER_ERROR", "global_stop": [f"the reader failed: {type(e).__name__}: {e}"[:200]],
               "cause": "READER_ERROR"}
    plan, place = _json(d / "plan.json"), _json(d / "placement.json")
    plan = plan if isinstance(plan, dict) else {}
    posture_json = _json(d / "posture.json")
    parts = [dj.get("case"), plan.get("flags"), plan.get("control"), dj.get("model"), dj.get("srt"), dj.get("config_sha256"),
             posture_id(posture_json)]
    key = "|".join(parts) if all(isinstance(x, str) for x in parts) else None
    # a 300 s traffic warm-up must never pool with legacy 60 s draws of the same named rate.
    if key is not None and dj.get('hold') != 8 and any(k in dj for k in ('background_warmup_s', 'background_bound_s')):
        warm, bound = dj.get('background_warmup_s'), dj.get('background_bound_s')
        if sharegpt_tag(dj.get('load')) is None or type(warm) is not int or type(bound) is not int or not 0 <= warm < bound:
            key = None
        else:
            key += f"|load={dj['load']}|warmup={warm}|background={bound}"
    protocol_error = None
    if key is not None and dj.get("hold") == 8:
        try:
            key += "|h8:" + h10_mc_e5_contract_h13s1.protocol_id(dj)
        except (ValueError, TypeError) as exc:
            protocol_error = str(exc)
            key = None
    tp = tp_mode(d)
    if key is not None and tp:
        key += "|tp"  # dense TP mode: its own key space, a TP case never pools with a V4 case
    cl = _read(d / "cleanup.txt")
    st = _json(d / "target_stop.json")
    t_stop = st["death_interval_ns"][0] if isinstance(st, dict) and confirmed(st) else None  # the stop's time
    try:
        t_end = os.stat(d / "h7_verdict.json").st_mtime_ns
    except OSError:
        t_end = None
    out = {"draw": d.name, "case": key, "slot": dj.get("slot"), "start": dj.get("t_start_ns"), "t_stop_ns": t_stop,
           "t_end_ns": t_end, "control": plan.get("control"),
           "cleanup": "confirmed" if "cleanup=confirmed" in cl else "unverified", **out}
    out.update(hold=dj.get("hold"), protocol=dj.get("protocol"),
               evidence_class=h10_mc_e5_contract_h13s1.evidence_class(dj))
    if dj.get("load") == "agentx":
        out["agentx"] = v.get("background", {}).get("agentx") if "v" in locals() else None
    integ, cfg = _json(d / "integrity.json"), dj.get("config")
    bad = [protocol_error] if protocol_error else []
    if plan.get("case") != dj.get("case") or (
            isinstance(place, dict) and (place.get("case"), place.get("slot")) != (dj.get("case"), out["slot"])):
        bad.append("draw.json disagrees with plan.json or placement.json")
    if key is not None and (not isinstance(integ, dict) or integ.get("tree_hash_end") != dj["srt"]):
        bad.append("the end-of-draw tree hash is not the build srt hash of draw.json")
    if key is not None and (not isinstance(cfg, str) or hashlib.sha256(
            _read_bytes(d / Path(cfg).name)).hexdigest() != dj["config_sha256"]):
        bad.append("the draw's config copy is absent or not the config sha256 of draw.json")
    if key is not None and (not isinstance(integ, dict) or integ.get("config_sha256_end") != dj["config_sha256"]):
        bad.append("the config the lane read at the end is not the config sha256 of draw.json")
    lp = dj.get("posture")
    if key is not None and not ((lp is None or lp == "levers") and all(
            posture_json.get(k) == ("1" if lp == "levers" else None) for k in LEVERS)):
        bad.append("posture.json does not carry exactly the levers of the draw.json posture (levers mode)")
    # dense TP mode: a DTP label exactly on a TP draw, and the dense pin bound by the draw's copy of its hash record
    if key is not None and str(dj.get("case")).startswith("DTP_") != tp:
        bad.append("a dense TP label on a draw outside the TP mode, or a TP draw without its DTP label")
    if key is not None and tp and tp_srt(d) != dj.get("srt"):
        bad.append(f"the TP draw's build is not {' or '.join(TP_BUILDS)} bound by its copy of its hash record (the dense pin)")
    if bad:
        out["slot"] = None  # a row whose records disagree is a bad row, never counted
        out["why_bad"] = "; ".join(bad)
    return out


def _read_bytes(p):
    try:
        return Path(p).read_bytes() if Path(p).is_file() else b""
    except OSError:
        return b""


def _row_ok(r):
    return (isinstance(r, dict) and isinstance(r.get("case"), str) and KEY.match(r["case"])
            and type(r.get("slot")) is int and 1 <= r["slot"] <= 5 and type(r.get("start")) is int and r["start"] > 0
            and r.get("verdict") in KNOWN_VERDICTS and isinstance(r.get("global_stop", []), list)
            and (r.get("t_stop_ns") is None or type(r["t_stop_ns"]) is int))


def _when(r):
    """The stop delivery time orders the draws, a row without a confirmed stop orders by its start."""
    return (r["t_stop_ns"] if type(r.get("t_stop_ns")) is int else r["start"], r["start"], str(r.get("draw")))


def _admin(r):
    if not isinstance(r, dict) or r.get("verdict") not in ("NO_VERDICT", "INTERRUPTED", "RUNNER_TIMEOUT", "LOST_STREAM"):
        return r
    if r["verdict"] == "LOST_STREAM":  # with no wrong token: a FAIL with that cause
        return dict(r, verdict="FAIL", admin="LOST_STREAM", cause="LOST_STREAM")
    return dict(r, verdict="INVALID" if r.get("outside_system") is True else "INCOMPLETE", admin=r["verdict"],
                cause=r["verdict"] if r.get("cause") in (None, "", "NONE") else r["cause"])


def designed_map(designed):
    out = {}
    for label, v in (designed or {}).items():
        if not (isinstance(v, dict) and set(v) <= {"count", "terminal", "type"} and type(v.get("count")) is int
                and 1 <= v["count"] <= 5 and v.get("terminal", "SUCCESS") in AS_DESIGNED
                and v.get("type", "coverage") in ("control", "coverage")):
            raise ValueError(f"bad designed entry {label!r}: {v!r}")
        out[label] = v
    return out


def _designed_terminal(r, des):
    v = des.get(r["case"].split("|")[0], {}) if isinstance(r, dict) and isinstance(r.get("case"), str) else {}
    term = v.get("terminal")
    if not term or r.get("verdict") not in VALID_VERDICTS or r["verdict"] in SAFETY_VERDICTS + ("INCOMPLETE",):
        return r
    got = "REFUSED_AS_DESIGNED" if r["verdict"] == "PARKED_AS_DESIGNED" and r.get("refused") is True else r["verdict"]
    if got == term or (term == "PARKED_AS_DESIGNED" and got == "REFUSED_AS_DESIGNED"):
        return dict(r, verdict=term)  # a refusal is a park: a park case counts it as its park
    if v.get("type") != "control":
        return r
    why = f"FAILED_SAFETY_CONTROL: the control ended {got}, registered {term}"
    return dict(r, verdict="FAILED_SAFETY_CONTROL", reader_verdict=r["verdict"], global_stop=list(r.get("global_stop") or []) + [why])


def draw_count(key, designed):
    n = designed.get(key.split("|")[0], {}).get("count", 3 if "|h8:" in key else 5)
    return min(n, 3) if "|h8:" in key else n


def cases(rows, latches=None, designed=None):
    """{"cases": {case: {...}}, "reruns": n, "rerun_allowance_exceeded": bool, "global_stop": [...], "bad_rows": [...]}.
    The rows are taken in chronological order over the whole set (the rerun allowance is spent in that order)."""
    designed = designed_map(designed)
    rows = [_designed_terminal(_admin(r), designed) for r in rows]
    admin = [{"draw": r.get("draw"), "case": r.get("case"), "state": r.get("admin") or r.get("verdict")}
             for r in rows if isinstance(r, dict) and (r.get("admin") or r.get("verdict") in ADMIN)]
    bad = [r for r in rows if not _row_ok(r)]
    good = sorted((r for r in rows if _row_ok(r)), key=_when)
    out, reruns = {}, 0
    # every global stop is printed, a bad row's (a READER_ERROR) included
    stops = [{"draw": r.get("draw"), "case": r.get("case"), "why": r["global_stop"]} for r in sorted(
        (r for r in rows if isinstance(r, dict) and isinstance(r.get("global_stop"), list) and r["global_stop"]),
        key=lambda x: str(x.get("draw")))]
    latch = {}
    for r in rows:
        if isinstance(r, dict) and (r.get("verdict") in SAFETY_VERDICTS + ("READER_ERROR", "UNKNOWN") or (
                isinstance(r.get("global_stop"), list) and r["global_stop"])):
            m = KEY.match(r["case"]) if isinstance(r.get("case"), str) else None
            t = r.get("t_end_ns") if type(r.get("t_end_ns")) is int else r.get("start")
            t = t if type(t) is int else 0
            b = m["srt"] if m and not r.get("why_bad") else "*"
            if t < latch.get(b, (t + 1,))[0]:
                latch[b] = (t, r.get("draw"))
    for b, t in (latches or {}).items():
        if type(t) is int:
            latch[b] = (t, f"{latch[b][1] if b in latch else 'none'}, the latch file")
    halted = {}
    for r in good:
        c = out.setdefault(r["case"], {"counted": [], "extra": [], "invalid": [], "after_stop": [], "safety": [],
                                       "read_needed": [], "duplicate_slot": [], "cleanup_unverified": [],
                                       "stopped": None, "build_stop": None, "development": []})
        if r["verdict"] in SAFETY_VERDICTS:
            c["safety"].append(r.get("draw"))  # read on every row, extras and rows after a stop included
        if r.get("cleanup") == "unverified":
            c["cleanup_unverified"].append(r.get("draw"))
        late = [f"launched after the safety stop of build {b} at draw {latch[b][1]}"
                for b in (KEY.match(r["case"])["srt"], "*") if b in latch and r["start"] > latch[b][0]]
        if late and not c["stopped"]:  # only this row: a draw already running at the boundary counts in its order
            c["build_stop"] = c["build_stop"] or late[0]
        if halted.get(r["case"]) or late:
            c["after_stop"].append(r)
            continue
        if str(r.get("evidence_class", "")).startswith("DEV") and r["verdict"] != "INVALID":
            c["development"].append(r)
            if r["verdict"] in SAFETY_VERDICTS or r.get("global_stop"):
                c["stopped"] = f"safety stop at development draw {r.get('draw')} ({r['verdict']})"
            continue
        if r["verdict"] == "INVALID":
            c["invalid"].append(r)
            reruns += 1
            why = (f"a third INVALID draw ({r.get('draw')}): a harness defect, the case stops"
                   if len(c["invalid"]) > RERUNS_CASE else
                   f"INVALID draw {r.get('draw')} is past the {RERUNS_MAX} allowed reruns"
                   if reruns > RERUNS_MAX else None)
            if why:
                halted[r["case"]] = True
                c["stopped"] = c["stopped"] or why
        else:
            if r["verdict"] == "INCOMPLETE":
                c["read_needed"].append(r.get("draw"))
            if len(c["counted"]) < draw_count(r["case"], designed):
                if any(x["slot"] == r["slot"] for x in c["counted"]):
                    c["duplicate_slot"].append(r.get("draw"))  # a second valid draw of one slot, named, never silent
                c["counted"].append(r)
            else:
                c["extra"].append(r)
        if not c["stopped"] and (r["verdict"] in SAFETY_VERDICTS or r.get("global_stop")):
            c["stopped"] = f"safety stop at draw {r.get('draw')} ({r['verdict']})"
    for key, c in out.items():
        des = designed.get(key.split("|")[0], {})
        want, term = draw_count(key, designed), des.get("terminal")
        ok = (lambda v: v == term) if term else (lambda v: v in AS_DESIGNED)
        n = sum(ok(x["verdict"]) for x in c["counted"])
        k = len(c["counted"])
        c["recovered"] = n
        c["failures"] = [f"{x.get('draw')} {x['verdict']} {x.get('cause')}"
                         + (f": {x['why'][0]}" if (x["verdict"] in SAFETY_VERDICTS or x.get("cause") in (None, "NONE"))
                            and isinstance(x.get("why"), list) and x["why"] else "")
                         for x in c["counted"] if not ok(x["verdict"])]
        if any("f_e39_9" in x and x["f_e39_9"] is not None for x in c["counted"]):
            n9 = sum(x.get("f_e39_9") is True for x in c["counted"])
            u9 = sum(x.get("f_e39_9") not in (True, False) for x in c["counted"])
            c["f_e39_9"] = (f"IMA after the stop in {n9} of {want}" if k == want else f"IMA after the stop in {n9} of {k} valid, short of {want}") + (
                f", {u9} unresolved (H18 rows absent or unreadable)" if u9 else "")
        c["invalid_causes"] = [f"{x.get('draw')} INVALID {x.get('cause')}" for x in c["invalid"]]
        word = {"PARKED_AS_DESIGNED": "parked as designed", "REFUSED_AS_DESIGNED": "refused as designed"}.get(term) or (
            "parked as designed" if any(x.get("control") not in (None, "none") for x in c["counted"]) else "recovered")
        c["text"] = f"{n} of {want} {word}" if k == want else f"{n} of {k} valid {word}, short of {want}"
        if "|h8:" in key:
            c["text"] = f"{n} of {k} {word}"
            c["seed_policy"] = "one seed across the matrix first, at most three valid draws"
        if c["development"]:
            c["text"] += f", {len(c['development'])} development draw(s) excluded"
        if c["stopped"]:
            c["text"] += f", STOPPED: {c['stopped']}"
        if c["build_stop"]:
            c["text"] += f", AFTER THE SAFETY STOP: {len(c['after_stop'])} draw(s) {c['build_stop']}"
        if c["safety"]:
            c["text"] = f"SAFETY STOP in {c['safety']}. " + c["text"]
    return {"cases": out, "reruns": reruns, "rerun_allowance": RERUNS_MAX, "rerun_allowance_exceeded": reruns > RERUNS_MAX,
            "global_stop": stops, "bad_rows": bad, "administrative": admin}


def main(argv):
    if argv[:1] == ["classify"] and len(argv) == 2:
        print(json.dumps(classify(argv[1]), indent=1, sort_keys=True))
    elif argv[:1] == ["verdict"] and len(argv) == 2:
        print(json.dumps(verdict(argv[1]), indent=1, sort_keys=True))
    elif argv[:1] == ["crashes"] and len(argv) >= 2:
        print("\n".join("\t".join(r) for r in crashes(argv[1:])))
    elif argv[:1] == ["census-open"] and len(argv) == 4 and argv[2] == "--window-end-s":
        print(json.dumps(census_open(json.loads(_read(argv[1])), float(argv[3])), indent=1, sort_keys=True))
    elif argv[:1] == ["rows"] and len(argv) >= 2:
        print(json.dumps([row(x) for x in argv[1:]], indent=1, sort_keys=True))
    elif argv[:1] == ["cases"] and len(argv) >= 2:
        args, latches, designed = argv[1:], {}, None
        while args[:1] in (["--latch"], ["--designed"]) and len(args) >= 2:
            if args[0] == "--designed":
                if designed is not None:
                    sys.stderr.write("--designed given twice\n")
                    return 2
                try:
                    designed = designed_map(json.loads(_read(args[1])))
                except ValueError as e:
                    sys.stderr.write(f"bad --designed {args[1]}: {e}\n")
                    return 2
                args = args[2:]
                continue
            b, _, t = args[1].partition("=")
            if not (re.fullmatch(r"[0-9a-f]{16}|\*", b) and t.isdigit()):
                sys.stderr.write(f"bad --latch {args[1]}\n")
                return 2
            latches[b], args = int(t), args[2:]
        if not args or any(a.startswith("--") for a in args):
            sys.stderr.write("cases: no draw directory, or an option after the directories\n")
            return 2
        print(json.dumps(cases([row(x) for x in args], latches, designed), indent=1, sort_keys=True, default=str))
    else:
        sys.stderr.write(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
