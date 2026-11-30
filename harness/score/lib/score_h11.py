#!/usr/bin/env python3
"""draw scores: one row per draw, every value read from a raw record.

Usage: score_h11.py [--repo R] [--out ROOT] [--draw ID ...] [--no-existing] [--only-draws]
Writes under --out (default the repo).{json,md} and / fig2_pause_by_context
.{json,csv}, fig2_agentx_load.json, fig2_longbench_load.json, fig3_overhead.json, fig4_rate.json, fig5_phases.json.
"""
import argparse
import csv
import datetime
import json
import re
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parents[3]
NIL = "not in log"
# the data that already exists. (draw id, cell, record that cites the draw)
EXISTING = [
    ("V18_H9FLW4B4R9_01", "FL.W4.B4.R9", "docs/E39/h10/draw_table.json"),
    ("V18_H9FLW4KB4R9_01", "FL.W4K.B4.R9", "docs/E39/h10/draw_table.json"),
    ("V18_H9FLW4XB4R9_01", "FL.W4X.B4.R9", "docs/E39/h10/draw_table.json"),
    ("V18_H9FLW4MR9_01", "FL.W4.M.R9", "docs/hold9_paper_update.md"),
    ("V18_H9FLW4KMR9_01", "FL.W4K.M.R9", "docs/hold9_paper_update.md"),
    ("V18_H9FLW4HMR9_01", "FL.W4H.M.R9", "docs/hold9_paper_update.md"),
    ("V18_H9FLW4XMR9_01", "FL.W4X.M.R9", "docs/hold9_paper_update.md"),
    ("V18_H9Q3MC128MD3_01", "Q3M.C128.M.D3", "docs/E39/h9/draw1_table.json"),
    ("V18_H9Q3MC128B4D3_01", "Q3M.C128.B4.D3", "docs/E39/h10/draw_table.json"),
]
MODEL = {"FL": "deepseek-ai/DeepSeek-V4-Flash", "GR": "gradientai/Llama-3-70B-Instruct-Gradient-1048k",
         "Q235": "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8", "Q30": "Qwen/Qwen3-30B-A3B-Instruct-2507",
         "Q3M": "Qwen/Qwen3-30B-A3B-Instruct-2507", "L70": "meta-llama/Llama-3.1-70B-Instruct"}
MODEL_CODE = {"Q3M": "Q30"}  # the code of Qwen3-30B is the plan's Q30
ARM = {"MC": "M-C", "MG": "M-G", "M": "M-V", "MV": "M-V", "B4": "B4", "B4K": "B4K", "RB": "RB", "RS": "RB", "C0": "C0", "B3": "B3"}
POINT_CTX = {"W4": 131072, "W4K": 258048, "W4H": 520192, "W4X": 1040384}  # Flash per stream
CLASSES = [("128K", 131072), ("256K", 262144), ("320K", 327680), ("512K", 524288), ("1M", 1048576)]
FIG2_PLAN = {"FL": ["128K", "256K", "512K", "1M"], "GR": ["128K", "256K", "320K"], "Q235": ["128K", "256K"],
             "Q30": ["128K", "1M"]}  # Q30 at 1M by YaRN, timing only, beside its 128K rows
FIG2_ARMS = ["M-C", "M-G", "M-V", "B4", "B4K", "RB"]
PHASES = [("detect", "detection"), ("quiesce", "quiesce"), ("communicator_repair", "repair"), ("kv_rebuild", "rebuild"),
          ("adopt_fence", "adopt_fence"), ("graph_recapture", "recapture"), ("resume", "resume")]
GATE = re.compile(r"strict digest gate passed (\d+) of (\d+) on (\d+) of (\d+)")
VERDICT = re.compile(r"^(RECOVERED|RECOVERY_INCOMPLETE|[A-Z_]*PARK[A-Z_]*|DRILL_[A-Z_]+|FAILED[A-Z_]*): (.*)$")
GLOBAL_FAIL = ("SAFETY_VIOLATION", "BACKSTOP_HANG", "FAILED_SAFETY_CONTROL", "INVALID")
GPU_KEYS = ("parity_device_bytes", "accumulator_bytes", "digest_step_plan_bytes", "digest_ref_plan_bytes")
HOST_KEYS = ("parity_host_bytes", "parity_mirror_host_bytes", "host_log_bytes", "reference_host_bytes")


def js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def txt(p):
    try:
        return Path(p).read_text(errors="replace")
    except OSError:
        return None


def nil(where):
    return f"{NIL} ({where})"


def r2(x, nd=2):
    return round(x, nd) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def load_b4_metrics(repo):
    p = str(Path(__file__).resolve().parent)
    if p not in sys.path:
        sys.path.insert(0, p)
    sys.dont_write_bytecode = True
    import b4_metrics  # noqa: E402
    return b4_metrics


def parse_cell(cell):
    parts = (cell or "").split(".")
    code = parts[0] if parts else None
    return {"code": MODEL_CODE.get(code, code), "point": parts[1] if len(parts) > 1 else None,
            "arm": ARM.get(parts[2], parts[2]) if len(parts) > 2 else None, "tag": ".".join(parts[3:]) or None}


def ctx_class(n):
    if not isinstance(n, (int, float)):
        return None
    name, ref = min(CLASSES, key=lambda c: abs(c[1] - n))
    return name if abs(ref - n) <= 0.2 * ref else None


# ---------- inputs ----------

def queue_draws(repo):
    """draws from the queue files: {draw id: (cell, queue file, FAIL or SKIP marker text or None)}."""
    out = {}
    for q in sorted((repo / "logs/E39/h8/queue").glob("*H11-s1*.q")):
        hdr, ids = {}, []
        for ln in (txt(q) or "").splitlines():
            if ln.startswith("#!"):
                k, _, v = ln[2:].partition(" ")
                hdr[k] = v.strip()
            elif ln.strip() and not ln.startswith("#"):
                ids.append(ln.split()[0])
        mark = next((f"{k}: {' '.join((txt(str(q) + '.' + k) or '').split())}"[:300]
                     for k in ("FAIL", "SKIP") if Path(str(q) + "." + k).is_file()), None)
        for i in ids:
            out[i] = (hdr.get("cell"), str(q.relative_to(repo)), mark)
    return out


def folder_of(repo, did):
    d = repo / "logs/E39/h8/b4" / f"draw_{did}"
    if d.is_dir():
        return "b4", d
    d = repo / "logs/E39/h5" / f"drill_{did}"
    return ("drill", d) if d.is_dir() else (None, None)


def cell_from_folder(kind, d):
    if kind == "b4":
        return ((js(d / "summary.json") or {}).get("cell") or js(d / "cell.json") or {}).get("cell")
    return (js(d / "h10_registration.json") or {}).get("cell")


# ---------- shared readers ----------

def scan_server_log(p):
    """dead_tp, the [E39_MEM] phase=armed fields per active rank, and the first max_total_num_tokens of one server log."""
    out = {"dead_tp": None, "mem": {}, "pool": None, "file": p.name}
    try:
        fh = open(p, errors="replace")
    except OSError:
        return None
    with fh:
        for ln in fh:
            if out["dead_tp"] is None and "dead_tp=" in ln:
                m = re.search(r"dead_tp=(\d+)", ln)
                out["dead_tp"] = int(m.group(1)) if m else None
            if out["pool"] is None and "max_total_num_tokens=" in ln:
                m = re.search(r"max_total_num_tokens=(\d+)", ln)
                out["pool"] = int(m.group(1)) if m else None
            if "[E39_MEM] phase=armed role=active" in ln:
                f = dict(re.findall(r"(\w+)=(\S+)", ln.split("[E39_MEM]", 1)[1]))
                out["mem"].setdefault(f.get("rank"), f)
    return out


def mem_summary(scan):
    if not scan or not scan["mem"]:
        return {k: nil("sglang_active_X.log [E39_MEM] phase=armed") for k in ("parity_bytes", "protection_gpu_bytes", "host_bytes")}, None

    def total(keys):
        s = 0
        for f in scan["mem"].values():
            for k in keys:
                try:
                    s += int(f.get(k, 0))
                except ValueError:
                    pass
        return s
    per_rank = {r: {k: f.get(k) for k in GPU_KEYS + HOST_KEYS + ("kv_tokens", "kv_protected_bytes", "parity_bank_bytes",
                                                                   "parity_tmpfs_bytes", "parity_service_peak_rss_bytes")
                    if k in f} for r, f in scan["mem"].items()}
    return {"parity_bytes": total(("parity_device_bytes", "parity_host_bytes")),
            "protection_gpu_bytes": total(GPU_KEYS), "host_bytes": total(HOST_KEYS),
            "mem_ranks": len(scan["mem"]),
            "mem_rule": "sum over the armed active ranks of [E39_MEM]: parity = parity_device + parity_host, GPU = "
                        + " + ".join(GPU_KEYS) + ", host = " + " + ".join(HOST_KEYS)}, per_rank


def windows(bm, streams, S, resume, start_key):
    """The b4_metrics.read cohort rule, with end to end added. Lost and partial requests never enter a percentile."""
    w = {n: {"n": 0, "lost": 0, "ttft": [], "tpot": [], "e2e": []} for n in ("before", "in_flight", "pause", "after", "tail")}
    for s in streams:
        segs, arr = s.get("segments") or [], s.get("arrivals") or []
        start = segs[0].get("t_send") if segs else s.get(start_key)
        end = s.get("t_end")
        if start is None:
            continue
        end_c = end if end is not None else float("inf")
        g = ("before" if end_c < S else "in_flight") if start < S else (
            "pause" if resume is None or start < resume else "after" if start < resume + 120 else "tail")
        c = w[g]
        c["n"] += 1
        done = s.get("completed", s.get("done"))
        c["lost"] += not bool(done)
        if not done or not arr or end is None:
            continue
        c["ttft"].append(arr[0][1] - start)
        c["e2e"].append(end - start)
        if (s.get("tokens") or 0) > 1:
            c["tpot"].append((end - arr[0][1]) / (s["tokens"] - 1))
    out = {}
    for n, c in w.items():
        if n == "tail" and c["n"] == 0:
            continue
        row = {"n": c["n"], "lost": c["lost"]}
        for m in ("ttft", "tpot", "e2e"):
            q = bm.quantiles(c[m])
            row[m] = {"p50_s": r2(q["p50"], 4), "p99_s": r2(q["p99"] if q["p99"] is not None else q["max"], 4),
                      "p99_label": q["p99_label"]} if q["n"] else nil(f"0 completed requests in the {n} window")
        out[n] = row
    return out


def gate_text(*texts):
    for t in texts:
        m = GATE.search(t or "")
        if m:
            return f"passed {m.group(1)} of {m.group(2)} on {m.group(3)} of {m.group(4)}"
    return None


# ---------- kill draws (Mendset arms, C0 no-fault) ----------

def score_drill(repo, d, bm):
    r = {"kind": "kill draw", "draw_dir": str(d.relative_to(repo))}
    dj = js(d / "draw.json") or {}
    r["build"] = dj.get("build") or nil("draw.json build")
    r["tree"] = dj.get("runtime_build") or nil("draw.json runtime_build")
    r["pin_srt"] = dj.get("srt") or nil("draw.json srt")
    r["model_id"] = dj.get("model")
    r["prompt_tokens"] = dj.get("prompt_tokens")
    fv = txt(d / "final_verdict.txt")
    drv = txt(d / "driver.log") or ""
    # a re-read with the fixed reader (raw logs unchanged) beside the draw wins over the draw's own verdict file
    h7 = js(d / "h7_verdict.h12reread.json") or js(d / "h7_verdict.h11reread.json") or js(d / "h7_verdict.json") or {}
    lines = [m for m in (VERDICT.match(x) for x in drv.splitlines()) if m]
    best = next((m for m in lines if not m.group(1).startswith("DRILL_")), lines[0] if lines else None)
    word = best.group(1) if best else None
    reread = js(d / "result.h11reread.json") or {}
    if reread.get("status") in ("RECOVERED", "RECOVERY_INCOMPLETE"):
        word = reread["status"]
    hv, why = h7.get("verdict"), " / ".join(map(str, h7.get("why") or []))[:400]
    if fv is None:
        r["verdict"], r["cause"] = "RUNNING", "no final_verdict.txt yet"
    elif hv in GLOBAL_FAIL:
        r["verdict"], r["cause"] = "FAIL", f"h7_verdict.json {hv}: {why}"
    elif word == "RECOVERED":
        r["verdict"], r["cause"] = "RECOVERED", None
    elif word == "RECOVERY_INCOMPLETE":
        r["verdict"], r["cause"] = "INCOMPLETE", f"h7_verdict.json {hv}: {why}"
    elif word and "PARK" in word:
        r["verdict"], r["cause"] = "PARKED", f"driver.log {word}: {best.group(2)[:200]}"
    else:
        r["verdict"], r["cause"] = "FAIL", f"driver.log {word or 'no verdict line'}, h7_verdict.json {hv}: {why}"
    r["verdict_line"] = (f"{best.group(1)}: {best.group(2)}"[:300] if best else (fv or "").strip()[:300]) or None
    g = gate_text(best.group(2) if best else None, fv)
    r["digest_gate"] = g or nil("driver.log, final_verdict.txt")
    scan = scan_server_log(d / "sglang_active_X.log")
    dead = scan["dead_tp"] if scan else None
    st = js(d / "streams.json")
    ps = js(d / "pause_split.json") or {}
    if st and st.get("streams"):
        ss = st["streams"]
        # The driver's resume gap (the gap that holds the spare's resume) beats the largest gap, which under
        # load can be a later re-prefill stall. Streams without a timed resume keep max_gap_s.
        wm_src = js(d / "resume_watermarks.h11reread.json") or js(d / "resume_watermarks.json") or {}  # a re-read wins
        wm = {w["stream"]: w["timing"]["pause_s"] for w in wm_src.get("streams", [])
              if (w.get("timing") or {}).get("ok") and isinstance(w["timing"].get("pause_s"), (int, float))}
        for s in ss:
            s["max_gap_s"] = wm.get(s.get("stream"), s["max_gap_s"])
        dp = any(s.get("dp_rank") is not None for s in ss)
        if dp and dead is not None:
            stop = [s["max_gap_s"] for s in ss if s.get("dp_rank") == dead]
            surv = [s["max_gap_s"] for s in ss if s.get("dp_rank") != dead]
            r["pause_stopped_s"] = r2(stop[0]) if stop else nil(f"streams.json, no stream on dead_tp={dead}")
            r["pause_survivors_s"] = r2(statistics.median(surv)) if surv else nil("streams.json survivors")
            r["pause_survivors_range_s"] = [r2(min(surv)), r2(max(surv))] if surv else None
        elif dp:
            r["pause_stopped_s"] = nil("sglang_active_X.log dead_tp")
            r["pause_survivors_s"] = nil("sglang_active_X.log dead_tp")
        else:  # TP: every stream is on the stopped instance
            g_ = [s["max_gap_s"] for s in ss]
            r["pause_stopped_s"] = r2(statistics.median(g_))
            r["pause_survivors_s"] = "not applicable (TP, every stream spans the stopped rank)"
        r["pause_rule"] = (f"resume_watermarks.json timing.pause_s ({len(wm)} streams), else streams.json max_gap_s, "
                           "stopped stream = dp_rank equal to dead_tp of sglang_active_X.log")
        r["lost_requests"] = sum(not s.get("done") for s in ss)
        ref = next((s for s in ss if s.get("dp_rank") == dead), ss[0])
        if isinstance(dj.get("prompt_tokens"), int) and ref.get("max_gap_after_token") is not None:
            r["context_at_stop"] = dj["prompt_tokens"] + ref["max_gap_after_token"]
        ts = js(d / "target_stop.json") or {}
        di, off = ts.get("death_interval_ns"), (ts.get("clock_probe") or {}).get("offset_est_ns")
        if di and off is not None:
            S = (di[0] - off) / 1e9
            firsts = []
            for s in ss:
                a = s.get("arrivals") or []
                k = next((i for i in range(1, len(a)) if a[i][1] > S and a[i][1] - a[i - 1][1] >= s.get("max_gap_s", 0) - 1e-3), None)
                if k is not None:
                    firsts.append(a[k][1])
            r["windows"] = windows(bm, ss, S, min(firsts) if firsts else None, "t_start")
            r["windows_clock"] = "stop = target_stop.json death_interval_ns[0] minus clock_probe.offset_est_ns, login clock"
        else:
            r["windows"] = nil("target_stop.json death_interval_ns and clock_probe")
    else:
        for k in ("pause_stopped_s", "pause_survivors_s", "lost_requests", "windows"):
            r[k] = nil("streams.json")
    r["stopped_rank"] = dead if dead is not None else nil("sglang_active_X.log dead_tp")
    iv = {x.get("interval"): x for x in ps.get("intervals") or []}
    r["detection_s"] = r2(iv["detection"]["ms"] / 1000, 3) if iv.get("detection", {}).get("ms") is not None else nil("pause_split.json detection")
    ph = {}
    for name, key in PHASES:
        x = iv.get(key)
        ph[name] = {"s": r2(x["ms"] / 1000, 3), "bounds_s": [r2(b / 1000, 3) for b in x.get("bounds_ms") or []],
                    "status": x.get("status")} if x and x.get("ms") is not None else nil(f"pause_split.json {key}")
    sp = next((v for k, v in ((js(d / "phase_split.json") or {}).get("members") or {}).items() if k.startswith("spare")), None)
    P = (sp or {}).get("phases") or {}

    def span(a, b):
        return r2((P[b]["t_ns"] - P[a]["t_ns"]) / 1e9, 3) if a in P and b in P else nil(f"phase_split.json spare {a}, {b}")
    ph["digest_gate"] = {"s": span("gate_wait", "gate_done"), "rule": "phase_split.json spare gate_wait to gate_done"} \
        if "gate_wait" in P and "gate_done" in P else nil("phase_split.json spare gate_wait, gate_done")
    ph["kv_rebuild_spare"] = {"s": span("rebuild_start", "rebuilt_hashed"), "rule": "phase_split.json spare rebuild_start to rebuilt_hashed"} \
        if "rebuild_start" in P and "rebuilt_hashed" in P else nil("phase_split.json spare rebuild_start, rebuilt_hashed")
    r["phases"] = ph
    r["client_pause_pause_split_s"] = r2(ps["client_pause_ms"] / 1000, 3) if ps.get("client_pause_ms") is not None else nil("pause_split.json client_pause_ms")
    rc = js(d / "recompute_status.json")
    r["tokens_recomputed"] = rc.get("tokens") if rc and rc.get("tokens") is not None else (
        nil(f"recompute_status.json: {rc.get('status')}, {rc.get('why')}") if rc else nil("recompute_status.json"))
    m, per = mem_summary(scan)
    r.update(m)
    r["mem_per_rank"] = per
    kvt = {f.get("kv_tokens") for f in (scan or {}).get("mem", {}).values()}
    r["realized_pool_tokens"] = (scan or {}).get("pool") or (int(next(iter(kvt))) if len(kvt) == 1 and None not in kvt else
                                                             nil("sglang_active_X.log max_total_num_tokens"))
    return r


# ---------- B4, B4K, RB draws ----------

def score_b4(repo, d, bm):
    r = {"kind": "baseline draw", "draw_dir": str(d.relative_to(repo))}
    sm = js(d / "summary.json")
    cell = (sm or {}).get("cell") or js(d / "cell.json") or {}
    r["build"] = cell.get("build") or nil("summary.json cell.build")
    pp = (cell.get("launch_env") or {}).get("PYTHONPATH")
    r["tree"] = Path(pp.split(":")[0]).parent.name if pp else nil("cell launch_env.PYTHONPATH")
    r["pin_srt"] = cell.get("srt") or nil("summary.json cell.srt")
    r["model_id"] = (cell.get("resolved") or {}).get("model")
    r["prompt_tokens"] = cell.get("input_tokens")
    r["digest_gate"] = "not applicable (no parity rebuild)"
    if sm is None:
        r["verdict"], r["cause"] = ("RUNNING", "no summary.json yet") if not (d / "draw.DONE").exists() else ("FAIL", "draw.DONE without summary.json")
        return r
    met = sm.get("metrics") or {}
    if not sm.get("valid"):
        r["verdict"], r["cause"] = "FAIL", "summary.json invalid: " + " / ".join(map(str, sm.get("invalid_reasons") or []))[:300]
    elif not sm.get("recovered"):
        r["verdict"], r["cause"] = "FAIL", "summary.json recovered false"
    else:
        r["verdict"], r["cause"] = "RECOVERED", None
    if sm.get("rs_terminal_failure"):
        r["cause"] = (r["cause"] + " / " if r["cause"] else "") + f"rs_terminal_failure {sm['rs_terminal_failure']}"[:200]
    r["verdict_line"] = f"summary.json valid={sm.get('valid')} recovered={sm.get('recovered')}"
    ss = sm.get("streams") or []
    tp = (cell.get("resolved") or {}).get("dp") == 1
    stop = sm.get("stop_rank")
    st_ = [s["stall_s"] for s in ss if s.get("stall_s") is not None and (tp or s.get("rank_asked") == stop)]
    sv = [s["stall_s"] for s in ss if s.get("stall_s") is not None and not tp and s.get("rank_asked") != stop]
    r["stopped_rank"] = stop
    r["pause_stopped_s"] = r2(statistics.median(st_)) if st_ else nil("summary.json streams stall_s")
    r["pause_survivors_s"] = r2(statistics.median(sv)) if sv else ("not applicable (TP)" if tp else nil("summary.json streams stall_s"))
    r["pause_survivors_range_s"] = [r2(min(sv)), r2(max(sv))] if sv else None
    r["pause_rule"] = "summary.json streams stall_s, stopped = rank_asked equal to stop_rank, survivors median"
    det = (sm.get("detect_after_stop_s") or {}).get("median")
    r["detection_s"] = r2(det, 3) if det is not None else nil("summary.json detect_after_stop_s")
    bt = (sm.get("b_ttft_s") or {}).get("median")
    ph = {"detect": {"s": r["detection_s"]} if det is not None else nil("summary.json detect_after_stop_s"),
          "re_prefill": {"s": r2(bt, 3), "rule": "summary.json b_ttft_s median"} if bt is not None else nil("summary.json b_ttft_s")}
    rb, rs = js(d / "rb_reboot.json"), js(d / "rs_recovery.json")
    if rb and rb.get("begin_ns") and rb.get("end_ns"):
        ph["reboot_wait"] = {"s": r2((rb["end_ns"] - rb["begin_ns"]) / 1e9, 3), "rule": "rb_reboot.json end_ns minus begin_ns"}
    if rs and (rs.get("ready") or {}).get("launch_to_ready_s") is not None:
        ph["restart_to_ready"] = {"s": rs["ready"]["launch_to_ready_s"], "rule": "rs_recovery.json ready.launch_to_ready_s"}
    for name, _ in PHASES[1:]:
        ph.setdefault(name, "not applicable (no parity rebuild)")
    r["phases"] = ph
    r["lost_requests"] = met.get("lost_requests") if met.get("lost_requests") is not None else nil("summary.json metrics.lost_requests")
    r["tokens_recomputed"] = met.get("tokens_recomputed") if met.get("tokens_recomputed") is not None else nil(
        f"summary.json metrics.tokens_recomputed, unknown requests {met.get('recompute_unknown_requests')}")
    for k in ("parity_bytes", "protection_gpu_bytes", "host_bytes"):
        r[k] = "not applicable (unprotected arm)"
    if met.get("hicache"):
        r["host_bytes"] = nil("summary.json hicache, no tier byte total")  # B4K tier bytes are not in the summary
    rec = [q for q in (js(d / "hicache_readings.json") or {}).get("requests", []) if q.get("purpose") == "recovery"]
    if rec:  # B4K tier hit: prompt tokens the receiver restored from the tier over the tokens it replayed
        tr, tt = sum(q["tokens_restored"] for q in rec), sum(q["replay_input_tokens"] for q in rec)
        r["tier_hit"] = {"restored": tr, "replayed": tt, "rate": r2(tr / tt, 3) if tt else None, "requests": len(rec),
                         "rule": "hicache_readings.json recovery requests, sum tokens_restored over sum replay_input_tokens"}
    caps = [c.get("token_capacity") for c in sm.get("receiver_capacity") or [] if c.get("token_capacity")]
    r["realized_pool_tokens"] = caps[0] if caps else nil("summary.json receiver_capacity")
    r["pool_source"] = "summary.json receiver_capacity token_capacity (the receiver)"
    stk = next((s.get("tokens_at_stop") for s in ss if s.get("rank_asked") == stop), None)
    if isinstance(r["prompt_tokens"], int) and stk is not None:
        r["context_at_stop"] = r["prompt_tokens"] + stk
    led, ts = js(d / "streams.json"), js(d / "target_stop.json") or {}
    if led and ts.get("login_t_send_ns"):
        rows = [s for s in led.get("streams", []) if s.get("instance", "A") == "A"]
        if cell.get("workload") in ("sharegpt", "agentx"):
            rows = [s for s in rows if s.get("kind") == "traffic"]
        r["windows"] = windows(bm, rows, ts["login_t_send_ns"] / 1e9, met.get("t_resume"), "t_arrival")
        r["windows_clock"] = "stop = target_stop.json login_t_send_ns, resume = summary.json metrics.t_resume (b4_metrics rule)"
    else:
        r["windows"] = nil("streams.json, target_stop.json login_t_send_ns")
    return r


# ---------- rows ----------

def score(repo, bm, did, cell, source, qmark=None):
    pc = parse_cell(cell)
    kind, d = folder_of(repo, did)
    row = {"draw_id": did, "cell": cell or NIL, "model": pc["code"], "arm": pc["arm"], "point": pc["point"], "source": source,
           "count": None}
    if kind == "b4":
        row.update(score_b4(repo, d, bm))
    elif kind == "drill":
        row.update(score_drill(repo, d, bm))
    else:
        row.update({"verdict": "QUEUED", "cause": "no draw folder yet", "draw_dir": None})
    if qmark and row["verdict"] in ("QUEUED", "RUNNING"):
        row["verdict"], row["cause"] = "FAIL", f"queue marker {qmark}"
    row["model_id"] = row.get("model_id") or MODEL.get(pc["code"], NIL)
    ctx = row.get("prompt_tokens") or POINT_CTX.get(pc["point"] or "")
    row["context_tokens"] = ctx if ctx else NIL
    row["context_source"] = "draw.json prompt_tokens or cell input_tokens" if row.get("prompt_tokens") else (
        "planned, by the point name" if ctx else None)
    row["context_class"] = ctx_class(ctx) if ctx else None
    m = re.fullmatch(r"(AX|LB)([LMH])", pc["point"] or "")
    row["workload"] = {"AX": "AgentX", "LB": "LongBench v2"}[m.group(1)] if m else ("no fault" if pc["arm"] == "C0" else "synthetic")
    row["load"] = {"L": "low", "M": "medium", "H": "high"}[m.group(2)] if m else None
    if row["verdict"] not in ("QUEUED", "RUNNING"):
        row["count"] = "1 of 1"
    return row


def collect(repo, a):
    todo = []  # (id, cell, source, queue marker)
    seen = set()

    def add(i, c, s, mk=None):
        if i not in seen:
            seen.add(i)
            todo.append((i, c, s, mk))
    if not a.only_draws:
        for i, (c, q, mk) in queue_draws(repo).items():
            add(i, c, f"queue {q}", mk)
        for root, pre in (("logs/E39/h5", "drill_"), ("logs/E39/h8/b4", "draw_")):
            for p in sorted((repo / root).glob(f"{pre}*H11*")):
                if p.is_dir():
                    i = p.name[len(pre):]
                    add(i, cell_from_folder(*folder_of(repo, i)), f"folder {root}")
        if not a.no_existing:
            for i, c, s in EXISTING:
                found = i in (txt(repo / s) or "")
                add(i, c, f"existing, cited in {s}" + ("" if found else ", id NOT found in that file"))
    for i in a.draw or []:
        kind, d = folder_of(repo, i)
        add(i, cell_from_folder(kind, d) if kind else None, "--draw")
    return todo


# ---------- outputs ----------

def fv(x, nd=2):
    if isinstance(x, dict) and "s" in x:
        return fv(x["s"], nd)
    if isinstance(x, float):
        return f"{x:.{nd}f}" if abs(x) < 1e5 else f"{x:.0f}"
    if isinstance(x, str) and x.startswith("not applicable"):
        return "n/a"
    return "-" if x is None or isinstance(x, str) and x.startswith(NIL) else str(x)


def gb(x):
    return f"{x / 1e9:.2f}" if isinstance(x, int) else str(x)


def wcell(r, w, m):
    W = r.get("windows")
    if not isinstance(W, dict) or w not in W:
        return "-"
    x = W[w][m]
    return f"{x['p50_s']:.3g}/{x['p99_s']:.3g}" if isinstance(x, dict) else "-"


def render(res):
    rows = res["rows"]
    L = ["# Draw scores", "",
         f"Generated {res['generated']} by `scripts/e39/h11/score_h11.py`. {len(rows)} draws: "
         + ", ".join(f"{k} {v}" for k, v in res["counts"].items()) + ".",
         "One row per draw, a finished draw counts 1 of 1, never pooled. Every value comes from the draw's raw records,",
         "the field and file are in score_h11.json. '-' in a cell means the JSON says 'not in log' or 'not applicable'.",
         "Pause: Flash splits the stopped rank and the median of the survivors (range in the JSON). Bytes in GB (1e9).", "",
         "| Cell | Model | Arm | Context | Verdict | Cause | Pause stopped s | Pause survivors s | Detect s | Strict digest gate |"
         " Tokens recomputed | Lost | Parity GB | Protection GPU GB | Host GB | Pool tokens | Draw | Build | Pin srt | Source | Count |",
         "|" + "---|" * 21]
    for r in rows:
        L.append("| " + " | ".join(str(c).replace("|", "/") for c in (
            r["cell"], r["model"], r["arm"], r["context_tokens"], r["verdict"], (r.get("cause") or "-")[:160],
            fv(r.get("pause_stopped_s")), fv(r.get("pause_survivors_s")), fv(r.get("detection_s")),
            r.get("digest_gate") if str(r.get("digest_gate", "")).startswith("passed") else "-",
            fv(r.get("tokens_recomputed")) if isinstance(r.get("tokens_recomputed"), int) else "-",
            fv(r.get("lost_requests")) if isinstance(r.get("lost_requests"), int) else "-",
            gb(r.get("parity_bytes")) if isinstance(r.get("parity_bytes"), int) else "-",
            gb(r.get("protection_gpu_bytes")) if isinstance(r.get("protection_gpu_bytes"), int) else "-",
            gb(r.get("host_bytes")) if isinstance(r.get("host_bytes"), int) else "-",
            fv(r.get("realized_pool_tokens")) if isinstance(r.get("realized_pool_tokens"), int) else "-",
            r["draw_id"], r.get("build") or "-", r.get("pin_srt") or "-", r["source"], r.get("count") or "-")) + " |")
    L += ["", "## Recovery phases, seconds", "",
          "Mendset: pause_split.json intervals (detect from the stop to the first verdict line, quiesce, communicator repair,",
          "KV rebuild from the repair to the gate PASS, adoption fence, graph recapture, resume to the first resumed token)",
          "and phase_split.json of the spare (digest gate wait to done, KV rebuild start to rebuilt). Baselines: detect and",
          "the receiver re-prefill (b_ttft_s), RB adds the reboot wait and the restart to ready. Baseline detect is the",
          "client's detection after the stop (summary.json detect_after_stop_s), Mendset detect is the server's first verdict.", "",
          "| Draw | Arm | Detect | Quiesce | Comm repair | KV rebuild | Digest gate (spare) | KV rebuild (spare) | Adopt fence |"
          " Recapture | Resume | Re-prefill | Reboot wait | Restart to ready |", "|" + "---|" * 14]
    for r in rows:
        p = r.get("phases") or {}
        if not any(isinstance(v, dict) for v in p.values()):
            continue
        L.append("| " + " | ".join([r["draw_id"], str(r["arm"])] + [fv(p.get(k), 3) if isinstance(p.get(k), dict) else "-" for k in (
            "detect", "quiesce", "communicator_repair", "kv_rebuild", "digest_gate", "kv_rebuild_spare", "adopt_fence",
            "graph_recapture", "resume", "re_prefill", "reboot_wait", "restart_to_ready")]) + " |")
    L += ["", "## B4K tier hit", "", "hicache_readings.json of the receiver, recovery requests only.", "",
          "| Draw | Cell | Requests | Tokens restored | Tokens replayed | Tier hit rate |", "|" + "---|" * 6]
    L += [f"| {r['draw_id']} | {r['cell']} | {r['tier_hit']['requests']} | {r['tier_hit']['restored']} | "
          f"{r['tier_hit']['replayed']} | {fv(r['tier_hit']['rate'], 3)} |" for r in rows if r.get("tier_hit")]
    L += ["", "## Latency by window, p50/p99 s", "",
          "Windows by request start and end (b4_metrics.py rule): before, in flight, pause, after. p99 is the max when a window",
          "has fewer than 100 requests (label in the JSON). A long-context closed-loop draw has every request in flight.", "",
          "| Draw | " + " | ".join(f"{m} {w}" for m in ("TTFT", "TPOT", "E2E") for w in ("before", "in flight", "pause", "after")) + " |",
          "|" + "---|" * 13]
    for r in rows:
        if isinstance(r.get("windows"), dict):
            L.append("| " + " | ".join([r["draw_id"]] + [wcell(r, w, m) for m in ("ttft", "tpot", "e2e")
                                                          for w in ("before", "in_flight", "pause", "after")]) + " |")
    return "\n".join(L) + "\n"


def figdata(res):
    rows = res["rows"]
    done = [r for r in rows if r.get("count")]
    syn = [r for r in done if r["workload"] == "synthetic" and r["arm"] in FIG2_ARMS + ["B3"]]
    f2 = []
    for r in syn:
        f2.append({"model": r["model"], "arm": r["arm"], "context_class": r["context_class"], "context_tokens": r["context_tokens"],
                   "pause_stopped_s": r.get("pause_stopped_s"), "pause_survivors_s": r.get("pause_survivors_s"),
                   "verdict": r["verdict"], "digest_gate": r.get("digest_gate"), "draw_id": r["draw_id"], "build": r.get("build"),
                   "pin_srt": r.get("pin_srt"), "source": r["source"], "count": r["count"]})
    have = {(x["model"], x["context_class"], x["arm"]) for x in f2 if isinstance(x["pause_stopped_s"], (int, float))}
    miss = [f"{m} {c} {a}" for m, cs in FIG2_PLAN.items() for c in cs for a in FIG2_ARMS if (m, c, a) not in have]
    gen = {"generated": res["generated"], "generator": "scripts/e39/h11/score_h11.py"}
    out = {"fig2_pause_by_context": dict(gen, schema="e39.h11.fig2_context.v1", rows=f2, missing=miss,
                                         note="Q30 rows are a fallback, outside the plan list.")}
    for name, wl, item in (("fig2_agentx_load", "AgentX", "2 (d to f)"), ("fig2_longbench_load", "LongBench v2", "2 (g to i)")):
        rs = [{"model": r["model"], "arm": r["arm"], "load": r["load"], "pause_stopped_s": r.get("pause_stopped_s"),
               "pause_survivors_s": r.get("pause_survivors_s"), "verdict": r["verdict"], "draw_id": r["draw_id"], "count": r["count"]}
              for r in done if r["workload"] == wl]
        hv = {(x["model"], x["load"], x["arm"]) for x in rs}
        out[name] = dict(gen, schema=f"e39.h11.{name}.v1", rows=rs, note=f"figure {item}",
                         missing=[f"{m} {lv} {a}" for m in FIG2_PLAN for lv in ("low", "medium", "high") for a in FIG2_ARMS
                                  if (m, lv, a) not in hv])
    f3 = []
    for p in sorted(Path(res["repo"]).glob("logs/E39/h11/nf/*/receipt.json")):
        rc = js(p) or {}
        pair, rt, ma = rc.get("pair", p.parent.name), rc.get("ratios_m_over_c0") or {}, (rc.get("M") or {}).get("arm") or {}
        f3.append({"model": pair.split(".")[0], "arm": "M-" + pair.split("_")[0].split(".")[-1][1:2], "pair": pair,
                   "build": ma.get("build"), "level": ma.get("level"), "valid": rc.get("valid"), "target": rc.get("target"),
                   "output_ratio": rt.get("output_tok_per_s"), "tpot_p50_ratio": rt.get("tpot_p50_s"),
                   "tpot_p99_ratio": rt.get("tpot_p99_s"), "ttft_p50_ratio": rt.get("ttft_p50_s"),
                   "ttft_p99_ratio": rt.get("ttft_p99_s"), "source": str(p.relative_to(res["repo"])), "count": "1 of 1"})
    hv3 = {(x["model"], x["arm"]) for x in f3 if x["valid"]}
    out["fig3_overhead"] = dict(gen, schema="e39.h11.fig3_overhead.v1", rows=f3, note="figure 3",
                                missing=[f"{m} no-fault pair C0 and {a}: output ratio, TPOT p50, TTFT p50" for m in FIG2_PLAN
                                         for a in ("M-C", "M-G", "M-V") if (m, a) not in hv3])
    out["fig4_rate"] = dict(gen, schema="e39.h11.fig4_rate.v1", rows=[], note="figure 4",
                            missing=[f"{m} output rate before, during, after per load and the steady ratio" for m in FIG2_PLAN])
    p5 = [{"model": r["model"], "arm": r["arm"], "context_class": r["context_class"], "draw_id": r["draw_id"], "verdict": r["verdict"],
           "phases_s": {k: (v.get("s") if isinstance(v, dict) else None) for k, v in (r.get("phases") or {}).items()}}
          for r in done if r["arm"] in ("M-C", "M-G", "M-V") and r.get("phases")]
    want = [("FL", "128K"), ("FL", "1M"), ("FL", "256K"), ("GR", "256K"), ("Q235", "256K")]
    out["fig5_phases"] = dict(gen, schema="e39.h11.fig5_phases.v1", rows=p5, note="figure 5",
                              missing=[f"{m} {c} {a}" for m, c in want for a in ("M-C", "M-G", "M-V")
                                       if not any(x["model"] == m and x["context_class"] == c and x["arm"] == a for x in p5)])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(CODE))
    ap.add_argument("--out", help="output root, default the repo")
    ap.add_argument("--draw", nargs="*", default=[])
    ap.add_argument("--no-existing", action="store_true")
    ap.add_argument("--only-draws", action="store_true")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    out = Path(a.out).resolve() if a.out else repo
    bm = load_b4_metrics(repo)
    rows = [score(repo, bm, *t) for t in collect(repo, a)]
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    gen = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S %Z")
    res = {"schema": "e39.h11.score.v1", "generated": gen, "repo": str(repo), "counts": counts, "rows": rows}
    o = out / "docs/E39/h11"
    (o / "figdata").mkdir(parents=True, exist_ok=True)
    (o / "score_h11.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (o / "score_h11.md").write_text(render(res))
    for name, body in figdata(res).items():
        (o / "figdata" / f"{name}.json").write_text(json.dumps(body, indent=1, default=str) + "\n")
    f2 = figdata(res)["fig2_pause_by_context"]["rows"]
    with open(o / "figdata/fig2_pause_by_context.csv", "w", newline="") as fh:
        cols = ["model", "arm", "context_class", "context_tokens", "pause_stopped_s", "pause_survivors_s", "verdict",
                "digest_gate", "draw_id", "build", "pin_srt", "source", "count"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(f2)
    print(f"{o}/score_h11.md rows={len(rows)} " + " ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
