#!/usr/bin/env python3
"""draw scores: one rule for every arm, every value read from the raw logs.

Usage: score_h12.py [--repo R] [--out ROOT] [--grid FILE] [--glob PAT] [--draw ID ...] [--only-draws]
                    [--twin DRAW=TWIN_DIR ...] [--nf GLOB]

Draws scored (read only, nothing in a draw folder is written): the draw ids of the grid (its REUSED and DONE rows),
every folder <glob> and <glob>, and any --draw id.
--only-draws scores only the --draw ids. No-fault pairs: every receipt.json under --nf.

Rules, the same for every arm:
- pause_s: the gap that spans the death (fair_rescore.span_gap), median and range over the requests in flight on the
  stopped rank (Flash) or instance (TP). Cohort: the long load requests in a load draw, the anchor streams in a
  synthetic draw. pause_all_s: the median of that gap over every interrupted request of the instance, both cohorts.
- stop: the death on the login clock, (death_interval_ns[0] - clock_probe.offset_est_ns) / 1e9, else the middle of the
  death window. resume: the latest first token after the gap of the stopped-cohort requests.
- time_lost_s: per interrupted stopped-cohort request, its duration minus the same request's duration in the no-fault
  twin (--twin, the request matched by its AgentX or LongBench id, an anchor by its index). Without a twin, an
  estimate: the finish time minus (the last token before the death + the remaining tokens x the request's own TPOT
  before the death), labeled "estimate". It counts every stall after the stop on every arm.
- ttft_resumed_s: the first token after the death minus the stop, median over the stopped-cohort requests.
- load windows: the long cohort, completed requests only. before = started in the 300 s before the stop and ended
  before it, during = in flight at the stop or started before the resume, after = started after the resume. TTFT =
  first token minus start, TPOT = (end minus first token) / (tokens - 1). p99 is the max under 100 samples (b4_metrics).
- rate: 1 s bins of delivered tokens from 300 s before the stop to the last token of the draw, all streams and the
  interrupted streams, one CSV per draw at /<draw_id>.csv. The file is read back and must hold
  rows. steady_ratio: mean rate 60 s to 360 s after the resume over the mean rate in the 300 s before the stop.
- context_at_stop: prompt tokens plus the tokens delivered before the death-spanning gap (never the largest
  gap), on the stopped anchor (else the median over the stopped long requests). stop_token: those tokens.
- lost_requests: requests in flight at the death with no token after it and not completed.
- prefix_hit: sum #cached-token over sum (#new-token + #cached-token) of the "Prefill batch" lines of the draw's server
  logs, before the stop and from the resume to the draw's last token (log prefixes read as America/Chicago, to the
  second). The server logs: sglang*.log in the draw folder, else (B4, B4K, RB) the logs of the draw's lanes
  (placement.json physical_lane and receiver_wrapper, live or under singlestep_archive) that span the draw.
- tokens_recomputed (Mendset): the runtime census (recompute_status.json), else the #new-token sum of the Prefill batch
  lines from the stop to the last resumed token of every interrupted request, an upper bound.
- phases: detect, quiesce, repair, rebuild (repair to the gate PASS, the check included), check (the spare's strict
  digest gate, gate_wait to gate_done), recapture and resume (graphs released to the first resumed token of the
  stopped cohort). repair ends at the same rank's phase=grow_done t_ns when it lies inside pause_split.json's
  whole-second bounds. A negative interval is refused, never printed as a value.
- dm11_min_pause: each stopped-cohort gap must be at least max(1 s, 10 x the request's median gap before the death),
  so a chosen gap is a real pause.
- no-fault pairs: the receipt's ratios (protected over control) and both sides' load summary. Target 0.90.
A value with no record prints "not in log" with the file it was looked for in.

Writes under --out (default the repo), /*.csv, and fills
the grid CSV (default results/e39_h12_grid.csv): a row with the draw id, else (a draw id matching --glob only) the first
PLANNED row of the same case, else a new row (a fallback M-G or M-V draw, an unplanned run). No row is dropped.
"""
import argparse
import csv
import datetime
import fnmatch
import json
import os
import re
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parents[3]
NIL = "not in log"
MIN_PAUSE_S, MIN_PAUSE_X = 1.0, 10.0
BEFORE_S, STEADY = 300.0, (60.0, 360.0)
BAND_LOW = (("1M", 786432), ("512K", 393216), ("256K", 196608), ("128K", 131072), ("64K", 49152), ("32K", 24576))
LOG_TZ = ZoneInfo(os.environ["MENDSET_LOG_TZ"]) if os.environ.get("MENDSET_LOG_TZ") else None
STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
PREFILL = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] Prefill batch.*#new-token: (\d+), #cached-token: (\d+)")
NAME = {"FL": "DeepSeek-V4-Flash", "Q30": "Qwen3-30B-A3B-Instruct-2507", "GR": "Llama-3-70B-Instruct-Gradient-1048k",
        "Q235": "Qwen3-235B-A22B-Instruct-2507-FP8"}


def nil(where):
    return f"{NIL} ({where})"


def r3(x):
    return round(x, 3) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return {"n": len(xs), "median": r3(statistics.median(xs)), "min": r3(min(xs)), "max": r3(max(xs))} if xs else None


def libs(repo):
    for p in (Path(__file__).resolve().parent,):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    sys.dont_write_bytecode = True
    import score_h11 as S  # noqa: E402
    import fair_rescore as F  # noqa: E402
    return S, F


# ---------- streams with their token counts ----------

def load_streams(F, d, kind):
    """Per stream: id, key (request id), cohort, rank, pts [(t, cumulative token)], start, end, done, prompt."""
    out = []
    if kind == "b4":
        for o in F.iter_streams(d / "streams.json"):
            if o.get("instance", "A") != "A":
                continue
            segs = o.get("segments") or []
            rank = segs[0].get("dp_rank") if segs and segs[0].get("dp_rank") is not None else o.get("rank_asked")
            src = o.get("prompt_source") or ""
            out.append({"id": o["stream"], "key": src.split(":", 1)[1] if ":" in src else f"anchor{o['stream']}",
                        "cohort": "long" if o.get("kind") == "traffic" else "anchor", "rank": rank,
                        "pts": sorted((a[1], a[0]) for a in o.get("arrivals") or []),
                        "start": segs[0].get("t_send") if segs else o.get("t_arrival"), "end": o.get("t_end"),
                        "done": bool(o.get("completed")), "prompt": segs[0].get("input_len") if segs else None})
        return out
    p = d / "streams.json"
    if p.exists():
        for o in json.loads(p.read_text()).get("streams", []):
            out.append({"id": "a%s" % o["stream"], "key": f"anchor{o['stream']}", "cohort": "anchor", "rank": o.get("dp_rank"),
                        "pts": sorted((a[1], a[0]) for a in o.get("arrivals") or []), "start": o.get("t_start"),
                        "end": o.get("t_end"), "done": bool(o.get("done")), "prompt": None})
    p = d / "background.jsonl"
    if p.exists():
        starts, ends = {}, {}
        for line in p.open():
            e = json.loads(line)
            if e.get("ev") == "start":
                starts[e["i"]] = e
            elif e.get("ev") == "end":
                ends[e["i"]] = e
        for i, st in starts.items():
            en = ends.get(i)
            out.append({"id": "b%s" % i, "key": st.get("id") or f"b{i}", "cohort": "long", "rank": st.get("dp_rank"),
                        "pts": sorted((c[0] / 1e9, c[1]) for c in (en or {}).get("chunks") or []), "start": st["t_ns"] / 1e9,
                        "end": en["t_ns"] / 1e9 if en else None, "no_end_event": en is None,
                        "done": bool((en or {}).get("success")), "prompt": st.get("prompt_len")})
    return out


def classify(F, s, w):
    """fair_rescore.score_draw's per-stream rule, with the token count before the gap."""
    if s.get("no_end_event") and not (s["start"] is not None and s["start"] > w["hi"]):
        return {"class": "no_per_token_times"}
    ts = [t for t, _ in s["pts"]]
    c, g, a, b, later = F.span_gap(ts, s["start"], s["end"], s["done"], w["lo"], w["hi"])
    rec = {"class": c, "gap_s": g, "t_prev": a, "t_next": b, "later_max_gap_s": later}
    if c == "gap":
        k = ts.index(b)
        rec["tok_prev"] = s["pts"][k - 1][1]
        pre = [ts[j] - ts[j - 1] for j in range(1, k)]
        rec["pre_median_gap_s"] = statistics.median(pre) if pre else None
        if k >= 2 and s["pts"][k - 1][1] > s["pts"][0][1]:
            rec["pre_tpot_s"] = (a - ts[0]) / (s["pts"][k - 1][1] - s["pts"][0][1])
    return rec


# ---------- metrics ----------

def windows(bm, longs, S0, R):
    w = {n: {"ttft": [], "tpot": [], "n": 0} for n in ("before", "during", "after")}
    for s in longs:
        st, en = s["start"], s["end"]
        if st is None:
            continue
        if st >= S0 - BEFORE_S and en is not None and en < S0:
            g = "before"
        elif st < S0 and (en is None or en >= S0) or (S0 <= st and (R is None or st < R)):
            g = "during"
        elif R is not None and st >= R:
            g = "after"
        else:
            continue
        w[g]["n"] += 1
        if not s["done"] or not s["pts"] or en is None:
            continue
        w[g]["ttft"].append(s["pts"][0][0] - st)
        n = s["pts"][-1][1] - s["pts"][0][1]
        if n > 0:
            w[g]["tpot"].append((en - s["pts"][0][0]) / n)
    out = {}
    for g, c in w.items():
        row = {"n": c["n"]}
        for m in ("ttft", "tpot"):
            q = bm.quantiles(c[m])
            row[m] = {"p50_s": r3(q["p50"]), "p99_s": r3(q["p99"] if q["p99"] is not None else q["max"]),
                      "p99_label": q["p99_label"], "n": q["n"]}
        out[g] = row
    return out


def rate_bins(ss, interrupted, S0):
    """{bin: [all tokens, interrupted tokens]}, 1 s bins relative to the stop, from -300 s to the last token."""
    bins = {}
    for s in ss:
        prev = 0
        for t, tok in s["pts"]:
            d, prev = max(0, tok - prev), max(prev, tok)
            k = int((t - S0) // 1)
            if k < -BEFORE_S:
                continue
            b = bins.setdefault(k, [0, 0])
            b[0] += d
            if s["id"] in interrupted:
                b[1] += d
    return bins


def write_rate(path, bins):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_from_stop_s", "all_tok_s", "interrupted_tok_s"])
        for k in range(int(-BEFORE_S), max(bins) + 1) if bins else ():  # no token delivered: header only
            w.writerow([k] + bins.get(k, [0, 0]))
    with path.open() as fh:
        rows = sum(1 for _ in fh) - 1
    return rows


def log_t(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=LOG_TZ).timestamp()


def server_logs(repo, d, kind, lo, hi):
    """The draw's server logs: sglang*.log in the draw folder, else (a B4, B4K or RB draw, whose folder holds none) the
    logs of its lanes (placement.json physical_lane and receiver_wrapper), live or archived per lane start, that span
    part of [lo, hi]."""
    own = sorted(p for p in d.glob("sglang*.log") if p.is_file())
    if own or kind != "b4" or hi is None:
        return own
    pl = json.loads((d / "placement.json").read_text()) if (d / "placement.json").is_file() else {}
    out = []
    for lane in dict.fromkeys(x for x in (pl.get("physical_lane"), pl.get("receiver_wrapper")) if x):
        root = Path((os.environ.get("MENDSET_SERVER_LOGS") or str(repo) + "-lane{lane}/logs").format(lane=lane))
        for p in sorted([*root.glob("sglang*.log"), *root.glob("singlestep_archive/*/sglang*.log")]):
            if p.stat().st_mtime < lo:
                continue
            with open(p, errors="replace") as fh:
                m = next(filter(None, (STAMP.match(ln) for ln in fh)), None)
            if m and log_t(m.group(1)) <= hi:
                out.append(p)
    return out


def prefix_hit(d, paths, S0, R, end, R_all):
    """before: the 300 s before the stop, after: the resume to the draw's last token. new_tokens_stop_to_resume: the
    #new-token sum from the stop to the last resumed token of every interrupted request."""
    acc = {"before": [0, 0], "after": [0, 0]}
    rec = 0
    files = [p.name if p.parent == d else str(p) for p in paths]
    for p in paths:
        with open(p, errors="replace") as fh:
            for ln in fh:
                if "Prefill batch" not in ln:
                    continue
                m = PREFILL.match(ln)
                if not m:
                    continue
                t = log_t(m.group(1))
                g = "before" if S0 - BEFORE_S <= t < S0 else "after" if R is not None and R <= t <= end else None
                if g:
                    acc[g][0] += int(m.group(3))
                    acc[g][1] += int(m.group(2)) + int(m.group(3))
                if R_all is not None and S0 - 1 < t <= R_all:  # whole-second log stamps: the stop's own second counts
                    rec += int(m.group(2))
    out = {g: r3(c / n) if n else nil(f"no Prefill batch line {g} in {', '.join(files) or 'no server log of the draw'}")
           for g, (c, n) in acc.items()}
    out["new_tokens_stop_to_resume"] = rec if paths and R_all is not None else None
    out["files"] = files
    return out


def first_key(d, names, keys):
    for n in names:
        try:
            x = json.loads((d / n).read_text())
        except (OSError, ValueError):
            continue
        for k in keys:
            if isinstance(x, dict) and x.get(k) is not None:
                return x[k], f"{n} {k}"
    return nil(" or ".join(f"{n}" for n in names) + " " + "/".join(keys)), None


def phase(v):
    """A phase value, or the refusal of a negative interval."""
    if not isinstance(v, dict) or not isinstance(v.get("s"), (int, float)):
        return v if isinstance(v, str) else nil("pause_split.json")
    if v["s"] < 0 or v.get("status") == "negative":
        return f"refused (negative interval {v['s']} s)"
    return v["s"]


RULED_OUTCOMES = {  # draws the reader marked INVALID that a decision classified as a counted outcome
    "V18_H12GRLB256KONEMCD8C_01": "crash after the stop: recovered (strict digest gate 160 of 160 on 4 of 4), then the 262144 "
    "pool overflowed, a re-prefill loop, OOM, fail-closed park",
}


def score_draw(S, F, bm, repo, out_root, did, twins):
    kind, d = S.folder_of(repo, did)
    if not kind:
        return {"draw_id": did, "verdict": "QUEUED", "cause": "no draw folder yet"}
    # score_h11 also json-loads the B4 streams.json (up to 961 MB) for its own windows, which this scorer
    # recomputes, so that one read is skipped here
    _js = S.js
    S.js = lambda p: None if kind == "b4" and str(p).endswith("streams.json") else _js(p)
    try:
        base = S.score(repo, bm, did, S.cell_from_folder(kind, d), "score_h12")
    finally:
        S.js = _js
    r = {k: base.get(k) for k in ("draw_id", "cell", "model", "arm", "point", "verdict", "cause", "verdict_line",
                                  "digest_gate", "build", "tree", "pin_srt", "model_id", "prompt_tokens", "draw_dir",
                                  "detection_s", "tokens_recomputed", "tier_hit", "pause_stopped_s", "realized_pool_tokens")}
    if did in RULED_OUTCOMES:  # a crash after the stop is a counted outcome
        r["reader_cause"], r["verdict"], r["cause"] = r.get("cause"), "FAIL", RULED_OUTCOMES[did]
    r["context_at_stop_h11_rule"] = base.get("context_at_stop")
    r["lost_requests_h11_rule"] = base.get("lost_requests")
    load = bool(re.match(r"(AX|LB)", str(base.get("point") or "")))
    r["dataset_kind"] = "load" if load else "synthetic"
    rec = S.js(d / ("cell.json" if kind == "b4" else "draw.json")) or {}
    sub = rec.get("subset") or (rec.get("h11_load") or {}).get("subset")
    pol = ((S.js(Path(sub) if Path(str(sub)).is_absolute() else repo / str(sub)) or {}).get("policy") or {}) if sub else {}
    lo_in = pol.get("min_input", pol.get("min_tokens"))
    r["subset"], r["band"] = sub, next((b for b, e in BAND_LOW if isinstance(lo_in, int) and lo_in >= e), None)
    tsj = S.js(d / "target_stop.json")
    w = F.death_window(tsj) if tsj else None
    if w is None:
        r["status"] = "no target_stop.json death window, the pause is not computed"
        return r
    off = (tsj.get("clock_probe") or {}).get("offset_est_ns")
    S0 = (tsj["death_interval_ns"][0] - off) / 1e9 if off is not None else (w["lo"] + w["hi"]) / 2
    r["stop_clock"] = "death_interval_ns[0] minus clock_probe.offset_est_ns" if off is not None else "middle of the death window"
    ss = load_streams(F, d, kind)
    if not ss:
        r["status"] = "no streams.json and no background.jsonl"
        return r
    anchors = [s for s in ss if s["cohort"] == "anchor"]
    if kind == "b4":
        tp = ((S.js(d / "cell.json") or {}).get("resolved") or {}).get("dp") == 1
    else:
        tp = all(s["rank"] is None for s in anchors) if anchors else base["model"] != "FL"
    stop = w["stop_rank"]
    coh = "long" if load else "anchor"
    per = []
    for s in ss:
        c = classify(F, s, w)
        if c["class"] == "not_in_flight":
            continue
        c.update(id=s["id"], key=s["key"], cohort=s["cohort"], rank=s["rank"], on_stopped=tp or s["rank"] == stop,
                 start=s["start"], end=s["end"], done=s["done"], prompt=s["prompt"],
                 tok_end=s["pts"][-1][1] if s["pts"] else 0)
        per.append(c)
    gaps = [p for p in per if p["class"] == "gap"]
    mine = [p for p in gaps if p["cohort"] == coh and p["on_stopped"]]
    r["tp"], r["stop_rank"], r["pause_cohort"] = tp, stop, coh
    r["pause"] = med([p["gap_s"] for p in mine])
    r["pause_s"] = r["pause"]["median"] if r["pause"] else nil(f"no {coh} request in flight on the stopped rank at the death")
    if not r["pause"]:
        r["refused"] = "no long request in flight on the stopped rank at the stop"
    r["pause_all"] = med([p["gap_s"] for p in gaps])
    r["pause_all_s"] = r["pause_all"]["median"] if r["pause_all"] else nil("no interrupted request")
    r["classes"] = {c: sum(1 for p in per if p["class"] == c) for c in sorted({p["class"] for p in per})}
    r["later_max_gap"] = med([p["later_max_gap_s"] for p in mine])
    R = max((p["t_next"] for p in mine), default=None)
    r["ttft_resumed"] = med([p["t_next"] - S0 for p in mine])
    r["ttft_resumed_s"] = r["ttft_resumed"]["median"] if r["ttft_resumed"] else nil("no resumed request")
    # time lost
    tw = twins.get(did)
    lost = []
    if tw:
        tk = {s["key"]: s for s in load_streams(F, Path(tw), "b4" if (Path(tw) / "summary.json").exists() else "drill")}
        for p in mine:
            t = tk.get(p["key"])
            if t and t["done"] and p["done"] and None not in (t["start"], t["end"], p["start"], p["end"]):
                lost.append((p["end"] - p["start"]) - (t["end"] - t["start"]))
        r["time_lost_rule"] = f"no-fault twin {tw}, {len(lost)} of {len(mine)} requests matched"
    else:
        for p in mine:
            if p["done"] and p.get("pre_tpot_s") and p["end"] is not None:
                lost.append(p["end"] - (p["t_prev"] + (p["tok_end"] - p["tok_prev"]) * p["pre_tpot_s"]))
        r["time_lost_rule"] = "estimate: finish minus (last token before the death + remaining tokens x own pre-death TPOT)"
    r["time_lost"] = med(lost)
    r["time_lost_s"] = (r["time_lost"]["median"] if tw else f"estimate {r['time_lost']['median']}") if r["time_lost"] \
        else nil("no completed stopped-cohort request")
    # context at the stop and the stop token
    anc = [p for p in gaps if p["cohort"] == "anchor" and p["on_stopped"]]
    r["stop_token"] = anc[0]["tok_prev"] if anc else statistics.median(p["tok_prev"] for p in mine) if mine else nil(
        "no stopped request with a gap")  # the anchor's token sets the common stop
    ptoks = base.get("prompt_tokens") if isinstance(base.get("prompt_tokens"), int) and not load else None
    ctx = [(p["prompt"] or ptoks) + p["tok_prev"] for p in mine if p["prompt"] or ptoks]
    r["context_at_stop"] = statistics.median(ctx) if ctx else nil("no stopped request with a prompt length")
    r["sessions_at_stop"] = sum(1 for p in per if p["cohort"] == coh)
    r["lost_requests"] = sum(1 for p in per if p["class"] == "no_token_after_death")
    bad = [p["id"] for p in mine if p["gap_s"] < max(MIN_PAUSE_S, MIN_PAUSE_X * (p.get("pre_median_gap_s") or 0))]
    r["dm11_min_pause"] = {"ok": not bad and bool(mine), "checked": len(mine), "failed": bad,
                           "rule": f"gap >= max({MIN_PAUSE_S} s, {MIN_PAUSE_X} x median gap before the death)"}
    # load windows, rate, prefix hit
    longs = [s for s in ss if s["cohort"] == "long"]
    r["load_windows"] = windows(bm, longs, S0, R) if longs else "not applicable (no load traffic)"
    bins = rate_bins(ss, {p["id"] for p in gaps}, S0)
    rp = out_root / "docs/E39/h12/figdata/rate" / f"{did}.csv"
    r["rate_rows"] = write_rate(rp, bins)
    r["rate_csv"] = str(rp.relative_to(out_root)) if r["rate_rows"] > 0 else "no rows"
    before = [bins.get(k, [0, 0])[0] for k in range(int(-BEFORE_S), 0)]
    if R is not None and bins:
        a0, a1 = int(R - S0 + STEADY[0]), min(int(R - S0 + STEADY[1]), max(bins))
        after = [bins.get(k, [0, 0])[0] for k in range(a0, a1)]
        r["steady_ratio"] = r3(statistics.mean(after) / statistics.mean(before)) if after and sum(before) else nil(
            f"the draw's last token at +{max(bins)} s is before the steady window start +{a0} s after the stop"
            if not after else "no tokens in the 300 s before the stop")
    else:
        r["steady_ratio"] = nil("no resume")
    end = max((t for s in ss for t, _ in s["pts"]), default=None)
    R_all = max((p["t_next"] for p in gaps), default=None)
    r["prefix_hit"] = prefix_hit(d, server_logs(repo, d, kind, S0 - BEFORE_S, end), S0, R, end, R_all)
    rec = r["prefix_hit"]["new_tokens_stop_to_resume"]
    if kind == "drill" and not isinstance(r["tokens_recomputed"], int) and rec is not None:
        r["tokens_recomputed_rule"] = ("sum #new-token of the Prefill batch lines of the draw's server logs from the stop to"
                                       " the last resumed token of every interrupted request, an upper bound (a new request"
                                       f" admitted in that window counts too). Runtime census: {r['tokens_recomputed']}")
        r["tokens_recomputed"] = rec
    # B4K tier
    if base["arm"] == "B4K":
        r["tokens_restored"] = (base.get("tier_hit") or {}).get("restored", nil("hicache_readings.json recovery requests"))
        r["tier_bytes"], _ = first_key(d, ("tier_cleanup.json", "tier_receipt.json"), ("published_bytes", "tier_bytes", "bytes"))
        r["tier_files"], _ = first_key(d, ("tier_cleanup.json", "tier_receipt.json"), ("published_files", "tier_files", "files"))
        r["tier_read_s"], _ = first_key(d, ("tier_receipt.json", "tier_cleanup.json", "hicache_readings.json"),
                                        ("tier_read_s", "read_s", "file_observation_s"))
        r["copy_complete_at_stop"], _ = first_key(d, ("tier_receipt.json", "hicache_readings.json", "summary.json"),
                                                  ("copy_complete_at_stop",))
        r["tier_medium"], _ = first_key(d, ("tier_receipt.json",), ("medium", "root"))
    # phases
    ph = base.get("phases") or {}
    r["phases"] = {"detect": phase(ph.get("detect")), "quiesce": phase(ph.get("quiesce")),
                   "repair": phase(ph.get("communicator_repair")), "rebuild": phase(ph.get("kv_rebuild")),
                   "check": phase(ph.get("digest_gate")), "recapture": phase(ph.get("graph_recapture")),
                   "resume": phase(ph.get("resume"))}
    if kind == "drill":
        iv = {x.get("interval"): x for x in (S.js(d / "pause_split.json") or {}).get("intervals") or []}
        m = re.search(r"t_released_ms=(\d+)", str((iv.get("recapture") or {}).get("to_source")))
        if m and off is not None and mine:
            v = r3(statistics.median(p["t_next"] for p in mine) - (int(m.group(1)) / 1e3 - off / 1e9))
            r["phases"]["resume"] = v if v >= 0 else f"refused (negative interval {v} s)"
            r["resume_rule"] = "graphs released (spare t_released_ms, minus the clock offset) to the median first resumed token"
        # repair: pause_split's "repaired" end is a whole-second stamp, the same rank's grow_done t_ns is the exact end
        rp = iv.get("repair") or {}
        m = re.match(r"(sglang_\w+\.log):\d+: .*tp_rank=(\d+) .*t_destroyed_ms=(\d+)", str(rp.get("from_source")))
        b = rp.get("bounds_ms") or []
        if m and len(b) == 2 and (d / m.group(1)).is_file():
            pat = re.compile(rf"phase=grow_done role=\S+ tp_rank={m.group(2)} .*?t_ns=(\d+)")
            with open(d / m.group(1), errors="replace") as fh:
                g = [int(x.group(1)) for x in map(pat.search, fh) if x]
            v = r3(g[0] / 1e9 - int(m.group(3)) / 1e3) if len(g) == 1 else None
            if v is not None and b[0] / 1e3 - 1e-3 <= v <= b[1] / 1e3 + 1e-3:  # inside the whole-second bounds
                r["phases"]["repair"] = v if v >= 0 else f"refused (negative interval {v} s)"
                r["repair_rule"] = (f"{m.group(1)} tp_rank {m.group(2)}: phase=grow_done t_ns minus t_destroyed_ms, inside "
                                    f"pause_split.json repair bounds_ms {b}")
                rb = iv.get("rebuild") or {}
                if rb.get("from") == "repaired" and isinstance(rb.get("ms"), (int, float)) and isinstance(rp.get("ms"), (int, float)):
                    w = r3((rp["ms"] + rb["ms"]) / 1e3 - v)  # rebuild starts at the exact repair end, repair plus rebuild kept
                    r["phases"]["rebuild"] = w if w >= 0 else f"refused (negative interval {w} s)"
                    r["rebuild_rule"] = "pause_split.json repair plus rebuild ms minus the exact repair"
            else:
                r["repair_rule"] = f"pause_split.json repair kept: {len(g)} grow_done line(s), value {v}, bounds_ms {b}"
    else:
        for k in ("quiesce", "repair", "rebuild", "check", "recapture", "resume"):
            r["phases"][k] = "not applicable (no parity rebuild)"
        r["baseline_phases"] = {k: v for k, v in ph.items() if isinstance(v, dict)}
    r["streams"] = [{k: r3(v) for k, v in p.items() if k not in ("start", "end")} for p in per]
    r["status"] = "computed"
    return r


def nf_rows(repo, pat):
    out = []
    for p in sorted(repo.glob(pat)):
        rc = json.loads(p.read_text())
        rt = rc.get("ratios_m_over_c0") or rc.get("ratios") or {}
        out.append({"pair": rc.get("pair", p.parent.name), "band": rc.get("band"), "receipt": str(p.relative_to(repo)), "valid": rc.get("valid"),
                    "target": rc.get("target"), "nofault_out_ratio": r3(rt.get("output_tok_per_s")),
                    "nofault_tpot50_ratio": r3(rt.get("tpot_p50_s")), "nofault_ttft50_ratio": r3(rt.get("ttft_p50_s")),
                    "ratios": rt, "sides": {k: (v or {}).get("load") for k, v in rc.items()
                                            if isinstance(v, dict) and "load" in v}})
    return out


# ---------- grid ----------

def case_of(r, g, may_match=True):
    """The grid identity of a scored draw: from its grid row, else from its records."""
    if g:
        return {k: g[k] for k in ("model", "dataset", "band", "prompt_tokens", "level", "arm", "stop")}
    pt = str(r.get("point") or "")
    m = re.match(r"(AX|LB)(?:1M|512K?|256K?)?([LMH]?)", pt)  # points carry the band: AX1ML, LB512KM, LB256H
    ds = {"AX": "AgentX", "LB": "LongBench v2"}[m.group(1)] if m else "synthetic"
    lvl = {"L": "low", "M": "medium", "H": "high", "": "one"}[m.group(2)] if m else "none"
    sy = re.fullmatch(r"SY(?:1M|512K?|256K?)([LM])", pt)  # busy-rank synthetic low and medium, "none" is high
    if sy:
        lvl = {"L": "low", "M": "medium"}[sy.group(1)]
    ctx = r.get("prompt_tokens") if not m else None
    band = r.get("band")
    if isinstance(ctx, int):
        band = min((("1M", 1048576), ("512K", 524288), ("256K", 262144), ("128K", 131072), ("64K", 65536), ("32K", 32768)),
                   key=lambda b: abs(b[1] - ctx))[0]
    return {"model": NAME.get(r.get("model"), r.get("model")), "dataset": ds, "band": band, "prompt_tokens": ctx,
            "level": lvl, "arm": r.get("arm"), "stop": None if may_match else "older campaign form (its own stop)"}


def fill(grid_rows, cols, r, score_file, may_match):
    row = next((g for g in grid_rows if g["draw_id"] == r["draw_id"]), None)
    c = case_of(r, row, may_match)
    if row is None:
        keys = ("model", "dataset", "band", "level", "arm") + (("prompt_tokens",) if c["dataset"] == "synthetic" else ())
        # an INVALID draw (harness, not an outcome) never takes the planned row of the first valid draw
        if may_match and all(c[k] is not None for k in keys) and "INVALID" not in str(r.get("cause")):
            row = next((g for g in grid_rows if g["status"] == "PLANNED" and all(str(g[k]) == str(c[k]) for k in keys)), None)
    if row is None:
        row = dict.fromkeys(cols, "")
        row.update({k: v for k, v in c.items() if v is not None})
        # a repeat of a case whose planned row is taken keeps that row's identity, so it lands in the same case
        twin = next((g for g in grid_rows if g["draw_id"] and g["reason"] and not g["reason"].startswith("no planned row")
                     and all(str(g[k]) == str(c[k]) for k in ("model", "dataset", "band", "level", "arm"))), None)
        if twin and c["dataset"] != "synthetic":
            row.update({k: twin[k] for k in ("layout", "prompt_tokens", "sessions_at_stop", "stop") if k in twin})
        row["reason"] = "no planned row matched, added by score_h12.py"
        grid_rows.append(row)
    r["case"] = {k: row.get(k, "") for k in ("model", "dataset", "band", "prompt_tokens", "level", "arm", "stop")}
    lw = r.get("load_windows") if isinstance(r.get("load_windows"), dict) else {}

    def q(win, m, p):
        w = lw.get(win) or {}
        x = w.get(m) or {}
        v = x.get(p, "")
        return f"none ({w.get('n', 0)} long requests in the {win} window, {x.get('n', 0)} with a {m.upper()})" if v is None else v
    ph = r.get("phases") or {}
    row.update(draw_id=r["draw_id"], verdict=r.get("verdict", ""), score_file=score_file,
               status="REUSED" if row.get("status") == "REUSED" else "DONE")
    if r.get("build"):
        row["build"] = str(r["build"]).replace("sglang-up-", "").replace("-fs1", "")
    if r.get("status") != "computed":
        row["reason"] = (row.get("reason") or "") + f". Score: {r.get('status') or r.get('cause')}"
        return row
    row.update(sessions_at_stop=r["sessions_at_stop"], stop_token=r["stop_token"], pause_s=r["pause_s"],
               pause_all_s=r["pause_all_s"], time_lost_s=r["time_lost_s"], ttft_resumed_s=r["ttft_resumed_s"],
               load_ttft_p50_before=q("before", "ttft", "p50_s"), load_ttft_p50_after=q("after", "ttft", "p50_s"),
               load_ttft_p99_before=q("before", "ttft", "p99_s"), load_ttft_p99_after=q("after", "ttft", "p99_s"),
               load_tpot_p50_before=q("before", "tpot", "p50_s"), load_tpot_p50_after=q("after", "tpot", "p50_s"),
               load_tpot_p99_before=q("before", "tpot", "p99_s"), load_tpot_p99_after=q("after", "tpot", "p99_s"),
               tokens_recomputed=(f"{r['tokens_recomputed']} (upper bound)" if r.get("tokens_recomputed_rule")
                                  else r.get("tokens_recomputed")), tokens_restored=r.get("tokens_restored", ""),
               tier_bytes=r.get("tier_bytes", ""), tier_read_s=r.get("tier_read_s", ""),
               copy_complete_at_stop=r.get("copy_complete_at_stop", ""), tier_medium=r.get("tier_medium", ""),
               prefix_hit_before=r["prefix_hit"]["before"], prefix_hit_after=r["prefix_hit"]["after"],
               steady_ratio=r["steady_ratio"], lost_requests=r["lost_requests"], detect_s=r.get("detection_s"),
               rate_csv=r["rate_csv"], **{f"phase_{k}_s": v for k, v in ph.items()})
    if r.get("refused") and "refused:" not in (row.get("reason") or ""):
        row["reason"] = (row.get("reason") or "") + f". Draw refused: {r['refused']}"
    if row.get("dataset") == "synthetic" and row.get("status") == "REUSED":
        row["reason"] = re.sub(r" context_at_stop \S+ \(this scorer\)\.", "", row.get("reason") or "") + \
            f" context_at_stop {r['context_at_stop']} (this scorer)."
    return row


def fill_nf(grid_rows, cols, n, score_file):
    """Fill the protected row of a pair with its ratios and the control row with its id, matched by the pair name
    (<model>.<AX|LB>[band]<L|M|H|ONE>.NF.<arm>) and the band, else a new row."""
    m = re.match(r"([A-Z0-9]+)\.(AX|LB)(1M|512K?|256K?)?([LMH]?)(?:ONE)?\.NF\.([A-Z0-9]+)", n["pair"])
    band = n.get("band") or (m and m.group(3) and m.group(3).rstrip("K") + ("" if m.group(3) == "1M" else "K"))
    arm = ("B4K" if m.group(5).startswith("B4K") else "M-C") if m else "M-C"
    model = NAME.get(m.group(1), m.group(1)) if m else ""
    ds = {"AX": "AgentX", "LB": "LongBench v2"}[m.group(2)] if m else ""
    lvl = {"L": "low", "M": "medium", "H": "high", "": "one"}[m.group(4)] if m else ""
    for side in ("no-fault", "control"):
        row = next((g for g in grid_rows if g["draw_id"] == n["pair"] and g["arm"] == f"{arm} {side}"), None)
        if row is None and m and band:
            row = next((g for g in grid_rows if g["status"] == "PLANNED" and g["arm"] == f"{arm} {side}" and g["model"] == model
                        and g["dataset"] == ds and g["band"] == band and g["level"] == lvl), None)
        if row is None:
            row = dict.fromkeys(cols, "")
            row.update(model=model, dataset=ds, level=lvl, arm=f"{arm} {side}", stop="no fault",
                       reason="no planned row matched (no band in the receipt), added by score_h12.py")
            grid_rows.append(row)
        row.update(draw_id=n["pair"], verdict="valid" if n["valid"] else "invalid", status="DONE", score_file=score_file)
        n.setdefault("case", {k: row.get(k, "") for k in ("model", "dataset", "band", "level", "arm")})
        if side == "no-fault":
            row.update(nofault_out_ratio=n["nofault_out_ratio"], nofault_tpot50_ratio=n["nofault_tpot50_ratio"],
                       nofault_ttft50_ratio=n["nofault_ttft50_ratio"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(CODE))
    ap.add_argument("--out", help="output root, default the repo")
    ap.add_argument("--grid", default=None, help="grid CSV to fill, default <out>/results/e39_h12_grid.csv")
    ap.add_argument("--glob", default="*H12*")
    ap.add_argument("--draw", nargs="*", default=[])
    ap.add_argument("--only-draws", action="store_true")
    ap.add_argument("--twin", nargs="*", default=[], help="DRAW_ID=TWIN_DIR, a no-fault run of the same workload")
    ap.add_argument("--nf", default="logs/E39/h12/nf/*/receipt.json")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    out = Path(a.out).resolve() if a.out else repo
    S, F = libs(repo)
    F.selftest()
    bm = S.load_b4_metrics(repo)
    gpath = Path(a.grid) if a.grid else out / "results/e39_h12_grid.csv"
    with gpath.open(newline="") as fh:
        rd = csv.DictReader(fh)
        cols, grid = rd.fieldnames, list(rd)
    ids = list(a.draw)
    if not a.only_draws:
        ids += [g["draw_id"] for g in grid if g["draw_id"] and g["status"] in ("REUSED", "DONE") and g["stop"] != "no fault"]
        for root, pre in (("logs/E39/h5", "drill_"), ("logs/E39/h8/b4", "draw_")):
            # a draw still running has no end marker yet, it is scored on the next pass
            ids += [p.name[len(pre):] for p in sorted((repo / root).glob(pre + a.glob)) if p.is_dir()
                    and ((p / "draw.DONE").exists() or (p / "final_verdict.txt").exists())
                    and not re.search(r"NF(M|C0)", p.name)]  # a no-fault spare arm is half of a pair (--nf), not a fault draw
    ids = list(dict.fromkeys(ids))
    twins = dict(t.split("=", 1) for t in a.twin)
    sf = "docs/E39/h12/score_h12.json"
    rows = []
    for i in ids:
        sys.stderr.write(f"scoring {i}\n")
        rows.append(score_draw(S, F, bm, repo, out, i, twins))
    nf = nf_rows(repo, a.nf)
    for r in rows:
        if r.get("verdict") != "QUEUED":
            fill(grid, cols, r, sf, fnmatch.fnmatch(r["draw_id"], a.glob))  # an older draw never takes a planned row
    for n in nf:
        fill_nf(grid, cols, n, sf)
    counts = {}
    for r in rows:
        counts[r.get("verdict")] = counts.get(r.get("verdict"), 0) + 1
    gen = datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S %Z")
    res = {"schema": "e39.h12.score.v1", "generated": gen, "rule": __doc__.split("Rules, the same for every arm:")[1].split(
        "Writes under")[0].strip(), "counts": counts, "rows": rows, "nofault_pairs": nf}
    (out / "docs/E39/h12").mkdir(parents=True, exist_ok=True)
    (out / sf).write_text(json.dumps(res, indent=1, default=str) + "\n")
    with gpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(grid)
    empty = [r["draw_id"] for r in rows if r.get("status") == "computed" and r.get("rate_csv") == "no rows"]
    bad = [ch for ch in (";", "\u2014") if ch in gpath.read_text()]
    print(f"{out / sf} rows={len(rows)} nf={len(nf)} " + " ".join(f"{k}={v}" for k, v in counts.items())
          + f" rate_without_rows={empty} grid_forbidden={bad}")
    return 1 if empty or bad else 0


if __name__ == "__main__":
    sys.exit(main())
