#!/usr/bin/env python3
"""B4 readings from client token times. Missing evidence stays null."""
import math
import statistics

COHORTS = ("before", "in_flight", "pause", "after", "tail")


def quantiles(values):
    xs = sorted(x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x))
    def q(p):
        return xs[max(0, math.ceil(p * len(xs)) - 1)] if xs else None
    return {"n": len(xs), "p50": q(.5), "p90": q(.9), "p99": q(.99) if len(xs) >= 100 else None,
            "max": max(xs) if xs else None, "mean": statistics.mean(xs) if xs else None,
            "median": statistics.median(xs) if xs else None,
            "p99_label": "p99" if len(xs) >= 100 else f"max ({len(xs)})"}


def stream_pause(s, stop):
    before = [a for a in s.get("arrivals", []) if a[1] <= stop]
    segments = s.get("segments", [])
    # A later decode hiccup is not the fault pause. First token on the migration
    # segment follows the exact prefix received from original A.
    first = [g["t_first"] for g in segments if g.get("role") == "B" and g.get("t_first") is not None]
    end = min(first) if first else None
    return {"stream": s["stream"], "rank": s["rank_asked"],
            "last_before": before[-1][1] if before else None, "first_after": end,
            "client_pause_s": end - before[-1][1] if before and end is not None else None,
            "stop_to_resume_s": end - stop if end is not None else None}


def delivered(streams, lo, hi):
    total = 0
    for s in streams:
        prev = 0
        for n, t, _ in s.get("arrivals", []):
            if lo <= t < hi:
                total += max(0, n - prev)
            prev = n
    return total


def decode_windows(s, stop):
    """The 100-token windows, with no interpolation of batched frames."""
    arrivals = s.get("arrivals", [])
    t = {n: stamp for n, stamp, _ in arrivals}
    before = [n for n, stamp, _ in arrivals if stamp <= stop]
    migration = {i for i, g in enumerate(s.get("segments", [])) if g.get("role") == "B"}
    after = [n for n, _, i in arrivals if i in migration]
    if not before or not after:
        return None
    p, q = before[-1], after[0]
    if not all(i in t for i in (p - 99, p, q, q + 99)):
        return None
    pre, post = (t[p] - t[p - 99]) / 99, (t[q + 99] - t[q]) / 99
    if pre <= 0 or post <= 0:
        return None
    return {"stream": s["stream"], "before_tpot_s": pre, "after_tpot_s": post,
            "before_tok_s": 1 / pre, "after_tok_s": 1 / post, "transient_ratio": pre / post}


def read(ledger, stop):
    S = stop["login_t_send_ns"] / 1e9
    cell = ledger.get("cell", {})
    all_streams = [s for s in ledger.get("streams", []) if s.get("instance", "A") == "A"]
    rows = [s for s in all_streams if s.get("kind") == "traffic"] if cell.get("workload") in ("sharegpt", "agentx") else all_streams
    interrupted = [s for s in all_streams if any(g.get("role") == "B" for g in s.get("segments", []))]
    affected = [s for s in all_streams if s in interrupted or any(
        g.get("role") == "A" and g.get("t_send", float("inf")) <= S
        and (s.get("t_end") is None or s["t_end"] >= S) for g in s.get("segments", []))]
    pause_rows = [stream_pause(s, S) for s in interrupted]
    # The instance resume clock is independent of whether a cohort has 0 samples.
    firsts = [p["first_after"] for p in pause_rows if p["first_after"] is not None]
    resume = min(firsts) if firsts else None
    anchors = [s for s in all_streams if s.get("kind") == "anchor"]
    selected = {s["stream"] for s in anchors or rows}
    pauses = [p for p in pause_rows if p["stream"] in selected]
    tp = cell.get("resolved", {}).get("dp") == 1
    victim = stop.get("tp_rank")
    stopped = [p["client_pause_s"] for p in pauses if tp or p["rank"] == victim]
    survivors = [p["client_pause_s"] for p in pauses if not tp and p["rank"] != victim]
    windows = {name: {"n": 0, "lost": 0, "ttft_samples_s": [], "tpot_samples_s": []} for name in COHORTS}
    for s in rows:
        segs, arr = s.get("segments", []), s.get("arrivals", [])
        if not segs:
            continue
        start, end = segs[0]["t_send"], s.get("t_end") or ledger.get("t_cut") or float("inf")
        group = ("before" if end < S else "in_flight") if start < S else (
            "pause" if resume is None or start < resume else "after" if start < resume + 120 else "tail")
        w = windows[group]
        w["n"] += 1
        w["lost"] += not bool(s.get("completed"))
        # Lost and partial requests have counts but never silently enter latency percentiles.
        if not s.get("completed") or not arr:
            continue
        first = arr[0][1]
        w["ttft_samples_s"].append(first - start)
        if s["tokens"] > 1:
            w["tpot_samples_s"].append((end - first) / (s["tokens"] - 1))
    for w in windows.values():
        w["ttft_s"] = quantiles(w["ttft_samples_s"])
        w["tpot_s"] = quantiles(w["tpot_samples_s"])
    # Full window coverage is required. Short fixtures and censored runs cannot
    # claim a 120-second post-recovery throughput reading.
    end = (ledger.get("arrivals_end") or {}).get("t")
    start = ledger.get("t_start")
    before = delivered(rows, S - 60, S) / 60 if start is not None and start <= S - 60 else None
    after = delivered(rows, resume, resume + 120) / 120 if resume is not None and end is not None and end >= resume + 120 else None
    decode = [w for s in rows for w in [decode_windows(s, S)] if w is not None]
    ratio = after / before if before and after is not None else None
    scope = "aggregate_output_60s_before_120s_after"
    if cell.get("workload") == "fixed":
        before = statistics.median(w["before_tok_s"] for w in decode) if decode else None
        after = statistics.median(w["after_tok_s"] for w in decode) if decode else None
        ratio = statistics.median(w["transient_ratio"] for w in decode) if decode else None
        scope = "median_per_stream_100_tokens_before_and_after"
    migrations = [g for s in all_streams for g in s.get("segments", []) if g.get("role") == "B" and g.get("t_request_sent")]
    measured = [g["prompt_tokens_server"] - g["cached_tokens"] for g in migrations
                if type(g.get("prompt_tokens_server")) is int and type(g.get("cached_tokens")) is int
                and 0 <= g["cached_tokens"] <= g["prompt_tokens_server"]]
    unknown = len(migrations) - len(measured)
    result = {"clock": "last_client_token_before_stop_to_first_migration_token", "pause_split": "all_TP_streams" if tp else "DP_rank",
            "pause_stopped_s": quantiles(stopped), "pause_survivors_s": quantiles(survivors), "pause_streams": pauses,
            "pause_cohort": "anchors" if anchors else "workload", "all_interrupted_pause_streams": pause_rows,
            "server_stop_to_first_s": resume - S if resume is not None else None,
            "t_resume": resume, "cohorts": windows, "thr_before_tok_s": before, "thr_after_tok_s": after,
            "thr_after_ratio": ratio, "throughput_window": scope, "decode_windows": decode,
            "decode_before_tpot_s": quantiles([w["before_tpot_s"] for w in decode]),
            "decode_after_tpot_s": quantiles([w["after_tpot_s"] for w in decode]),
            "lost_requests": sum(not bool(s.get("completed")) for s in rows),
            "tokens_recomputed": sum(measured) if unknown == 0 else None,
            "tokens_recomputed_known": sum(measured), "recompute_unknown_requests": unknown,
            "recompute_source": "receiver server prompt_tokens minus cached_tokens, migration segments only",
            "replay_input_tokens": sum(g["input_len"] for g in migrations),
            "anchor_losses": sum(not bool(s.get("completed")) for s in anchors),
            "recovered": bool(affected) and all(s.get("completed") for s in affected)}
    if cell.get("method") in ("B4K", "B4F"):
        from b4f_reader import read as read_tier  # B4K cells keep b4k_reader through b4f_reader's dispatch
        tier = read_tier(ledger)
        result.update(hicache=tier, tokens_recomputed=tier["tokens_recomputed"],
                      tokens_recomputed_known=tier["tokens_recomputed_known"],
                      recompute_unknown_requests=tier["missing_requests"],
                      recompute_source="receiver request ID and native HiCache per-request cache breakdown")
        for name in ("tokens_restored", "tokens_cached_device", "tokens_cached_host", "recomputed_page_tokens",
                     "page_boundary_tokens", "missing_publication_pages", "incomplete_write_pages", "file_observation_s"):
            result[name] = tier[name]
        result["tier_outcome"] = tier["tier_outcome"]
    return result


def validate_router(led, stop):
    bad = []
    S = stop["login_t_send_ns"] / 1e9
    recv = [r.get("url") for r in led.get("receivers", [])]
    # RB (RS restarted on the same node): the one receiver is the restarted A, at A's URL by design.
    rb = led.get("cell", {}).get("method") == "RS" and led.get("cell", {}).get("rs", {}).get("restart") == "same_node"
    if len(recv) != 1 or (recv[0] == led.get("url")) != rb or led.get("b_load_ranks") or led.get("b_prewarm_on"):
        bad.append("the router needs exactly one idle receiver")
    if led.get("router_error") or led.get("worker_errors"):
        bad.append("router or workload error: " + str(led.get("router_error") or led.get("worker_errors")))
    events = led.get("router_events", [])
    moved = [e for e in events if e.get("event") == "receiver"]
    if len(moved) != 1 or moved[0].get("stop_send_ns") != stop["login_t_send_ns"] or moved[0]["t"] < S:
        bad.append("no unique router transition for this stamped stop")
    restart = [e for e in events if e.get("event") == "restarted_A"]
    for s in led.get("streams", []):
        for g in s.get("segments", []):
            role, t = g.get("role"), g.get("t_send", 0)
            if role in ("B", "B_new") and (not moved or t < moved[0]["t"] or g.get("url") not in recv):
                bad.append(f"stream {s['stream']} reached a receiver before the router stop")
            if role == "A_restart" and (not restart or t < restart[0]["t_first"] or g.get("url") != led.get("url")):
                bad.append(f"stream {s['stream']} used restarted A without a first-token proof")
            if role == "A" and moved and t > moved[0]["t"]:
                bad.append(f"stream {s['stream']} reached old A after the router stop")
    if led.get("cell", {}).get("method") == "RS":
        from rs_runtime import validate
        bad.extend(validate(led, stop))
    return bad
