#!/usr/bin/env python3
"""B4MX: the per-request print of one mixed-stop B4, B4K or RB draw, a copy of the B4FMX print
with two changes: hicache_readings.json is read when the arm
wrote it (B4K), else the recomputed count is the receiver's own count from the client ledger (the B segment's input
length minus its cached tokens, server meta_info), and the digest text names the arm.

Usage: b4mx_print.py <draw folder>   (prints the JSON record)
"""
import json
from pathlib import Path
import re
import sys

PREFILL_RE = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),.*"
                        r"#queue-req: (\d+), #pending-token: (\d+)")
BAND = (0.5, 1.5)
OOM_RE = re.compile(r"out of memory|OutOfMemory|\bOOM\b", re.I)


def rank_tag(cell, rank):
    return re.compile(r"\bTP0\b" if cell["resolved"]["dp"] == 1 else r"\bDP%d\b" % rank)


def failed_log(draw, lane, stop_s):
    """The active lane's log archived at its restart: the smallest archive epoch at or after the stop."""
    logs = []
    for p in (Path(draw) / "server_logs").glob(lane + "_*_sglang_active_X*.log"):
        m = re.fullmatch(re.escape(lane) + r"_(\d+)_sglang_active_X.*\.log", p.name)
        if m and int(m.group(1)) >= int(stop_s):
            logs.append((int(m.group(1)), p))
    return min(logs)[1] if logs else None


def chain(log, tag, prompt):
    """The chunk chain of a request of `prompt` tokens in the failed log. SGLang logs a
    Prefill batch line after the chunk's forward, its pending count is the waiting queue plus the chunked request's
    remaining tokens, so a chain line must have one new sequence and an empty queue. The chain starts on a line with
    prompt - pending - new == cached and goes on while each next line of the rank takes exactly its new tokens off the
    pending count. Any other prefill line of the rank ends it. Returns the chain only when it is the last prefill work of
    the rank in the log and unfinished (pending > 0), else None."""
    cur, last = None, None
    with open(log, errors="replace") as f:
        for line in f:
            m = PREFILL_RE.search(line) if "Prefill batch" in line else None
            if not m or not tag.search(line):
                continue
            seq, new, cached, queue, pending = map(int, m.groups())
            iso = seq == 1 and queue == 0
            if cur and iso and pending == cur["pending"] - new:
                cur.update(chunks=cur["chunks"] + 1, pending=pending, last_new=new)
            elif iso and pending > 0 and prompt - pending - new == cached:
                cur = {"cached_at_start": cached, "chunks": 1, "pending": pending, "last_new": new}
            else:
                cur = None
            last = cur
    if not last or last["pending"] <= 0:
        return None
    done = prompt - last["pending"]
    return dict(last, committed_logged=done, committed_chunks=last["chunks"],
                note="the last logged chunk had finished its forward, the next chunk from %d is unknown" % done)


def oom_lines(paths):
    out = {}
    for p in paths:
        with open(p, errors="replace") as f:
            n = sum(1 for line in f if OOM_RE.search(line))
        if n:
            out[p.name] = n
    return out


def main(draw):
    d = Path(draw)
    led = json.loads((d / "streams.json").read_text())
    cell = json.loads((d / "cell.json").read_text())
    stop = json.loads((d / "target_stop.json").read_text())
    place = json.loads((d / "placement.json").read_text())
    hc = json.loads((d / "hicache_readings.json").read_text()) if (d / "hicache_readings.json").is_file() else {}
    arm = cell.get("method")
    fire = json.loads((d / "mixed_fire.json").read_text()) if (d / "mixed_fire.json").exists() else None
    stop_s = (stop["death_interval_ns"][0] - stop["clock_probe"]["offset_est_ns"]) / 1e9
    lane, recv = place["physical_lane"], place["receiver_wrapper"]
    flog = failed_log(d, lane, stop_s)
    rlog = d / "server_logs" / (recv + "_sglang_active_X.log")  # the receiver's current instance (never an archive)
    rows_hc = {(r["stream"], r["segment"]): r for r in hc.get("requests", [])}
    reqs = []
    for s in led["streams"]:
        segs = s.get("segments") or []
        ai = [i for i, g in enumerate(segs) if g.get("role") == "A"]
        if s.get("instance", "A") != "A" or not ai:
            continue
        a = segs[ai[0]]
        if a.get("t_send") is None or a["t_send"] >= stop_s or a.get("outcome") == "complete":
            continue  # not in flight on the active instance at the stop
        bi = [i for i, g in enumerate(segs) if g.get("role") == "B"]
        b = segs[bi[0]] if bi else {}
        prompt = len(s.get("prompt_ids") or [])
        phase = "prefill" if not a.get("n") else "decode"
        row = {"stream": s["stream"], "kind": s.get("kind"), "rank": s.get("rank_asked"), "prompt_tokens": prompt,
               "long": prompt >= cell.get("long_min_tokens", 1 << 62), "phase_at_stop": phase,
               "tokens_on_active": a.get("n") or 0, "rerouted": bool(bi)}
        if phase == "decode":
            row["committed_at_stop"] = prompt + (a.get("n") or 0)
            row["committed_source"] = "prompt plus every token the client received from the active instance (all computed before its death)"
        else:
            rank = s.get("rank_asked")
            ch = chain(flog, rank_tag(cell, rank), prompt) if flog and (cell["resolved"]["dp"] == 1 or isinstance(rank, int)) else None
            row["committed_at_stop"] = ch["committed_logged"] if ch else None
            row["prefill_chain"] = ch
            row["committed_source"] = ("the last chunk line of the unfinished isolated chain in %s" % flog.name if ch
                                       else "no unfinished isolated chunk chain of this request in the failed log")
        h = (rows_hc.get((s["stream"], bi[0])) or {}) if bi else {}
        for k in ("status", "tokens_restored", "tokens_recomputed", "tokens_cached_device", "tokens_cached_host",
                  "replay_input_tokens"):
            row[k] = h.get(k)
        row["recompute_source"] = "hicache_readings.json" if h else None
        if not h and bi and isinstance(b.get("input_len"), int) and isinstance(b.get("cached_tokens"), int):
            # B4 and RB: no tier, the receiver recomputes every replayed token it did not find in its own cache
            row.update(status="measured", replay_input_tokens=b["input_len"], tokens_cached_device=b["cached_tokens"],
                       tokens_restored=0, tokens_recomputed=b["input_len"] - b["cached_tokens"],
                       recompute_source="streams.json B segment input_len minus cached_tokens (receiver meta_info)")
        b_sent = b.get("t_request_sent") or b.get("t_send")
        row["receiver_ttft_s"] = round(b["t_first"] - b_sent, 3) if b.get("t_first") and b_sent else None
        if phase == "prefill":
            row["client_ttft_s"] = round(b["t_first"] - a["t_send"], 3) if b.get("t_first") else None
            row["ttft_note"] = "from the client send to the active instance to the first token from the receiver"
        else:
            row["pause_s"] = round(b["t_first"] - a["t_last"], 3) if b.get("t_first") and a.get("t_last") else None
            row["pause_note"] = "the receiver's first token minus the last token from the active instance (client clock)"
            # a decode stream that waited behind the long chunked prefill has an old last token: this part is the stop's
            row["from_stop_s"] = round(b["t_first"] - stop_s, 3) if b.get("t_first") else None
        row["resumed"] = bool(bi) and bool(s.get("completed")) and s.get("prefix_violations", 0) == 0
        row["digest_gate"] = "none: %s has no digest gate, the client checks positions and the token prefix" % arm
        reqs.append(row)
    named = next((r for r in reqs if fire and r["stream"] == fire.get("stream")), None)
    target = (cell.get("mixed") or {}).get("committed_tokens")
    band = [BAND[0] * target, BAND[1] * target] if target else None
    got = named.get("committed_at_stop") if named else None
    near = bool(band and got and band[0] <= got <= band[1])
    have = [p for p in (flog, rlog) if p and p.is_file()]
    oom = oom_lines(have)
    landed = bool(len(have) == 2 and named and named["phase_at_stop"] == "prefill" and named["long"] and near
                  and any(r["phase_at_stop"] == "decode" for r in reqs if r is not named))
    miss = ("stop missed the band: committed %d, band %d to %d around the target %d" % (got, band[0], band[1], target)
            if band and got and not near else None)
    if len(have) < 2:
        verdict = "LOGS_MISSING"
    elif oom:
        verdict = "OUT_OF_MEMORY"
    elif not landed:
        verdict = "MIXED_MISSED"
    elif not all(r["resumed"] for r in reqs):
        verdict = "NOT_RESUMED"
    else:
        verdict = "MIXED_RESUMED"
    parts = []
    for r in reqs:
        x = "s%d %s %s committed %s restored %s recomputed %s" % (
            r["stream"], r["kind"], r["phase_at_stop"], r["committed_at_stop"], r["tokens_restored"], r["tokens_recomputed"])
        x += (" ttft %s s" % r["client_ttft_s"]) if r["phase_at_stop"] == "prefill" else (
            " pause %s s (%s s from the stop)" % (r["pause_s"], r["from_stop_s"]))
        parts.append(x + (" resumed" if r["resumed"] else " NOT resumed"))
    return {"schema": "e39.b4mx.mixed_readings.v1", "draw": d.name, "arm": arm, "selector": (cell.get("mixed") or {}).get("selector"),
            "verdict": verdict, "case_landed": landed, "target_committed_tokens": target, "committed_band": band,
            "landed_near_target": near, "miss_reason": miss, "named_stream": fire.get("stream") if fire else None,
            "fire": fire, "stop_login_s": stop_s, "failed_log": flog.name if flog else None,
            "receiver_log": rlog.name if rlog.is_file() else None, "oom_lines": oom,
            "oom_scan": "server log text of the failed and the receiver's current instance only", "requests": reqs,
            "cohort": len(reqs), "decode_requests": sum(r["phase_at_stop"] == "decode" for r in reqs),
            "line": " | ".join(([miss] if miss else []) + parts)}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
