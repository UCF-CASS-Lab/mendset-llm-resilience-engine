#!/usr/bin/env python3
"""Summary of one baseline or our-method draw: the client ledger
(migrate_client.py streams.json) read against the stop record (harness/lib/kill_stamp.py target_stop.json).
Offline, read only.

  valid       the EXPERIMENT happened:
  recovered   every A stream then completed with intact positions. A stream that never recovers is a FAILED recovery
              (recovered false), never an invalid experiment: it is not required to have an arrival after U.
Usage: baseline_summary.py --streams DIR/streams.json --stop DIR/target_stop.json --at-token K --arm b4|b1r_resident|ours
       --out DIR/summary.json [--headroom H] [--expect-starttime T] [--outcome DIR/outcome.json]
       [--target-source stub|coordinator] [--max-window-s 5]
"""
import argparse
from pathlib import Path
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
INTERRUPTED = ("stall", "no_first_token", "conn_closed", "conn_error", "error_event", "early_end", "http_status")


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "min": round(min(xs), 4), "median": round(statistics.median(xs), 4),
            "max": round(max(xs), 4)}


def rate(arr):
    if len(arr) < 2 or arr[-1][1] <= arr[0][1]:
        return None
    return round((arr[-1][0] - arr[0][0]) / (arr[-1][1] - arr[0][1]), 3)


def largest_gap(arr):
    gaps = [(arr[k][1] - arr[k - 1][1], k) for k in range(1, len(arr))]
    return max(gaps) if gaps else None


def death_upper(stop):
    di, ob = stop.get("death_interval_ns"), stop.get("offset_bounds_from_kill_ns")
    if not (isinstance(di, list) and len(di) == 2 and isinstance(ob, list) and len(ob) == 2):
        return None
    return (di[1] - ob[0]) / 1e9


def per_stream(s, S, U, t_cut):
    arr = sorted(s["arrivals"], key=lambda a: a[1])
    before = [a for a in arr if a[1] <= S]
    out = {"stream": s["stream"], "rank_asked": s["rank_asked"], "tokens": s["tokens"], "max_new": s["max_new"],
           "completed": s.get("completed"), "positions_ok": s.get("positions_ok"), "error": s.get("error"),
           "migrations": sum(1 for x in s.get("segments") or [] if x.get("role") == "B" and x.get("t_request_sent")),
           "migrations_reserved": s.get("migrations", 0), "prompt_tokens": len(s.get("prompt_ids") or []),
           "tokens_at_stop": before[-1][0] if before else 0}
    if U is not None:
        upto = [a for a in arr if a[1] <= U]
        out["tokens_at_death_upper"] = upto[-1][0] if upto else 0
        out["arrivals_after_death_upper"] = sum(1 for a in arr if a[1] > U)
    g = largest_gap(before)
    out["pre_stop_max_gap_s"] = round(g[0], 4) if g else 0.0
    tail = ([before[-1]] if before else []) + [a for a in arr if a[1] > S]
    g = largest_gap(tail)
    after = []
    out.update(stall_s=None, stall_after_token=None, stall_before_token=None, stop_to_resume_s=None,
               stall_lower_bound_s=None)
    if s.get("completed") and g:
        out.update(stall_s=round(g[0], 4), stall_after_token=tail[g[1] - 1][0], stall_before_token=tail[g[1]][0],
                   stop_to_resume_s=round(tail[g[1]][1] - S, 4))
        after = tail[g[1]:]
    elif not s.get("completed"):
        end = s.get("t_end") or t_cut
        last = arr[-1][1] if arr else None
        if end is not None and last is not None:
            out["stall_lower_bound_s"] = round(max(end, last) - last, 4)
            if g:
                out["stall_lower_bound_s"] = round(max(out["stall_lower_bound_s"], g[0]), 4)
    out["rate_before_tok_s"], out["rate_after_tok_s"] = rate(before), rate(after)
    out["_after"] = after
    segs = s.get("segments") or []
    a = segs[0] if segs else {}
    out["a_outcome"] = a.get("outcome")
    out["_a_t_detect"] = a.get("t_detect")
    out["_t_end"] = s.get("t_end")
    if a.get("t_detect") is not None:
        out["detect_after_stop_s"] = round(a["t_detect"] - S, 4)
        if U is not None:
            out["detect_after_death_upper_s"] = round(a["t_detect"] - U, 4)
        if a.get("t_last") is not None:
            out["detect_after_last_token_s"] = round(a["t_detect"] - a["t_last"], 4)
    b = [x for x in segs if x.get("role") == "B" and x.get("t_request_sent")]
    out["_b_t_send"] = b[0].get("t_send") if b else None
    if b:
        b0 = b[0]
        sel = b0.get("selection") or {}
        chosen = [c for c in sel.get("candidates") or [] if c.get("receiver") == sel.get("chosen")]
        out.update(b_outcome=b0.get("outcome"), b_receiver=b0.get("receiver"), b_dp_rank=b0.get("dp_rank"),
                   recomputed_tokens=b0.get("input_len"), b_cached_tokens=b0.get("cached_tokens"),
                   b_predicted_hit=chosen[0].get("predicted_hit") if chosen else None,
                   b_ttft_s=round(b0["t_first"] - b0["t_send"], 4) if b0.get("t_first") else None,
                   b_decode_tok_s=b0.get("decode_tok_s"), b_t_first=b0.get("t_first"),
                   detect_to_b_send_s=round(b0["t_send"] - a["t_detect"], 4)
                   if a.get("t_detect") and b0.get("t_send") else None)
        out["prefilled_tokens"] = (b0["input_len"] - b0["cached_tokens"]
                                   if b0.get("input_len") is not None and b0.get("cached_tokens") is not None else None)
    return out


def b_damage(s, t0):
    """A receiver's own request around the first migrated token's arrival at that receiver (t0)."""
    arr = sorted(s["arrivals"], key=lambda a: a[1])
    before = [a for a in arr if a[1] <= t0]
    after = ([before[-1]] if before else []) + [a for a in arr if a[1] > t0]
    g = largest_gap(after)
    return {"stream": s["stream"], "receiver": s.get("receiver"), "rank_asked": s["rank_asked"],
            "completed": s.get("completed"), "rate_before_tok_s": rate(before), "rate_after_tok_s": rate(after),
            "max_gap_after_s": round(g[0], 4) if g else None,
            "pre_max_gap_s": round(largest_gap(before)[0], 4) if len(before) > 1 else None}


def validity(led, stop, rows, own, args, S, S_ret, U):
    bad = []
    h8 = led.get("router_policy") in ("idle_receiver_until_restart_token", "warm_restart_on_spare", "full_reroute_to_receiver")
    if not (stop.get("delivered") is True and stop.get("state_observed") is True):
        bad.append("the stop was not delivered and observed (delivered=%r state_observed=%r)"
                   % (stop.get("delivered"), stop.get("state_observed")))
    if S_ret - S > args.max_window_s:
        bad.append("the stop window is %.2f s, over %.1f s" % (S_ret - S, args.max_window_s))
    if led.get("client_host") != stop.get("login_host"):
        bad.append("client host %r is not the stop's login host %r: the clocks differ"
                   % (led.get("client_host"), stop.get("login_host")))
    if U is None:
        bad.append("the stop record has no death interval or no offset bounds: the death cannot be placed")
    if args.expect_starttime is not None and stop.get("victim_starttime_ticks") != args.expect_starttime:
        bad.append("the victim's start time %r is not the %r resolved before the client started (another process)"
                   % (stop.get("victim_starttime_ticks"), args.expect_starttime))
    if not rows:
        bad.append("the ledger has no A stream")
    if [r["rank_asked"] for r in rows] != list(led.get("ranks") or []):
        bad.append("the A streams' ranks %s are not the registered ranks %s"
                   % ([r["rank_asked"] for r in rows], led.get("ranks")))
    if len({r["stream"] for r in rows}) != len(rows):
        bad.append("the A stream ids are not unique")
    for r in rows:
        k = r["stream"]
        hi_cap = r["max_new"] - args.headroom
        if U is not None and r["_t_end"] is not None and r["_t_end"] < U:
            bad.append("stream %d: the A stream ended before the death upper bound" % k)
        if r["tokens_at_stop"] < args.at_token:
            bad.append("stream %d had %d tokens at the stop, under %d" % (k, r["tokens_at_stop"], args.at_token))
        if r.get("_a_t_detect") is not None and r["_a_t_detect"] < S:
            bad.append("stream %d: FALSE migration, A ended %.3f s before the stop" % (k, S - r["_a_t_detect"]))
        if U is None:
            continue
        if r["tokens_at_death_upper"] >= r["max_new"]:
            bad.append("stream %d had finished (%d tokens) by the death upper bound" % (k, r["tokens_at_death_upper"]))
        elif r["tokens_at_death_upper"] > hi_cap:
            bad.append("stream %d had %d tokens at the death upper bound, over max_new - headroom %d"
                       % (k, r["tokens_at_death_upper"], hi_cap))
        if r.get("_a_t_detect") is not None and S <= r["_a_t_detect"] < U:
            bad.append("stream %d: A ended inside the death uncertainty window (%.3f s before its upper bound)"
                       % (k, U - r["_a_t_detect"]))
        if r.get("_b_t_send") is not None and r["_b_t_send"] < U:
            bad.append("stream %d migrated before the death upper bound" % k)
        if r["completed"] and r["arrivals_after_death_upper"] == 0:
            bad.append("stream %d completed with no arrival after the death upper bound" % k)
    if args.arm in ("b4", "b4k", "b4f", "rs"):
        if not own and not h8:
            bad.append("arm b4 registers receiver load, the ledger has no receiver request of its own")
        if h8 and own:
            bad.append("the B4 receiver must have no own load")
        for s in own:
            arr = [a for a in s["arrivals"] if a[1] <= S]
            if not arr:
                bad.append("receiver %s own stream %d produced no token by the stop" % (s.get("receiver"), s["stream"]))
            if U is not None and s.get("t_end") is not None and s["t_end"] < U:
                bad.append("receiver %s own stream %d ended before the death upper bound"
                           % (s.get("receiver"), s["stream"]))
    elif args.arm == "b1r_resident" and own:
        bad.append("arm b1r_resident is an idle standby, the ledger has %d receiver requests" % len(own))
    if args.arm in ("b4", "b4k", "b4f", "rs", "b1r_resident"):
        if led.get("mode") != "migrate":
            bad.append("arm %s needs a migrate ledger, this one is %r" % (args.arm, led.get("mode")))
        for r in rows:
            if r["not_interrupted"]:
                bad.append("stream %d was not interrupted: its A segment ended %r, not by a detected failure"
                           % (r["stream"], r["a_outcome"]))
        recv = [x.get("url") for x in led.get("receivers") or []]
        mi = led.get("model_info") or {}
        first = mi.get(led.get("url"))
        rs_failed = args.arm == "rs" and bool(led.get("rs", {}).get("failure"))
        expected_models = {led.get("url")} if rs_failed else {led.get("url")} | set(recv)
        if not recv or set(mi) != expected_models or not isinstance(first, dict) or \
                not all(first.get(k) for k in ("model_path", "tokenizer_path")) or any(m != first for m in mi.values()):
            bad.append("the ledger does not show one model and tokenizer for exactly A and every receiver: %s" % mi)
        urls = {led.get("url")} | set(recv)
        if any(g.get("url") not in urls for s in led["streams"] for g in s.get("segments") or []):
            bad.append("a segment went to a url that is neither A nor a registered receiver")
        sys.path.insert(0, HERE)
        import migrate_client as mc
        caps = led.get("receiver_capacity") or []
        expected_caps = [led.get("url")] if rs_failed else recv
        if [c.get("url") for c in caps] != expected_caps:
            bad.append("the ledger has no capacity record per receiver: %s" % caps)
        for k, c in enumerate(caps):
            try:
                own_k = [s for s in led["streams"] if s.get("instance") == "B" and s.get("receiver") == k + 1]
                a_k = [s for s in led["streams"] if s.get("instance", "A") == "A"]
                if h8:
                    a_k = [{"rank_asked": s["rank"], "prompt_ids": [0] * s["input_len"], "max_new": s["max_new"]}
                           for s in c["checked_inputs"]]
                re = mc.capacity_check({x: c[x] for x in ("token_capacity", "max_running_per_dp", "page_size",
                                                          "max_req_input_len")}, own_k, a_k,
                                       led.get("b_route", "same") == "same")
                ok = re["ok"] and re["need_per_rank"] == c.get("need_per_rank") and c.get("ok") is True
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                ok = False
            if not ok:
                bad.append("receiver %d: the capacity record does not hold the worst-case load, recomputed from "
                           "the ledger: %s" % (k + 1, c))
    if h8:
        import b4_metrics
        bad.extend(b4_metrics.validate_router(led, stop))
    if args.arm == "ours" and (led.get("mode") != "observe" or own):
        bad.append("arm ours needs an observer ledger with no receiver")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", required=True)
    ap.add_argument("--stop", required=True)
    ap.add_argument("--at-token", type=int, required=True)
    ap.add_argument("--arm", choices=("b4", "b4k", "b4f", "rs", "b1r_resident", "ours"), required=True)
    ap.add_argument("--headroom", type=int, default=0, help="a stream must be at most max_new - headroom at U")
    ap.add_argument("--expect-starttime", type=int, default=None,
                    help="/proc/<pid>/stat field 22 of the target, read when it was resolved")
    ap.add_argument("--outcome", default=None)
    ap.add_argument("--target-source", choices=("stub", "coordinator"), default=None,
                    help="stub: A was unprotected (pgrep stub map); coordinator: A was armed")
    ap.add_argument("--max-window-s", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    led, stop = json.load(open(args.streams)), json.load(open(args.stop))
    if not stop.get("login_t_send_ns") or not stop.get("login_t_return_ns"):
        raise SystemExit("the stop record has no login send and return stamps")
    S, S_ret = stop["login_t_send_ns"] / 1e9, stop["login_t_return_ns"] / 1e9
    U = death_upper(stop)
    h8 = led.get("router_policy") in ("idle_receiver_until_restart_token", "warm_restart_on_spare", "full_reroute_to_receiver")
    a_streams = [s for s in led["streams"] if s.get("instance", "A") == "A" and (not h8 or s.get("kind") == "anchor")]
    own = [s for s in led["streams"] if s.get("instance") == "B"]
    rows = [per_stream(s, S, U, led.get("t_cut")) for s in a_streams]
    for r in rows:
        r["not_interrupted"] = r["a_outcome"] not in INTERRUPTED if led.get("mode") == "migrate" else None
    bad = validity(led, stop, rows, own, args, S, S_ret, U)
    for r in rows:
        r.pop("_a_t_detect")
        r.pop("_b_t_send")
        r.pop("_t_end")
    afters = [r.pop("_after") for r in rows]
    starts, ends = [a[0][1] for a in afters if len(a) > 1], [a[-1][1] for a in afters if len(a) > 1]
    agg_after = None
    if starts and max(ends) > min(starts):
        agg_after = round(sum(a[-1][0] - a[0][0] for a in afters if len(a) > 1) / (max(ends) - min(starts)), 3)
    damage = []
    for k in sorted({s.get("receiver") for s in own}):
        firsts = [r["b_t_first"] for r in rows if r.get("b_t_first") and r.get("b_receiver") == k]
        if firsts:
            damage += [b_damage(s, min(firsts)) for s in own if s.get("receiver") == k]
    migrated = [r for r in rows if r.get("recomputed_tokens") is not None]
    unknown = [r for r in migrated if r.get("prefilled_tokens") is None]
    recovered = bool(rows) and all(r["completed"] for r in rows)
    summ = {"schema": "e39_b4_baseline_summary_v4", "arm": args.arm, "mode": led.get("mode"), "url": led.get("url"),
            "migrate_url": led.get("migrate_url"), "receivers": led.get("receivers"), "b_select": led.get("b_select"),
            "b_prewarm_on": led.get("b_prewarm_on"), "stall_threshold_s": led.get("stall_s"),
            "max_new": led.get("max_new"), "headroom": args.headroom, "ranks": led.get("ranks"),
            "b_load_ranks": led.get("b_load_ranks"), "b_load_ranks_per_receiver": led.get("b_load_ranks_per_receiver"),
            "model_info": led.get("model_info"), "receiver_capacity": led.get("receiver_capacity"),
            "prompts_file": led.get("prompts_file"), "prompt_repeat": led.get("prompt_repeat"),
            "at_token": args.at_token, "target_source": args.target_source,
            "a_armed": None if args.target_source is None else args.target_source == "coordinator",
            "stop_rank": stop.get("tp_rank"), "stop_host": stop.get("host"), "stop_rc_reason": stop.get("rc_reason"),
            "stop_window_s": round(S_ret - S, 4), "victim_death_interval_ns": stop.get("death_interval_ns"),
            "death_upper_bound_after_stop_s": round(U - S, 4) if U is not None else None,
            "victim_starttime_ticks": stop.get("victim_starttime_ticks"), "expect_starttime": args.expect_starttime,
            "valid": not bad, "invalid_reasons": bad, "recovered": recovered,
            "ledger_complete": led.get("complete"), "ledger_cut_signal": led.get("cut_signal"),
            "n_streams": len(rows), "n_completed": sum(1 for r in rows if r["completed"]),
            "n_positions_bad": sum(1 for r in rows if r["positions_ok"] is False),
            "n_not_interrupted": sum(1 for r in rows if r["not_interrupted"])
            if led.get("mode") == "migrate" else None,
            "stall_s_completed": stats([r["stall_s"] for r in rows]),
            "stall_lower_bound_s_not_completed": stats([r["stall_lower_bound_s"] for r in rows]),
            "stop_to_resume_s": stats([r["stop_to_resume_s"] for r in rows]),
            "pre_stop_max_gap_s": stats([r["pre_stop_max_gap_s"] for r in rows]),
            "rate_before_tok_s": stats([r["rate_before_tok_s"] for r in rows]),
            "rate_after_tok_s": stats([r["rate_after_tok_s"] for r in rows]),
            "aggregate_rate_after_resume_tok_s": agg_after,
            "detect_after_stop_s": stats([r.get("detect_after_stop_s") for r in rows]),
            "b_ttft_s": stats([r.get("b_ttft_s") for r in rows]),
            "recomputed_tokens": stats([r.get("recomputed_tokens") for r in rows]),
            "recomputed_tokens_sum": sum(r["recomputed_tokens"] for r in migrated),
            "prefilled_tokens_sum": None if unknown else sum(r["prefilled_tokens"] for r in migrated),
            "prefilled_tokens_known_sum": sum(r["prefilled_tokens"] for r in migrated if r not in unknown),
            "n_prefill_unknown": len(unknown),
            "migrations_sum": sum(r["migrations"] for r in rows),
            "migrations_per_receiver": {str(k): sum(1 for r in migrated if r.get("b_receiver") == k)
                                        for k in sorted({r.get("b_receiver") for r in migrated})},
            "b_own_damage": damage, "streams": rows}
    if args.outcome:
        summ["server_outcome"] = json.load(open(args.outcome))
    if h8:
        import b4_metrics
        summ["metrics"] = b4_metrics.read(led, stop)
        summ["recovered"] = summ["metrics"]["recovered"]
        if args.arm == "rs":
            from rs_runtime import check
            from rs_client_pool import timing_summary
            summ.update(timing_summary(led, stats))
            summ["wall_censored"] = bool(led.get("cut_signal") and led.get("cut_signal") != "RS_RELAUNCH_FAILED")
            summ["experiment_complete"] = led.get("complete") is True and not led.get("rs", {}).get("failure")
            try:
                proof = check(Path(args.streams).parent)
                summ["recovered"] = summ["recovered"] and proof["all_interrupted_served"]
                summ["rs_terminal_failure"] = proof.get("failure")
                summ["wall_censored"] = bool(led.get("cut_signal") and not proof.get("failure"))
                summ["experiment_complete"] = led.get("complete") is True and not proof.get("failure")
                if summ["wall_censored"]:
                    bad.append("RS experiment was censored by a client or wall cut")
            except (OSError, ValueError, KeyError, TypeError) as e:
                bad.append("RS persisted evidence: " + str(e))
                summ["recovered"] = False
            summ["valid"] = not bad
        summ["cell"] = led["cell"]
        summ["router_policy"] = led["router_policy"]
        traffic = os.path.join(os.path.dirname(args.streams), "background.jsonl")
        if os.path.exists(traffic):
            sys.path.insert(0, os.path.join(os.environ.get("E39_REPO") or os.path.abspath(os.path.join(HERE, "../../..")),
                                          "harness/lib"))
            import bg_load
            resumed = summ["metrics"]["t_resume"]
            bg = bg_load.read(traffic, stop["login_t_send_ns"], round(resumed * 1e9) if resumed is not None else None)
            with open(os.path.join(os.path.dirname(args.streams), "background.json"), "w") as f:
                json.dump(bg, f, indent=1)
    with open(args.out, "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: summ[k] for k in ("arm", "mode", "valid", "invalid_reasons", "recovered", "n_streams",
                                           "n_completed", "stall_s_completed", "stop_to_resume_s",
                                           "detect_after_stop_s", "b_ttft_s", "recomputed_tokens_sum")}))


if __name__ == "__main__":
    main()
