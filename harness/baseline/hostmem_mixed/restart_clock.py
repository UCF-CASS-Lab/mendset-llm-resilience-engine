#!/usr/bin/env python3
"""restart baselines: the time from a stop until a freshly launched UNPROTECTED
instance on the same nodes serves the interrupted requests again. Login-node tool, never a lane action.

table   the rate queue's launch clock from records already on disk, the method of restart_times_s31.py
        (whose page_cache() is imported, unchanged), filtered by date and label.
direct  one measured restart after a migrate draw on an unprotected A: the user stops A's lane and starts the SAME
        unprotected topology again; this waits for the start DONE marker, then replays every interrupted A stream of
        the draw concurrently, pinned to the same ranks, with one of two policies. O is the A segment's delivered
        count, the position B4 migrated from (the count at S misses the tokens A decoded
        between S and its death), recorded next to the count at S:
          component  prompt plus the O ids, max_new_tokens 1
          retry      the prompt only, streamed to the original max_new (the B0 semantics: the generated tokens are lost
                     and generated again); reports the time to the first token AND the time to regain position O + 1
        BOTH ARE COMPONENT CLOCKS, never an end-to-end arm: the relaunch happens after the
        whole migration draw (its receivers drained), so the replay starts late and direct_stop_to_regain_s contains the
        B4 draw. The end-to-end B0 and B1r-pagecache arms are the restart policies of the open-loop generator
        which relaunch on detection and keep the interrupted cohort.
          detect_s          the draw's median detect_after_stop_s (summary.json)
          stop_lane_s       stop DONE epoch minus the stop tag time
          launch_to_ready_s start DONE epoch minus the start tag time
          replay_s          the slowest time from a replay's send to its regain of position O + 1
          composed_restart_s = the sum of the four (gaps excluded, listed separately)
          direct_stop_to_regain_s = the last regain minus the stop send S (every gap included, the B4 draw too, this
                            host's clock): a wall reading of this procedure, never a restart arm's time
Usage: restart_clock.py table [--since 20261008] [--all] [--label-re '_c0[ab]?_'] [--md OUT]
       restart_clock.py direct --draw DIR --stop-tag stop_F_... --start-tag start_F_... --url http://HOST:30000
                               --out DIR/restart.json [--policy component|retry] [--wait-s 1800]
"""
import argparse
import datetime
import glob
import importlib.util
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("E39_REPO") or os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import baseline_summary as bs  # noqa: E402  one stats helper
LINE = re.compile(r"cell (\S+): launch (start_([A-Z])_(\d{8}_\d{6})) DONE \(topology (\S+), armed (\d+)")


def s31():
    spec = importlib.util.spec_from_file_location("restart_times_s31",
                                                  os.path.join(REPO, "scripts", "e39", "restart_times_s31.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tag_time(tag):
    return datetime.datetime.strptime("_".join(tag.rsplit("_", 2)[-2:]), "%Y%m%d_%H%M%S").timestamp()


def marker(lanes, tag):
    for kind in ("DONE", "FAIL"):
        p = os.path.join(lanes, tag + "." + kind)
        if os.path.exists(p):
            parts = open(p).read().split()
            return kind, float(parts[1]) if len(parts) > 1 else None, p
    return None, None, None


def table(args):
    mod, rows = s31(), []
    lanes = os.path.join(REPO, "logs", "E39", "lanes")
    for state in sorted(glob.glob(os.path.join(REPO, "logs", "E39", "s31", "overhead_*.state"))):
        for line in open(state, errors="replace"):
            m = LINE.search(line)
            if not m:
                continue
            label, tag, lane, stamp, topo, armed = m.groups()
            if stamp[:8] < args.since or (not args.all and (armed != "0" or "pro_" in os.path.basename(topo))):
                continue
            if args.label_re and not re.search(args.label_re, label):
                continue
            kind, ready, done = marker(lanes, tag)
            if kind != "DONE" or ready is None:
                continue
            t0 = tag_time(tag)
            led = os.path.join(REPO, "logs", "E39", "overhead", label + "_c1_r1", "streams.json")
            first = None
            if os.path.exists(led):
                arr = [s["arrivals"][0][1] for s in json.load(open(led))["streams"] if s.get("arrivals")]
                first = min(arr) if arr else None
            cache, _src = mod.page_cache(label)
            rows.append({"label": label, "lane": lane, "tag": tag, "topology": topo, "armed": int(armed),
                         "launch_to_ready_s": round(ready - t0, 1),
                         "launch_to_first_token_s": round(first - t0, 1) if first else None,
                         "page_cache": cache, "sources": [state, done, led]})
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "sources"}))
    if args.md:
        out = ["| cell | lane | armed | launch to ready s | launch to first served token s | page cache |",
               "|---|---|---|---|---|---|"]
        pc = lambda c: "%.1f percent" % c["resident_percent"] if isinstance(c, dict) else c  # noqa: E731
        out += ["| %s | %s | %s | %s | %s | %s |" % (r["label"], r["lane"], r["armed"], r["launch_to_ready_s"],
                                                     r["launch_to_first_token_s"], pc(r["page_cache"])) for r in rows]
        open(args.md, "w").write("\n".join(out) + "\n")


def replay_component(url, s, k, res, lock):
    ctx = s["prompt_ids"] + s["ids"][:k]
    body = {"input_ids": ctx, "routed_dp_rank": s["rank_asked"],
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}}
    if s.get("unrouted_tp"):
        body.pop("routed_dp_rank")
    req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = {"stream": s["stream"], "policy": "component", "context_tokens": len(ctx), "position_at_stop": k,
         "t_send": time.time()}
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            obj = json.loads(resp.read().decode())
        meta = obj.get("meta_info") or {}
        fr = meta.get("finish_reason")
        r.update(cached_tokens=meta.get("cached_tokens"), e2e_latency=meta.get("e2e_latency"),
                 completion_tokens=meta.get("completion_tokens"), prompt_tokens=meta.get("prompt_tokens"),
                 finish_reason=fr)
        # exactly one new token, a length finish, and the server consumed exactly the context sent
        r["ok"] = (meta.get("completion_tokens") == 1 and len(obj.get("output_ids") or []) == 1
                   and (fr.get("type") if isinstance(fr, dict) else fr) == "length"
                   and meta.get("prompt_tokens") == len(ctx))
        r["t_regain"] = time.time() if r["ok"] else None  # after the body was read and validated
        if not r["ok"]:
            r["error"] = "not exactly one served token on the full context: %s" % json.dumps(
                {x: meta.get(x) for x in ("completion_tokens", "prompt_tokens", "finish_reason")})[:300]
        elif len(s["ids"]) > k:
            r["token_matches_original"] = obj["output_ids"][0] == s["ids"][k]  # a reading, never a gate
    except Exception as e:  # noqa: BLE001
        r.update(t_regain=None, ok=False, error=repr(e)[:300])
    with lock:
        res.append(r)


def replay_stream(url, s, k, policy, res, lock, mc, margs):
    """retry: the prompt only, max_new streamed."""
    ctx, want = list(s["prompt_ids"]), s["max_new"]
    rec = {"stream": s["stream"], "instance": "R", "rank_asked": s["rank_asked"], "prompt_ids": ctx,
           "max_new": want, "tokens": 0, "ids": [], "arrivals": [], "segments": [], "migrations": 0,
           "prefix_violations": 0, "ended": False, "done": False, "finish_reason": None, "error": None}
    payload = {"input_ids": ctx, "routed_dp_rank": s["rank_asked"], "stream": True,
               "sampling_params": {"temperature": 0.0, "max_new_tokens": want, "ignore_eos": True}}
    with mc.LOCK:
        seg = mc.new_segment(rec, "R", url, ctx, want, None, None)
    mc.run_segment(rec, seg, payload, want, margs, False)
    mc.summarize(rec)
    hit = [a[1] for a in rec["arrivals"] if a[0] >= k + 1]  # the first position past the stop
    r = {"stream": s["stream"], "policy": policy, "context_tokens": len(ctx), "position_at_stop": k,
         "t_send": seg["t_send"], "t_first_token": seg["t_first"], "t_regain": hit[0] if hit else None,
         "t_complete": rec["arrivals"][-1][1] if rec["completed"] else None, "cached_tokens": seg["cached_tokens"],
         "prompt_tokens": seg["prompt_tokens_server"], "outcome": seg["outcome"],
         "ok": bool(rec["completed"] and hit and seg["prompt_tokens_server"] == len(ctx))}
    if not r["ok"]:
        r["error"] = "replay did not complete intact on the full context: %s %s" % (seg["outcome"], seg["detail"])
    r["regenerated_prefix_matches_original"] = rec["ids"][:k] == s["ids"][:k]  # a reading, never a gate
    with lock:
        res.append(r)


def host_port(url):
    u = urllib.parse.urlsplit(url)
    return u.hostname, u.port


def direct(args):
    lanes = args.lanes_dir or os.path.join(os.environ.get("MENDSET_RUNS", REPO), "lanes", "records")
    stop = json.load(open(os.path.join(args.draw, "target_stop.json")))
    summ = json.load(open(os.path.join(args.draw, "summary.json")))
    led = json.load(open(os.path.join(args.draw, "streams.json")))
    ident = json.load(open(os.path.join(args.draw, "identity.json")))
    spec = importlib.util.spec_from_file_location("migrate_client", os.path.join(HERE, "migrate_client.py"))
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    if summ.get("valid") is not True:
        raise SystemExit("the draw summary is not valid (%s): no restart is measured on it"
                         % "; ".join(summ.get("invalid_reasons") or ["no verdict"]))
    if not led.get("client_host") or led.get("client_host") != stop.get("login_host"):
        raise SystemExit("the ledger host %r and the stop's login host %r differ: two clocks"
                         % (led.get("client_host"), stop.get("login_host")))
    at_stop = {r["stream"]: r["tokens_at_stop"] for r in summ["streams"]}
    by_id = {s["stream"]: s for s in led["streams"] if s.get("instance", "A") == "A"}
    missing = sorted(set(at_stop) - set(by_id))
    if missing:
        raise SystemExit("summary streams %s are not A streams of the ledger" % missing)
    want = [by_id[k] for k in sorted(at_stop)]
    if led.get("cell", {}).get("resolved", {}).get("dp") == 1:
        want = [dict(s, unrouted_tp=True) for s in want]
    at = {s["stream"]: (s.get("segments") or [{}])[0].get("n") for s in want}
    for s in want:
        if s.get("positions_ok") is not True or at[s["stream"]] is None or len(s["ids"]) < at[s["stream"]]:
            raise SystemExit("stream %d: the source prefix is not intact (positions_ok %r, %d ids, A delivered %r)"
                             % (s["stream"], s.get("positions_ok"), len(s["ids"]), at[s["stream"]]))
    S = stop["login_t_send_ns"] / 1e9
    lane = (ident.get("tag") or "").split("_")[1:2]
    if host_port(args.url) != host_port(led.get("url") or ""):
        raise SystemExit("the url %s is not the draw's A url %s" % (args.url, led.get("url")))
    if not lane or not args.stop_tag.startswith("stop_%s_" % lane[0]) or \
            not args.start_tag.startswith("start_%s_" % lane[0]):
        raise SystemExit("the tags %s %s do not name the draw's lane %s" % (args.stop_tag, args.start_tag, lane))
    if tag_time(args.stop_tag) + 1 < S:
        raise SystemExit("the stop tag %s is before the draw's stop" % args.stop_tag)
    kind, stop_done, _ = marker(lanes, args.stop_tag)
    if kind != "DONE":
        raise SystemExit("the stop tag %s has no DONE marker (%s)" % (args.stop_tag, kind))
    if stop_done is None or tag_time(args.start_tag) + 1 < stop_done:
        raise SystemExit("the start tag %s is not after the stop DONE" % args.start_tag)
    try:
        txt = open(os.path.join(lanes, "." + args.start_tag + ".sh")).read()
    except OSError:
        txt = ""
    m = re.search(r"GHOSTSERVE_TOPOLOGY='([^']*)'", txt)
    if not m or m.group(1) != ident.get("topology"):
        raise SystemExit("the start %s runs topology %s, the draw ran %s"
                         % (args.start_tag, m.group(1) if m else None, ident.get("topology")))
    t_end = time.time() + args.wait_s
    while True:
        kind, ready, _ = marker(lanes, args.start_tag)
        if kind == "FAIL":
            raise SystemExit("the start %s FAILED" % args.start_tag)
        if kind == "DONE" or time.time() > t_end:
            break
        time.sleep(1.0)
    if kind != "DONE":
        raise SystemExit("no DONE for %s within %d s" % (args.start_tag, args.wait_s))
    t_seen = time.time()
    a_model = (led.get("model_info") or {}).get(led.get("url"))
    now_model, bad = mc.model_identity([args.url])
    if bad or not a_model or now_model[args.url] != a_model:
        raise SystemExit("the restarted A serves %s, the draw's A served %s %s" % (now_model, a_model, bad))
    res, lock = [], threading.Lock()
    if args.policy == "component":
        th = [threading.Thread(target=replay_component, args=(args.url, s, at[s["stream"]], res, lock)) for s in want]
    else:
        margs = argparse.Namespace(ttft_timeout=args.replay_timeout_s, stall_s=args.replay_timeout_s,
                                   timeout=args.replay_timeout_s)
        th = [threading.Thread(target=replay_stream, args=(args.url, s, at[s["stream"]], args.policy, res, lock, mc,
                                                           margs)) for s in want]
    for t in th:
        t.start()
    for t in th:
        t.join()
    ok = [r for r in res if r.get("ok")]
    one_each = sorted(r["stream"] for r in res) == sorted(at)
    all_ok = one_each and len(ok) == len(res) == len(want)
    replay_s = max(r["t_regain"] - r["t_send"] for r in ok) if all_ok else None
    same_clock = stop.get("login_host") == os.uname().nodename.split(".")[0]
    det = (summ.get("detect_after_stop_s") or {}).get("median")
    t_stop_tag, t_start_tag = tag_time(args.stop_tag), tag_time(args.start_tag)
    terms = {"detect_s": det, "stop_lane_s": round(stop_done - t_stop_tag, 1),
             "launch_to_ready_s": round(ready - t_start_tag, 1),
             "replay_s": round(replay_s, 3) if replay_s is not None else None}
    label = {"component": "b1r_pagecache_component_clock", "retry": "b0_replay_component_clock"}[args.policy]
    out = {"schema": "e39_b4_restart_direct_v4", "arm": label, "end_to_end_arm": False, "policy": args.policy,
           "draw": args.draw,
           "url": args.url, "stop_tag": args.stop_tag, "start_tag": args.start_tag, "terms": terms,
           "composed_restart_s": round(sum(terms.values()), 1) if None not in terms.values() else None,
           "gaps_not_in_composed_s": {"stop_send_to_stop_tag_including_detection": round(t_stop_tag - S, 1),
                                      "stop_done_to_start_tag": round(t_start_tag - stop_done, 1),
                                      "start_done_to_replay_send": round(min(r["t_send"] for r in res) - ready, 1)
                                      if res and all(r.get("t_send") for r in res) else None},
           "direct_stop_to_regain_s": round(max(r["t_regain"] for r in ok) - S, 1) if all_ok and same_clock else None,
           "same_clock_as_stop": same_clock, "all_replays_served": all_ok, "one_replay_per_stream": one_each,
           "t_seen_start_done": t_seen, "replays": sorted(res, key=lambda r: r["stream"]),
           "position_replayed": at, "tokens_at_stop": at_stop,
           "replay_errors": len(want) - len(ok),
           "replay_context_tokens_median": statistics.median(r["context_tokens"] for r in res) if res else None,
           "note": "tag times have one-second resolution and are local time of the login node that ran lane.sh; "
                   "detect_s is the client stall detector of the draw; the gaps are listed for the reader and are "
                   "not to be added to the composed value (the first one contains the detection); a component clock "
                   "is never an end-to-end arm"}
    if args.policy == "retry" and all_ok:
        out["retry_first_token_s"] = bs.stats([r["t_first_token"] - r["t_send"] for r in ok])
        out["retry_regain_position_s"] = bs.stats([r["t_regain"] - r["t_send"] for r in ok])
        out["replay_complete_s"] = bs.stats([r["t_complete"] - r["t_send"] for r in ok])
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("arm", "terms", "composed_restart_s", "direct_stop_to_regain_s",
                                          "replay_errors")}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("table")
    a.add_argument("--since", default="20261008")
    a.add_argument("--all", action="store_true", help="armed and Pro cells too")
    a.add_argument("--md", default=None)
    a.add_argument("--label-re", default=None,
                   help="keep labels matching this regex, for example '_c0[ab]?_' for C0 cells only (cm1 excluded)")
    b = sub.add_parser("direct")
    b.add_argument("--draw", required=True)
    b.add_argument("--stop-tag", required=True)
    b.add_argument("--start-tag", required=True)
    b.add_argument("--url", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--policy", choices=("component", "retry"), default="component")
    b.add_argument("--wait-s", type=int, default=1800)
    b.add_argument("--replay-timeout-s", type=float, default=900.0,
                   help="retry: the first-token and between-token deadline of a replay")
    b.add_argument("--lanes-dir", default=None)
    args = ap.parse_args()
    table(args) if args.cmd == "table" else direct(args)


if __name__ == "__main__":
    main()
