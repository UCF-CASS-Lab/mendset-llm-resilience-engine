#!/usr/bin/env python3
"""baseline client: Dynamo-style request migration (baseline B4, and B1r-resident
with an idle receiver), or a plain observer for our method's draws. Same workload, same clock, same ledger in all.
Cut: SIGUSR1 or SIGTERM is only RECORDED by the handler (t_signal_received). The main loop makes the cut transition
under the same lock as every dispatch commit and every arrival, within 0.05 s (t_cut), also between the
tokenize and prewarm requests and right before the streams start. A dispatch is committed (its
segment, send time and cache evidence) in one lock region with its cut check, so it lies wholly before the cut or
never happens; after the cut every worker DROPS its arrivals. The ledger is copied in the lock region of the cut
transition, so it is frozen at t_cut exactly, written explicitly
incomplete, confirmed by read-back, streams.flushed is written, exit 3 (the flush of harness/lib/n1_streams.py).

Outputs in --out: progress.json every second (A's streams: tokens, ended, migrated; the receivers' own requests:
b_load_tokens, b_load_ended) and streams.json (schema e39_b4_migrate_v4).

Usage:
  migrate_client.py --url http://A:30000 [--migrate-url http://B1:30000[,http://B2:30000] [--b-load-ranks 0,1,2,3]
                    [--b-select least_outstanding|cache_aware] [--b-prewarm-on 1,2]] --ranks 0,1,2,3,3
                    --max-new 1500 [--stall-s 2] [--prompts-file prompts.json | --prompt-repeat 344] --out DIR
"""
import argparse
import copy
import http.client
import json
import os
import signal
import socket
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("E39_REPO") or os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "harness", "lib"))
from pinned_streams import PROMPT  # noqa: E402  the fixed 41-token prompt, byte for byte
from n1_streams import write_json  # noqa: E402  the flush write
import ctx_prompt  # noqa: E402  the long-context prompt of the context draws

CUT = {"signal": None, "t": None}  # the cut transition: made only under LOCK, by cut_now() in the main loop
CUT_REQ = {"signal": None, "t": None}  # the signal's receipt: the handler writes only here, never the ledger
LOCK = threading.Lock()
STATE = []  # every stream record (read under LOCK for the receivers' load)
RECV = []  # receivers: {"receiver": 1-based index, "url", "seen": [{"rank", "ids", "seg"} inputs dispatched to it]}
MIGRATION_LIMIT = 1
SHAREGPT_PREFIX = "Stream number {i}. "  # first, so no two streams share a prefix page (ctx_prompt.py lines 33-34)


def on_signal(signum, _frame):
    if CUT_REQ["signal"] is None:
        CUT_REQ["t"] = time.time()
        CUT_REQ["signal"] = signal.Signals(signum).name


def cut_locked():
    if CUT["signal"] is None and CUT_REQ["signal"] is not None:
        CUT["t"], CUT["signal"] = time.time(), CUT_REQ["signal"]
    return CUT["signal"] is not None


def cut_now():
    with LOCK:
        return cut_locked()


def freeze():
    with LOCK:
        if cut_locked() or all(s["ended"] for s in STATE):
            return copy.deepcopy(STATE)
    return None


def post_json(url, path, payload, timeout):
    u = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, body=json.dumps(payload).encode(),
                         headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError("%s%s http %s: %s" % (url, path, resp.status, body[:200]))
        return json.loads(body.decode())
    finally:
        conn.close()


def model_identity(urls):
    info, bad = {}, []
    for u in urls:
        try:
            m = post_json(u, "/get_model_info", None, 20)
            info[u] = {k: m.get(k) for k in ("model_path", "tokenizer_path")}
        except Exception as e:  # noqa: BLE001
            info[u] = None
            bad.append("%s/get_model_info: %r" % (u, e))
            continue
        if not all(info[u].values()):
            bad.append("%s reports no model_path or tokenizer_path: %s" % (u, info[u]))
        elif info[u] != info[urls[0]]:
            bad.append("%s serves %s, A serves %s" % (u, info[u], info[urls[0]]))
    return info, bad


def receiver_capacity(url, own, a_streams, route_same):
    rec = {"url": url, "ok": False}
    try:
        info = post_json(url, "/get_server_info", None, 30)
        st = info.get("internal_states") or []
        rec["token_capacity"] = min(int(x["memory_usage"]["token_capacity"]) for x in st)
        rec["max_running_per_dp"] = min(int(x["effective_max_running_requests_per_dp"]) for x in st)
        pages = [v for v in [info.get("page_size")] + [x.get("page_size") for x in st] if isinstance(v, int) and v > 0]
        # the largest page reported, else 256 (the V4 radix page, harness/lib/ctx_prompt.py): a larger page is a larger
        # need, so the default never under-counts for this model
        rec["page_size"], rec["page_size_source"] = (max(pages), "server") if pages else (256, "default")
        rec["max_req_input_len"] = info.get("max_req_input_len")
    except Exception as e:  # noqa: BLE001  no internal state, or a field missing: the capacity is unknown
        rec["reason"] = "capacity unknown: %r" % e
        return rec
    return capacity_check(rec, own, a_streams, route_same)


def capacity_check(rec, own, a_streams, route_same):
    page = rec["page_size"]
    need, ranks = {}, {s["rank_asked"] for s in own + a_streams}
    for s in own + a_streams:
        p = len(s["prompt_ids"])
        size = -(-p // page) * page + s["max_new"] + page if s in own else p + s["max_new"] + 2 * page - 1
        for r in ([s["rank_asked"]] if route_same or s in own else ranks):
            t, n = need.get(r, (0, 0))
            need[r] = (t + size, n + 1)
    rec["need_per_rank"] = {str(r): {"tokens": t, "requests": n} for r, (t, n) in sorted(need.items())}
    over = [r for r, (t, n) in need.items() if t >= rec["token_capacity"] or n > rec["max_running_per_dp"]]
    longest = max([len(s["prompt_ids"]) + s["max_new"] for s in a_streams] or [0])
    too_long = rec.get("max_req_input_len") is not None and longest >= rec["max_req_input_len"]
    rec["ok"] = not over and not too_long
    rec.pop("reason", None)
    if over:
        rec["reason"] = "ranks %s need %d tokens or more (or more than %d requests) of a capacity of %d" % (
            sorted(over), max(need[r][0] for r in over), rec["max_running_per_dp"], rec["token_capacity"])
    elif too_long:
        rec["reason"] = "a migrated input of up to %d tokens reaches max_req_input_len %d" % (
            longest, rec["max_req_input_len"])
    return rec


def merge_ids(seg_ids, ids, n, n_prev):
    """The segment's ids after one frame, and whether the frame is consistent. Cumulative frames carry every id so far,
    incremental frames carry the new ids. A frame that does not advance the count (SGLang's abort frame repeats the last
    id with the same count, tokenizer_manager.py:2824-2827) must agree with what is held and adds nothing."""
    if n == n_prev:
        ok = (ids == seg_ids) or (len(ids) <= len(seg_ids) and ids == seg_ids[len(seg_ids) - len(ids):])
        return seg_ids, ok
    if len(ids) == n and ids[:len(seg_ids)] == seg_ids:
        return list(ids), True
    if len(seg_ids) + len(ids) == n:
        return seg_ids + list(ids), True
    return seg_ids, False


def common_prefix(a, b):
    n, k = min(len(a), len(b)), 0
    while k < n and a[k] == b[k]:
        k += 1
    return k


def receiver_load(k):
    """Outstanding requests this client sent to receiver k. Under LOCK."""
    return sum(1 for r in STATE for s in r["segments"] if s.get("receiver") == k and s["outcome"] is None)


def choose_receiver(ctx, policy, block, rank):
    cands = []
    for rv in RECV:
        hit = max([0] + [common_prefix(ctx, e["ids"]) for e in rv["seen"] if rank is None or e["rank"] == rank])
        hit -= hit % block
        cands.append({"receiver": rv["receiver"], "outstanding": receiver_load(rv["receiver"]), "predicted_hit": hit,
                      "rank": rank})
    if policy == "cache_aware":
        key = lambda c: (-c["predicted_hit"], c["outstanding"], c["receiver"])  # noqa: E731
    else:
        key = lambda c: (c["outstanding"], c["receiver"])  # noqa: E731
    return min(cands, key=key), cands


def new_segment(rec, role, url, input_ids, remaining, receiver, rank, rs_ttft_timeout=None):
    """The dispatch commit, under LOCK: the segment, its send time and its cache evidence on the receiver's rank. The
    caller has checked the cut in the same lock region, so a committed dispatch always precedes the cut."""
    seg = {"role": role, "url": url, "receiver": receiver, "t_send": time.time(), "t_first": None, "t_last": None,
           "n": 0, "n_first": None, "input_len": len(input_ids), "remaining_asked": remaining, "cached_tokens": None,
           "prompt_tokens_server": None, "dp_rank": None, "finish_reason": None, "outcome": None, "t_detect": None,
           "detail": None, "done": False}
    if rs_ttft_timeout is not None:
        seg["ttft_deadline_mono"] = time.monotonic() + rs_ttft_timeout
    rec["segments"].append(seg)
    if rec.get("request_id"):
        seg["request_id"] = rec["request_id"] + "-" + str(len(rec["segments"]) - 1)
    if receiver is not None:
        RECV[receiver - 1]["seen"].append({"rank": rank, "ids": list(input_ids), "seg": seg})
    return seg


def run_segment(rec, seg, payload, remaining, args, watch):
    """One streaming request for a committed segment. Updates rec under LOCK. Returns the segment."""
    rs_deadline = seg.get("ttft_deadline_mono")
    if rs_deadline is not None and seg["role"] in ("B", "B_new"):
        try:
            ready = args.router.wait_receiver(rs_deadline)
        except TimeoutError as e:
            with LOCK:
                seg["outcome"], seg["t_detect"], seg["detail"] = "no_first_token", time.time(), str(e)
            return seg
        if not ready:
            with LOCK:
                seg["outcome"], seg["t_detect"], seg["detail"] = "cut", time.time(), "cut while awaiting RS receiver"
            return seg
    if rs_deadline is not None and time.monotonic() >= rs_deadline:
        with LOCK:
            seg["outcome"], seg["t_detect"], seg["detail"] = "no_first_token", time.time(), "TTFT budget expired before send"
        return seg
    with LOCK:
        k = rec["segments"].index(seg)
        base_ids = list(rec["ids"])
        if CUT["signal"] is not None:
            seg["outcome"], seg["t_detect"], seg["detail"] = "cut", time.time(), "not sent: the client was cut"
            return seg
    seg_ids = []
    deadline = rs_deadline if rs_deadline is not None else time.monotonic() + args.ttft_timeout
    u = urllib.parse.urlsplit(seg["url"])
    http_timeout = max(.000001, deadline - time.monotonic()) if rs_deadline is not None else args.ttft_timeout
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=http_timeout)
    router = getattr(args, "router", None)
    if seg.get("request_id"):
        payload = dict(payload, rid=seg["request_id"])
    if seg["role"] == "B" and getattr(args, "hicache", None) and "directory" in args.hicache:  # B4F has no file list
        from b4k_reader import observe_files
        seg["hicache_files"] = observe_files(args.hicache["directory"], payload["input_ids"], seg["request_id"],
                                             model=args.hicache["served_model_name"])
    if router is not None:
        router.register(seg, conn)

    def ended(outcome, detail=None):
        with LOCK:
            seg["outcome"], seg["t_detect"], seg["detail"] = outcome, time.time(), detail
            if outcome in ("http_status", "conn_error") and seg["n"] == 0 and seg["receiver"] is not None:
                rv = RECV[seg["receiver"] - 1]
                rv["seen"] = [e for e in rv["seen"] if e["seg"] is not seg]
        return seg

    def late():
        return "stall" if seg["n"] else "no_first_token"

    try:
        conn.request("POST", "/generate", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        with LOCK:  # absent in a frozen ledger: the send was not confirmed before the cut
            seg["t_request_sent"] = time.time()
        sock = conn.sock  # kept: getresponse may hand the socket to the response and clear conn.sock
        if router is not None:
            router.bind_socket(seg, sock)
        if rs_deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                return ended("no_first_token", "TTFT budget expired during HTTP dispatch")
            if sock is not None:
                sock.settimeout(left)
        resp = conn.getresponse()
        if resp.status != 200:
            return ended("http_status", "http %s: %r" % (resp.status, resp.read(300)))
        buf = b""
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    return ended(late(), "deadline passed between frames")
                if sock is not None:
                    sock.settimeout(left)
                try:
                    data = resp.read1(65536)
                except (socket.timeout, TimeoutError):
                    return ended(late(), "no byte before the deadline")
                except http.client.IncompleteRead:
                    data = b""  # closed without the chunked terminator: the end of the stream, as readline saw it
                if time.monotonic() > deadline:
                    return ended(late(), "bytes arrived after the deadline")
                if not data:
                    break
                buf += data
                continue
            raw, buf = buf[:nl + 1], buf[nl + 1:]
            now = time.time()
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                with LOCK:
                    seg["done"] = True
                break
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            if obj.get("error") is not None and "meta_info" not in obj:
                return ended("error_event", json.dumps(obj)[:300])
            meta = obj.get("meta_info") or {}
            n = meta.get("completion_tokens")
            ids = obj.get("output_ids")
            with LOCK:
                if CUT["signal"] is not None:
                    seg["outcome"], seg["t_detect"], seg["detail"] = "cut", time.time(), "arrival after the cut dropped"
                    return seg
                if seg["prompt_tokens_server"] is None and meta.get("prompt_tokens") is not None:
                    seg["prompt_tokens_server"] = meta.get("prompt_tokens")
                if meta.get("cached_tokens") is not None:
                    seg["cached_tokens"] = meta.get("cached_tokens")
                if getattr(args, "hicache", None):
                    from b4k_reader import capture_metadata
                    capture_metadata(seg, meta)
                if meta.get("dp_rank") is not None:
                    seg["dp_rank"] = meta.get("dp_rank")
                if meta.get("finish_reason"):
                    seg["finish_reason"] = meta["finish_reason"]
                if ids is not None and n is not None:
                    seg_ids, ok = merge_ids(seg_ids, ids, int(n), seg["n"])
                    if not ok:
                        rec["prefix_violations"] += 1
                if n is not None and n > seg["n"]:
                    if seg["n"] == 0:
                        seg["t_first"], seg["n_first"] = now, int(n)
                    seg["n"] = int(n)
                    seg["t_last"] = now
                    rec["arrivals"].append([len(base_ids) + int(n), now, k])
                    rec["tokens"] = len(base_ids) + int(n)
                    rec["ids"] = base_ids + seg_ids
                    deadline = time.monotonic() + (args.stall_s if watch else args.timeout)
        if seg["n"] >= remaining:
            with LOCK:
                seg["outcome"] = "complete"
            return seg
        if not seg["done"]:
            return ended("conn_closed", "closed without [DONE] at %d of %d tokens" % (seg["n"], remaining))
        return ended("early_end", "[DONE] at %d of %d tokens, finish %r" % (seg["n"], remaining, seg["finish_reason"]))
    except (socket.timeout, TimeoutError) as e:
        return ended(late(), repr(e))
    except Exception as e:  # noqa: BLE001  connection refused, reset, incomplete chunked read, ...
        return ended("conn_error", repr(e)[:300])
    finally:
        conn.close()
        if router is not None:
            router.unregister(seg)


def prepare_stream(args, rec):
    """Commit the first segment before an RS request waits in the client queue."""
    sp = {"temperature": 0.0, "max_new_tokens": rec["max_new"], "ignore_eos": True}
    with LOCK:
        if rec["instance"] == "A":
            url, role, recv = args.url, "A", None
            if getattr(args, "router", None) is not None:
                url, role, recv = args.router.destination()
        else:
            recv = rec["receiver"]
            url, role = RECV[recv - 1]["url"], "B_own"
        payload = {"input_ids": rec["prompt_ids"], "routed_dp_rank": rec["rank_asked"], "stream": True,
                   "sampling_params": dict(sp)}
        if getattr(args, "unrouted_tp", False):
            payload.pop("routed_dp_rank")
        seg = None
        if CUT["signal"] is None:
            seg = new_segment(rec, role, url, rec["prompt_ids"], rec["max_new"], recv, rec["rank_asked"],
                              args.ttft_timeout if hasattr(getattr(args, "router", None), "wait_receiver") else None)
        else:
            rec["error"] = "the client was cut before this stream was dispatched"
    return seg, payload


def run_stream(args, rec, prepared=None):
    sp = {"temperature": 0.0, "max_new_tokens": rec["max_new"], "ignore_eos": True}
    try:
        seg, payload = prepare_stream(args, rec) if prepared is None else prepared
        if seg is not None:
            seg = run_segment(rec, seg, payload, rec["max_new"], args,
                              bool(RECV) and rec["instance"] == "A" and not getattr(args, "router", None))
        while seg is not None and seg["outcome"] != "complete":
            if getattr(args, "router", None) is not None and seg["role"] == "A":
                args.router.await_stop(min(args.timeout, 120), cut_now)
            with LOCK:
                remaining = rec["max_new"] - len(rec["ids"])
                consistent = len(rec["ids"]) == rec["tokens"] and rec["prefix_violations"] == 0
                ctx = rec["prompt_ids"] + rec["ids"]
                why = None
                if remaining <= 0:
                    why = None  # every token already arrived: nothing to migrate
                elif rec["instance"] != "A" or not RECV:
                    why = "no migration (observer or a receiver's own request)"
                elif rec["migrations"] >= MIGRATION_LIMIT:
                    why = "migration limit %d reached" % MIGRATION_LIMIT
                elif CUT["signal"] is not None:
                    why = "the client was cut, no new migration"
                elif not consistent:
                    why = "token ids inconsistent with the counts: refusing to migrate a corrupt context"
                elif getattr(args, "router", None) is not None and (seg["role"] != "A" or not args.router.stopped):
                    why = "the router reroutes only requests interrupted on the original A after the stamped stop"
                go = remaining > 0 and not why
                if why:
                    rec["error"] = "segment %d ended %s (%s): %s" % (len(rec["segments"]) - 1, seg["outcome"],
                                                                     seg["detail"], why)
                if go:
                    dest = rec["rank_asked"] if args.b_route == "same" else None
                    pick, cands = choose_receiver(ctx, args.b_select, args.kv_block, dest)
                    rec["migrations"] += 1
                    payload = {"input_ids": ctx, "stream": True, "sampling_params": dict(sp, max_new_tokens=remaining)}
                    if args.b_route == "same" and not getattr(args, "unrouted_tp", False):
                        payload["routed_dp_rank"] = rec["rank_asked"]
                    k = pick["receiver"]
                    seg = new_segment(rec, "B", RECV[k - 1]["url"], ctx, remaining, k, dest,
                                      args.ttft_timeout if hasattr(getattr(args, "router", None), "wait_receiver") else None)
                    seg["selection"] = {"policy": args.b_select, "chosen": k, "candidates": cands}
            if not go:
                break
            seg = run_segment(rec, seg, payload, remaining, args, False)
        with LOCK:
            rec["done"] = bool(seg) and seg["done"] and seg["outcome"] == "complete"
            rec["finish_reason"] = seg["finish_reason"] if seg else None
    except Exception as e:  # noqa: BLE001
        with LOCK:
            rec["error"] = repr(e)[:300]
    with LOCK:
        rec["t_end"] = time.time()
        rec["ended"] = True


def summarize(rec):
    """Per-stream readings that need no stop time (baseline_summary.py adds the stop-relative ones)."""
    rec["n_ids"] = len(rec["ids"])
    pos = [a[0] for a in rec["arrivals"]]
    rec["positions_ok"] = (rec["n_ids"] == rec["tokens"] and rec["prefix_violations"] == 0
                           and pos == sorted(set(pos)) and (not pos or pos[-1] == rec["tokens"]))
    rec["completed"] = rec["positions_ok"] and rec["tokens"] == rec["max_new"] and not rec.get("error")
    arr = rec["arrivals"]
    gaps = [(arr[k][1] - arr[k - 1][1], arr[k - 1][0], arr[k][0]) for k in range(1, len(arr))]
    if gaps:
        g = max(gaps)
        rec["max_gap_s"], rec["max_gap_after_token"], rec["max_gap_before_token"] = round(g[0], 4), g[1], g[2]
        steady = sorted(x[0] for x in gaps)
        rec["median_gap_s"] = round(steady[len(steady) // 2], 4)
    for seg in rec["segments"]:
        if seg["t_first"] is not None:
            seg["ttft_s"] = round(seg["t_first"] - seg["t_send"], 4)
            if seg["n"] > seg["n_first"] and seg["t_last"] > seg["t_first"]:
                seg["decode_tok_s"] = round((seg["n"] - seg["n_first"]) / (seg["t_last"] - seg["t_first"]), 3)


def load_prompts(args, n):
    if args.prompts_file and args.prompt_repeat:
        raise SystemExit("--prompts-file and --prompt-repeat exclude each other")
    if not args.prompts_file:
        tpl, src = (ctx_prompt.template(args.prompt_repeat), "ctx%d" % args.prompt_repeat) if args.prompt_repeat \
            else (PROMPT, "fixed41")
        return [{"source": src, "text": tpl.format(i=i)} for i in range(n)]
    rows = json.load(open(args.prompts_file))["prompts"]
    if len(rows) < n:
        raise SystemExit("prompts file has %d prompts, %d streams asked" % (len(rows), n))
    return [{"source": "sharegpt:%s" % rows[i]["id"], "text": SHAREGPT_PREFIX.format(i=i) + rows[i]["text"]}
            for i in range(n)]


def int_list(txt):
    return [int(x) for x in txt.split(",")] if txt else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="instance A")
    ap.add_argument("--migrate-url", default=None,
                    help="the receivers, comma separated (one or two); absent = observer mode, never migrates")
    ap.add_argument("--b-route", choices=("same", "none"), default="same",
                    help="routed_dp_rank of a migrated request: the stream's own rank, or none (B's balancer)")
    ap.add_argument("--b-select", choices=("least_outstanding", "cache_aware"), default="least_outstanding")
    ap.add_argument("--kv-block", type=int, default=1, help="cache_aware: the predicted hit is floored to this")
    ap.add_argument("--b-prewarm-on", default="", help="receiver indices (1-based) that serve every A prompt first")
    ap.add_argument("--b-load-ranks", default="",
                    help="each receiver's own requests: one list for every receiver, or one per receiver split by ';'")
    ap.add_argument("--b-load-max-new", type=int, default=0, help="their tokens (default 2 x --max-new)")
    ap.add_argument("--b-load-prompt-repeat", type=int, default=None,
                    help="their prompt: ctx_prompt blocks, 0 = the 41-token prompt; absent = the A streams' prompt")
    ap.add_argument("--ranks", required=True, help="comma list: one stream per entry, pinned to that rank on A")
    ap.add_argument("--max-new", type=int, default=1500)
    ap.add_argument("--stall-s", type=float, default=2.0)
    ap.add_argument("--ttft-timeout", type=float, default=300.0)
    ap.add_argument("--timeout", type=float, default=900.0, help="wait after a token when the stall detector is off")
    ap.add_argument("--prompts-file", default=None, help="sample_sharegpt.py output; absent = the 41-token prompts")
    ap.add_argument("--prompt-repeat", type=int, default=0,
                    help="harness/lib/ctx_prompt.py blocks (41 + about 93 tokens each: 344 is about 32K); 0 = 41 tokens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--h8-cell", help="registered cell JSON, enables the idle-receiver router")
    args = ap.parse_args()
    if args.h8_cell:
        import h8_workload
        return h8_workload.run(args, sys.modules[__name__])
    urls = [u for u in (args.migrate_url or "").split(",") if u]
    if len(urls) > 2:
        raise SystemExit("--migrate-url takes one or two receivers")
    if (args.b_load_ranks or args.b_prewarm_on or args.b_select != "least_outstanding"
            or args.b_load_prompt_repeat is not None) and not urls:
        raise SystemExit("--b-load-ranks, --b-load-prompt-repeat, --b-prewarm-on and --b-select need --migrate-url")
    if args.kv_block < 1:
        raise SystemExit("--kv-block must be 1 or more")
    loads = args.b_load_ranks.split(";") if ";" in args.b_load_ranks else [args.b_load_ranks] * len(urls)
    if len(loads) != len(urls):
        raise SystemExit("--b-load-ranks has %d lists for %d receivers" % (len(loads), len(urls)))
    b_ranks = [int_list(x) for x in loads]
    prewarm_on = int_list(args.b_prewarm_on)
    if any(k < 1 or k > len(urls) for k in prewarm_on):
        raise SystemExit("--b-prewarm-on names a receiver that does not exist")
    RECV.extend({"receiver": k + 1, "url": u, "seen": []} for k, u in enumerate(urls))
    os.makedirs(args.out, exist_ok=True)
    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    ranks = int_list(args.ranks)
    plan = [("A", r, None) for r in ranks] + [("B", r, k + 1) for k, rr in enumerate(b_ranks) for r in rr]
    prompts = load_prompts(args, len(plan))
    if args.b_load_prompt_repeat is not None:
        n = args.b_load_prompt_repeat
        tpl = ctx_prompt.template(n)
        prompts = [p if inst == "A" else {"source": "ctx%d" % n if n > 0 else "fixed41", "text": tpl.format(i=i)}
                   for i, (p, (inst, _, _)) in enumerate(zip(prompts, plan))]
    models, bad = model_identity([args.url] + urls)
    if bad:
        print("migrate_client: refused, model identity: %s" % "; ".join(bad), file=sys.stderr)
        return 2
    for i, (inst, r, recv) in enumerate(plan):
        if cut_now():
            break
        url = args.url if inst == "A" else urls[recv - 1]
        tok = post_json(url, "/tokenize", {"prompt": prompts[i]["text"]}, 60)
        rec = {"stream": i, "instance": inst, "rank_asked": r, "prompt_source": prompts[i]["source"],
               "prompt_text": prompts[i]["text"], "prompt_ids": list(tok["tokens"]),
               "max_new": args.max_new if inst == "A" else (args.b_load_max_new or 2 * args.max_new),
               "tokens": 0, "ids": [], "arrivals": [], "segments": [], "migrations": 0,
               "prefix_violations": 0, "ended": False, "done": False, "finish_reason": None, "error": None}
        if recv is not None:
            rec["receiver"] = recv
        STATE.append(rec)
    caps = []
    if urls and not cut_now():
        a_recs = [s for s in STATE if s["instance"] == "A"]
        caps = [receiver_capacity(u, [s for s in STATE if s.get("receiver") == k + 1], a_recs, args.b_route == "same")
                for k, u in enumerate(urls)]
        if not all(c["ok"] for c in caps):
            print("migrate_client: refused, receiver capacity: %s" % "; ".join(
                "%s: %s" % (c["url"], c["reason"]) for c in caps if not c["ok"]), file=sys.stderr)
            return 2
    prewarm = []
    for k in prewarm_on:
        for s in STATE:
            if s["instance"] != "A" or cut_now():
                continue
            row = {"receiver": k, "stream": s["stream"], "input_len": len(s["prompt_ids"]), "t_send": time.time()}
            try:
                post_json(urls[k - 1], "/generate", {"input_ids": s["prompt_ids"], "routed_dp_rank": s["rank_asked"],
                                                     "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}}, 600)
            except Exception as e:  # noqa: BLE001
                raise SystemExit("prewarm of receiver %d failed: %r" % (k, e))
            RECV[k - 1]["seen"].append({"rank": s["rank_asked"], "ids": list(s["prompt_ids"]), "seg": None})
            row["t_return"] = time.time()
            prewarm.append(row)
    cut_now()
    t_start = time.time()
    threads = [threading.Thread(target=run_stream, args=(args, s), daemon=True) for s in STATE]
    for t in threads:
        t.start()
    prog = os.path.join(args.out, "progress.json")
    a_streams = [s for s in STATE if s["instance"] == "A"]
    b_streams = [s for s in STATE if s["instance"] == "B"]
    t_prog = 0.0
    while True:  # the cut lands within 0.05 s of the signal
        final = freeze()
        if final is not None:
            break
        if time.time() - t_prog >= 1.0:
            with LOCK:
                t_prog = time.time()
                snap = {"t": t_prog, "tokens": [s["tokens"] for s in a_streams],
                        "ended": [s["ended"] for s in a_streams], "migrated": [s["migrations"] for s in a_streams],
                        "b_load_tokens": [s["tokens"] for s in b_streams],
                        "b_load_ended": [s["ended"] for s in b_streams]}
            with open(prog + ".tmp", "w") as f:
                json.dump(snap, f)
            os.replace(prog + ".tmp", prog)
        time.sleep(0.05)
    complete = CUT["signal"] is None
    for s in final:
        summarize(s)
    ledger = {"schema": "e39_b4_migrate_v4", "url": args.url, "migrate_url": args.migrate_url,
              "receivers": [{"receiver": r["receiver"], "url": r["url"]} for r in RECV],
              "mode": "migrate" if urls else "observe", "migration_limit": MIGRATION_LIMIT,
              "b_route": args.b_route, "b_select": args.b_select, "kv_block": args.kv_block,
              "model_info": models, "receiver_capacity": caps, "b_prewarm_on": prewarm_on, "prewarm": prewarm,
              "ranks": ranks, "b_load_ranks": [r for rr in b_ranks for r in rr], "b_load_ranks_per_receiver": b_ranks,
              "b_load_prompt_repeat": args.b_load_prompt_repeat, "max_new": args.max_new, "stall_s": args.stall_s, "ttft_timeout": args.ttft_timeout,
              "timeout": args.timeout, "prompts_file": args.prompts_file, "prompt_repeat": args.prompt_repeat,
              "client_host": os.uname().nodename.split(".")[0], "t_start": t_start, "complete": complete,
              "cut_signal": CUT["signal"], "t_cut": CUT["t"], "t_signal_received": CUT_REQ["t"],
              "flush_confirmed": False, "streams": final}
    path = os.path.join(args.out, "streams.json")
    back = write_json(path, ledger)
    if back.get("streams") != json.loads(json.dumps(final)) or back.get("complete") is not complete:
        print("migrate_client: the ledger read back differs from the ledger written", file=sys.stderr)
        return 4
    ledger["flush_confirmed"] = True
    if write_json(path, ledger).get("flush_confirmed") is not True:
        print("migrate_client: the confirmation did not read back", file=sys.stderr)
        return 4
    if not complete:
        with open(os.path.join(args.out, "streams.flushed"), "w") as f:
            f.write("%s %d\n" % (CUT["signal"], time.time_ns()))
            f.flush()
            os.fsync(f.fileno())
    print(json.dumps([{k: s.get(k) for k in ("stream", "instance", "rank_asked", "tokens", "migrations", "completed",
                                              "max_gap_s", "error")} for s in final]))
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
