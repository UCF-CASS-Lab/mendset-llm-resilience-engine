#!/usr/bin/env python3
"""stream client: N streaming requests, each pinned to a data-parallel rank, with per-token arrival times.

Usage:
  pinned_streams_v18.py --url http://HOST:PORT --ranks 0,1,2,3,3 --max-new 400 --out DIR
Outputs in DIR: progress.json (live), events.jsonl (every line as it arrives, the decoded text in raw, or raw_hex if it
is not UTF-8), compressed to events.jsonl.gz at the end and then removed, and streams.json last (the final ledger, its
events_sha256 names the events file). A killed client leaves events.jsonl and no streams.json. Exit 0 when every
stream ended (finished or error).
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import threading
import time
import urllib.request

PROMPT = ("Write a long, detailed and careful explanation of how a bill becomes a law in a parliamentary system, "
          "with numbered steps, and then explain the same process again for a presidential system. Stream number {i}.")


FINISH_OK = ("length", "stop")


def run_stream(i, rank, args, state, events):
    rec = state[i]
    payload = {"text": PROMPT.format(i=i), "routed_dp_rank": rank, "stream": True,
               "sampling_params": {"temperature": 0.0, "max_new_tokens": args.max_new, "ignore_eos": True}}
    req = urllib.request.Request(args.url + "/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    rec["t_start"] = time.time()
    last_fin = None  # finish_reason of the last data event, which must be a success before [DONE]
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for k, raw in enumerate(resp):
                try:
                    text = raw.decode("utf-8")  # strict: bad bytes are kept as hex and fail the check
                    events(i, k, {"raw": text})
                except UnicodeDecodeError:
                    events(i, k, {"raw_hex": raw.hex()})
                    rec["unchecked_events"] += 1
                    continue
                line = text.strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    rec["unchecked_events"] += 1  # SGLang sends only data lines and blank separators
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    rec["done"] = True
                    if not (isinstance(last_fin, dict) and last_fin.get("type") in FINISH_OK):
                        rec["error"] = rec.get("error") or f"no successful finish before [DONE]: {last_fin!r}"
                    break
                try:
                    obj = json.loads(body)
                except ValueError:
                    obj = None
                if not isinstance(obj, dict) or not isinstance(obj.get("meta_info", {}), dict):
                    rec["unchecked_events"] += 1
                    last_fin = None
                    continue
                meta = obj.get("meta_info", {})
                last_fin = meta.get("finish_reason")
                if last_fin and not (isinstance(last_fin, dict) and last_fin.get("type") in FINISH_OK):
                    rec["error"] = rec.get("error") or f"finish not a success: {last_fin!r}"
                n = meta.get("completion_tokens")
                now = time.time()
                ids = obj.get("output_ids")
                if (type(n) is not int or not isinstance(ids, list)
                        or not all(type(x) is int for x in ids)):
                    rec["unchecked_events"] += 1  # an event the position check cannot read fails it
                else:
                    if len(ids) != n:
                        rec["count_mismatches"] += 1
                    if n <= rec["tokens"]:
                        # same count and same ids: a refresh with nothing new, anything else repeats a position
                        same = n == rec["tokens"] and ids == rec["ids"]
                        rec["refresh_events" if same else "repeated_positions"].append([n, now, len(ids)])
                if ids is not None:
                    # cumulative token ids: a later chunk must extend the earlier one, never rewrite or repeat it
                    if ids[:len(rec["ids"])] != rec["ids"]:
                        rec["prefix_violations"] += 1
                    rec["ids"] = list(ids)
                if n is not None and n > rec["tokens"]:
                    rec["arrivals"].append([int(n), now])
                    rec["tokens"] = int(n)
                rec["dp_rank"] = meta.get("dp_rank", rec["dp_rank"])
                if meta.get("finish_reason"):
                    rec["finish_reason"] = meta["finish_reason"]
                rec["text_tail"] = (obj.get("text") or "")[-120:]
        if not rec["done"]:
            rec["error"] = rec.get("error") or "end of stream before [DONE]"
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
    rec["t_end"] = time.time()
    rec["ended"] = True


def summarize(rec):
    # positions check: every completion position delivered exactly once (no duplicate, no gap), read per event
    rec["n_ids"] = len(rec["ids"])
    rec["positions_ok"] = (rec["n_ids"] == rec["tokens"] and rec["prefix_violations"] == 0
                           and rec["count_mismatches"] == 0 and rec["unchecked_events"] == 0
                           and not rec["repeated_positions"]
                           and not rec["refresh_events"])
    arr = rec["arrivals"]
    gaps = [(arr[k][1] - arr[k - 1][1], arr[k - 1][0], arr[k][0]) for k in range(1, len(arr))]
    if gaps:
        g = max(gaps)
        rec["max_gap_s"] = round(g[0], 3)
        rec["max_gap_after_token"] = g[1]
        rec["max_gap_before_token"] = g[2]
        steady = sorted(x[0] for x in gaps)
        rec["median_gap_s"] = round(steady[len(steady) // 2], 4)


def finish_events(plain, ev):
    """Compress the plain events file to ev, hash ev in chunks, then remove the plain file. Returns the sha256."""
    with open(plain, "rb") as src, gzip.open(ev, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    h = hashlib.sha256()
    with open(ev, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    os.remove(plain)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--ranks", required=True, help="comma list: one stream per entry, pinned to that rank")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ranks = [int(x) for x in args.ranks.split(",")]
    state = [{"stream": i, "rank_asked": r, "dp_rank": None, "tokens": 0, "arrivals": [], "ended": False,
              "done": False, "ids": [], "prefix_violations": 0, "count_mismatches": 0, "unchecked_events": 0,
              "repeated_positions": [], "refresh_events": []} for i, r in enumerate(ranks)]
    # every received line goes to disk as it arrives (line buffered), so a killed client leaves partial evidence
    plain = os.path.join(args.out, "events.jsonl")
    evf, lock = open(plain, "w", buffering=1), threading.Lock()

    def events(i, k, row):
        line = json.dumps({"stream": i, "k": k, "t": time.time(), **row}) + "\n"
        with lock:
            evf.write(line)

    threads = [threading.Thread(target=run_stream, args=(i, r, args, state, events), daemon=True)
               for i, r in enumerate(ranks)]
    for t in threads:
        t.start()
    prog = os.path.join(args.out, "progress.json")
    while not all(s["ended"] for s in state):
        snap = {"t": time.time(), "tokens": [s["tokens"] for s in state], "ended": [s["ended"] for s in state]}
        with open(prog + ".tmp", "w") as f:
            json.dump(snap, f)
        os.replace(prog + ".tmp", prog)
        time.sleep(1.0)
    for s in state:
        summarize(s)
    evf.close()
    # the events file is final before streams.json, whose existence a driver reads as the end of the client
    ev_sha = finish_events(plain, os.path.join(args.out, "events.jsonl.gz"))
    # schema kept at v1 (its readers check the name): every v1 field is kept, positions_ok is stricter
    ledger = {"schema": "e39_pinned_streams_v1", "client": "pinned_streams_v18", "url": args.url, "ranks": ranks,
              "max_new": args.max_new, "events_file": "events.jsonl.gz", "events_sha256": ev_sha, "streams": state}
    with open(os.path.join(args.out, "streams.json"), "w") as f:
        json.dump(ledger, f, indent=1)
    print(json.dumps([{k: s.get(k) for k in ("stream", "rank_asked", "dp_rank", "tokens", "done", "max_gap_s",
                                              "max_gap_after_token", "median_gap_s", "positions_ok", "error")}
                      for s in state]))


if __name__ == "__main__":
    main()
