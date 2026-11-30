#!/usr/bin/env python3
"""stream client: N streaming requests, each pinned to a data-parallel rank, with per-token arrival times.

Usage:
  pinned_streams.py --url http://HOST:PORT --ranks 0,1,2,3,3 --max-new 400 --out DIR [--prompt-tokens-hint 200]
Outputs in DIR: progress.json (live), streams.json (final ledger). Exit 0 when every stream ended (finished or error).
"""
import argparse
import json
import os
import threading
import time
import urllib.request

PROMPT = ("Write a long, detailed and careful explanation of how a bill becomes a law in a parliamentary system, "
          "with numbered steps, and then explain the same process again for a presidential system. Stream number {i}.")


def run_stream(i, rank, args, state):
    rec = state[i]
    payload = {"text": PROMPT.format(i=i), "routed_dp_rank": rank, "stream": True,
               "sampling_params": {"temperature": 0.0, "max_new_tokens": args.max_new, "ignore_eos": True}}
    req = urllib.request.Request(args.url + "/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    rec["t_start"] = time.time()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    rec["done"] = True
                    break
                try:
                    obj = json.loads(body)
                except ValueError:
                    continue
                meta = obj.get("meta_info", {})
                n = meta.get("completion_tokens")
                now = time.time()
                ids = obj.get("output_ids")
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
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
    rec["t_end"] = time.time()
    rec["ended"] = True


def summarize(rec):
    # positions check: every completion position delivered exactly once (no duplicate, no gap)
    rec["n_ids"] = len(rec["ids"])
    rec["positions_ok"] = rec["n_ids"] == rec["tokens"] and rec["prefix_violations"] == 0
    arr = rec["arrivals"]
    gaps = [(arr[k][1] - arr[k - 1][1], arr[k - 1][0], arr[k][0]) for k in range(1, len(arr))]
    if gaps:
        g = max(gaps)
        rec["max_gap_s"] = round(g[0], 3)
        rec["max_gap_after_token"] = g[1]
        rec["max_gap_before_token"] = g[2]
        steady = sorted(x[0] for x in gaps)
        rec["median_gap_s"] = round(steady[len(steady) // 2], 4)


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
              "done": False, "ids": [], "prefix_violations": 0} for i, r in enumerate(ranks)]
    threads = [threading.Thread(target=run_stream, args=(i, r, args, state), daemon=True) for i, r in enumerate(ranks)]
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
    ledger = {"schema": "e39_pinned_streams_v1", "url": args.url, "ranks": ranks, "max_new": args.max_new,
              "streams": state}
    with open(os.path.join(args.out, "streams.json"), "w") as f:
        json.dump(ledger, f, indent=1)
    print(json.dumps([{k: s.get(k) for k in ("stream", "rank_asked", "dp_rank", "tokens", "done", "max_gap_s",
                                              "max_gap_after_token", "median_gap_s", "positions_ok", "error")}
                      for s in state]))


if __name__ == "__main__":
    main()
