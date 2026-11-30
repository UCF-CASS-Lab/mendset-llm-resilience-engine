#!/usr/bin/env python3
"""N1 qualification bank: the stream client with a FLUSH PATH.
A NEW wrapper around harness/lib/pinned_streams.py, which is never edited here (other chains read it): the streams, the
per-token arrival times, the progress file and the per-stream summary are that file's own (run_stream, summarize).

Usage: n1_streams.py --url http://HOST:PORT --ranks 0,1,2,3,3 --max-new 600 --timeout 900 --out DIR
"""
import argparse
import copy
import json
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pinned_streams as ps  # noqa: E402  the client itself, reused unchanged

CUT = {"signal": None, "t": None}


def on_signal(signum, _frame):
    if CUT["signal"] is None:
        CUT["signal"], CUT["t"] = signal.Signals(signum).name, time.time()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path) as f:
        return json.load(f)


def snapshot(state):
    for _ in range(20):  # the stream threads may still append while a parked instance is silent: copy until stable
        try:
            return copy.deepcopy(state)
        except RuntimeError:
            time.sleep(0.05)
    return copy.deepcopy(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    ranks = [int(x) for x in args.ranks.split(",")]
    state = [{"stream": i, "rank_asked": r, "dp_rank": None, "tokens": 0, "arrivals": [], "ended": False,
              "done": False, "ids": [], "prefix_violations": 0} for i, r in enumerate(ranks)]
    threads = [threading.Thread(target=ps.run_stream, args=(i, r, args, state), daemon=True)
               for i, r in enumerate(ranks)]
    for t in threads:
        t.start()
    prog = os.path.join(args.out, "progress.json")
    while not all(s["ended"] for s in state) and CUT["signal"] is None:
        snap = {"t": time.time(), "tokens": [s["tokens"] for s in state], "ended": [s["ended"] for s in state]}
        with open(prog + ".tmp", "w") as f:
            json.dump(snap, f)
        os.replace(prog + ".tmp", prog)
        time.sleep(1.0)
    complete = CUT["signal"] is None
    final = snapshot(state)
    for s in final:
        ps.summarize(s)
    ledger = {"schema": "e39_n1_streams_v1", "url": args.url, "ranks": ranks, "max_new": args.max_new,
              "complete": complete, "cut_signal": CUT["signal"], "t_cut": CUT["t"], "flush_confirmed": False,
              "streams": final}
    path = os.path.join(args.out, "streams.json")
    back = write_json(path, ledger)
    ok = back.get("streams") == json.loads(json.dumps(final)) and back.get("complete") is complete
    if not ok:
        print("n1_streams: the ledger read back differs from the ledger written", file=sys.stderr)
        return 4
    ledger["flush_confirmed"] = True
    back = write_json(path, ledger)
    if back.get("flush_confirmed") is not True:
        print("n1_streams: the confirmation did not read back", file=sys.stderr)
        return 4
    if not complete:
        with open(os.path.join(args.out, "streams.flushed"), "w") as f:
            f.write(f"{CUT['signal']} {time.time_ns()}\n")
            f.flush()
            os.fsync(f.fileno())
    print(json.dumps([{k: s.get(k) for k in ("stream", "rank_asked", "dp_rank", "tokens", "done", "max_gap_s",
                                              "max_gap_after_token", "median_gap_s", "positions_ok", "error")}
                      for s in final]))
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
