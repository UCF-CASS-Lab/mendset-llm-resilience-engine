#!/usr/bin/env python3
"""content check of a resume draw: re-score every delivered token with a clean prefill.

Usage: teacher_check.py --url http://HOST:PORT --streams DIR/streams.json --ranks 0,3 --out DIR/teacher.json
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinned_streams import PROMPT  # noqa: E402


# One request bound: 3 times the worst measured row, 411 s at 1040384 tokens with four ranks prefilling at once
def post(url, payload, timeout=1260):
    req = urllib.request.Request(url + "/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def generation_health(url, timeout=30):
    """Return a bounded generation-progress check, not the HTTP-only health route."""
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/health_generate', timeout=timeout) as r:
            if r.status == 200:
                return True, None
            return False, 'generation health HTTP {}'.format(r.status)
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)


def write_ledger(path, result):
    """Keep completed rows and the first error even if the outer harness times out."""
    directory = os.path.dirname(os.path.abspath(path))
    with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as f:
        tmp = f.name
        try:
            json.dump(result, f, indent=1)
            f.write('\n')
        except BaseException:
            os.unlink(tmp)
            raise
    try:
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def prompt_ids(url, text, rank):
    out = post(url, {"text": text, "routed_dp_rank": rank, "return_logprob": True, "logprob_start_len": 0,
                     "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}})
    return [x[1] for x in out["meta_info"]["input_token_logprobs"]]


def score(url, pids, oids, rank):
    out = post(url, {"input_ids": pids + oids, "routed_dp_rank": rank, "return_logprob": True,
                     "logprob_start_len": len(pids), "top_logprobs_num": 1,
                     "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}})
    meta = out["meta_info"]
    lps = meta["input_token_logprobs"]
    tops = meta["input_top_logprobs"]
    rows = []
    for j, tok in enumerate(oids):
        lp, tid = lps[j][0], lps[j][1]
        top = tops[j][0][1] if tops[j] else None
        rows.append((tid == tok, top == tok, lp))
    return rows, meta.get("dp_rank")


def part(rows):
    rows = [r for r in rows if r[2] is not None]
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "top1_agree": round(sum(r[1] for r in rows) / len(rows), 4),
            "mean_logprob": round(sum(r[2] for r in rows) / len(rows), 4),
            "ids_aligned": all(r[0] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--streams", required=True)
    ap.add_argument("--ranks", default="0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.streams) as f:
        led = json.load(f)
    res = {"schema": "e39_teacher_check_v1", "streams_file": args.streams, "url": args.url, "rows": [], "errors": [], "completed": False}
    ranks = [int(x) for x in args.ranks.split(',')]
    attempted = [0]
    total = len(led['streams']) * len(ranks)
    write_ledger(args.out, res)
    # The rows of different data-parallel ranks are independent requests, so each rank sends its rows in its own
    # thread, in the sequential order. The ledger keeps rows and errors in that order (stream, then rank).
    lock, done = threading.Lock(), {}

    def record(key, kind, item):
        with lock:
            done[key] = (kind, item)
            res["rows"] = [v for _, (k, v) in sorted(done.items()) if k == 'row']
            res["errors"] = [v for _, (k, v) in sorted(done.items()) if k == 'error']
            write_ledger(args.out, res)

    def lane(rank):
        for i, s in enumerate(led["streams"]):
            cut = s.get("max_gap_after_token") or 0     # tokens delivered before the pause
            for j in [j for j, r in enumerate(ranks) if r == rank]:
                with lock:
                    if 'engine_lost' in res:
                        return
                    attempted[0] += 1
                try:
                    text = PROMPT.format(i=s["stream"])
                    pids = prompt_ids(args.url, text, rank)
                    rows, served_on = score(args.url, pids, s["ids"], rank)
                    kind, item = 'row', {"stream": s["stream"], "owner_rank": s["rank_asked"], "scored_on": rank,
                                         "served_on": served_on, "pause_after_token": cut,
                                         "before": part(rows[:cut]), "after": part(rows[cut:])}
                except Exception as e:  # noqa: BLE001
                    kind, item = 'error', f"stream {s['stream']} rank {rank}: {e!r}"
                record((i, j), kind, item)
                if kind == 'error':
                    healthy, health_error = generation_health(args.url)
                    if not healthy:
                        with lock:
                            res.setdefault('engine_lost', {'first_error': item, 'health_error': health_error,
                                                           'reason': 'generation liveness not confirmed',
                                                           'skipped_rows': total - attempted[0]})
                            write_ledger(args.out, res)

    lanes = list(dict.fromkeys(ranks))
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        for f in [pool.submit(lane, r) for r in lanes]:
            f.result()
    res['completed'] = True
    write_ledger(args.out, res)
    for r in res["rows"]:
        print(json.dumps(r))
    print(json.dumps({"errors": res["errors"]}))
    if res['errors']:
        # prompted.py calls main() directly, so a returned status would be lost.
        raise SystemExit(1)


if __name__ == "__main__":
    main()
