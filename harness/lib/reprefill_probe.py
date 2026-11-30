#!/usr/bin/env python3
"""comparator for the kill-position sweep: what re-prefilling the lost context would cost.

Usage: reprefill_probe.py --url http://HOST:PORT --streams DIR/streams.json --target K --out DIR/reprefill.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinned_streams import PROMPT  # noqa: E402
from teacher_check import post, prompt_ids, write_ledger  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--streams", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument('--teacher-ledger', help='Stop without sending requests after this teacher reported engine loss')
    args = ap.parse_args()
    with open(args.streams) as f:
        led = json.load(f)
    res = {"schema": "e39_reprefill_v1", "streams_file": args.streams, "target": args.target, "rows": [],
           "errors": []}
    if args.teacher_ledger:
        # A missing or mismatched supplied ledger cannot certify a usable engine.
        try:
            with open(args.teacher_ledger) as f:
                teacher = json.load(f)
            if teacher.get('streams_file') != args.streams or teacher.get('url') != args.url:
                raise ValueError('teacher ledger belongs to another request source or URL')
            if teacher.get('engine_lost'):
                res['engine_lost'] = teacher['engine_lost']
                raise ValueError('teacher could not confirm generation liveness')
            if teacher.get('completed') is not True:
                raise ValueError('teacher did not finish, possibly stopped by its outer time bound')
        except Exception as exc:  # noqa: BLE001
            res['errors'].append('re-prefill skipped: {!r}'.format(exc))
            write_ledger(args.out, res)
            print(json.dumps({'errors': res['errors']}))
            raise SystemExit(1)
    for s in led["streams"]:
        if s["rank_asked"] != args.target:
            continue
        try:
            pids = prompt_ids(args.url, PROMPT.format(i=s["stream"]), args.target)
            k = int(s.get("max_gap_after_token") or 0)
            ids = pids + s["ids"][:k]
            runs = []
            for _ in range(2):
                t0 = time.time()
                out = post(args.url, {"input_ids": ids, "routed_dp_rank": args.target,
                                      "sampling_params": {"temperature": 0.0, "max_new_tokens": 1}})
                runs.append({"wall_s": round(time.time() - t0, 4),
                             "e2e_latency_s": out.get("meta_info", {}).get("e2e_latency")})
            res["rows"].append({"stream": s["stream"], "prompt_tokens": len(pids), "generated_at_stop": k,
                                "context_tokens": len(ids), "runs": runs, "reprefill_s": runs[-1]["wall_s"]})
        except Exception as e:  # noqa: BLE001
            res["errors"].append(f"stream {s['stream']}: {e!r}")
    write_ledger(args.out, res)
    for r in res["rows"]:
        print(json.dumps({k: r[k] for k in ("stream", "context_tokens", "reprefill_s")}))
    print(json.dumps({"errors": res["errors"]}))


if __name__ == "__main__":
    main()
