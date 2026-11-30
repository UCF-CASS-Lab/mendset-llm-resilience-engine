#!/usr/bin/env python3
"""long-context loads for the draws and the C0 capacity runs.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agentx_load as ax  # noqa: E402

AX_SCHEMA = "e39.h11.agentx_subset.v1"
LB_SCHEMA = "e39.h11.longbench_subset.v1"
BASE_SEED = 3366532
AX_DATASET = ax.DATASET
LB_IDS_DIR = __import__('os').environ['MENDSET_DATA'] + '/longbench_v2/e39_h11'
AX_POLICY = {
    "block_size": 64, "min_input": 131200, "max_input": 196800, "max_output": 4096, "turns_per_trace": 16,
    "gap_s": 1.0, "nesting": "level k uses session indices 0 to k-1 on every rank",
    "selection": "lowest SHA256(agentx.select.v1|seed|trace_id) over traces with at least 16 eligible main turns",
    "eligible": "main-agent turn, min_input <= in <= max_input, 1 <= out <= max_output, in + out <= pool_tokens",
    "token_mapping": ax.POLICY["token_mapping"],
}
LB_POLICY = {
    "min_tokens": 131072, "output_tokens": 1024, "gap_s": 1.0,
    "nesting": "level k uses stream indices 0 to k-1 on every rank",
    "render": "LongBench v2 0shot.txt, pred.py replace order with strip(), one user message, the server chat encoder",
    "eligible": "min_tokens <= tokens and tokens + output_tokens <= item_ceiling_tokens (default pool_tokens), no truncation",
    "order": "lowest SHA256(longbench.select.v1|seed|item_id)",
    "assignment": "stream j (rank j mod R, index j div R) takes the ordered items at positions j, j + R*S, ... and cycles",
}
AX12_SCHEMA = "e39.h12.agentx_subset.v1"
LB12_SCHEMA = "e39.h12.longbench_subset.v1"
BAND_KEYS = ("min_input", "max_input", "output_tokens", "reserve_tokens", "charge_tokens")
_CAP = ("sessions per rank = min((pool - reserve_tokens) // (worst + charge_tokens), sources // ranks), "
        "fewer sources than ranks keeps the first ranks busy (the stop rank is listed first)")
AX12_FIXED = {
    "block_size": 64, "turns_per_trace": 16, "gap_s": 1.0, "nesting": AX_POLICY["nesting"],
    "selection": AX_POLICY["selection"], "token_mapping": AX_POLICY["token_mapping"], "capacity": _CAP,
    "eligible": "main-agent turn, min_input <= in <= max_input, every turn decodes output_tokens with ignore_eos",
}
LB12_FIXED = {
    "gap_s": 1.0, "nesting": LB_POLICY["nesting"], "render": LB_POLICY["render"], "order": LB_POLICY["order"],
    "capacity": _CAP, "eligible": "min_input <= tokens <= max_input, no truncation, output_tokens with ignore_eos",
    "assignment": "stream j (rank j mod R, index j div R) takes the ordered items at positions j, j + W, ... "
                  "(W = k*R, the streams of level k, dealt at load) once, never cycled, so no item repeats inside a draw",
}


def h12_policy(fixed, lo, hi, out, reserve, charge):
    return dict(fixed, min_input=lo, max_input=hi, output_tokens=out, reserve_tokens=reserve, charge_tokens=charge)


def h12_cap(p, pool, worst, sources, ranks):
    """Sessions per rank and the busy ranks: the pool after the anchor reserve, charged as the harness does, and the
    source count (traces or items). Fewer sources than ranks keeps the first ranks, one session each."""
    fit = footprint_cap(pool - p["reserve_tokens"], worst + p["charge_tokens"])
    if fit < 1:
        raise ValueError("no session fits")
    cap = min(fit, sources // len(ranks))
    return (cap, ranks) if cap >= 1 else (1, ranks[:sources])


def lb12_deal(sessions, ranks, level):
    """LongBench: the built stream j (rank j mod R, index j div R) holds the slot's ordered items j, j + W...
    Deal them again over the level's own k*R streams (stream j takes order[j::k*R]): disjoint, every item once."""
    pos = lambda s: s["session_index"] * len(ranks) + ranks.index(s["dp_rank"])
    streams = sorted(sessions, key=pos)
    order = [t for _, t in sorted(((pos(s) + i * len(streams), t) for s in streams for i, t in enumerate(s["turns"])),
                                  key=lambda x: x[0])]
    w = level * len(ranks)
    out = [dict(s, turns=[dict(t, index=i) for i, t in enumerate(order[j::w])]) for j, s in enumerate(streams[:w])]
    used = [t["item"] for s in out for t in s["turns"]]
    assert len(used) == len(set(used)) == len(order), "LongBench items repeat or are lost"
    return out


def sha(data):
    return hashlib.sha256(data).hexdigest()


def footprint_cap(pool, worst):
    return pool // worst


def build_ax(dataset, pool, ranks, model, vocab, policy=None):
    if vocab <= 100000:
        raise ValueError("synthesized token IDs reach 99999, the vocabulary is too small")
    h12, p = policy is not None, policy or AX_POLICY
    digest, candidates, counts = hashlib.sha256(), [], {"traces": 0, "band_turns": 0, "band_turns_out_over_max": 0,
                                                        "band_turns_over_pool": 0, "eligible_turns": 0}
    with Path(dataset).open("rb") as f:
        for line_no, raw in enumerate(f, 1):
            digest.update(raw)
            trace = json.loads(raw)
            counts["traces"] += 1
            if trace.get("block_size") != 64 or trace.get("hash_id_scope") != "local":
                raise ValueError("expected 64-token blocks and trace-local hash IDs")
            turns = []
            for index, r in enumerate(trace["requests"]):
                if "requests" in r:
                    continue
                n, out, ids = r["in"], r["out"], r["hash_ids"]
                if n != 64 * len(ids):
                    raise ValueError("input length or block IDs malformed")
                if not p["min_input"] <= n <= p["max_input"]:
                    continue
                counts["band_turns"] += 1
                recorded = out
                if h12:
                    out = p["output_tokens"]
                elif not 1 <= out <= p["max_output"]:
                    counts["band_turns_out_over_max"] += 1
                    continue
                if n + out > pool:
                    counts["band_turns_over_pool"] += 1
                    continue
                turns.append({"index": index, "in": n, "out": out, "hash_ids": ids, "trace_t": r.get("t"),
                              "trace_think_s": r.get("think_time"), "source_model": r.get("model")})
                if h12:
                    turns[-1]["recorded_out"] = recorded
            counts["eligible_turns"] += len(turns)
            if len(turns) >= p["turns_per_trace"]:
                candidates.append({"id": trace["id"], "source_line": line_no, "source_line_sha256": sha(raw),
                                   "eligible_turns": len(turns), "turns": turns[:p["turns_per_trace"]]})
    counts["candidate_traces"] = len(candidates)
    if not candidates:
        raise ValueError("no trace has enough eligible turns in the band")
    worst = max(t["in"] + t["out"] for c in candidates for t in c["turns"])
    cap = footprint_cap(pool, worst)
    if h12:
        cap, ranks = h12_cap(p, pool, worst, len(candidates), ranks)
    if cap < 1 or len(candidates) < cap * len(ranks):
        raise ValueError(f"pool {pool} holds {cap} sessions per rank, {len(candidates)} candidate traces")
    slots = []
    for slot in (1, 2, 3):
        seed = BASE_SEED + slot - 1
        order = sorted(candidates, key=lambda t: (sha(f"agentx.select.v1|{seed}|{t['id']}".encode()), t["id"]))
        sessions = [dict(t, dp_rank=ranks[j % len(ranks)], session_index=j // len(ranks))
                    for j, t in enumerate(order[:cap * len(ranks)])]
        slots.append({"slot": slot, "seed": seed, "sessions": sessions})
    return {"schema": AX12_SCHEMA if h12 else AX_SCHEMA, "model": model, "vocab_size": vocab, "pool_tokens": pool, "dp_ranks": ranks,
            "worst_turn_tokens": worst, "sessions_per_rank_max": cap, "source": str(Path(dataset).resolve()),
            "source_sha256": digest.hexdigest(), "dataset": "semianalysisai/cc-traces-weka-062126",
            "license": "Apache-2.0", "policy": p, "counts": counts, "slots": slots,
            "token_count_note": "the traces carry no text: in is the recorded block count times 64, the client posts "
                                "exactly in synthesized token IDs, so every model's own tokenizer sees in tokens"}


def build_lb(counts_path, pool, ranks, model, ceiling, policy=None):
    meta = json.loads(Path(counts_path).read_text())
    h12, p = policy is not None, policy or LB_POLICY
    kept, excluded = [], []
    for r in meta["items"]:
        n = r["tokens"]
        if h12 and not p["min_input"] <= n <= p["max_input"]:
            excluded.append({"id": r["id"], "tokens": n, "reason": "outside the band %d to %d" % (p["min_input"], p["max_input"])})
        elif h12:
            if "offset" not in r:
                raise ValueError(f"item {r['id']} has no token ids in the ids file")
            kept.append({k: r[k] for k in ("id", "tokens", "offset", "prompt_sha256", "domain", "length", "data_index")})
        elif n < p["min_tokens"]:
            excluded.append({"id": r["id"], "tokens": n, "reason": "below 131072 rendered tokens"})
        elif n + p["output_tokens"] > ceiling:
            excluded.append({"id": r["id"], "tokens": n, "reason": f"input plus 1024 output exceeds {ceiling}"})
        elif "offset" not in r:
            raise ValueError(f"item {r['id']} has no token ids in the ids file")
        else:
            kept.append({k: r[k] for k in ("id", "tokens", "offset", "prompt_sha256", "domain", "length", "data_index")})
    if not kept:
        raise ValueError("no item in the band")
    worst = max(r["tokens"] for r in kept) + p["output_tokens"]
    cap = min(footprint_cap(pool, worst), len(kept) // len(ranks))
    if h12:
        cap, ranks = h12_cap(p, pool, worst, len(kept), ranks)
    if cap < 1:
        raise ValueError("no stream fits")
    slots = []
    for slot in (1, 2, 3):
        seed = BASE_SEED + slot - 1
        order = sorted(kept, key=lambda r: (sha(f"longbench.select.v1|{seed}|{r['id']}".encode()), r["id"]))
        width = cap * len(ranks)
        sessions = [{"id": f"lb{seed}s{j}", "dp_rank": ranks[j % len(ranks)], "session_index": j // len(ranks),
                     "turns": [{"index": i, "item": r["id"], "in": r["tokens"], "out": p["output_tokens"],
                                "offset": r["offset"], "prompt_sha256": r["prompt_sha256"]}
                               for i, r in enumerate(order[j::width])]} for j in range(width)]
        if h12:  # every item at most once per slot: the streams' item lists are disjoint and never cycle
            used = [t["item"] for s in sessions for t in s["turns"]]
            assert len(used) == len(set(used)) == len(kept), "LongBench items repeat or are lost"
        slots.append({"slot": slot, "seed": seed, "sessions": sessions})
    return {"schema": LB12_SCHEMA if h12 else LB_SCHEMA, "model": model, "model_key": meta["model_key"], "pool_tokens": pool, "item_ceiling_tokens": ceiling,
            "dp_ranks": ranks, "worst_item_tokens": worst, "sessions_per_rank_max": cap, "policy": p, "encoder": meta["encoder"],
            "data_sha256": meta["data_sha256"], "template_sha256": meta["template_sha256"],
            "ids_file": Path(meta["ids_file"]).name, "ids_sha256": meta["ids_sha256"],
            "counts": {"items": len(meta["items"]), "kept": len(kept), "excluded": len(excluded)},
            "items": [r["id"] for r in kept], "excluded": excluded, "slots": slots}


def load(path, registered, slot, level):
    raw, digest = ax.check_registered(path, registered)
    obj = json.loads(raw)
    if obj.get("schema") not in (AX_SCHEMA, LB_SCHEMA, AX12_SCHEMA, LB12_SCHEMA):
        raise ValueError("not a known long-load subset")
    p = obj["policy"]
    if obj["schema"] in (AX12_SCHEMA, LB12_SCHEMA):
        fixed = AX12_FIXED if obj["schema"] == AX12_SCHEMA else LB12_FIXED
        if p != h12_policy(fixed, *(p.get(k) for k in BAND_KEYS)):
            raise ValueError("subset policy differs from this client")
        if any(not p["min_input"] <= t["in"] <= p["max_input"] or t["out"] != p["output_tokens"]
               for sl in obj["slots"] for s in sl["sessions"] for t in s["turns"]):
            raise ValueError("a turn lies outside the band or decodes another output length")
    elif p != (AX_POLICY if obj["schema"] == AX_SCHEMA else LB_POLICY):
        raise ValueError("subset policy differs from this client")
    if [s["slot"] for s in obj["slots"]] != [1, 2, 3] or slot not in (1, 2, 3):
        raise ValueError("exactly three slots required")
    if not 1 <= level <= obj["sessions_per_rank_max"]:
        raise ValueError(f"level {level} outside 1 to {obj['sessions_per_rank_max']} sessions per rank")
    chosen = dict(obj["slots"][slot - 1])
    if obj["schema"] == LB12_SCHEMA:
        chosen["sessions"] = lb12_deal(chosen["sessions"], obj["dp_ranks"], level)
    else:
        chosen["sessions"] = [s for s in chosen["sessions"] if s["session_index"] < level]
    if len(chosen["sessions"]) != level * len(obj["dp_ranks"]) or len({s["id"] for s in chosen["sessions"]}) != len(chosen["sessions"]):
        raise ValueError("sessions are missing or repeated")
    for s in chosen["sessions"]:
        for t in s["turns"]:
            if t["in"] + t["out"] > obj["pool_tokens"]:
                raise ValueError("turn exceeds the pool")
    return obj, chosen, digest


class LongReplay(ax.Replay):
    """The replay with k sessions per rank, the subset's model name and LongBench prompts read from ids."""

    def __init__(self, obj, chosen, digest, out, url, duration_s, timeout_s, ids_dir, level, max_cycles=0):
        super().__init__(chosen, digest, out, url, duration_s, timeout_s, max_cycles)
        self.obj, self.level, self.ids = obj, level, None
        if obj["schema"] in (LB_SCHEMA, LB12_SCHEMA):
            path = Path(ids_dir) / obj["ids_file"]
            self.ids = path.open("rb")
            self.ids_lock = threading.Lock()
        if obj["schema"] == LB12_SCHEMA:
            self.max_cycles = 1  # a LongBench stream reads its items once, no item repeats inside a draw

    def prompt(self, session, turn, cycle, cache):
        if self.ids is None:
            return ax.synthesize(self.chosen["seed"], session["id"], cycle, turn["hash_ids"], cache)
        with self.ids_lock:
            self.ids.seek(4 * turn["offset"])
            blob = self.ids.read(4 * turn["in"])
        if sha(blob) != turn["prompt_sha256"]:
            raise ValueError(f"LongBench ids differ for item {turn['item']}")
        return list(struct.unpack(f">{turn['in']}I", blob))

    def worker(self, session):
        rank, cycle = session["dp_rank"], 0
        try:
            while not self.stop.is_set() and (not self.max_cycles or cycle < self.max_cycles):
                cache, prev = {}, None
                for turn in session["turns"]:
                    if self.stop.is_set():
                        return
                    prompt = self.prompt(session, turn, cycle, cache)
                    shared = 0  # AX: the leading blocks this turn shares with the session's previous turn
                    if prev is not None and "hash_ids" in turn:
                        for x, y in zip(prev, turn["hash_ids"]):
                            if x != y:
                                break
                            shared += 1
                    prev = turn.get("hash_ids")
                    with self.lock:
                        if self.stop.is_set():
                            return
                        i = self.seq
                        self.seq += 1
                        t0 = time.time_ns()
                        rid = f"h11-{self.chosen['seed']}-{rank}-{session['session_index']}-{cycle}-{turn['index']}"
                        self.led.write(ax.canonical({"ev": "start", "i": i, "t_ns": t0, "prompt_len": len(prompt),
                                       "max_new": turn["out"], "dp_rank": rank, "trace_id": session["id"],
                                       "session_index": session["session_index"], "item": turn.get("item"),
                                       "prefix_tokens": 64 * shared, "turn": turn["index"], "cycle": cycle, "seed": self.chosen["seed"], "id": rid,
                                       "prompt_sha256": sha(struct.pack(f">{len(prompt)}I", *prompt))}) + "\n")
                        if i == 0:
                            self.out.with_suffix(".started").touch(exist_ok=False)
                    result = ax.request(self.url, prompt, turn["out"], rank, rid, self.timeout_s, t0)
                    result.update(i=i, id=rid, trace_id=session["id"], turn=turn["index"], cycle=cycle,
                                  session_index=session["session_index"])
                    with self.lock:
                        self.led.write(ax.canonical(result) + "\n")
                        self.completed += int(result["success"])
                        self.failed += int(not result["success"])
                    if self.stop.wait(self.obj["policy"]["gap_s"]):
                        return
                cycle += 1
        except Exception as exc:
            with self.lock:
                self.thread_errors.append(f"rank {rank}: {type(exc).__name__}: {exc}")
            self.end_arrivals("worker error")
        finally:
            with self.lock:
                self.workers_done += 1


LOG_TIME = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
LOG_HIT = re.compile(r"Prefill batch.*#cached-token: (\d+)")
LOG_RETRACT = re.compile(r"[Rr]etract")


def server_window(logs, t0_ns, t1_ns):
    """The #cached-token sum and the retraction lines of the server logs between t0 and t1. The log prints the
    node's local time, read here in the reader's local time, so run it on a host in the nodes' zone."""
    hits, retracts, lines = 0, 0, 0
    for path in logs:
        with open(path, errors="replace") as f:
            for line in f:
                m = LOG_TIME.match(line)
                if not m:
                    continue
                t = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) * 1e9
                if not t0_ns - 1e9 <= t <= t1_ns + 1e9:
                    continue
                h = LOG_HIT.search(line)
                if h:
                    hits += int(h.group(1))
                    lines += 1
                retracts += bool(LOG_RETRACT.search(line))
    return {"cached_tokens": hits, "prefill_lines": lines, "retract_lines": retracts}


def capacity(ledger, logs=(), slack=0.25, hit_floor=0.9):
    """C0 capacity check of one level run. A lost request fails it in every mode.
    AX client rule: a later turn of a session counts as served from the cache when its TTFT over the session's
    first-turn TTFT is at most its new-token fraction plus the slack. AX log rule (with --server-log): the
    #cached-token sum is at least hit_floor times the shared prefix tokens of the later turns, and no retraction.
    LB: no retraction in the server log. Without a log, LB is the arithmetic capacity of its subset."""
    starts, ends = {}, {}
    for line in Path(ledger).read_text().splitlines():
        r = json.loads(line)
        if r.get("ev") in ("start", "end"):
            (starts if r["ev"] == "start" else ends)[r["i"]] = r
    lost = sum(1 for i in starts if not ends.get(i, {}).get("success"))
    lb = any(s.get("item") is not None for s in starts.values())
    first, late, prefix = {}, [], 0
    for i in sorted(starts):
        s, e = starts[i], ends.get(i)
        if e is None or not e["success"]:
            continue
        key = (s["dp_rank"], s["session_index"])
        if key not in first:
            first[key] = e["ttft_s"]
            continue
        prefix += s.get("prefix_tokens", 0)
        late.append((e["ttft_s"] / first[key], 1 - s.get("prefix_tokens", 0) / s["prompt_len"]))
    out = {"kind": "LB" if lb else "AX", "sessions": len(first), "later_requests": len(late), "lost": lost}
    if not lb:
        out.update(client_rule_ok=bool(late) and all(r <= f + slack for r, f in late), shared_prefix_tokens=prefix,
                   max_ttft_ratio_over_new_fraction=max((r - f for r, f in late), default=None))
    if logs:
        t0 = min(s["t_ns"] for s in starts.values())
        t1 = max(e["t_ns"] for e in ends.values())
        out.update(server_window(logs, t0, t1))
        out["log_rule_ok"] = out["retract_lines"] == 0 and (lb or out["cached_tokens"] >= hit_floor * prefix)
    rule = out.get("log_rule_ok") if logs else out.get("client_rule_ok")
    out["resident"] = None if rule is None else (lost == 0 and rule)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("build-ax")
    p.add_argument("--dataset", default=AX_DATASET)
    for q, kind in ((p, "ax"), (sub.add_parser("build-lb"), "lb")):
        q.add_argument("--pool-tokens", type=int, required=True)
        q.add_argument("--dp-ranks", default="0,1,2,3")
        q.add_argument("--model", required=True)
        q.add_argument("--out", required=True)
        if kind == "ax":
            q.add_argument("--vocab-size", type=int, required=True)
        else:
            q.add_argument("--counts", required=True)
            q.add_argument("--item-ceiling", type=int, default=0, help="input plus output bound per item, default the pool")
    for cmd in ("run", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--subset", required=True)
        p.add_argument("--registered", required=True)
        p.add_argument("--slot", type=int, choices=(1, 2, 3), required=True)
        p.add_argument("--sessions-per-rank", type=int, required=True)
        if cmd == "run":
            p.add_argument("--host", required=True)
            p.add_argument("--port", type=int, default=30000)
            p.add_argument("--out", required=True)
            p.add_argument("--duration-s", type=float, default=1800)
            p.add_argument("--request-timeout-s", type=float, default=1800)
            p.add_argument("--max-cycles", type=int, default=0)
            p.add_argument("--ids-dir", default=LB_IDS_DIR)
    p = sub.add_parser("inflight")
    p.add_argument("ledger")
    p.add_argument("--rank", type=int, choices=(0, 1, 2, 3), required=True)
    p = sub.add_parser("capacity")
    p.add_argument("ledger")
    p.add_argument("--server-log", action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.error("a command is required")
    if a.cmd in ("build-ax", "build-lb"):
        ranks = [int(x) for x in a.dp_ranks.split(",")]
        obj = (build_ax(a.dataset, a.pool_tokens, ranks, a.model, a.vocab_size) if a.cmd == "build-ax"
               else build_lb(a.counts, a.pool_tokens, ranks, a.model, a.item_ceiling or a.pool_tokens))
        with Path(a.out).open("x") as f:  # compact: the AX subsets carry every block ID
            f.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        print(ax.canonical({"counts": obj["counts"], "sessions_per_rank_max": obj["sessions_per_rank_max"]}))
        return 0
    if a.cmd == "inflight":
        ids = ax.inflight(a.ledger, a.rank)
        print(ax.canonical({"rank": a.rank, "in_flight": ids, "checked_ns": time.time_ns()}))
        return 0 if ids else 1
    if a.cmd == "capacity":
        r = capacity(a.ledger, a.server_log)
        print(ax.canonical(r))
        return 0 if r["resident"] else 3 if r["resident"] is None else 1
    obj, chosen, digest = load(a.subset, a.registered, a.slot, a.sessions_per_rank)
    if a.cmd == "verify":
        print(ax.canonical({"slot": a.slot, "seed": chosen["seed"], "subset_sha256": digest, "model": obj["model"],
                            "sessions_per_rank": a.sessions_per_rank, "sessions": [s["id"] for s in chosen["sessions"]]}))
        return 0
    if any(not math.isfinite(x) or x <= 0 for x in (a.duration_s, a.request_timeout_s)):
        raise ValueError("positive finite deadlines required")
    ax.MODEL = __import__("os").path.expandvars(obj["model"])  # the request body names the subset's model
    ax.POLICY = obj["policy"]  # the run meta records this subset's policy
    return LongReplay(obj, chosen, digest, a.out, f"http://{a.host}:{a.port}", a.duration_s, a.request_timeout_s,
                      a.ids_dir, a.sessions_per_rank, a.max_cycles).run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"h11_longload: REFUSED: {exc}")
