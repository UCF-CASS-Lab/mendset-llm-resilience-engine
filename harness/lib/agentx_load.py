#!/usr/bin/env python3
"""Registered AgentX main-agent replay for the kill draws.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
from urllib.parse import urlsplit

DATASET = os.path.join(os.environ['MENDSET_DATA'], 'agentx_cc_traces/traces.jsonl')
SUBSET = "harness/data/E39/prep/plans/agentx_subset.json"
REGISTERED = "harness/data/E39/prep/plans/REGISTERED.sha256"
MODEL = "deepseek-ai/DeepSeek-V4-Flash"
SCHEMA = "e39.agentx_subset.v1"
BASE_SEED = 3366532
CASE_INDEX = 34
CASES = ("AGX_FL", "AGX_FLB3")
POLICY = {
    "block_size": 64, "min_input": 131072, "max_input_exclusive": 200000,
    "max_output": 4096, "context_cap": 262144, "turns_per_trace": 16,
    "sessions_per_dp_rank": 1, "dp_ranks": [0, 1, 2, 3], "gap_s": 1.0,
    "selection": "lowest SHA256(agentx.select.v1|seed|trace_id), first 16 eligible main turns in file order",
    "replay": "repeat each selected trace on its assigned rank, cycle in block namespace",
    "token_mapping": "SHAKE256(agentx.block.v1|seed|trace_id|cycle|hash_id), 64 big-endian u32 mod 99000 + 1000",
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def check_registered(path, registered):
    raw = Path(path).read_bytes()
    digest = sha(raw)
    return raw, digest


def eligible_turns(trace):
    if trace.get("block_size") != 64 or trace.get("hash_id_scope") != "local":
        raise ValueError("expected 64-token blocks and trace-local hash IDs")
    turns = []
    for index, r in enumerate(trace["requests"]):
        if "requests" in r:  # subagent groups are deliberately excluded
            continue
        n, out, ids = r.get("in"), r.get("out"), r.get("hash_ids")
        if type(n) is not int or type(out) is not int or not isinstance(ids, list):
            raise ValueError("malformed main-agent turn")
        if n != 64 * len(ids) or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("input length or local block ID is malformed")
        if not (POLICY["min_input"] <= n < POLICY["max_input_exclusive"] and 1 <= out <= POLICY["max_output"]):
            continue
        turns.append({"index": index, "in": n, "out": out, "hash_ids": ids,
                      "trace_t": r.get("t"), "trace_think_s": r.get("think_time"),
                      "source_model": r.get("model")})
    return turns


def select(candidates, seed):
    return sorted(candidates, key=lambda t: (sha(f"agentx.select.v1|{seed}|{t['id']}".encode()), t["id"]))[:4]


def build_subset(path):
    digest, candidates, seen = hashlib.sha256(), [], set()
    counts = {"traces": 0, "main_turns": 0, "eligible_turns": 0, "candidate_traces": 0}
    with Path(path).open("rb") as f:
        for line_no, raw in enumerate(f, 1):
            digest.update(raw)
            trace = json.loads(raw)
            if not isinstance(trace.get("id"), str) or trace["id"] in seen:
                raise ValueError("trace ID absent or duplicated")
            seen.add(trace["id"])
            turns = eligible_turns(trace)
            counts["traces"] += 1
            counts["main_turns"] += sum("requests" not in r for r in trace["requests"])
            counts["eligible_turns"] += len(turns)
            if len(turns) >= POLICY["turns_per_trace"]:
                candidates.append({"id": trace["id"], "source_line": line_no,
                                   "source_line_sha256": sha(raw), "eligible_turns": len(turns),
                                   "turns": turns[:POLICY["turns_per_trace"]]})
    if len(candidates) < 4:
        raise ValueError("fewer than four eligible traces")
    counts["candidate_traces"] = len(candidates)
    slots = []
    for slot in (1, 2, 3):
        seed = BASE_SEED + slot - 1
        sessions = [dict(t, dp_rank=rank) for rank, t in enumerate(select(candidates, seed))]
        slots.append({"slot": slot, "seed": seed, "sessions": sessions})
    return {"schema": SCHEMA, "source": str(Path(path).resolve()), "source_sha256": digest.hexdigest(),
            "dataset": "semianalysisai/cc-traces-weka-062126", "license": "Apache-2.0",
            "policy": POLICY, "counts": counts, "slots": slots}


def load_subset(path, registered, slot):
    raw, digest = check_registered(path, registered)
    obj = json.loads(raw)
    if obj.get("schema") != SCHEMA or canonical(obj.get("policy")) != canonical(POLICY):
        raise ValueError("subset schema or registered workload policy differs")
    if [s["slot"] for s in obj["slots"]] != [1, 2, 3] or slot not in (1, 2, 3):
        raise ValueError("exactly three subset slots required")
    chosen = obj["slots"][slot - 1]
    if chosen["seed"] != BASE_SEED + slot - 1:
        raise ValueError("unexpected subset seed")
    sessions = chosen["sessions"]
    if [s["dp_rank"] for s in sessions] != [0, 1, 2, 3] or len({s["id"] for s in sessions}) != 4:
        raise ValueError("four distinct traces pinned one per rank required")
    for session in sessions:
        turns = session["turns"]
        if len(turns) != POLICY["turns_per_trace"]:
            raise ValueError("wrong turn count")
        indices = [r["index"] for r in turns]
        if indices != sorted(set(indices)):
            raise ValueError("turn order or uniqueness differs")
        for r in turns:
            if not (type(r["in"]) is int and POLICY["min_input"] <= r["in"] < POLICY["max_input_exclusive"]
                    and type(r["out"]) is int and 1 <= r["out"] <= POLICY["max_output"]
                    and r["in"] + r["out"] <= POLICY["context_cap"]
                    and r["in"] == len(r["hash_ids"]) * 64
                    and all(type(h) is int and h >= 0 for h in r["hash_ids"])):
                raise ValueError("turn outside the registered token bounds")
    return chosen, digest


def block_ids(seed, trace_id, cycle, hash_id):
    key = f"agentx.block.v1|{seed}|{trace_id}|{cycle}|{hash_id}".encode()
    return [1000 + x % 99000 for x in struct.unpack(">64I", hashlib.shake_256(key).digest(256))]


def synthesize(seed, trace_id, cycle, hashes, cache):
    result = []
    for h in hashes:
        if h not in cache:
            cache[h] = block_ids(seed, trace_id, cycle, h)
        result.extend(cache[h])
    return result


_STOP_API = None


def stop_api():
    """Scope the existing v2 derivation to the three slots in this process only."""
    global _STOP_API
    if _STOP_API is None:
        import importlib.util
        import random_stop
        spec = importlib.util.spec_from_file_location('agentx_random_stop', random_stop.__file__)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        api.SLOTS = 3
        api.Refused = random_stop.Refused
        _STOP_API = api
    return _STOP_API


def load_plan(path, registered=None):
    api = stop_api()
    p = api.load(path, registered)
    if (p["schema"] != api.SCHEMA2 or p["case"] not in CASES or p["case_index"] != CASE_INDEX
            or p["seed"] != str(BASE_SEED) or p["flags"] != "admit" or p["control"] != "none"):
        raise ValueError("not a registered AgentX stop plan")
    return p


def sse_events(response, sock, deadline):
    """Parse complete SSE events, including comments, CRLF and multiple data lines."""
    data = []
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("request deadline")
        sock.settimeout(left)
        raw = response.readline(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("SSE line too large")
        if not raw:
            if data:
                raise ValueError("truncated SSE event")
            return
        line = raw.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)


def request(url, prompt, max_new, rank, request_id, timeout_s, start_ns):
    """One request, exact token counts, no automatic retry of a lost turn."""
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.query or u.fragment:
        raise ValueError("URL must be an HTTP(S) server base URL without query or fragment")
    endpoint = u.path.rstrip("/") + "/v1/completions"
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = cls(u.hostname, u.port, timeout=timeout_s)
    queued_ns, start_ns = start_ns, time.time_ns()
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    output, chunks, itl = [], [], []
    ttft = first_t = last_t = None
    finish, error, usage, done = None, "", None, False
    sockets = []

    def expire():
        # A wall deadline also bounds a peer that drips bytes without a newline.
        for sock in sockets or [conn.sock]:
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    timer = threading.Timer(timeout_s, expire)
    timer.daemon = True
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_new, "temperature": 0,
            "ignore_eos": True, "stream": True, "return_token_ids": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "routed_dp_rank": rank, "rid": request_id}
    try:
        timer.start()
        conn.request("POST", endpoint, body=canonical(body).encode(), headers={"Content-Type": "application/json"})
        sock = conn.sock
        sockets.append(sock)
        sock.settimeout(max(0.001, deadline - time.monotonic()))
        resp = conn.getresponse()
        if resp.status != 200:
            raise ValueError(f"HTTP {resp.status} {resp.reason}")
        for data in sse_events(resp, sock, deadline):
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise ValueError(f"server error: {event['error']}")
            if event.get("usage") is not None:
                usage = event["usage"]
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("expected one choice per stream")
            for choice in choices:
                if choice.get("index") != 0:
                    raise ValueError("unexpected choice index")
                ids = choice.get("token_ids", [])
                if not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids):
                    raise ValueError("missing or invalid incremental token_ids")
                returned_prompt = choice.get("prompt_token_ids")
                if returned_prompt is not None and returned_prompt != prompt:
                    raise ValueError("server changed prompt token IDs")
                if ids:
                    now = time.monotonic()
                    if first_t is None:
                        first_t, ttft = now, now - t0
                    else:
                        itl.append(now - last_t)
                    last_t = now
                    output.extend(ids)
                    chunks.append([time.time_ns(), len(output)])
                    if len(output) > max_new:
                        raise ValueError("more delivered tokens than requested")
                reason = choice.get("finish_reason")
                if reason is not None:
                    if reason != "length" or finish is not None:
                        raise ValueError(f"unexpected or repeated finish reason: {reason}")
                    finish = reason
            if event.get("usage") is not None and usage.get("completion_tokens") != len(output):
                raise ValueError("incremental usage disagrees with delivered token IDs")
        if not done:
            raise ValueError("EOF before [DONE]")
        if finish != "length" or len(output) != max_new:
            raise ValueError(f"short or aborted completion: {len(output)}/{max_new}, finish={finish}")
        if not isinstance(usage, dict) or usage.get("completion_tokens") != len(output) or usage.get("prompt_tokens") != len(prompt):
            raise ValueError("server usage absent or disagrees with delivered token IDs or prompt length")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[-2000:]
    finally:
        timer.cancel()
        conn.close()
    # latency_s ends at the last delivered token, as in bench_serving. E2E also
    # records the HTTP close separately so metadata-only chunks cannot inflate TPOT.
    latency = (last_t - t0) if last_t is not None else time.monotonic() - t0
    return {"ev": "end", "t_ns": time.time_ns(), "start_ns": start_ns, "queued_ns": queued_ns, "success": not error,
            "ttft_s": ttft, "latency_s": latency, "http_e2e_s": time.monotonic() - t0,
            "tpot_s": (latency - ttft) / (len(output) - 1) if len(output) > 1 else None,
            "itl_s": itl, "chunks": chunks, "output_len": len(output), "tokens": len(output),
            "output_ids": output, "finish": finish, "error": error, "done": done,
            "completion": "complete" if not error else "lost", "dp_rank": rank,
            "dp_rank_source": "requested routed_dp_rank, not echoed by OpenAI API", "usage": usage}


class Replay:
    def __init__(self, chosen, subset_sha, out, url, duration_s, timeout_s, max_cycles=0):
        self.chosen, self.subset_sha = chosen, subset_sha
        self.out, self.url = Path(out), url
        self.duration_s, self.timeout_s, self.max_cycles = duration_s, timeout_s, max_cycles
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.seq = self.failed = self.completed = 0
        self.workers_done = 0
        self.thread_errors = []
        self.by = None
        self.signal_number = None

    def end_arrivals(self, by):
        with self.lock:
            if self.by is None:
                self.by = by
                self.stop.set()
                self.led.write(canonical({"ev": "arrivals_end", "t_ns": time.time_ns(), "by": by}) + "\n")

    def worker(self, session):
        rank, cycle = session["dp_rank"], 0
        try:
            while not self.stop.is_set() and (not self.max_cycles or cycle < self.max_cycles):
                cache = {}
                for turn in session["turns"]:
                    if self.stop.is_set():
                        return
                    prompt = synthesize(self.chosen["seed"], session["id"], cycle, turn["hash_ids"], cache)
                    with self.lock:
                        if self.stop.is_set():
                            return
                        i = self.seq
                        self.seq += 1
                        t0 = time.time_ns()
                        rid = f"agx-{self.chosen['seed']}-{rank}-{cycle}-{turn['index']}"
                        record = {"ev": "start", "i": i, "t_ns": t0, "prompt_len": len(prompt),
                                  "max_new": turn["out"], "dp_rank": rank, "trace_id": session["id"],
                                  "turn": turn["index"], "cycle": cycle, "seed": self.chosen["seed"],
                                  "id": rid, "prompt_sha256": sha(struct.pack(f">{len(prompt)}I", *prompt))}
                        self.led.write(canonical(record) + "\n")
                        if i == 0:
                            self.out.with_suffix(".started").touch(exist_ok=False)
                    result = request(self.url, prompt, turn["out"], rank, rid, self.timeout_s, t0)
                    result.update(i=i, id=rid, trace_id=session["id"], turn=turn["index"], cycle=cycle)
                    with self.lock:
                        self.led.write(canonical(result) + "\n")
                        self.completed += int(result["success"])
                        self.failed += int(not result["success"])
                    if self.stop.wait(POLICY["gap_s"]):
                        return
                cycle += 1
        except Exception as exc:
            with self.lock:
                self.thread_errors.append(f"rank {rank}: {type(exc).__name__}: {exc}")
            self.end_arrivals("worker error")
        finally:
            with self.lock:
                self.workers_done += 1

    def run(self):
        for suffix in (".stop", ".started", ".meta.json", ".summary.json"):
            if self.out.with_suffix(suffix).exists():
                raise ValueError(f"stale output sidecar: {self.out.with_suffix(suffix)}")
        self.led = self.out.open("x", buffering=1)
        write_json(self.out.with_suffix(".meta.json"), {"schema": "e39.agentx_run.v1",
                   "subset_sha256": self.subset_sha, "slot": self.chosen["slot"], "seed": self.chosen["seed"],
                   "policy": POLICY, "duration_s": self.duration_s, "request_timeout_s": self.timeout_s,
                   "max_cycles": self.max_cycles, "url": self.url, "client_sha256": sha(Path(__file__).read_bytes())})
        threads = [threading.Thread(target=self.worker, args=(s,)) for s in self.chosen["sessions"]]
        deadline = time.monotonic() + self.duration_s
        old_handlers = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                old_handlers[sig] = signal.signal(sig, lambda n, f: setattr(self, "signal_number", n))
        try:
            for thread in threads:
                thread.start()
            while not self.stop.wait(0.05):
                if self.signal_number is not None:
                    self.end_arrivals(f"signal {self.signal_number}")
                elif self.out.with_suffix(".stop").exists():
                    self.end_arrivals("stop file")
                elif time.monotonic() >= deadline:
                    self.end_arrivals("duration")
                elif self.workers_done == len(threads):
                    self.end_arrivals("exhausted")
            for thread in threads:
                thread.join()  # every HTTP operation is bounded by request_timeout_s
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            self.led.close()
        summary = {"requests": self.seq, "completed": self.completed, "lost": self.seq - self.completed,
                   "arrivals_end": self.by, "thread_errors": self.thread_errors,
                   "all_sent_have_end": self.completed + self.failed == self.seq}
        write_json(self.out.with_suffix(".summary.json"), summary)
        print(canonical(summary))
        return 0 if self.seq and not self.failed and not self.thread_errors and not self.by.startswith("signal") else 1


def inflight(path, rank, at_ns=None):
    starts, ends = {}, {}
    lines = Path(path).read_text().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            r = json.loads(line)
        except ValueError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                continue  # a concurrent writer may have one incomplete final line
            raise
        if r.get("ev") == "start":
            starts[r["i"]] = r
        elif r.get("ev") == "end":
            ends[r["i"]] = r
    at_ns = time.time_ns() if at_ns is None else at_ns
    def end_ns(i):
        e = ends.get(i)
        if e is None:
            return math.inf
        return e["start_ns"] + round(e["latency_s"] * 1e9) if e.get("success") else e["t_ns"]
    return [i for i, s in starts.items() if s.get("dp_rank") == rank
            and ends.get(i, {}).get("start_ns", s["t_ns"]) <= at_ns < end_ns(i)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    build = sub.add_parser("build-subset")
    build.add_argument("--dataset", default=DATASET)
    build.add_argument("--out", required=True)
    for cmd in ("run", "verify"):
        p = sub.add_parser(cmd)
        p.add_argument("--subset", default=SUBSET)
        p.add_argument("--registered", default=REGISTERED)
        p.add_argument("--slot", type=int, choices=(1, 2, 3), required=True)
        if cmd == "run":
            p.add_argument("--host", required=True)
            p.add_argument("--port", type=int, default=30000)
            p.add_argument("--out", required=True)
            p.add_argument("--duration-s", type=float, default=1800)
            p.add_argument("--request-timeout-s", type=float, default=600)
    p = sub.add_parser("slot")
    p.add_argument("plan")
    p.add_argument("k", choices=("1", "2", "3"))
    p.add_argument("--world-map", required=True)
    p.add_argument("--instance", required=True)
    p = sub.add_parser("inflight")
    p.add_argument("ledger")
    p.add_argument("--rank", type=int, choices=(1, 2, 3), required=True)
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.error("a command is required")
    if a.cmd == "build-subset":
        obj = build_subset(a.dataset)
        write_json(a.out, obj)
        print(canonical(obj["counts"]))
        return 0
    if a.cmd == "slot":
        load_plan(a.plan)
        print(*stop_api().slot(a.plan, a.k, a.world_map, a.instance))
        return 0
    if a.cmd == "inflight":
        ids = inflight(a.ledger, a.rank)
        print(canonical({"rank": a.rank, "in_flight": ids, "checked_ns": time.time_ns()}))
        return 0 if ids else 1
    chosen, digest = load_subset(a.subset, a.registered, a.slot)
    if a.cmd == "verify":
        print(canonical({"slot": a.slot, "seed": chosen["seed"], "subset_sha256": digest,
                         "traces": [s["id"] for s in chosen["sessions"]]}))
        return 0
    if any(not math.isfinite(x) or x <= 0 for x in (a.duration_s, a.request_timeout_s)):
        raise ValueError("positive finite deadlines required")
    return Replay(chosen, digest, a.out, f"http://{a.host}:{a.port}", a.duration_s, a.request_timeout_s).run()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"agentx_load: REFUSED: {exc}")
