#!/usr/bin/env python3
"""workloads and the one-idle-receiver router for migrate_client.
"""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import random
from collections import deque
import signal
import socket
import shutil
import threading
import time
from urllib.parse import urlsplit

import b4_cell


class Router:
    def __init__(self, active, receiver, out, full=False):
        self.active, self.receiver, self.out = active, receiver, Path(out)
        self.full = full  # full reroute: after the stop every request stays on the receiver
        self.lock = threading.Lock()
        self.connections = {}
        self.stopped = self.restarted = False
        self.stop = self.restart = None
        self.events = []
        self.error = None

    def refresh(self):
        with self.lock:
            if not self.stopped and (self.out / "target_stop.json").exists():
                try:
                    s = json.loads((self.out / "target_stop.json").read_text())
                except (ValueError, OSError):
                    return
                if s.get("delivered") is not True or s.get("state_observed") is not True:
                    return
                if s.get("login_host") != socket.gethostname().split(".")[0]:
                    self.error = "the stop and router clocks are on different hosts"
                    return
                self.stopped, self.stop = True, s
                self.events.append({"event": "receiver", "t": time.time(),
                                    "stop_send_ns": s["login_t_send_ns"]})
            if self.stopped and not self.restarted and (self.out / "restart_serving.json").exists():
                try:
                    r = json.loads((self.out / "restart_serving.json").read_text())
                except (ValueError, OSError):
                    return
                if (r.get("url") == self.active and r.get("client_host") == socket.gethostname().split(".")[0]
                        and isinstance(r.get("t_first"), (int, float))
                        and r["t_first"] >= self.stop["login_t_return_ns"] / 1e9
                        and r.get("stop_send_ns") == self.stop["login_t_send_ns"] and r.get("served") is True):
                    self.restarted, self.restart = True, r
                    self.events.append({"event": "restarted_A", "t": time.time(), "t_first": r["t_first"]})
                else:
                    self.error = "restart proof is not a served token for this draw, URL and client clock"
            close = list(self.connections.values()) if self.stopped else []
        # Repeat while the connection exists. It may still be connecting at the first observation.
        for seg, conn, sock in close:
            if seg["role"] == "A":
                seg["router_interrupted"] = True
                try:
                    active_socket = sock or conn.sock
                    if active_socket is not None:
                        active_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def destination(self):
        self.refresh()
        if self.restarted and not self.full:
            return self.active, "A_restart", None
        if self.stopped:
            return self.receiver, "B_new", 1
        return self.active, "A", None

    def await_stop(self, timeout, cut):
        # A real reset can precede publication of the guarded stop record.
        # Wait for that evidence before deciding whether replay is authorized.
        deadline = time.monotonic() + timeout
        while not self.stopped and not self.error and not cut():
            self.refresh()
            if self.stopped or time.monotonic() >= deadline:
                break
            time.sleep(.02)

    def register(self, seg, conn):
        with self.lock:
            self.connections[id(seg)] = (seg, conn, None)
        self.refresh()

    def bind_socket(self, seg, sock):
        with self.lock:
            if id(seg) in self.connections:
                _, conn, _ = self.connections[id(seg)]
                self.connections[id(seg)] = (seg, conn, sock)
        self.refresh()

    def unregister(self, seg):
        with self.lock:
            self.connections.pop(id(seg), None)


def poisson(rate, duration, seed):
    """Absolute offsets, independent of request completion and client concurrency."""
    # The benchmark in bg_load seeds NumPy's legacy RNG and emits the first
    # request immediately. Preserve that sequence while scheduling absolute times.
    import numpy as np
    rng, t = np.random.RandomState(seed), 0.0
    yield t
    while True:
        t += float(rng.exponential(1.0 / rate))
        if t >= duration:
            return
        yield t


def sharegpt(c, count):
    """Same first conversation pair and length filters as the serving benchmark.

    Tokenize locally with the topology tokenizer before the load clock starts.
    """
    data = json.loads(Path(c["dataset"]).read_text())
    tokname = c["resolved"]["tokenizer"]
    if isinstance(data, dict) and data.get("schema") == "e39.sharegpt_tokens.v1":
        if data.get("tokenizer") != tokname:
            raise ValueError("prepared ShareGPT IDs have a different tokenizer")
        rows = data["requests"]
        if not rows:
            raise ValueError("empty prepared ShareGPT corpus")
        if len(rows) < count and data.get("cycle") is True:
            rows = (rows * math.ceil(count / len(rows)))[:count]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokname, trust_remote_code=True, local_files_only=True)
        rows = []
        data = [item for item in data if len(item.get("conversations", item.get("conversation", []))) >= 2]
        random.Random(c["traffic_seed"]).shuffle(data)
        for i, item in enumerate(data):
            conv = item.get("conversations", item.get("conversation", []))
            prompt = tok.encode(conv[0]["value"], add_special_tokens=True)
            output = tok.encode(conv[1]["value"], add_special_tokens=True)
            if len(prompt) >= 2 and len(output) >= 2:
                rows.append({"id": item.get("id", str(i)), "input_ids": prompt, "max_new": len(output)})
            if len(rows) >= count:
                break
    if not rows:
        raise ValueError("ShareGPT has no eligible requests")
    if len(rows) < count:
        raise ValueError("ShareGPT corpus cannot cover the full registered arrival window")
    for r in rows:
        if (not r.get("input_ids") or any(type(t) is not int or t < 0 for t in r["input_ids"])
                or type(r.get("max_new")) is not int or r["max_new"] < 1):
            raise ValueError("malformed ShareGPT request")
    return list(rows[:count])


def record(mc, rank, prompt, max_new, source, kind, scheduled=None):
    with mc.LOCK:
        if mc.cut_locked():
            return None
        rec = {"stream": len(mc.STATE), "instance": "A", "rank_asked": rank, "prompt_source": source,
               "prompt_text": None, "prompt_ids": list(prompt), "max_new": max_new, "tokens": 0,
               "ids": [], "arrivals": [], "segments": [], "migrations": 0, "prefix_violations": 0,
               "ended": False, "done": False, "finish_reason": None, "error": None, "kind": kind,
               "t_scheduled": scheduled, "t_arrival": time.time()}
        rec["request_id"] = f"h8-b4-{time.time_ns()}-{rec['stream']}"
        mc.STATE.append(rec)
    return rec


def long_inflight(mc, c):
    """the long requests of the stopped rank (every rank on TP) still in flight (read like the progress loop)."""
    rank, tp = c.get("stop_rank"), c["resolved"]["dp"] == 1
    return sum(1 for r in mc.STATE if not r["ended"] and len(r["prompt_ids"]) >= c["long_min_tokens"]
               and (tp or r["rank_asked"] == rank))


def long_state(mc, c):
    """B4FMX: each long request of the stopped rank (every rank on TP), in stream order:
    [stream, prompt tokens, output tokens, A send time or None, ended]. b4_ready.py fires the mixed stop from it."""
    rank, tp = c.get("stop_rank"), c["resolved"]["dp"] == 1
    rows = []
    for r in mc.STATE:
        if len(r["prompt_ids"]) >= c["long_min_tokens"] and (tp or r["rank_asked"] == rank):
            seg = r["segments"][0] if r["segments"] else None
            rows.append([r["stream"], len(r["prompt_ids"]), r["tokens"], seg["t_send"] if seg and seg.get("role") == "A" else None,
                         r["ended"]])
    return rows


class RestartDispatcher:
    """Reserve each rank's measured floor and share only the remaining workers."""

    def __init__(self, args, mc, sizing):
        self.args, self.mc, self.sizing = args, mc, sizing
        self.reservations = sizing['rank_reservations']
        self.pending = [deque() for _ in self.reservations]
        self.busy = [0] * len(self.reservations)
        self.shared = sizing['workers'] - sum(self.reservations)
        if self.shared < 0:
            raise ValueError('RS workers cannot cover rank reservations')
        self.condition = threading.Condition()
        self.closing = False
        self.cursor = 0
        self.workers = []
        try:
            for _ in range(sizing["workers"]):
                worker = threading.Thread(target=self.run, daemon=True)
                worker.start()
                self.workers.append(worker)
        except Exception as error:
            self.close()
            for worker in self.workers:
                worker.join(timeout=5)
            raise ValueError(f"could start only {len(self.workers)} of {sizing['workers']} RS workers "
                             f"from cgroup room {sizing['room']}, refusing a reduced pool: {error}") from error

    def submit(self, rec, synchronous=False):
        with self.mc.LOCK:
            rec["t_dequeue"] = None
        try:
            prepared = self.mc.prepare_stream(self.args, rec)
        except Exception as error:
            with self.mc.LOCK:
                rec.update(error=repr(error)[:300], ended=True, t_end=time.time())
            return
        finished = threading.Event() if synchronous else None
        rank = rec['rank_asked']
        if type(rank) is not int or not 0 <= rank < len(self.pending):
            raise ValueError('RS request rank is outside its reservations')
        with self.condition:
            if self.closing:
                raise ValueError('RS dispatch is closed')
            self.pending[rank].append((rec, prepared, finished))
            self.condition.notify()
        if finished is not None:
            finished.wait()

    def take(self):
        with self.condition:
            while True:
                extra = sum(max(0, n - r) for n, r in zip(self.busy, self.reservations))
                ranks = [(self.cursor + i) % len(self.pending) for i in range(len(self.pending))]
                rank = next((r for r in ranks if self.pending[r] and self.busy[r] < self.reservations[r]), None)
                if rank is None and extra < self.shared:
                    rank = next((r for r in ranks if self.pending[r]), None)
                if rank is not None:
                    item = self.pending[rank].popleft()
                    self.busy[rank] += 1
                    self.cursor = (rank + 1) % len(self.pending)
                    break
                if self.closing and not any(self.pending):
                    return None
                self.condition.wait()
        with self.mc.LOCK:
            item[0]['t_dequeue'] = time.time()
        return rank, item

    def finish(self, rank):
        with self.condition:
            self.busy[rank] -= 1
            self.condition.notify()

    def run(self):
        while True:
            taken = self.take()
            if taken is None:
                return
            rank, (rec, prepared, finished) = taken
            try:
                self.mc.run_stream(self.args, rec, prepared)
            except Exception as error:
                with self.mc.LOCK:
                    rec.update(error=repr(error)[:300], ended=True, t_end=time.time())
            finally:
                self.finish(rank)
                if finished is not None:
                    finished.set()

    def close(self):
        with self.condition:
            self.closing = True
            self.condition.notify_all()


def run(args, mc):
    c = b4_cell.load(args.h8_cell, mc.REPO)
    urls = [s for s in (args.migrate_url or "").split(",") if s]
    same = c.get("method") == "RS" and c["rs"].get("restart") == "same_node"
    if len(urls) != 1 or (urls[0] == args.url) != same or args.b_load_ranks or args.b_prewarm_on:
        raise ValueError("B4 needs exactly one distinct idle receiver (RB: the restarted A url), no own load or prewarm")
    if mc.int_list(args.ranks) != c["ranks"] or args.max_new != c["max_new"]:
        raise ValueError("client arguments differ from the cell's ranks or token budget")
    if any((urlsplit(u).port or 80) != c["resolved"]["port"] for u in [args.url] + urls):
        raise ValueError("endpoint port differs from the topology")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("streams.json", "restart_serving.json", "target_stop.json"):
        if (out / name).exists():
            raise ValueError(f"stale workload output: {name}")
    mc.CUT.update(signal=None, t=None)
    mc.CUT_REQ.update(signal=None, t=None)
    mc.STATE.clear()
    mc.RECV[:] = [{"receiver": 1, "url": urls[0], "seen": []}]
    signal.signal(signal.SIGUSR1, mc.on_signal)
    signal.signal(signal.SIGTERM, mc.on_signal)
    is_rs = c.get("method") == "RS"
    rs3 = is_rs and 'client_capacity_file' in c['rs']
    if rs3:
        from rs_allocation import register_client
        try:
            admission = register_client(out, c)
        except Exception as error:
            reason = 'RS draw refused before admissions: ' + str(error)
            mc.write_json(str(out / 'rs_client_refused.json'), {'reason': reason, 't': time.time(), 'admissions': 0})
            return 2
    models, bad = mc.model_identity([args.url] if is_rs else [args.url] + urls)
    if bad:
        raise ValueError("model identity: " + "; ".join(bad))
    # The expected identifiers come from topology, not Flash constants.
    expected = {"model_path": c["resolved"].get("model_path", c["resolved"]["model"]), "tokenizer_path": c["resolved"]["tokenizer"]}
    for key, value in expected.items():
        if models[args.url][key] != value and os.path.realpath(models[args.url][key]) != os.path.realpath(value):
            raise ValueError(f"endpoint {key} differs from the registered topology: {models[args.url][key]}")
    shutil.copyfile(c["topology"], out / "topology.json")
    placement = {}
    if os.environ.get('H8_B4_PLACEMENT'):
        placement = json.loads(Path(os.environ['H8_B4_PLACEMENT']).read_text())
        form = placement.get('receiver_form')
        if (placement.get('schema') != 'e39.h8.b4_placement.v1' or form not in ('own', 'borrow', 'rb')
                or (form == 'rb') != same
                or placement.get('active_host') != urlsplit(args.url).hostname
                or placement.get('receiver_host') != urlsplit(urls[0]).hostname
                or placement.get('reserved_nodes') != {'own': 2, 'borrow': 4, 'rb': 1}[form]
                or placement.get('receiver_XN') is not (form == 'borrow')):
            raise ValueError('B4 placement differs from the active and receiver endpoints')
    mc.write_json(str(out / "launch_record.json"), {"model": c["resolved"]["model"], "build": c["build"],
                  "method": c.get("method", "B4"), "tier": {"B4K": "file", "B4F": "e39tier"}.get(c.get("method"), "none"),
                  "page_size": __import__("b4k_tier").page_size(c["resolved"]["model"]) if c.get("method") in ("B4K", "B4F") else 1,
                  "srt": c.get("srt"), "load": c.get("load", c["workload"]), "rate": c.get("rate"),
                  "dataset": c.get("dataset", c.get("subset")), "dataset_sha256": c.get("dataset_sha256"),
                  "active_node": urlsplit(args.url).hostname, "receiver_node": urlsplit(urls[0]).hostname,
                  "physical_lane": placement.get('physical_lane'), "receiver_form": placement.get('receiver_form', 'unknown'),
                  "receiver_XN": placement.get('receiver_XN'), "reserved_nodes": placement.get('reserved_nodes'),
                  "serving_nodes": 1 if is_rs else 2, "arm_label": "RB" if same else c.get("method", "B4"),
                  "reboot_wait_s": c["rs"]["reboot_wait_s"] if same else None,
                  "layout": c["resolved"]["layout"], "config": "topology.json",
                  "config_sha256": c["resolved"]["sha256"], "cell": c.get("cell", c["cell_sha256"]),
                  "hold": 8, "warmup_s": c["warmup_s"], "launch_env": c["launch_env"]})
    args.timeout = args.ttft_timeout = c["timeout_s"]
    args.router = Router(args.url, urls[0], out, full=c.get("reroute") == "full")
    if is_rs:
        from rs_runtime import make_router
        args.router = make_router(Router, args.url, urls[0], out, c, mc)
        shutil.copyfile(os.environ["RS_WARM_RECORD"], out / "rs_warm.json")
        warm = json.loads((out / 'rs_warm.json').read_text())
        warm['client_observed_ns'] = time.time_ns()
        mc.write_json(str(out / 'rs_warm.json'), warm)
    if c.get("method") == "B4F":
        # the draw's tier server record (the receipt is written after the draw from the tier's own snapshots)
        server = json.loads(Path(os.environ["B4F_TIER_SERVER"]).read_text())
        if (server.get("addr") != os.environ.get("E39_TIER_ADDR") or placement.get("physical_lane") != c["matched_lane"]
                or placement.get("receiver_form") != "own" or server.get("host") != urlsplit(urls[0]).hostname):
            raise ValueError("B4F tier server differs from the draw address or the matched receiver node")
        args.hicache = {"provider": "e39tier", "server": server, "served_model_name": c["resolved"]["model"]}
        mc.write_json(str(out / "tier_server.json"), server)
    if c.get("method") == "B4K":
        from b4k_tier import verify_receipt
        receipt = json.loads(Path(os.environ["B4K_TIER_RECEIPT"]).read_text())
        verify_receipt(receipt)
        if (receipt["cell_sha256"] != c["cell_sha256"] or receipt["directory"] != os.environ["B4K_TIER_DIR"]
                or receipt["placement"] != placement or placement.get("physical_lane") != c["matched_lane"]
                or placement.get("receiver_form") != "own"):
            raise ValueError("B4K tier receipt differs from the registration or matched node pair")
        args.hicache = receipt
        mc.write_json(str(out / "tier_receipt.json"), receipt)
    args.unrouted_tp = c["resolved"]["dp"] == 1
    args.b_route, args.b_select = "same", "least_outstanding"
    args.prompt_repeat = c["prompt_repeat"]
    if c.get("anchor_prompts"):
        ids = json.loads(Path(c["anchor_prompts"]).read_text())["ids"]
        anchors = [dict(rank=r, ids=row, source=c["anchor_prompts"]) for r, row in zip(c["ranks"], ids)]
    else:
        prompts = mc.load_prompts(args, len(c["ranks"]))
        anchors = [dict(rank=r, ids=mc.post_json(args.url, "/tokenize", {"prompt": p["text"]}, 60)["tokens"],
                        source=p["source"]) for r, p in zip(c["ranks"], prompts)]
    offsets = list(poisson(c["rate"], c["duration_s"], c["traffic_seed"])) if c["workload"] == "sharegpt" else []
    rows = sharegpt(c, len(offsets)) if offsets else []
    ax = chosen = subset_sha = None
    h11 = str(c.get("load", "")).split(":")[0] in ("ax11", "lb11")
    if c["workload"] == "agentx":
        spec = importlib.util.spec_from_file_location("h8_registered_agentx", c["agentx_client"])
        ax = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ax)
        if h11:
            h11_obj, chosen, subset_sha = ax.load(c["subset"], c["registered"], c["slot"], int(c["load"].split(":")[1]))
        else:
            chosen, subset_sha = ax.load_subset(c["subset"], c["registered"], c["slot"])
        chosen = copy.deepcopy(chosen)
        if c["resolved"]["dp"] == 1:
            for session in chosen["sessions"]:
                session["dp_rank"] = 0
    # Fixed simultaneous streams retain the whole-cohort capacity check.
    # Open arrivals are scheduler-queued. Check each maximum request plus all
    # anchors, not the sum of every request across the entire run.
    cap_inputs = [{"rank_asked": a["rank"], "prompt_ids": a["ids"], "max_new": c["max_new"]} for a in anchors]
    if rows:
        worst = max(rows, key=lambda r: len(r["input_ids"]) + r["max_new"])
        cap_inputs += [{"rank_asked": r, "prompt_ids": worst["input_ids"], "max_new": worst["max_new"]}
                       for r in range(c["resolved"]["dp"])]
    if ax:
        for session in chosen["sessions"]:
            turn = max(session["turns"], key=lambda r: r["in"] + r["out"])
            cap_inputs.append({"rank_asked": session["dp_rank"], "prompt_ids": [0] * turn["in"], "max_new": turn["out"]})
    # The identical C0 topology on A supplies an early capacity bound for RS.
    # A real receiver check replaces it after launch and gates every resend.
    cap = mc.receiver_capacity(args.url if is_rs else urls[0], [], cap_inputs, True)
    if is_rs:
        mc.write_json(str(out / "rs_capacity_inputs.json"), cap_inputs)
    if not cap["ok"]:
        raise ValueError("receiver capacity: " + cap.get("reason", "unknown"))
    cap["scope"] = "anchors_plus_largest_request_per_rank" if rows else "simultaneous_sessions"
    cap["checked_inputs"] = [{"rank": s["rank_asked"], "input_len": len(s["prompt_ids"]), "max_new": s["max_new"]}
                             for s in cap_inputs]
    dispatcher = None
    if rs3:
        from rs_client_pool import size_pool
        try:
            # The anchor and traffic producers start after sizing. AgentX also
            # starts one thread per session, in addition to the dispatch workers.
            sizing = size_pool(c, cap, reserved_tasks=2 + (len(chosen["sessions"]) if ax else 0))
            if sizing['rank_reservations'] != admission['sizing']['rank_reservations']:
                raise ValueError('fresh per-DP capacity differs from prelaunch admission')
            dispatcher = RestartDispatcher(args, mc, sizing)
        except Exception as error:
            reason = "RS draw refused at startup: " + str(error)
            mc.write_json(str(out / "rs_client_refused.json"), {"reason": reason, "t": time.time(), "admissions": 0})
            print(reason)
            return 2
    start, mono = time.time(), time.monotonic()
    stop_arrivals = threading.Event()
    threads, worker_errors = [], []
    arrivals_end = {"t": None, "by": None}
    first_traffic = threading.Event()
    first_traffic_mono = []
    producer_gate = threading.Event() if dispatcher is not None else None

    def wait_until(offset):
        while not stop_arrivals.is_set():
            left = mono + offset - time.monotonic()
            if left <= 0:
                return True
            stop_arrivals.wait(min(.05, left))
        return False

    def dispatch(rank, ids, budget, source, kind, scheduled=None, synchronous=False):
        if mc.cut_now():
            return None
        rec = record(mc, rank, ids, budget, source, kind, scheduled)
        if rec is None:
            return None
        if kind == "traffic" and not first_traffic.is_set():
            with mc.LOCK:
                if not first_traffic.is_set():
                    first_traffic_mono.append(time.monotonic())
                    first_traffic.set()
        if dispatcher is not None:
            dispatcher.submit(rec, synchronous=synchronous)
            if synchronous:
                mc.summarize(rec)
        elif synchronous:
            mc.run_stream(args, rec)
            mc.summarize(rec)
        else:
            t = threading.Thread(target=mc.run_stream, args=(args, rec), daemon=True)
            threads.append(t)
            t.start()
        return rec

    def anchor_worker():
        if producer_gate is not None:
            producer_gate.wait()
            if stop_arrivals.is_set():
                return
        if c["workload"] != "fixed" and not c.get("mixed"):  # B4FMX: the anchors decode before the long request arrives
            while not first_traffic.wait(.02):
                if stop_arrivals.is_set() or arrivals_end["t"] is not None:
                    return
        offset = 0 if c.get("mixed") else (first_traffic_mono[0] - mono if first_traffic_mono else 0) + c["warmup_s"]
        if wait_until(offset):
            for a in anchors:
                dispatch(a["rank"], a["ids"], c["max_new"], a["source"], "anchor")

    def traffic_worker():
        try:
            if producer_gate is not None:
                producer_gate.wait()
                if stop_arrivals.is_set():
                    return
            if rows:
                for i, delay in enumerate(offsets):
                    if not wait_until(delay):
                        break
                    row = rows[i]
                    dispatch(i % c["resolved"]["dp"], row["input_ids"], row["max_new"],
                             "sharegpt:" + str(row["id"]), "traffic", start + delay)
                wait_until(c["duration_s"])
            elif ax:
                if c.get("mixed") and not wait_until(c["mixed"]["traffic_after_s"]):  # B4FMX: after the anchors decode
                    return
                def request(_url, prompt, max_new, rank, request_id, timeout_s, start_ns):
                    rec = dispatch(rank, prompt, max_new, "agentx:" + request_id, "traffic", start_ns / 1e9, True)
                    if rec is None:
                        return {"ev": "end", "success": False, "error": "cut", "t_ns": time.time_ns()}
                    arr = rec["arrivals"]
                    t0 = rec["segments"][0]["t_send"] if rec["segments"] else rec["t_arrival"]
                    first = arr[0][1] if arr else None
                    return {"ev": "end", "t_ns": int(rec["t_end"] * 1e9), "start_ns": int(t0 * 1e9),
                            "success": rec["completed"], "tokens": rec["tokens"], "output_len": rec["tokens"],
                            "ttft_s": first - t0 if first else None, "latency_s": rec["t_end"] - t0,
                            "chunks": [[int(t * 1e9), n] for n, t, _ in arr], "finish": "length" if rec["completed"] else None,
                            "error": rec["error"], "dp_rank": rank}
                if h11:  # LongReplay posts through its agentx_load module, and its run meta records ax.POLICY (h11_longload.main)
                    ax.ax.request, ax.ax.POLICY = request, h11_obj["policy"]
                    replay = ax.LongReplay(h11_obj, chosen, subset_sha, str(out / "agentx.jsonl"), args.url,
                                           c["duration_s"], c["timeout_s"], ax.LB_IDS_DIR, int(c["load"].split(":")[1]))
                else:
                    ax.request = request
                    replay = ax.Replay(chosen, subset_sha, str(out / "agentx.jsonl"), args.url,
                                       c["duration_s"], c["timeout_s"])
                replay.run()
                worker_errors.extend(replay.thread_errors)
        except Exception as e:
            worker_errors.append(repr(e))
        finally:
            arrivals_end.update(t=time.time(), by="cut" if stop_arrivals.is_set() else "duration")

    aw = threading.Thread(target=anchor_worker, daemon=True)
    tw = threading.Thread(target=traffic_worker, daemon=True)
    if dispatcher is None:
        aw.start()
        tw.start()
    else:
        try:
            aw.start()
            tw.start()
        except RuntimeError as error:
            stop_arrivals.set()
            producer_gate.set()
            dispatcher.close()
            for thread in (aw, tw, *dispatcher.workers):
                if thread.is_alive():
                    thread.join(timeout=5)
            reason = 'RS draw refused before admissions: producer startup failed: ' + str(error)
            mc.write_json(str(out / 'rs_client_refused.json'), {'reason': reason, 't': time.time(), 'admissions': 0})
            return 2
        producer_gate.set()
    last_progress = 0
    hard_end = mono + c["warmup_s"] + c["duration_s"] + c["timeout_s"]
    while True:
        args.router.refresh()
        if is_rs and (out / "rs_failure.json").exists() and mc.CUT_REQ["signal"] is None:
            mc.CUT_REQ.update(signal="RS_RELAUNCH_FAILED", t=time.time())
        if time.monotonic() >= hard_end and mc.CUT_REQ["signal"] is None:
            mc.CUT_REQ.update(signal="TIMEOUT", t=time.time())
        if mc.cut_now():
            stop_arrivals.set()
            (out / "agentx.stop").touch()
            break
        with mc.LOCK:
            now = time.time()
            if now - last_progress >= .2:
                a = [r for r in mc.STATE if r["kind"] == "anchor"]
                prog = {"t": now, "t_start": start, "tokens": [r["tokens"] for r in a],
                        "ended": [r["ended"] for r in a], "migrated": [r["migrations"] for r in a],
                        "b_load_tokens": [], "b_load_ended": [], "requests": len(mc.STATE)}
                if c.get("long_min_tokens"):
                    prog["long_inflight"] = long_inflight(mc, c)
                if c.get("mixed"):
                    prog["long_state"] = long_state(mc, c)
                mc.write_json(str(out / "progress.json"), prog)
                last_progress = now
            done = not aw.is_alive() and not tw.is_alive() and all(s["ended"] for s in mc.STATE)
        if done and (not is_rs or args.router.ready_record is not None
                     or (out / "rs_ready.json").exists() or not args.router.stopped):
            break
        time.sleep(.02)
    if dispatcher is not None:
        dispatcher.close()
    with mc.LOCK:
        final = copy.deepcopy(mc.STATE)
    for s in final:
        mc.summarize(s)
    ledger = {"schema": "e39_b4_migrate_h8_v1",
              "router_policy": "full_reroute_to_receiver" if args.router.full else "idle_receiver_until_restart_token",
              "url": args.url, "migrate_url": urls[0], "receivers": [{"receiver": 1, "url": urls[0]}],
              "mode": "migrate", "migration_limit": 1, "b_route": "same", "b_select": "least_outstanding",
              "model_info": models, "receiver_capacity": [cap], "b_prewarm_on": [], "b_load_ranks": [],
              "b_load_ranks_per_receiver": [[]], "ranks": c["ranks"], "max_new": c["max_new"],
              "t_start": start, "arrivals_end": arrivals_end, "cell": c, "router_events": args.router.events,
              "router_error": args.router.error, "worker_errors": worker_errors, "complete": mc.CUT["signal"] is None,
              "cut_signal": mc.CUT["signal"], "t_cut": mc.CUT["t"], "t_signal_received": mc.CUT_REQ["t"],
              "client_host": socket.gethostname().split(".")[0],
              "dispatch_mode": "rs3_reserved_pool" if rs3 else "thread_per_request", "streams": final, "flush_confirmed": False}
    if dispatcher is not None:
        ledger.update(rs_client_workers=len(dispatcher.workers), rs_client_room=dispatcher.sizing["room"],
                      rs_client_sizing=dispatcher.sizing)
    if is_rs and (out / "target_stop.json").exists():
        from rs_runtime import POLICY, ledger_evidence
        ledger["router_policy"] = POLICY
        ledger_evidence(out, ledger, args.router)
    back = mc.write_json(str(out / "streams.json"), ledger)
    if back != json.loads(json.dumps(ledger)):
        return 4
    ledger["flush_confirmed"] = True
    mc.write_json(str(out / "streams.json"), ledger)
    export_traffic(out, ledger)
    if mc.CUT["signal"]:
        (out / "streams.flushed").write_text(f"{mc.CUT['signal']} {time.time_ns()}\n")
    print(json.dumps({"requests": len(final), "lost": sum(not r["completed"] for r in final),
                      "workload": c["workload"], "worker_errors": worker_errors}))
    return 3 if mc.CUT["signal"] else (2 if worker_errors or args.router.error else 0)


def export_traffic(out, ledger):
    """C contract: cumulative chunks across segments, explicit losses and end.

    No prompt or replay token is counted a second time. Anchors and the restart
    probe are excluded from traffic. Recompute uses request-level server metadata.
    """
    out = Path(out)
    traffic = [s for s in ledger["streams"] if s.get("kind") == "traffic"]
    if traffic:
        with (out / "background.jsonl").open("w") as f:
            for s in traffic:
                if not s["segments"]:
                    continue
                t0 = s["segments"][0]["t_send"]
                end = s.get("t_end") or ledger.get("t_cut")
                arr = s["arrivals"]
                f.write(json.dumps({"ev": "start", "i": s["stream"], "t_ns": round(t0 * 1e9),
                                   "max_new": s["max_new"], "prompt_len": len(s["prompt_ids"]),
                                   "dp_rank": s["rank_asked"], "id": s["request_id"]}) + "\n")
                f.write(json.dumps({"ev": "end", "i": s["stream"], "t_ns": round(end * 1e9),
                                   "start_ns": round(t0 * 1e9), "success": bool(s["completed"]),
                                   "ttft_s": arr[0][1] - t0 if arr else None, "latency_s": end - t0,
                                   "tokens": s["tokens"], "output_len": s["tokens"], "error": s["error"],
                                   "finish": "length" if s["completed"] else None, "dp_rank": s["rank_asked"],
                                   "chunks": [[round(t * 1e9), n] for n, t, _ in arr]}) + "\n")
            end = ledger["arrivals_end"]["t"] or ledger.get("t_cut")
            f.write(json.dumps({"ev": "arrivals_end", "t_ns": round(end * 1e9),
                               "by": ledger["arrivals_end"]["by"] or "cut"}) + "\n")
    unknown = False
    if ledger.get("cell", {}).get("method") in ("B4K", "B4F"):
        from b4f_reader import export
        export(out, ledger)
        return
    with (out / "recompute.jsonl").open("w") as f:
        for s in ledger["streams"]:
            for k, g in enumerate(s["segments"]):
                if g.get("role") != "B" or not g.get("t_request_sent"):
                    continue
                prompt, cached = g.get("prompt_tokens_server"), g.get("cached_tokens")
                if type(prompt) is not int or type(cached) is not int or not 0 <= cached <= prompt:
                    unknown = True
                    continue
                f.write(json.dumps({"event_id": f"{s['request_id']}:{k}", "request_id": s["request_id"],
                                   "t_ns": round((g.get("t_first") or g["t_request_sent"]) * 1e9),
                                   "purpose": "recovery", "tokens": prompt - cached,
                                   "source": f"streams.json:1 stream={s['stream']} segment={k} server meta_info"}) + "\n")
        if not unknown:
            f.write(json.dumps({"ev": "complete", "source": "streams.json:1"}) + "\n")
