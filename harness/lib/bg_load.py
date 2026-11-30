#!/usr/bin/env python3
"""background ShareGPT traffic during a kill draw, and its windows.

  bg_load.py run --host H --rate R --out LEDGER.jsonl [--num-prompts N]
      sglang.benchmark.serving as CR-SUITE runs it (backend sglang, ShareGPT, seed 1,
      Poisson arrivals at R per second, ignore_eos), with one ledger line at each request's start and one at its end:
      wall clock ns, TTFT, the inter-token latencies, the receipt time of every chunk with the server's cumulative
      completion_tokens, the finish reason and DP rank of the server's meta_info, the error. LEDGER.started is written
      at the first request. The arrivals end when LEDGER.stop exists (an arrivals_end line records when and why).
  bg_load.py read LEDGER.jsonl --t-stop-ns T [--t-resume-ns R]
      the windows of read() as JSON (also run by the driver's evidence check).
"""
import argparse
import json
import math
import re
import shlex
import sys
import time
from pathlib import Path

SG = __import__('os').environ['MENDSET_DATA'] + '/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json'
MODEL = "deepseek-ai/DeepSeek-V4-Flash"  # the CR-SUITE model name and tokenizer snapshot
TOK = __import__('os').environ['HF_HUB_CACHE'] + '/models--deepseek-ai--DeepSeek-V4-Flash/snapshots/60d8d70770c6776ff598c94bb586a859a38244f1'
PRE_S, POST_S = 60, 120  # the throughput windows before the stop and after the resume
WARMUP_S, RUN_S, STEADY_END_S = 300, 1440, 360


def topology_client(path, host):
    """Resolve X's client identity from its topology. Host is the allocated node, never a bind address.

    An explicit tokenizer wins, then the server's --tokenizer-path, then its model. The historical Flash
    snapshot is retained for an unchanged config. A config may put these client fields in X.load_client.
    """
    cfg = json.loads(Path(path).read_text())
    xs = [x for x in cfg['instances'] if x.get('name') == 'X']
    if len(xs) != 1:
        raise ValueError('topology must have exactly one active instance X')
    x = xs[0]
    c = x.get('load_client', {})
    cmd = shlex.split(x.get('launch_cmd', ''))
    def option(key):
        vals = [cmd[i + 1] for i, v in enumerate(cmd[:-1]) if v == key]
        vals += [v.split('=', 1)[1] for v in cmd if v.startswith(key + '=')]
        if len(vals) > 1:
            raise ValueError('repeated server option ' + key)
        return vals[0] if vals else None
    model = c.get('model') or option('--served-model-name') or x['model']
    tok = c.get('tokenizer') or x.get('tokenizer') or option('--tokenizer-path')
    tok = tok or (TOK if x['model'] == MODEL else x['model'])
    port = c.get('port', x.get('port'))
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('topology X port must be an integer from 1 to 65535')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', host or ''):
        raise ValueError('allocated client host must be a plain host name')
    if any(not isinstance(v, str) or not v or any(ord(t) < 32 for t in v) or '{' in v for v in (model, tok)):
        raise ValueError('unresolved model or tokenizer in topology')
    return dict(model=model, tokenizer=tok, host=host, port=port, endpoint=f'http://{host}:{port}')


def benchmark_argv(a, out):
    """Keep the legacy Flash argv byte for byte when no topology is supplied."""
    c = topology_client(a.topology, a.host) if getattr(a, 'topology', None) else vars(a)
    return ['bench_serving', '--backend', 'sglang', '--host', c['host'], '--port', str(c['port']), '--model', c['model'],
            '--tokenizer', c['tokenizer'], '--dataset-name', 'sharegpt', '--dataset-path', a.dataset, '--seed', '1',
            '--num-prompts', str(a.num_prompts or int(a.rate * getattr(a, 'arrival_budget_s', 1200))),
            '--request-rate', str(a.rate), '--output-file', str(out.with_suffix('.bench.jsonl'))]


def run(a):
    import contextvars
    from sglang.benchmark import serving as bs

    out = Path(a.out)
    if getattr(a, 'topology', None):
        client = topology_client(a.topology, a.host)
        client.update(topology=str(Path(a.topology).resolve()),
                      topology_sha256=__import__('hashlib').sha256(Path(a.topology).read_bytes()).hexdigest(),
                      rate=a.rate, arrival_budget_s=a.arrival_budget_s)
        out.with_suffix('.client.json').write_text(json.dumps(client, indent=2) + '\n')
    stop, started = out.with_suffix(".stop"), out.with_suffix(".started")
    led = open(out, "a", buffering=1)
    meta = contextvars.ContextVar("meta", default=None)  # one dict per request task
    real = bs.json

    class Json:  # the request function parses every chunk with bs.json.loads: keep this request's last meta_info
        def __getattr__(self, k):
            return getattr(real, k)

        @staticmethod
        def loads(s, *x, **k):
            v = real.loads(s, *x, **k)
            m = meta.get()
            if m is not None and isinstance(v, dict) and isinstance(v.get("meta_info"), dict):
                mi = v["meta_info"]
                fr, ct = mi.get("finish_reason"), mi.get("completion_tokens")
                m.update(dp_rank=mi.get("dp_rank", m.get("dp_rank")), id=mi.get("id", m.get("id")),
                         finish=fr.get("type") if isinstance(fr, dict) else fr if fr is not None else m.get("finish"))
                if type(ct) is int and ct != m.get("tokens"):  # the server's own count, with its receipt time
                    m["tokens"] = ct
                    m.setdefault("chunks", []).append([time.time_ns(), ct])
            return v

    bs.json = Json()
    orig, seq = bs.ASYNC_REQUEST_FUNCS["sglang"], iter(range(1 << 30))

    async def recorded(request_func_input, pbar=None):
        i, m = next(seq), {}
        meta.set(m)
        t0, p0 = time.time_ns(), time.perf_counter()
        led.write(json.dumps({"ev": "start", "i": i, "t_ns": t0, "max_new": request_func_input.output_len,
                              "prompt_len": request_func_input.prompt_len}) + "\n")
        if i == 0:
            started.touch()
        o = await orig(request_func_input, pbar)
        st = t0 + round((o.start_time - p0) * 1e9) if o.start_time else t0
        led.write(json.dumps({"ev": "end", "i": i, "t_ns": time.time_ns(), "start_ns": st, "success": bool(o.success),
                              "ttft_s": o.ttft, "latency_s": o.latency, "itl_s": o.itl, "output_len": o.output_len,
                              "error": (o.error or "")[-2000:], **m}) + "\n")
        return o

    bs.ASYNC_REQUEST_FUNCS["sglang"] = recorded
    gen = bs.get_request

    async def get_request(*x, **k):
        by = "exhausted"
        async for r in gen(*x, **k):
            if stop.exists():
                by = "stop file"
                break
            yield r
        led.write(json.dumps({"ev": "arrivals_end", "t_ns": time.time_ns(), "by": by}) + "\n")

    bs.get_request = get_request
    rget = bs.requests.get

    def get(url, *x, **k):
        if not str(url).endswith("/server_info"):
            return rget(url, *x, **k)
        try:
            return rget(url, *x, **dict(k, timeout=k.get("timeout") or 10))
        except Exception:  # noqa: BLE001
            return type("NoInfo", (), {"status_code": 0})()

    bs.requests.get = get
    sys.argv = benchmark_argv(a, out)
    bs.cli_main()
    led.close()


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)] if xs else None


def load(p, arrivals=None):
    """{i: (start, end or None)} of a ledger. A malformed line, an empty ledger or a ledger without its one
    arrivals_end line raises ValueError. arrivals: a dict that receives the arrivals_end record."""
    starts, ends, tail = {}, {}, []
    for s in Path(p).read_text().splitlines():
        r = json.loads(s)
        if isinstance(r, dict) and r.get("ev") == "arrivals_end" and type(r.get("t_ns")) is int:
            tail.append(r)
            continue
        if not isinstance(r, dict) or r.get("ev") not in ("start", "end") or type(r.get("i")) is not int \
                or r["i"] in (starts if r["ev"] == "start" else ends):
            raise ValueError(f"malformed or repeated ledger line: {s[:120]}")
        (starts if r["ev"] == "start" else ends)[r["i"]] = r
    if set(ends) - set(starts):
        raise ValueError(f"an end line without a start: {sorted(set(ends) - set(starts))[:5]}")
    if not starts or len(tail) != 1:
        raise ValueError(f"{len(starts)} requests and {len(tail)} arrivals_end lines (the client did not close its ledger)")
    if arrivals is not None:
        arrivals.update(tail[0])
    return {i: (s, ends.get(i)) for i, s in starts.items()}


def lost_why(s, e):
    """None for a request that finished with every token, else the reason it is lost."""
    if e is None:
        return "unfinished (no end line)"
    if not e.get("success"):
        return "error: " + (str(e.get("error")).strip().splitlines() or ["(empty)"])[-1][:160]
    if not (e.get("output_len") == e.get("tokens") == s.get("max_new") and e.get("finish") == "length"):
        return f"short: {e.get('tokens')} of {s.get('max_new')} tokens by the server, finish {e.get('finish')}"
    return None


def resume_ns(d):
    """The latest member resume on the login clock, read from the draw's own member logs (phase=resume_loop, mapped as
    the driver maps it: t - remote_ns + login_return_ns of that host's identity sample), independent of any later
    check of that member. None unless every one of the four members logged exactly one."""
    d = Path(d)
    active = json.loads((d / "target_stop.json").read_text())["host"]
    ids = {p.name[len("identity_"):-len(".json")]: json.loads(p.read_text()) for p in d.glob("identity_*.json")}
    spare = [h for h in ids if h != active]
    if active not in ids or len(spare) != 1:
        return None
    got = {}
    for name, host in (("sglang_active_X.log", active), ("sglang_spare_SX.log", spare[0])):
        p = d / name
        for m in re.finditer(r"\[E39_PHASE\] phase=resume_loop role=(\w+) tp_rank=(\d+) gen=\d+ t_ns=(\d+)",
                             p.read_text(errors="replace") if p.is_file() else ""):
            got.setdefault((m[1], m[2]), []).append(int(m[3]) - ids[host]["remote_ns"] + ids[host]["login_return_ns"])
    return max(v[0] for v in got.values()) if len(got) == 4 and all(len(v) == 1 for v in got.values()) else None


def read(p, t_stop_ns, t_resume_ns=None):
    """Cohorts by request start: before (started and finished before the stop), in_flight (started before the stop,
    not finished by it), pause (started from the stop to the resume), after (from the resume, POST_S s), tail (later).
    Per cohort: counts, lost, TTFT, TPOT and E2E p50 and p99 (s, completed requests only). Output tokens per second
    in the time windows [stop - PRE_S, stop), [stop, resume) and [resume, resume + POST_S). Every lost request on
    any rank is listed (the recovery claim covers every in-flight request)."""
    arrivals = {}
    reqs = load(p, arrivals)
    end_of = {i: (e["start_ns"] + round(e["latency_s"] * 1e9)) if e and e.get("success") else (e["t_ns"] if e else None)
              for i, (s, e) in reqs.items()}
    cuts = (t_stop_ns, t_resume_ns if t_resume_ns is not None else math.inf, (t_resume_ns or math.inf) + POST_S * 1e9)

    def cohort(i):
        s, e = reqs[i]
        t = e["start_ns"] if e else s["t_ns"]
        if t < cuts[0]:
            return "before" if end_of[i] is not None and end_of[i] < cuts[0] else "in_flight"
        return "pause" if t < cuts[1] else "after" if t < cuts[2] else "tail"

    rows = {k: [] for k in ("before", "in_flight", "pause", "after", "tail")}
    lost, tokens = [], []
    for i in sorted(reqs):
        s, e = reqs[i]
        c, why = cohort(i), lost_why(*reqs[i])
        rows[c].append(i)
        if why:
            lost.append({"i": i, "cohort": c, "dp_rank": e.get("dp_rank") if e else None, "why": why})
        prev = 0  # every delivered token at its chunk's receipt time, partial responses included
        for t, n in (e or {}).get("chunks") or []:
            tokens += [t] * (n - prev)
            prev = n

    def stats(ids):
        ok = [reqs[i][1] for i in ids if lost_why(*reqs[i]) is None]
        tpot = [(e["latency_s"] - e["ttft_s"]) / (e["output_len"] - 1) for e in ok if e["output_len"] > 1]
        out = {"requests": len(ids), "completed": len(ok), "lost": len(ids) - len(ok),
               "output_tokens": sum(e["output_len"] for e in ok)}
        for name, xs in (("ttft_s", [e["ttft_s"] for e in ok]), ("tpot_s", tpot), ("e2e_s", [e["latency_s"] for e in ok])):
            out[name] = {"p50": pct(xs, .5), "p99": pct(xs, .99)}
        return out

    def rate(a, b):
        return sum(a <= t < b for t in tokens) / ((b - a) / 1e9) if b != math.inf and b > a else None

    cs = {k: stats(v) for k, v in rows.items()}
    ranks = {}
    for i in rows["in_flight"]:
        e = reqs[i][1]
        k = str(e.get("dp_rank")) if e and e.get("dp_rank") is not None else "unknown"
        ranks[k] = ranks.get(k, 0) + 1
    cs["in_flight"]["by_dp_rank"] = ranks
    return {"t_stop_ns": t_stop_ns, "t_resume_ns": t_resume_ns, "requests": len(reqs), "cohorts": cs,
            "throughput_tok_s": {"before": rate(cuts[0] - PRE_S * 1e9, cuts[0]), "pause": rate(cuts[0], cuts[1]),
                                 "after": rate(cuts[1], cuts[2])},
            "lost": lost, "lost_count": len(lost), "arrivals_end": arrivals,
            # every sent request ended and the arrivals ended by the stop file: the drain is complete in the ledger
            "drained": arrivals.get("by") == "stop file" and all(e for _, e in reqs.values()),
            "throughput": "complete" if all(e for _, e in reqs.values()) else
                          "partial: the tokens of requests with no end line are not in the ledger",
            "resume": "measured" if t_resume_ns is not None else "not every member logged its resume, after not measured",
            "percentile": "nearest rank, completed requests only, seconds"}


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--host", required=True)
    r.add_argument("--port", type=int, default=30000)
    r.add_argument("--rate", type=float, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--num-prompts", type=int, default=0)
    r.add_argument("--model", default=MODEL)
    r.add_argument("--tokenizer", default=TOK)
    r.add_argument("--dataset", default=SG)
    r.add_argument("--topology", help="Resolve model, tokenizer and port from active instance X")
    r.add_argument("--arrival-budget-s", type=int, default=1200)
    w = sub.add_parser("read")
    w.add_argument("ledger")
    w.add_argument("--t-stop-ns", type=int, required=True)
    w.add_argument("--t-resume-ns", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not math.isfinite(a.rate) or a.rate <= 0 or a.arrival_budget_s <= 0:
            ap.error('rate and arrival budget must be positive and finite')
        run(a)
    else:
        print(json.dumps(read(a.ledger, a.t_stop_ns, a.t_resume_ns), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
