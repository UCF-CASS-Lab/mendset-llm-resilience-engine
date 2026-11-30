#!/usr/bin/env python3
"""pair receipt: the receipt (nf_pair_h11.py,
imported, not copied) with the rules added. Standard library only. Reads the pair folder, writes only
<pair dir>/receipt_h13.json and receipt_h13.txt, each created exclusively (never overwritten).

Usage: pair_h13.py receipt <pair dir> --variant V --warm-s 300 --arrivals-s 600 [--ranks 4] [--family flash|dense]
  <pair dir>/M and <pair dir>/C0 are the two arm folders (arm.txt, load.jsonl, load.meta.json, server logs, node samples).
  full        full protection against unprotected: M armed, the Flash parity service armed on every rank, the server
              arguments equal except --disable-custom-all-reduce (the stated exception)
  log_commit  logging and commit only: M armed (E39_MEM), no parity service armed line, arguments as full
  highbatch   full protection at about 64 running short requests: as full, plus running requests x ranks at least 48
              (median), prompts at most 8192 tokens (median), every request from a trace or an item (never synthetic)
  car_off     custom all-reduce off only: both arms unprotected, the same environment, the arguments differ exactly by
              --disable-custom-all-reduce on M
  spread      the unprotected control on the lane's two nodes: both unprotected, the same configuration, two hosts
  b4k, b4f tier write-through on against off; b4f is labelled "tier hosted on
              the control node"
Every variant: the same load on both arms (load metadata, subset, level, warm-up, arrivals, case, build and tree), no
fault evidence in either arm (a stop record, a death verdict, a park or a fail-stop line).

"""
import argparse
import collections
import json
import re
import shlex
import statistics as st
import sys
from pathlib import Path

OVERLAP_MIN = 0.90
DECODE = re.compile(r"(?:DP(\d+) )?TP(\d+)(?: EP\d+)?\] Decode batch, #running-req: (\d+), #(?:full )?token: (\d+).*"
                    r"gen throughput \(token/s\): ([\d.]+)")
LAG = re.compile(r"\[E39_PARITY_DRAM\] lag rank=(\d+) committed=(\d+) published=(\d+) lag_epochs=(\d+) lag_bytes=(\d+)")
PARITY_ARMED = re.compile(r"\[E39_PARITY_DRAM\] armed rank=(\d+) ")
TILE = re.compile(r"\[E39_TILE_PARITY\] target=(\d+) copy_bytes=(\d+) bank_bytes=(\d+)")
TIMERS = "[E39_G5_TIMERS]"
TIMER_MS = ("step", "digest_host", "digest_gpu", "digest_gpu_full", "journal", "snapshot", "commit", "barrier_1", "other")
FAULT = re.compile(r"DEATH VERDICT|\[E37_VERDICT\]|\[E37_PARK\]|FAIL-STOP")
BANDS = {"flash": ((100, 300, 1.15), (700, 850, 1.20)), "dense": ((0, 10 ** 6, 1.15),)}
KIND = {"full": "m", "log_commit": "m", "highbatch": "m", "car_off": None, "spread": None, "b4k": "b4k", "b4f": "b4k"}
LOAD_KEYS = ("client_sha256", "seed", "subset_sha256", "duration_s", "max_cycles", "request_timeout_s", "policy", "schema")
ARM_KEYS = ("subset", "level", "warm_s", "arrivals_s", "case", "build", "srt", "pin")
CAR = "--disable-custom-all-reduce"


def med(xs):
    return st.median(xs) if xs else None


def window(load):
    return load.get("window_start_ns"), load.get("window_end_ns")


def overlap(a, b):
    (s1, e1), (s2, e2) = a, b
    if None in (s1, e1, s2, e2) or e1 <= s1 or e2 <= s2:
        return None
    return max(0, min(e1, e2) - max(s1, s2)) / max(e1 - s1, e2 - s2)


def effective(repo, config):
    """(environment, server arguments) of the config's X instance: KEY=VAL and -u KEY before 'serve', --arg [value] after."""
    inst = next(i for i in json.loads((repo / config).read_text())["instances"] if i.get("name") == "X")
    w = shlex.split(str(inst.get("env_prefix") or "") + " " + inst["launch_cmd"])
    k = w.index("serve") if "serve" in w else len(w)
    env, args, j = {}, {}, 0
    while j < k:
        if w[j] == "-u" and j + 1 < k:
            env[w[j + 1]], j = None, j + 2
            continue
        if "=" in w[j] and not w[j].startswith("-"):
            a, b = w[j].split("=", 1)
            env[a] = b
        j += 1
    post, j = w[k + 1:], 0
    while j < len(post):
        if post[j].startswith("--"):
            nxt = j + 1 < len(post) and not post[j + 1].startswith("--")
            args[post[j]], j = (post[j + 1], j + 2) if nxt else (True, j + 1)
        else:
            j += 1
    return env, args


def differ(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def gaps(nf, arm_dir, w0, w1):
    """Per-token inter-token gaps of successful requests inside [w0, w1), and the requests that ended inside it."""
    _, ends, _ = nf.ledger(arm_dir / "load.jsonl")
    out, done = [], 0
    for e in ends.values():
        if not e["success"]:
            continue
        if w0 <= e["t_ns"] < w1:
            done += 1
        ch = e["chunks"]
        for (t0, k0), (t1, k1) in zip(ch, ch[1:]):
            if w0 <= t1 < w1 and k1 > k0:
                out += [(t1 - t0) / 1e9 / (k1 - k0)] * (k1 - k0)
    return {"completed_in_window": done, "inter_token_gaps": len(out), "tpot_median_all_gaps_s": med(out)}


def decode_steps(log):
    d = collections.defaultdict(list)
    if log.exists():
        with log.open(errors="replace") as f:
            for line in f:
                if "Decode batch" in line:
                    m = DECODE.search(line)
                    if m:
                        d[(m[1] or m[2], int(m[3]), int(m[4]))].append(float(m[5]))
    return d


def join(m_log, c_log, family):
    """The join on (rank, running, live tokens of the rank), protected over unprotected."""
    M, C = decode_steps(m_log), decode_steps(c_log)
    pts = []  # (live tokens per rank, running, step M ms, step C0 ms)
    for k, v in M.items():
        if k in C and k[1] >= 1:
            m, c = med(v), med(C[k])
            if m > k[1] * 5 and c > k[1] * 5:  # the filter: a step under 200 ms
                pts.append((k[2], k[1], 1e3 * k[1] / m, 1e3 * k[1] / c))
    bins = collections.defaultdict(list)
    for tok, run, sm, sc in pts:
        bins[(tok // 100000 * 100, run)].append((sm, sc))
    rows = [{"live_k_lo": b, "live_k_hi": b + 100, "running": run, "n": len(v), "step_m_ms": med([x[0] for x in v]),
             "step_c0_ms": med([x[1] for x in v])} for (b, run), v in sorted(bins.items())]
    for r in rows:
        r["step_ratio"] = r["step_m_ms"] / r["step_c0_ms"]
    t4 = {}
    for lo, hi, cap in BANDS[family]:
        sel = [p for p in pts if lo * 1000 <= p[0] < hi * 1000]
        ratio = med([p[2] for p in sel]) / med([p[3] for p in sel]) if sel else None
        t4[f"{lo}K_{hi}K"] = {"cap": cap, "ratio": ratio, "matched_steps": len(sel),
                              "verdict": "not in this row" if ratio is None else ("MET" if ratio <= cap else "MISS")}
    runs = med([run for (_, run, _), v in M.items() for _ in v])
    return {"matched_bins": rows, "t4": t4, "matched_steps": len(pts), "running_per_rank_median_m": runs}


def logs_of(arm_dir):
    for log in sorted(arm_dir.glob("*.log")):
        with log.open(errors="replace") as f:
            for line in f:
                yield log.name, line


def parity_armed(arm_dir):
    return {int(m[1]) for _, line in logs_of(arm_dir) for m in [PARITY_ARMED.search(line)] if m}


def parity(arm_dir, running):
    lag, tile, timers = collections.defaultdict(list), [], []
    for _, line in logs_of(arm_dir):
        m = LAG.search(line)
        if m:
            lag[int(m[1])].append(tuple(int(x) for x in m.groups()[1:]))
        m = TILE.search(line)
        if m:
            tile.append((int(m[2]), int(m[3])))
        if TIMERS in line:
            try:
                timers.append(json.loads(line.split(TIMERS, 1)[1]))
            except ValueError:
                pass
    est = med([b / e for v in lag.values() for _, _, e, b in v if e > 0])
    out = {"bytes_per_publication": ({"median_copy_bytes": med([c for c, _ in tile]), "bank_bytes": tile[0][1],
                                      "publications": len(tile), "rule": "[E39_TILE_PARITY] copy_bytes"} if tile
                                     else "metrics missing: no publication byte counter ([E39_TILE_PARITY])"),
           "estimate_log_bytes_per_epoch_per_rank": est,
           "estimate_rule": "retained backlog over lag epochs ([E39_PARITY_DRAM] lag lines), an estimate",
           "estimate_protected_bytes_per_written_token_per_rank": est / running if est and running else None,
           "per_buffer_split": "metrics missing: not logged"}
    out["part_timers_ms"] = ({k: med([t[k] for t in timers if isinstance(t.get(k), (int, float))])
                              for k in TIMER_MS if any(isinstance(t.get(k), (int, float)) for t in timers)}
                             if timers else "not applicable (no [E39_G5_TIMERS] line)")
    out["part_timers_rule"] = "medians of the logged per-step means (ms)"
    return out


def node_pairs(nf, arm_dir, host):
    pre, end = arm_dir / f"node_{host}.pre.txt", arm_dir / f"node_{host}.end.txt"
    return (nf.node_sample(pre), nf.node_sample(end)) if pre.exists() and end.exists() else None


def memory(nf, base, pair):
    a = {s: node_pairs(nf, pair / s, base[s]["arm"].get("active")) for s in ("M", "C0")}
    if not all(a.values()):
        return {"why": "no pre and end samples on both sides"}, ["metrics missing: memory (no pre and end samples)"]
    out, miss = {"rule": "per-rank GPU used, M minus C0, before the load and at the window end"}, []
    for i, when in enumerate(("pre", "end")):
        per = [m - c for m, c in zip(a["M"][i]["gpu_used_mib"], a["C0"][i]["gpu_used_mib"])]
        out[when] = {"gpu_mib_per_rank": per, "gpu_bytes": sum(per) * 1048576,
                     "node_host_bytes_printed": a["M"][i]["mem_used_bytes"] - a["C0"][i]["mem_used_bytes"]}
        miss += [f"metrics missing: memory (rank {r} {when} difference {d} MiB)" for r, d in enumerate(per) if d < 0]
    out["e39_mem_host_sums"] = (base.get("memory") or {}).get("e39_mem_host_sums")
    return out, miss


def plain(nf, pair, warm, arrivals):
    """car_off and spread: both arms unprotected, with the tree checks of the receipt."""
    c0, why_c = nf.arm(pair / "C0", warm, arrivals)
    m, why_m = nf.arm(pair / "M", warm, arrivals)
    why = [f"C0: {w}" for w in why_c] + [f"M: {w}" for w in why_m]
    for s, x in (("C0", c0), ("M", m)):
        if x["server"]["e39_mem_active_ranks"] or any(x["server"]["arm_contract_lines"].values()):
            why.append(f"{s} logged armed protection lines")
        pin = x["arm"].get("pin", "")
        if not x["server"]["tree_stamps"] or any(t != pin + "/sglang/__init__.py" for t in x["server"]["tree_stamps"]):
            why.append(f"{s}: the tree stamp {x['server']['tree_stamps']} does not name {pin}")
    r = {k: nf.ratio(m["load"].get(k), c0["load"].get(k)) for k in ("output_tok_per_s", "requests_per_s", "ttft_p50_s",
                                                                       "ttft_p99_s", "tpot_p50_s", "tpot_p99_s")}
    return {"schema": "e39.h11.nf_pair.v1", "ratios_m_over_c0": r, "memory": None, "valid": not why, "why": why,
            "C0": c0, "M": m}


def identity(nf, repo, pair, base, variant, family, ranks, jo):
    """The same load on both arms, no fault, and the variant's own configuration and protection evidence."""
    why, info, meta = [], {}, {}
    for s in ("M", "C0"):
        p = pair / s / "load.meta.json"
        meta[s] = json.loads(p.read_text()) if p.exists() else None
    if None in meta.values():
        why.append("a load.meta.json is absent")
    else:
        d = differ({k: meta["M"].get(k) for k in LOAD_KEYS}, {k: meta["C0"].get(k) for k in LOAD_KEYS})
        if d:
            why.append("the arms ran different loads: " + ", ".join(d))
    am, ac = base["M"]["arm"], base["C0"]["arm"]
    keys = [k for k in ARM_KEYS if variant not in ("b4k", "b4f") or k not in ("pin", "srt", "build")]
    bad = [k for k in keys if am.get(k) != ac.get(k)]
    if bad:
        why.append(f"arm records differ in {bad}")
    for s in ("M", "C0"):
        if (pair / s / "target_stop.json").exists():
            why.append(f"{s} has a stop record")
        hit = next((f"{n}: {line.strip()[:140]}" for n, line in logs_of(pair / s) if FAULT.search(line)), None)
        if hit:
            why.append(f"{s} has fault evidence ({hit})")
    try:
        (em, xm), (ec, xc) = effective(repo, am["config"]), effective(repo, ac["config"])
    except (OSError, KeyError, ValueError, StopIteration) as exc:
        return why + [f"the arm configs are unreadable: {exc!r}"], info
    info["config"] = {"M": am["config"], "C0": ac["config"], "env_differ": differ(em, ec), "args_differ": differ(xm, xc)}
    armed = sorted(parity_armed(pair / "M"))
    info["parity_armed_ranks"] = armed
    if variant in ("full", "highbatch", "log_commit"):
        extra = sorted(set(differ(xm, xc)) - {CAR})
        if extra:
            why.append(f"server arguments differ beyond {CAR}: {extra}")
        if family == "flash" and variant != "log_commit" and armed != list(range(ranks)):
            why.append(f"M parity service armed on ranks {armed}, expected 0 to {ranks - 1}")
        if variant == "log_commit" and (armed or em.get("GHOSTSERVE_DSV4_PARITY_DRAM") == "1"):
            why.append(f"log_commit: the parity service is on in M (armed ranks {armed})")
    if variant == "highbatch":
        run = jo["running_per_rank_median_m"]
        starts, _, _ = nf.ledger(pair / "M" / "load.jsonl")
        plen = med([s.get("prompt_len") or 0 for s in starts.values()])
        info["highbatch"] = {"running_per_rank_median": run, "prompt_len_median": plen}
        if run is None or run * ranks < 48:
            why.append(f"highbatch: median running requests {run} per rank, under 48 over {ranks} ranks")
        if plen is None or plen > 8192:
            why.append(f"highbatch: median prompt {plen} tokens, over 8192")
        if "synthetic" in str((meta["M"] or {}).get("schema", "")) or any(
                not (s.get("trace_id") or s.get("item")) for s in starts.values()):
            why.append("highbatch: a request without a trace or an item (synthetic prompts are out of scope)")
    if variant == "car_off":
        if differ(em, ec):
            why.append(f"car_off: environments differ in {differ(em, ec)}")
        if differ(xm, xc) != [CAR] or xm.get(CAR) is not True:
            why.append(f"car_off: the arguments must differ exactly by {CAR} on M, they differ in {differ(xm, xc)}")
    if variant == "spread":
        if differ(em, ec) or differ(xm, xc):
            why.append("spread: the two controls ran different configurations")
        if am.get("active") == ac.get("active"):
            why.append("spread: both controls ran on one host")
    return why, info


def receipt(nf, repo, pair, variant, warm, arrivals, ranks, family):
    kind = KIND[variant]
    base = plain(nf, pair, warm, arrivals) if kind is None else nf.receipt(pair, warm, arrivals, ranks, kind)
    why, miss = list(base["why"]), []
    if variant == "b4f" and any("tier_cleanup.json" in w for w in why):
        why = [w for w in why if "tier_cleanup.json" not in w]
        miss.append("metrics missing: tier cleanup record")
    if all((pair / s / f"node_{base[s]['arm'].get('active')}.{w}.txt").exists() for s in ("M", "C0") for w in ("pre", "end")):
        why = [w for w in why if "node sample unusable" not in w]  # the pre and end samples replace the in-window one
    ov = overlap(window(base["M"]["load"]), window(base["C0"]["load"]))
    if ov is None or ov < OVERLAP_MIN:
        why.append("metrics missing: concurrent windows")
    jo = join(pair / "M" / "sglang_active_X.log", pair / "C0" / "sglang_active_X.log", family)
    iw, info = identity(nf, repo, pair, base, variant, family, ranks, jo)
    why += iw
    side = {}
    for s in ("M", "C0"):
        w0, w1 = window(base[s]["load"])
        side[s] = gaps(nf, pair / s, w0, w1) if w0 is not None else {}
    mem, mm = memory(nf, base, pair) if kind is not None else ({}, [])
    miss += mm
    par = parity(pair / "M", jo["running_per_rank_median_m"]) if kind == "m" else "not applicable (no protected arm)"
    if isinstance(par, dict) and isinstance(par["bytes_per_publication"], str):
        miss.append(par["bytes_per_publication"])
    sample = pair / "M" / "service_sample.json"
    service = json.loads(sample.read_text()) if sample.exists() else None
    if service is None:
        miss.append("metrics missing: service CPU and host-memory bandwidth (not sampled)")
    return {"schema": "e39.h13.p3_pair.v2", "pair": pair.name, "variant": variant, "family": family,
            "label": "tier hosted on the control node" if variant == "b4f" else None,
            "valid": not why, "why": why, "metrics_missing": miss,
            "windows_client_clock_ns": {s: window(base[s]["load"]) for s in ("M", "C0")},
            "window_overlap": ov, "overlap_min": OVERLAP_MIN, "identity": info,
            "ratios_m_over_c0": base["ratios_m_over_c0"], "per_side": side,
            "tpot_median_all_gaps_ratio": nf.ratio(side["M"].get("tpot_median_all_gaps_s"),
                                                  side["C0"].get("tpot_median_all_gaps_s")),
            "memory_h13": mem, "memory_h11": base.get("memory"), "decode_join": jo, "parity": par, "service": service,
            "base_receipt": {k: base[k] for k in ("schema", "valid", "why")}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("receipt")
    p.add_argument("pair_dir")
    p.add_argument("--variant", choices=sorted(KIND), required=True)
    p.add_argument("--warm-s", type=float, required=True)
    p.add_argument("--arrivals-s", type=float, required=True)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--family", choices=sorted(BANDS), default="flash")
    p.add_argument("--repo", default=__import__("os").environ.get("MENDSET_ROOT") or ".")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    sys.path.insert(0, str(repo / "scripts/e39/h11"))
    sys.dont_write_bytecode = True
    import nf_pair_h11 as nf
    pair = Path(a.pair_dir)
    outs = [pair / "receipt_h13.json", pair / "receipt_h13.txt"]
    if any(o.exists() or o.is_symlink() for o in outs):
        print("pair_h13: REFUSED: a receipt_h13 file exists, never overwritten", file=sys.stderr)
        return 2
    try:
        rec = receipt(nf, repo, pair, a.variant, a.warm_s, a.arrivals_s, a.ranks, a.family)
    except (OSError, ValueError, KeyError) as exc:
        print(f"pair_h13: REFUSED: {exc!r}", file=sys.stderr)
        return 2
    r = rec["ratios_m_over_c0"]
    f = lambda x: "NA" if x is None else f"{x:.3f}"  # noqa: E731
    t4 = " ".join(f"T4[{k}]={v['verdict']}:{f(v['ratio'])}" for k, v in rec["decode_join"]["t4"].items())
    ps = rec["per_side"]
    line = (f"pair={rec['pair']} variant={a.variant} valid={rec['valid']} overlap={f(rec['window_overlap'])} "
            f"output_ratio={f(r['output_tok_per_s'])} tpot_p50_ratio={f(r['tpot_p50_s'])} "
            f"tpot_allgaps_ratio={f(rec['tpot_median_all_gaps_ratio'])} ttft_p50_ratio={f(r['ttft_p50_s'])} "
            f"completed M/C0={ps['M'].get('completed_in_window')}/{ps['C0'].get('completed_in_window')} "
            f"gaps M/C0={ps['M'].get('inter_token_gaps')}/{ps['C0'].get('inter_token_gaps')} {t4}")
    try:
        with outs[0].open("x") as fh:
            json.dump(rec, fh, indent=1, sort_keys=True, default=str)
            fh.write("\n")
        with outs[1].open("x") as fh:
            fh.write(line + "\n" + "".join(f"why: {w}\n" for w in rec["why"]) + "".join(f"{w}\n" for w in rec["metrics_missing"]))
    except OSError as exc:
        print(f"pair_h13: REFUSED: {exc!r}", file=sys.stderr)
        return 2
    print(line)
    for w in rec["why"]:
        print("why:", w)
    for w in rec["metrics_missing"]:
        print(w)
    return 0 if rec["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
