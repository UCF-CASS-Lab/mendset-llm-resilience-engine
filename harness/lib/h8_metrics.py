"""Read-only table columns. No launch defaults or current configs are evidence.
"""
import ast
import datetime
import hashlib
import gzip
import json
import math
import re
import shlex
import statistics
import sys
from pathlib import Path
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import bg_load

COHORTS = ("before", "in_flight", "pause", "after", "tail")
FEATURE_KEYS = ("model_path", "disable_cuda_graph", "cuda_graph_config", "disable_decode_cuda_graph", "disable_prefill_cuda_graph",
                "enable_piecewise_cuda_graph", "disable_piecewise_cuda_graph",
                "enable_prefill_cuda_graph", "chunked_prefill_size", "disable_radix_cache",
                "disable_overlap_schedule", "disable_custom_all_reduce", "schedule_policy",
                "max_running_requests", "page_size", "kv_cache_dtype", "attention_backend",
                "prefill_attention_backend", "decode_attention_backend", "tp_size", "dp_size",
                "ep_size", "enable_dp_attention", "speculative_algorithm", "speculative_draft_model_path",
                "max_total_tokens", "max_context_len", "enable_hierarchical_cache", "hicache_write_policy",
                "hicache_storage_backend", "hicache_storage_prefetch_policy", "hicache_ratio", "hicache_size",
                "hicache_mem_layout", "hicache_storage_backend_extra_config")
NS = 1_000_000_000


def js(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def canonical_load(value):
    kind, sep, rate = str(value or "").partition(":")
    if sep:
        try:
            return kind + ":" + format(float(rate), ".12g")
        except ValueError:
            pass
    return value


def samples(xs):
    """Nearest rank over requests, not over draw percentiles. n counts observations."""
    xs = [x for x in xs if finite(x)]
    n = len(xs)
    return {"n": n, "mean": statistics.fmean(xs) if xs else None,
            "p50": bg_load.pct(xs, .5), "p90": bg_load.pct(xs, .9) if n >= 10 else None,
            "p99": bg_load.pct(xs, .99) if n >= 100 else None,
            "max": max(xs) if xs else None, "p90_label": "p90" if n >= 10 else f"max ({n})",
            "tail_label": "p99" if n >= 100 else f"max ({n})"}


def seeds(xs):
    """A single observation has a value and n, no median or range claim."""
    xs = [x for x in xs if finite(x)]
    if not xs:
        return {"n": 0, "value": None}
    if len(xs) == 1:
        return {"n": 1, "value": xs[0]}
    if len(xs) == 2:
        return {"n": 2, "values": xs}
    return {"n": len(xs), "median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def read_server_args(path):
    """Parse Python literals without executing the logged ServerArgs constructor."""
    try:
        with open(path, errors="replace") as f:
            line = next((s.split("server_args=", 1)[1].strip() for s in f if "server_args=" in s), None)
    except OSError:
        return {}
    if not line:
        return {}
    try:
        obj = ast.parse(line, mode="eval").body
        out = {}
        for kw in obj.keywords:
            if kw.arg in FEATURE_KEYS:
                if kw.arg == "cuda_graph_config" and isinstance(kw.value, ast.Call):
                    out[kw.arg] = {phase.arg: {x.arg: ast.literal_eval(x.value) for x in phase.value.keywords
                                             if x.arg == "backend"} for phase in kw.value.keywords
                                  if phase.arg in ("decode", "prefill") and isinstance(phase.value, ast.Call)}
                    continue
                try:
                    out[kw.arg] = ast.literal_eval(kw.value)
                except (ValueError, TypeError):
                    out[kw.arg] = ast.unparse(kw.value)
        return out
    except (SyntaxError, AttributeError):
        return {}


def launch_records(d):
    """Per-process observed env first, then launch exports and the draw's config copy.

    Sources stay separate so conflicts and role-specific flags cannot be hidden by
    dict merging. No GHOSTSERVE or SGLANG flag is filtered by a hard-coded allowlist.
    """
    d = Path(d)
    dj = js(d / "draw.json", {})
    meta = js(d / "launch_record.json", {})
    client = js(d / "client.json", {})
    checked = js(d / "check_ready.json", {})
    b4 = js(d / "streams.json", {}) if (d / "summary.json").is_file() else {}
    cell = b4.get("cell", {})
    resolved = cell.get("resolved", {})
    try:
        provenance = (d / "provenance.txt").read_text()
    except OSError:
        provenance = ""
    job = re.search(r"\bjob=(\d+)\b", provenance)
    job = str(dj.get("job") or meta.get("job") or (job[1] if job else "")) or None
    hold = dj.get("hold", meta.get("hold", cell.get("hold")))
    envs, features, issues = [], {}, []
    def flags(env):
        return {k: v for k, v in env.items() if k.startswith(("GHOSTSERVE_", "SGLANG_"))}
    for p in sorted(d.glob("identity_*.json")):
        ident = js(p, {})
        for proc in ident.get("processes", []):
            if isinstance(proc, dict) and isinstance(proc.get("env"), dict):
                envs.append({"source": p.name, "host": ident.get("host"), "rank": proc.get("rank"),
                             "kind": proc.get("kind"), "flags": flags(proc["env"]), "observed": True})
    exports = {}
    ep = d / "singlestep_env.sh"
    if ep.is_file():
        for line in ep.read_text().splitlines():
            if not line.startswith("export "):
                continue
            try:
                words = shlex.split(line[7:], comments=True)
                for word in words:
                    k, sep, v = word.partition("=")
                    if sep:
                        exports[k] = v
            except ValueError:
                issues.append("unreadable export in singlestep_env.sh")
        envs.append({"source": ep.name, "flags": flags(exports), "observed": False})
    config_name = dj.get("config") or meta.get("config")
    if config_name:
        cp = d / Path(config_name).name
        cfg = js(cp, {})
        if dj.get("config_sha256") and cp.is_file() and hashlib.sha256(cp.read_bytes()).hexdigest() != dj["config_sha256"]:
            issues.append("draw config copy hash mismatch")
        for obj in cfg.get("instances", []) + cfg.get("spares", []):
            env = dict(obj.get("env") or {})
            try:
                for word in shlex.split(obj.get("launch_cmd", "")):
                    k, sep, v = word.partition("=")
                    if sep and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", k):
                        # Braced substitutions stay literal and are identified as config evidence.
                        env[k] = v
            except ValueError:
                issues.append("unreadable launch_cmd in " + cp.name)
            envs.append({"source": cp.name, "instance": obj.get("name"), "flags": flags(env), "observed": False})
    for p in sorted(d.glob("sglang_*.log")):
        sa = read_server_args(p)
        if not sa:
            continue
        f = {k: sa.get(k) for k in FEATURE_KEYS}
        for label, key in (("decode_cuda_graphs", "disable_cuda_graph"), ("radix_cache", "disable_radix_cache"),
                           ("overlap_schedule", "disable_overlap_schedule"), ("custom_all_reduce", "disable_custom_all_reduce")):
            f[label] = not sa[key] if type(sa.get(key)) is bool else None
        f["continuous_batching"] = True if "schedule_policy" in sa else None
        f["speculative_decoding"] = bool(sa.get("speculative_algorithm")) if "speculative_algorithm" in sa else None
        # Presence of a decode graph flag does not prove a prefill graph setting.
        f["prefill_cuda_graphs"] = sa.get("enable_prefill_cuda_graph", sa.get("enable_piecewise_cuda_graph"))
        if f["prefill_cuda_graphs"] is None and type(sa.get("disable_prefill_cuda_graph")) is bool:
            f["prefill_cuda_graphs"] = not sa["disable_prefill_cuda_graph"]
        if f["prefill_cuda_graphs"] is None and type(sa.get("disable_piecewise_cuda_graph")) is bool:
            f["prefill_cuda_graphs"] = not sa["disable_piecewise_cuda_graph"]
        for phase in ("decode", "prefill"):
            graph = sa.get("cuda_graph_config")
            backend = graph.get(phase, {}).get("backend") if isinstance(graph, dict) else None
            if backend is not None:
                f[phase + "_cuda_graphs"] = backend != "disabled"
        features[p.name] = f
    target = js(d / "target_stop.json", {})
    nodes = sorted({js(p, {}).get("host", p.stem[9:]) for p in d.glob("identity_*.json")})
    active = target.get("host") or meta.get("active_node") or checked.get("host") or exports.get("GHOSTSERVE_CP_HOST") or urlsplit(client.get("endpoint", "") or b4.get("url", "")).hostname
    if active and active not in nodes:
        nodes.append(active)
    spare = [h for h in nodes if h != active] if active else []
    receiver = urlsplit(b4.get("migrate_url", "")).hostname
    if receiver and receiver not in spare:
        spare.append(receiver)
        if receiver not in nodes:
            nodes.append(receiver)
    primary = next((v for k, v in features.items() if k.startswith("sglang_active_")), {})
    tp = dj.get("mode", client.get("mode")) == "tp" or resolved.get("dp") == 1 or (primary.get("enable_dp_attention") is False and (primary.get("tp_size") or 0) > 1)
    return {"environments": envs, "features": features, "nodes": {"active": active, "spare": spare, "all": nodes},
            "job": job, "hold": hold,
            "layout": "tp" if tp else "dp" if primary.get("enable_dp_attention") is True or resolved.get("dp", 0) > 1 else meta.get("layout"),
            "model": dj.get("model") or meta.get("model") or primary.get("model_path") or client.get("model") or resolved.get("model"),
            "build": dj.get("build") or meta.get("build") or cell.get("build"),
            "srt": dj.get("srt") or meta.get("srt") or checked.get("srt"), "issues": issues,
            "status": "recorded" if envs and features else "incomplete launch records"}


def model_code(model):
    model = str(model).lower()
    for marker, code in (("deepseek-v4-flash", "FL"), ("qwen3-235b", "Q235"), ("qwen3-30b", "Q3M"),
                         ("llama-3.1-70b", "L70"), ("qwen2.5-32b", "Q32"), ("llama-3.1-8b", "L8")):
        if marker in model:
            return code
    return None


def tier_posture(launch):
    """Observed per-copy tier settings, never a current config or assumed default."""
    keys = ("enable_hierarchical_cache", "hicache_write_policy", "hicache_storage_backend",
            "hicache_storage_prefetch_policy", "page_size")
    copies = {name: {key: fields.get(key) for key in keys} for name, fields in launch["features"].items()}
    complete = bool(copies) and all(all(value is not None for value in row.values()) for row in copies.values())
    valid = complete and all(row["enable_hierarchical_cache"] is True and row["hicache_write_policy"] == "write_through"
            and row["hicache_storage_backend"] == "file" and type(row["page_size"]) is int
            and row["page_size"] > 1 for row in copies.values())
    return {"copies": copies, "status": "recorded write-through file tier" if valid else "missing or incompatible tier posture",
            "valid": valid, "FEAT": "tier and page size differ from plain C0 and B4"}


def decode_windows(d, watermarks=None, n=100):
    """endpoint logic, including its 99 gaps for 100 tokens."""
    d = Path(d)
    st = {s["stream"]: s for s in js(d / "streams.json", {}).get("streams", [])}
    wm = js(Path(watermarks or d) / "resume_watermarks.json", {}).get("streams", [])
    if not wm and (d / "summary.json").is_file():
        stop = js(d / "target_stop.json", {}).get("login_t_send_ns")
        if stop is not None:
            for s in st.values():
                before = [a[0] for a in s.get("arrivals", []) if a[1] <= stop / NS]
                migrated = any(g.get("role") == "B" and g.get("t_first") is not None for g in s.get("segments", []))
                if before and migrated:
                    wm.append({"stream": s["stream"], "rank": s.get("rank_asked"), "pause_after_token": max(before)})
    rows = []
    for w in wm:
        p, s = w.get("pause_after_token"), st.get(w.get("stream"))
        if p is None or s is None:
            continue
        t = {a[0]: a[1] for a in s.get("arrivals", [])}
        if all(i in t for i in (p - n + 1, p, p + 1, p + n)):
            before, after = t[p] - t[p - n + 1], t[p + n] - t[p + 1]
            if before > 0 and after > 0:
                rows.append({"stream": w["stream"], "rank": w.get("rank"), "before_tpot_s": before / (n - 1),
                             "after_tpot_s": after / (n - 1), "rate_ratio": before / after})
    return {"streams": rows, "n": len(rows),
            **{k: statistics.median([r[k] for r in rows]) if rows else None
               for k in ("before_tpot_s", "after_tpot_s", "rate_ratio")}}


def pause_groups(rows, rank, layout):
    groups = {k: [] for k in ("stopped", "survivors", "unknown")}
    for r in rows:
        k = "stopped" if layout == "tp" else "unknown" if r.get("rank") is None or rank is None else (
            "stopped" if r["rank"] == rank else "survivors")
        groups[k].append(r)
    return {"stopped_rank": rank, "layout": layout, "streams": rows,
            "note": "all requests use the stopped TP rank" if layout == "tp" else "split by serving DP rank",
            **{k: {"n": len(v), "median_s": statistics.median([x["pause_s"] for x in v]) if v else None,
                   "max_s": max(x["pause_s"] for x in v) if v else None} for k, v in groups.items()}}


def watermark_pauses(d, layout, source=None):
    d = Path(d)
    rows = []
    all_rows = js(Path(source or d) / "resume_watermarks.json", {}).get("streams", [])
    for w in all_rows:
        timing = w.get("timing") or {}
        if timing.get("ok") and finite(timing.get("pause_s")):
            rows.append({"stream": w.get("stream"), "rank": w.get("rank"), "pause_s": timing["pause_s"]})
    return dict(pause_groups(rows, js(d / "target_stop.json", {}).get("tp_rank"), layout),
                dropped_not_ok=len(all_rows) - len(rows))


def b3_pause_columns(d, pause):
    """diagnostic removes one matched gate on the serving member's path.

    A TP stream is served by rank zero. Its gate call includes waiting for peer
    votes. Other members' parallel gate or hash times are never added to it.
    This is an interval-excluded diagnostic, not a measured scan-free run.
    """
    d = Path(d)
    tp = pause.get("layout") == "tp"
    groups, gates = {}, []
    for path in sorted(d.glob("sglang_*.log")):
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            fields = dict(re.findall(r"\b(\w+)=([^\s,:]+)", line))
            source = f"{path.name}:{lineno}"
            if "[E39_PHASE]" in line:
                try:
                    key = (path.name, fields["role"], int(fields["tp_rank"]), int(fields["gen"]))
                    event = dict(fields, t_ns=int(fields["t_ns"]), source=source)
                except (KeyError, ValueError):
                    continue
                groups.setdefault(key, {}).setdefault(fields.get("phase"), []).append(event)
            match = re.search(r"\[E39_B3_GATE\] (PASS|PARK)\b", line)
            if match:
                row = {"source": source, "log": path.name, "outcome": match[1],
                       "role": fields.get("role"), "valid": False}
                try:
                    flash_spare = not tp and row["role"] == "spare" and fields.get("own_hash_ms") == "None"
                    row.update(rank=int(fields["tag"]), epoch=int(fields["epoch"]),
                               survivors=int(fields["survivors"]), gate_ms=float(fields["gate_ms"]),
                               own_hash_ms=None if flash_spare else float(fields["own_hash_ms"]))
                    row["timing_valid"] = (finite(row["gate_ms"]) and row["gate_ms"] >= 0
                        and (flash_spare or finite(row["own_hash_ms"]) and 0 <= row["own_hash_ms"] <= row["gate_ms"] + .101)
                        and (row["role"] != "spare" or flash_spare or row["own_hash_ms"] == 0))
                    if flash_spare:
                        row["own_hash_limit_code"] = "FLASH_SPARE_HASH_NOT_RECORDED"
                except (KeyError, ValueError):
                    row["timing_valid"] = False
                for key in ("gate_ms", "own_hash_ms"):
                    if key in row and not finite(row[key]):
                        row[key] = None
                gates.append(row)
    for row in gates:
        candidates = []
        if row["outcome"] != "PASS" or not row["timing_valid"]:
            continue
        for (log, role, rank, generation), events in groups.items():
            phase_role = "survivor" if role == "active" else role
            if (log, phase_role, rank) != (row["log"], row["role"], row["rank"]):
                continue
            names = ("rebuild_start", "b3_gate_done", "resume_loop")
            if any(len(events.get(name, [])) != 1 for name in names):
                continue
            start, done, resume = (events[name][0] for name in names)
            try:
                keys = ("gate_ms", "own_hash_ms") if tp or "own_hash_ms" in done else ("gate_ms",)
                times = {key: float(done[key]) for key in keys}
                if (done.get("ok") != "True" or int(start["target_epoch"]) != row["epoch"]
                        or any(not finite(times[key]) or abs(times[key] - row[key]) > .001 for key in times)):
                    continue
            except (KeyError, TypeError, ValueError):
                continue
            begin_ns = done["t_ns"] - round(row["gate_ms"] * 1_000_000)
            # gate_ms has 0.1 ms precision in the runtime log.
            if begin_ns < start["t_ns"] - 100_000 or done["t_ns"] > resume["t_ns"]:
                continue
            candidates.append({"generation": generation, "start_ns": begin_ns, "end_ns": done["t_ns"],
                               "clock": "same member phase clock", "sources": [start["source"], done["source"], resume["source"]]})
        if len(candidates) == 1:
            row.update(valid=True, interval=candidates[0])
    valid = [row for row in gates if row["valid"]]
    stopped = pause.get("stopped_rank")
    collective = (len(valid) == len(gates) == 4 and {row["rank"] for row in valid} == set(range(4))
                  and len({(row["epoch"], row["interval"]["generation"]) for row in valid}) == 1
                  and all(row["survivors"] == 3 and row["role"] == ("spare" if row["rank"] == stopped else "survivor")
                          for row in valid))
    rows, adjusted = [], []
    for stream in pause["streams"]:
        rank = 0 if tp else stream.get("rank")
        selected = [row for row in valid if row["rank"] == rank]
        limit = "B3_GATE_TIMING_MISSING" if not gates else "B3_GATE_PATH_UNPROVEN"
        raw = stream["pause_s"]
        entry = {"stream": stream["stream"], "rank": stream.get("rank"), "with_gate_s": raw,
                 "without_gate_s": None, "removed_gate_s": None, "limit_code": limit}
        if len(selected) == 1 and collective:
            member = selected[0]
            removed = member["gate_ms"] / 1000
            entry.update(gate_ms=member["gate_ms"], own_hash_ms=member["own_hash_ms"],
                         critical_member={"role": member["role"], "rank": member["rank"], "epoch": member["epoch"]},
                         removed_interval=member["interval"])
            if finite(raw) and raw >= removed:
                entry.update(without_gate_s=raw - removed, removed_gate_s=removed, limit_code=None)
                adjusted.append(dict(stream, pause_s=raw - removed))
            else:
                entry["limit_code"] = "B3_GATE_EXCEEDS_VERIFIED_PAUSE"
        rows.append(entry)
    return {"with_gate": pause, "without_gate": pause_groups(adjusted, stopped, pause.get("layout")),
            "streams": rows, "gate_members": gates, "adjusted_n": len(adjusted),
            "missing_n": len(rows) - len(adjusted),
            "limit_code": "B3_VERIFIED_PAUSE_MISSING" if not rows else None,
            "status": "diagnostic measured interval removed" if rows and len(adjusted) == len(rows) else "missing or partial gate diagnostic",
            "label": "raw verified client pause and diagnostic excluding the serving member gate interval",
            "scan_only_pause_s": None, "scan_only_limit_code": "B3_SCAN_CRITICAL_PATH_NOT_ISOLATED",
            "note": "own_hash_ms is inside gate_ms and is not subtracted again. Parallel members are not summed. resume_loop is not replay completion."}


def chunk_pauses(reqs, stop_ns, rank, layout):
    """Last delivered token before stop to first after. TTFT is never a token pause."""
    rows = []
    for i, (s, e) in reqs.items():
        chunks, prev = [], 0
        for t, count in (e or {}).get("chunks", []):
            if count > prev:
                chunks.append(t)
            prev = count
        before, after = [t for t in chunks if t < stop_ns], [t for t in chunks if t >= stop_ns]
        if before and after:
            rows.append({"stream": i, "rank": (e or {}).get("dp_rank", s.get("dp_rank")),
                         "pause_s": (min(after) - max(before)) / NS})
    return pause_groups(rows, rank, layout)


def b4_pauses(d, layout):
    d = Path(d)
    stop = js(d / "target_stop.json", {})
    t = stop.get("login_t_send_ns")
    rows = []
    if t is not None:
        for s in js(d / "streams.json", {}).get("streams", []):
            if s.get("instance", "A") != "A":
                continue
            arrivals = [a[1] for a in s.get("arrivals", [])]
            before = [v for v in arrivals if v <= t / NS]
            segments = s.get("segments", [])
            after = [g["t_first"] for g in segments if g.get("role") == "B" and g.get("t_first") is not None] if segments else [v for v in arrivals if v > t / NS]
            if before and after:
                rows.append({"stream": s.get("stream"), "rank": s.get("rank_asked"),
                             "pause_s": min(after) - max(before)})
    return pause_groups(rows, stop.get("tp_rank"), layout)


def slo_limits(model, tier=1, workload=None):
    """Registered proxy limits, seconds.

    These are MLPerf-style proxies, not a claim of an official MLPerf submission.
    """
    model = (model or "").lower()
    if workload and str(workload).lower().startswith(("agentx", "ax")):
        return None
    if tier not in (1, 2):
        raise ValueError("SLO tier must be 1 or 2")
    if any(s in model for s in ("deepseek-v4-flash", "qwen3-235b", "qwen3-30b")):
        return {"ttft_s": 2.0 if tier == 1 else 1.5, "tpot_s": .08 if tier == 1 else .015,
                "proxy": "MLPerf DeepSeek-r1 " + ("server" if tier == 1 else "interactive")}
    if any(s in model for s in ("llama-3.1-70b", "qwen2.5-32b")):
        return {"ttft_s": 2.0 if tier == 1 else .45, "tpot_s": .2 if tier == 1 else .04,
                "proxy": "MLPerf Llama2-70b " + ("server" if tier == 1 else "interactive")}
    return None


def cohort_samples(reqs, stop, resume):
    """Identical cuts and successful-request filter to traffic_harvest.cohorts."""
    rows = {k: [] for k in COHORTS}
    end_after = resume + bg_load.POST_S * NS if resume is not None else math.inf
    for i, (s, e) in reqs.items():
        t = e["start_ns"] if e else s["t_ns"]
        end = e["start_ns"] + round(e["latency_s"] * NS) if e and e.get("success") else (e["t_ns"] if e else None)
        c = ("before" if end is not None and end < stop else "in_flight") if t < stop else (
            "pause" if resume is None or t < resume else "after" if t < end_after else "tail")
        ok = bg_load.lost_why(s, e) is None
        rows[c].append({"i": i, "ok": ok, "ttft_s": e["ttft_s"] if ok else None,
                        "itl_s": (e.get("itl_s") or []) if ok else [],
                        "tpot_s": (e["latency_s"] - e["ttft_s"]) / (e["output_len"] - 1)
                        if ok and e["output_len"] > 1 else None})
    return rows


def pooled_cohorts(draw_samples, model, workload=None):
    limits = slo_limits(model, workload=workload)
    out = {}
    for c in COHORTS:
        rs = [r for draw in draw_samples for r in draw[c]]
        good = [r for r in rs if r["ok"]]
        met = sum(finite(r["ttft_s"]) and finite(r["tpot_s"]) and r["ttft_s"] <= limits["ttft_s"]
                  and r["tpot_s"] <= limits["tpot_s"] for r in good) if limits else None
        out[c] = {"n": len(rs), "completed": len(good), "lost": len(rs) - len(good),
                  "ttft_s": samples([r["ttft_s"] for r in good]), "tpot_s": samples([r["tpot_s"] for r in good]),
                  "slo": {"limits": limits, "met": met, "n": len(rs),
                          "undefined_tpot": sum(r["tpot_s"] is None for r in good),
                          "attainment": met / len(rs) if limits and rs else None}}
        tier2 = slo_limits(model, tier=2, workload=workload)
        met2 = sum(finite(r["ttft_s"]) and finite(r["tpot_s"]) and r["ttft_s"] <= tier2["ttft_s"]
                   and r["tpot_s"] <= tier2["tpot_s"] for r in good) if tier2 else None
        out[c]["slo_tier2"] = {"limits": tier2, "met": met2, "n": len(rs),
                               "attainment": met2 / len(rs) if tier2 and rs else None}
        itl = [x for r in good for x in r.get("itl_s", []) if finite(x) and x >= 0]
        out[c]["itl_s"] = samples(itl)
        p90 = out[c]["itl_s"]["p90"]
        out[c]["interactivity_p90_tok_s_user"] = 1 / p90 if p90 else None
    return out


def token_chunks(reqs):
    chunks, problems = [], []
    for i, (s, e) in reqs.items():
        if e is None:
            problems.append(f"request {i} has no end record")
            continue
        prev, last = 0, -math.inf
        for t, n in e.get("chunks", []):
            if not (finite(t) and type(n) is int and n >= prev and t >= last):
                problems.append(f"request {i} has invalid cumulative chunks")
                break
            chunks.append((t, n - prev))
            prev, last = n, t
        if prev != e.get("tokens", e.get("output_len", 0)):
            problems.append(f"request {i} has incomplete chunks")
    return chunks, problems


def count_tokens(chunks, lo, hi):
    return sum(n for t, n in chunks if lo <= t < hi)


def eep(reqs, stop, arrivals_end, warmup_s=300):
    chunks, errors = token_chunks(reqs)
    first = min(s["t_ns"] for s, e in reqs.values())
    warm = (stop - first) / NS
    out = {"warmup_s": warm, "required_warmup_s": warmup_s, "horizon_s": (arrivals_end - stop) / NS,
           "baseline_tok_s": None, "time_to_95_s": None, "steady_ratio": None, "buckets": []}
    if errors or warm < warmup_s or arrivals_end <= stop:
        out["status"] = "incomplete token ledger" if errors else "insufficient warm-up" if warm < warmup_s else "no post-stop arrivals"
        out["issues"] = errors
        return out
    base = count_tokens(chunks, stop - 120 * NS, stop) / 120
    out["baseline_tok_s"] = base
    rates = [count_tokens(chunks, stop + j * 10 * NS, stop + (j + 1) * 10 * NS) / 10
             for j in range((arrivals_end - stop) // (10 * NS))]
    out["buckets"] = [{"start_s": 10 * i, "tok_s": x} for i, x in enumerate(rates)]
    if base <= 0:
        out["status"] = "zero baseline"
        return out
    hit = next((i for i in range(len(rates) - 2) if all(x >= .95 * base for x in rates[i:i + 3])), None)
    out["time_to_95_s"] = hit * 10 if hit is not None else None
    out["status"] = "reached" if hit is not None else "not reached by the end of the arrivals"
    start = stop + 300 * NS
    out["steady_status"] = "measured" if arrivals_end > start else "no steady window"
    if arrivals_end > start:
        out["steady_ratio"] = count_tokens(chunks, start, arrivals_end) / ((arrivals_end - start) / NS) / base
    return out


def cost(reqs, method):
    """GPU seconds held from first arrival to final completion. Lost output excluded."""
    gpus = 4 if method.lower() == "c0" else 8
    good = [e for s, e in reqs.values() if bg_load.lost_why(s, e) is None]
    if any(e is None for s, e in reqs.values()):
        return {"gpu_s_per_token": None, "status": "unfinished run", "gpus": gpus}
    lo = min(s["t_ns"] for s, e in reqs.values())
    hi = max(e["t_ns"] for s, e in reqs.values())
    tokens = sum(e["output_len"] for e in good)
    gpu_s = gpus * (hi - lo) / NS
    return {"gpus": gpus, "gpu_s": gpu_s, "output_tokens": tokens,
            "gpu_s_per_token": gpu_s / tokens if tokens and hi > lo else None,
            "output_tok_s_per_gpu": tokens / gpu_s if gpu_s > 0 else None,
            "status": "measured" if tokens and hi > lo else "no completed output"}


def closed_loop_cost(d, method):
    """Charge the held node pair across the full fixed-stream client run."""
    from stream_check_pro import stream_checks
    ledger = js(Path(d) / "streams.json", {})
    streams = ledger.get("streams", [])
    rows = []
    for s in streams:
        start = s.get("t_start", next((g.get("t_send") for g in s.get("segments", []) if g.get("t_send") is not None), None))
        end = s.get("t_end")
        maximum = s.get("max_new", ledger.get("max_new", ledger.get("cell", {}).get("max_new")))
        if not finite(start) or not finite(end) or end < start:
            return {"gpu_s_per_token": None, "status": "missing client run endpoint"}
        good = stream_checks([s], 1, maximum, None) is None
        if method.lower() in ("b4", "rs"):
            good = s.get("completed") and s.get("positions_ok") is True and s.get("tokens") == maximum and not s.get("error")
        rows.append((start, end, maximum if good and finite(maximum) else 0))
    if not rows:
        return {"gpu_s_per_token": None, "status": "no stream ledger"}
    gpus = 4 if method.lower() == "c0" else 8
    elapsed, tokens = max(r[1] for r in rows) - min(r[0] for r in rows), sum(r[2] for r in rows)
    return {"gpus": gpus, "gpu_s": elapsed * gpus, "output_tokens": tokens,
            "gpu_s_per_token": gpus * elapsed / tokens if tokens and elapsed > 0 else None,
            "output_tok_s_per_gpu": tokens / (gpus * elapsed) if elapsed > 0 else None,
            "status": "measured client run", "clock": "first client start to final client end"}


def reference_comparison(run, ref):
    """Explicit C0 pair, same model, load, dataset and active node. Align each stop.

    A reference must cover the method's full arrival horizon. Never extend missing
    reference buckets with zero or compare absolute wall-clock times across runs.
    """
    out = {"token_deficit": None, "failure_impact_s": None, "status": "unmatched C0"}
    for k in ("model", "load", "dataset", "active_node"):
        a, b = (canonical_load(run.get(k)), canonical_load(ref.get(k))) if k == "load" else (run.get(k), ref.get(k))
        if not a or a != b:
            out["reason"] = "missing or mismatched " + k
            return out
    if abs(run["eep"]["warmup_s"] - ref["eep"]["warmup_s"]) > 1 or min(
            run["eep"]["warmup_s"], ref["eep"]["warmup_s"]) < 300:
        out["reason"] = "missing or mismatched warm-up"
        return out
    dur = run["end_ns"] - run["stop_ns"]
    if dur <= 0 or ref["end_ns"] - ref["stop_ns"] < dur:
        out["reason"] = "C0 does not cover the method arrival window"
        return out
    a, ea = token_chunks(run["reqs"])
    b, eb = token_chunks(ref["reqs"])
    if ea or eb:
        out["reason"] = "incomplete token ledger"
        return out
    out.update(status="matched", horizon_s=dur / NS, reference=ref.get("draw"))
    before_run = count_tokens(a, run["stop_ns"] - 60 * NS, run["stop_ns"])
    before_ref = count_tokens(b, ref["stop_ns"] - 60 * NS, ref["stop_ns"])
    out["prefault_thr_ratio"] = before_run / before_ref if before_ref else None
    out["token_deficit"] = count_tokens(b, ref["stop_ns"], ref["stop_ns"] + dur) - count_tokens(a, run["stop_ns"], run["end_ns"])
    def means(r):
        buckets = [[] for _ in range(dur // (10 * NS))]
        for s, e in r["reqs"].values():
            if bg_load.lost_why(s, e) is None:
                k = (e["start_ns"] - r["stop_ns"]) // (10 * NS)
                if 0 <= k < len(buckets):
                    buckets[k].append(e["ttft_s"])
        return [statistics.fmean(x) if x else None for x in buckets]
    am, bm = means(run), means(ref)
    bad = [None if x is None or y is None else x > 1.05 * y for x, y in zip(am, bm)]
    out["missing_ttft_buckets"] = bad.count(None)
    out["ttft_buckets"] = [{"start_s": i * 10, "method_mean_s": x, "c0_mean_s": y}
                           for i, (x, y) in enumerate(zip(am, bm))]
    first = next((i for i, x in enumerate(bad) if x is True), None)
    back = next((i for i in range(first + 1, len(bad) - 2) if bad[i:i + 3] == [False] * 3), None) if first is not None else None
    out.update(impact_start_s=first * 10 if first is not None else None,
               impact_end_s=back * 10 if back is not None else None)
    if first is None:
        out["impact_status"] = "no observed impact" if bad and None not in bad else "insufficient TTFT buckets"
        out["failure_impact_s"] = 0 if bad and None not in bad else None
    elif back is None:
        out["impact_status"] = "not back by the end of the arrivals"
    else:
        out["impact_status"] = "back within 5 percent"
        out["failure_impact_s"] = (back - first) * 10
    return out


def recomputed(d, stop_ns):
    """Count attributed server prefill records, never prompt lengths or batch totals.

    Optional recompute.jsonl is an extract of server records with source=file:line,
    event_id, request_id, t_ns on the client clock, purpose=recovery and tokens.
    A complete record closes the extract. Teacher and content probes are excluded.
    Repeated TP copies of an event are deduplicated and conflicting copies refused.
    """
    p = Path(d) / "recompute.jsonl"
    if not p.is_file():
        streams = js(Path(d) / "streams.json", {}).get("streams", [])
        segments = [(s.get("stream"), i, seg) for s in streams if s.get("instance", "A") == "A"
                    for i, seg in enumerate(s.get("segments", [])) if seg.get("role") == "B" and seg.get("t_request_sent")]
        if segments:
            values, requests = [], {}
            for sid, i, seg in segments:
                prompt, cached = seg.get("prompt_tokens_server"), seg.get("cached_tokens")
                if not (type(prompt) is int and type(cached) is int and 0 <= cached <= prompt
                        and prompt == seg.get("input_len")):
                    return {"tokens": None, "status": "B4 server prefill metadata incomplete"}
                values.append(prompt - cached)
                requests.setdefault(str(sid), []).append(prompt - cached)
            return {"tokens": sum(values), "events": len(values), "status": "measured from B4 server metadata",
                    "per_request": [{"request_id": k, "recomputed_tokens": sum(v)} for k, v in sorted(requests.items())],
                    "sources": [f"streams.json stream {sid} segment {i} server prompt_tokens and cached_tokens"
                                for sid, i, seg in segments]}
        return {"tokens": None, "status": "no attributed server prefill records"}
    seen, closed, sources, intervals = {}, False, [], {}
    try:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("ev") == "complete":
                closed = True
                continue
            if closed:
                raise ValueError("prefill event after complete marker")
            if r.get("purpose") != "recovery":
                continue
            if not (stop_ns is not None and type(r.get("t_ns")) is int and r["t_ns"] >= stop_ns
                    and type(r.get("tokens")) is int and r["tokens"] >= 0 and r.get("event_id")
                    and r.get("request_id") is not None and re.fullmatch(r"[^\n]+:\d+(?: [^\n]*)?", r.get("source", ""))):
                raise ValueError("unattributed or invalid prefill event")
            key, value = str(r["event_id"]), (r["request_id"], r["tokens"], r["t_ns"])
            if key in seen and seen[key] != value:
                raise ValueError("conflicting prefill event copies")
            seen[key] = value
            if all(type(r.get(k)) is int for k in ("t_start_ns", "t_end_ns")) and stop_ns <= r["t_start_ns"] <= r["t_end_ns"]:
                interval = (r["t_start_ns"], r["t_end_ns"])
                if key in intervals and intervals[key] != interval:
                    raise ValueError("conflicting prefill timing copies")
                intervals[key] = interval
            sources.append(r["source"])
        if not closed:
            raise ValueError("no complete marker")
        elapsed = (max(x[1] for x in intervals.values()) - min(x[0] for x in intervals.values())) / NS if seen and intervals.keys() == seen.keys() else None
        requests = {}
        for rid, tokens, stamp in seen.values():
            requests.setdefault(str(rid), []).append(tokens)
        return {"tokens": sum(x[1] for x in seen.values()), "events": len(seen), "sources": sorted(set(sources)),
                "per_request": [{"request_id": k, "recomputed_tokens": sum(v)} for k, v in sorted(requests.items())],
                "status": "measured", "elapsed_s": elapsed, "elapsed_clock": "attributed recovery prefill interval on the client clock"}
    except (ValueError, TypeError):
        return {"tokens": None, "status": "incomplete or invalid attributed prefill records"}


def b4k_tokens(d, stop_ns):
    """Request-attributed tier restores and recomputation, with exact coverage.

    A shared prompt or an aggregate cached-token counter proves no storage hit.
    Read explicit restored_tokens in recompute.jsonl, or storage-specific counters
    on each receiver segment. Missing, conflicting and partial records stay null.
    Logical token counts are deduplicated across TP copies, never summed by rank.
    """
    d = Path(d)
    ledger = js(d / "streams.json", {})
    expected, segments = set(), []
    for stream in ledger.get("streams", []):
        if stream.get("instance", "A") != "A":
            continue
        receiver = [(i, seg) for i, seg in enumerate(stream.get("segments", [])) if seg.get("role") == "B"]
        sent = stream.get("t_start", next((g.get("t_send") for g in stream.get("segments", []) if g.get("role") == "A"), None))
        end = stream.get("t_end")
        crossing = finite(sent) and stop_ns is not None and sent * NS < stop_ns and (not finite(end) or end * NS >= stop_ns)
        if not receiver and stream.get("interrupted") is not True and not crossing:
            continue
        rid = stream.get("request_id", stream.get("stream"))
        if rid is None:
            return {"restored_tokens": None, "recomputed_tokens": None, "per_request": [],
                    "status": "missing interrupted request identity", "coverage_complete": False}
        expected.add(str(rid))
        segments.extend((str(rid), i, seg) for i, seg in receiver)
    records, errors, closed = {}, [], False
    path = d / "recompute.jsonl"
    def add(key, rid, restored, recompute, source, **extra):
        if not (isinstance(source, str) and re.fullmatch(r"[^\n]+:\d+(?: [^\n]*)?", source)):
            raise ValueError("missing file:line source")
        for value in (restored, recompute):
            if value is not None and not (type(value) is int and value >= 0):
                raise ValueError("invalid token count")
        value = {"request_id": str(rid), "restored_tokens": restored, "recomputed_tokens": recompute, **extra}
        if key in records and records[key][0] != value:
            raise ValueError("conflicting TP event copies")
        if key not in records:
            records[key] = (value, set())
        records[key][1].add(source)
    try:
        if path.is_file():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if closed:
                    raise ValueError("record after complete marker")
                if row.get("ev") == "complete":
                    closed = True
                    declared = row.get("request_ids")
                    if declared is not None:
                        declared = {str(x) for x in declared}
                        if expected and expected != declared:
                            raise ValueError("complete marker disagrees with interrupted requests")
                        expected = declared
                    continue
                if row.get("purpose") != "recovery":
                    continue
                if not (stop_ns is not None and type(row.get("t_ns")) is int and row["t_ns"] >= stop_ns
                        and row.get("event_id") and row.get("request_id") is not None):
                    raise ValueError("unattributed recovery event")
                recompute = row.get("recomputed_tokens", row.get("tokens_recomputed", row.get("tokens")))
                if ("restored_tokens" in row and "tokens_restored" in row and row["restored_tokens"] != row["tokens_restored"]
                        or "recomputed_tokens" in row and "tokens_recomputed" in row and row["recomputed_tokens"] != row["tokens_recomputed"]):
                    raise ValueError("conflicting recovery counter aliases")
                if "tokens" in row and row["tokens"] != recompute:
                    raise ValueError("conflicting recomputation counters")
                extra = {key: row.get(key) for key in ("misses", "incomplete_writes", "page_size", "page_boundary_tokens",
                         "tier_bytes_loaded", "tier_bytes_written", "recomputed_page_tokens", "decoded_tail_tokens",
                         "prompt_tokens_recomputed", "decoded_tail_tokens_recomputed", "missing_publication_pages",
                         "incomplete_write_pages", "incomplete_write_cause", "file_observation_scope", "reason",
                         "recompute_spans", "recomputed_spans", "prefetch_policy_limit", "receiver_request_id")}
                if extra["recompute_spans"] is None:
                    extra["recompute_spans"] = extra["recomputed_spans"]
                add(str(row["event_id"]), row["request_id"], row.get("restored_tokens", row.get("tokens_restored")), recompute,
                    row.get("source"), t_ns=row["t_ns"], **extra)
            if not closed:
                raise ValueError("no complete marker")
        else:
            # Receiver response metadata reports consumed prompt tokens and cache
            # counters separately. Only the explicit storage component is restored.
            for rid, index, seg in segments:
                sent = seg.get("t_request_sent", seg.get("t_send"))
                if not (finite(sent) and stop_ns is not None and round(sent * NS) >= stop_ns):
                    raise ValueError("receiver segment lacks a post-stop client clock")
                prompt, cached = seg.get("prompt_tokens_server"), seg.get("cached_tokens")
                recompute = prompt - cached if type(prompt) is int and type(cached) is int and 0 <= cached <= prompt and prompt == seg.get("input_len") else None
                detail = seg.get("cached_tokens_details") or {}
                restored = seg.get("restored_tokens", detail.get("storage", 0 if cached == 0 else None))
                if restored is not None and restored > 0:
                    partition = [detail.get(key) for key in ("device", "host", "storage")]
                    if not (seg.get("request_id") and seg.get("server_request_id") == seg["request_id"]
                            and detail.get("storage_backend") == "HiCacheFile"
                            and all(type(x) is int and x >= 0 for x in partition)
                            and sum(partition) == cached):
                        restored = None
                if restored is not None and (type(cached) is not int or type(restored) is not int or not 0 <= restored <= cached):
                    raise ValueError("storage tokens exceed total cache hits")
                source = seg.get("token_source", f"streams.json:1 request {rid} segment {index} server metadata")
                add((rid, index), rid, restored, recompute, source)
            closed = bool(segments)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        errors.append(str(exc))
    by_request = {}
    for value, sources in records.values():
        rid = value["request_id"]
        by_request.setdefault(rid, []).append(dict(value, sources=sorted(sources)))
    requests = []
    for rid in sorted(expected | by_request.keys()):
        events = by_request.get(rid, [])
        sums = {key: sum(e[key] for e in events) if events and all(e[key] is not None for e in events) else None
                for key in ("restored_tokens", "recomputed_tokens")}
        requests.append({"request_id": rid, **sums, "events": events,
                         "reason_status": "recorded span diagnostics, causal tier miss or incomplete write unobserved"
                                          if events and all(e.get("recomputed_spans") for e in events)
                                          else "recorded" if events and all(e.get("recompute_spans") for e in events)
                                          else "partial diagnostics, causal span reasons unobserved",
                         "status": "measured" if all(x is not None for x in sums.values()) else "missing request counters"})
    coverage = bool(expected) and closed and expected == by_request.keys() and not errors
    totals = {key: sum(r[key] for r in requests) if coverage and all(r[key] is not None for r in requests) else None
              for key in ("restored_tokens", "recomputed_tokens")}
    complete = coverage and all(value is not None for value in totals.values())
    return {**totals, "per_request": requests, "expected_requests": len(expected), "recorded_requests": len(by_request),
            "coverage_complete": coverage, "status": "measured" if complete else "missing or incomplete request-attributed tier records",
            "errors": errors, "classification": "B4 repeat, no tier hits" if complete and totals["restored_tokens"] == 0 else
                "B4K with measured tier hits" if complete else "tier hits unproven"}


def tier_io(d):
    """Optional attributed byte counters, never estimated from token totals."""
    record = js(Path(d) / "tier_io.json", {})
    values = {key: record.get(key) for key in ("tier_bytes_written", "tier_bytes_loaded")}
    valid = record.get("complete") is True and isinstance(record.get("source"), str) and re.fullmatch(r"[^\n]+:\d+(?: [^\n]*)?", record["source"])
    return {key: value if valid and type(value) is int and value >= 0 else None for key, value in values.items()} | {
        "status": "measured" if valid and all(type(v) is int and v >= 0 for v in values.values()) else "missing attributed tier byte counters",
        "source": record.get("source")}


def tier_binding(d, ledger):
    d = Path(d)
    cell = ledger.get("cell", {})
    placement, receipt, cleanup = (js(d / name, {}) for name in ("placement.json", "tier_receipt.json", "tier_cleanup.json"))
    errors = []
    if not (placement.get("schema") == "e39.h8.b4_placement.v1" and placement.get("receiver_form") == "own"
            and placement.get("reserved_nodes") == 2 and placement.get("receiver_XN") is False
            and cell.get("matched_lane") in ("G", "Q", "R") and placement.get("physical_lane") == cell["matched_lane"]
            and placement.get("active_host") == urlsplit(ledger.get("url", "")).hostname
            and placement.get("receiver_host") == urlsplit(ledger.get("migrate_url", "")).hostname
            and placement.get("active_host") and placement.get("receiver_host")):
        errors.append("B4K placement lacks its matched lane's own spare")
    if not (receipt.get("schema") == "e39.b4k.tier.v1" and receipt.get("cell_sha256")
            and receipt.get("cell_sha256") == cell.get("cell_sha256") and receipt.get("placement") == placement
            and receipt.get("nonce") and cleanup.get("nonce") == receipt["nonce"]
            and cleanup.get("draw_id") == receipt.get("draw_id") and cleanup.get("wiped") is True
            and cleanup.get("both_copies_down") is True):
        errors.append("B4K tier receipt or cleanup is missing or not bound to this draw")
    return {"valid": not errors, "errors": errors, "placement": placement, "receipt": receipt, "cleanup": cleanup,
            "sources": ["placement.json:1", "tier_receipt.json:1", "tier_cleanup.json:1"]}


def request_phases(d, stop_ns):
    """Client-observed phase and outcome, with explicit unknown prefill progress.

    A received token proves decode. No received token cannot distinguish queued
    work from prefill. Only an attributed request_phase.jsonl mark supplies a
    prefill chunk index. All marks must use the client nanosecond clock.
    """
    d = Path(d)
    rows, marks, errors = [], {}, []
    if stop_ns is None:
        return {"requests": [], "by_phase": {}, "status": "missing stop clock"}
    mark_path = d / "request_phase.jsonl"
    if mark_path.is_file():
        try:
            for line in mark_path.read_text().splitlines():
                mark = json.loads(line)
                rid = str(mark["request_id"])
                if not (type(mark.get("t_ns")) is int and mark["t_ns"] <= stop_ns
                        and mark.get("clock") == "client_realtime_ns"
                        and mark.get("phase") in ("prefill", "decode", "queued")
                        and re.fullmatch(r"[^\n]+:\d+(?: [^\n]*)?", mark.get("source", ""))):
                    raise ValueError("unbound request phase mark")
                if rid not in marks or mark["t_ns"] > marks[rid]["t_ns"]:
                    marks[rid] = mark
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            marks = {}
    def add(rid, arrivals, completed, source, scope):
        before = [n for n, stamp in arrivals if stamp < stop_ns]
        mark = marks.get(str(rid), {})
        phase = "decode" if before else mark.get("phase", "prefill_or_queued")
        chunk = mark.get("prefill_chunk_index") if phase == "prefill" else None
        if chunk is not None and (type(chunk) is not int or chunk < 0):
            chunk = None
        rows.append({"request_id": str(rid), "scope": scope, "phase": phase,
                     "decode_token": max(before) if before else None, "prefill_chunk_index": chunk,
                     "outcome": "completed" if completed else "lost_or_incomplete", "source": source,
                     "phase_source": mark.get("source"), "clock": "client_realtime_ns"})
    traffic = d / "background.jsonl"
    if traffic.is_file():
        for rid, (start, end) in bg_load.load(traffic).items():
            finish = end.get("t_ns") if end else None
            if start["t_ns"] < stop_ns and (finish is None or finish >= stop_ns):
                chunks = end.get("chunks", []) if end else []
                add(start.get("id", rid), [(n, stamp) for stamp, n in chunks],
                    bg_load.lost_why(start, end) is None, "background.jsonl:1 request " + str(rid), "traffic")
    ledger = js(d / "streams.json", {})
    for stream in ledger.get("streams", []):
        if stream.get("instance", "A") != "A" or traffic.is_file() and stream.get("kind") == "traffic":
            continue
        start = stream.get("t_start", next((g.get("t_send") for g in stream.get("segments", []) if g.get("role") == "A"), None))
        finish = stream.get("t_end")
        if finite(start) and start * NS < stop_ns and (not finite(finish) or finish * NS >= stop_ns):
            expected = stream.get("max_new", ledger.get("max_new", ledger.get("cell", {}).get("max_new")))
            delivered = stream.get("n_ids", stream.get("tokens"))
            completed = (stream.get("completed", stream.get("done")) is True and not stream.get("error")
                         and stream.get("positions_ok") is True and type(expected) is int and expected > 0
                         and type(delivered) is int and delivered == expected)
            add(stream.get("request_id", stream.get("stream")), [(a[0], round(a[1] * NS)) for a in stream.get("arrivals", [])],
                completed,
                "streams.json:1 stream " + str(stream.get("stream")), stream.get("kind", "anchor"))
    groups = {}
    for row in rows:
        key = row["phase"]
        group = groups.setdefault(key, {"n": 0, "completed": 0, "lost_or_incomplete": 0})
        group["n"] += 1
        group[row["outcome"]] += 1
    return {"requests": rows, "by_phase": groups, "errors": errors,
            "status": "client-observed decode and attributed prefill marks, unknown chunks remain missing"}


def reroute_phases(d, stop_ns):
    """B4/B4K receiver timings on one client clock, without additive claims."""
    rows = []
    for stream in js(Path(d) / "streams.json", {}).get("streams", []):
        if stream.get("instance", "A") != "A":
            continue
        for i, seg in enumerate(stream.get("segments", [])):
            if seg.get("role") != "B":
                continue
            sent, first, detect = seg.get("t_request_sent"), seg.get("t_first"), stream.get("t_detect")
            def elapsed(a, b):
                return b - a if finite(a) and finite(b) and b >= a else None
            rows.append({"request_id": stream.get("request_id", stream.get("stream")), "segment": i,
                         "detect_after_stop_s": elapsed(stop_ns / NS if stop_ns is not None else None, detect),
                         "migrate_after_detect_s": elapsed(detect, sent),
                         "receiver_send_to_first_s": elapsed(sent, first),
                         "receiver_prefill_s": None,
                         "receiver_prefill_status": "send-to-first includes queue and transport, not an isolated prefill duration",
                         "first_token_after_stop_s": elapsed(stop_ns / NS if stop_ns is not None else None, first),
                         "source": f"streams.json:1 stream {stream.get('stream')} segment {i}"})
    return rows


def server_measurements(d, stop_ns=None, resume_ns=None, layout=None):
    """Measured phase intervals, guarded pages, prefix hits and memory inventories.

    Prefix windows use the log's own phase timestamp to map its printed local
    date, then that host's recorded clock offset. Boundary-straddling 1 s log
    records are excluded and counted. Without a clock anchor no ratio is inferred.
    """
    d = Path(d)
    target = js(d / "target_stop.json", {})
    ids = {js(p, {}).get("host"): js(p, {}) for p in d.glob("identity_*.json")}
    phases, prefill, memory, guarded, digests, running = [], [], [], [], {}, []
    for p in sorted(d.glob("sglang_*.log")):
        anchor, events = None, []
        with p.open(errors="replace") as f:
            for num, line in enumerate(f, 1):
                source = f"{p.name}:{num}"
                stamp = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
                wall = int(datetime.datetime.fromisoformat(stamp[1]).replace(tzinfo=datetime.timezone.utc).timestamp()) * NS if stamp else None
                phase = re.search(r"\[E39_PHASE\] phase=(\w+) role=(\w+) tp_rank=(\d+) gen=(\d+|None) t_ns=(\d+)", line)
                if phase:
                    phases.append({"phase": phase[1], "role": phase[2], "rank": int(phase[3]),
                                   "generation": int(phase[4]) if phase[4] != "None" else None,
                                   "t_ns": int(phase[5]), "source": source,
                                   "host": target.get("host") if p.name.startswith("sglang_active_") else None})
                    if wall is not None and anchor is None:
                        anchor = int(phase[5]) // NS * NS - wall
                pr = re.search(r"Prefill batch,.*?#new-token: (\d+), #cached-token: (\d+)", line)
                if pr:
                    rank = re.search(r" (?:DP|TP)(\d+)", line)
                    events.append({"new": int(pr[1]), "cached": int(pr[2]), "wall": wall,
                                   "rank": int(rank[1]) if rank else None, "source": source})
                batch = re.search(r"Decode batch,.*?#running-req: (\d+)", line)
                if batch:
                    rank = re.search(r" (?:DP|TP)(\d+)", line)
                    events.append({"running": int(batch[1]), "wall": wall,
                                   "rank": int(rank[1]) if rank else None, "source": source})
                if "[E39_K7]" in line:
                    match = re.search(r"protected=(\d+)", line)
                    if match:
                        guarded.append({"protected": int(match[1]), "source": source})
                if "[E39_MEM] phase=armed " in line:
                    fields = dict(re.findall(r"(\w+)=([^\s,]+)", line.split("[E39_MEM]", 1)[1]))
                    memory.append({"source": source, "fields": fields})
                digest = re.search(r"\[E39_DIGEST\] armed mode=\S+ rank=(\d+) records=(\d+) .*\blanes=(\d+)", line)
                if digest:
                    digests[(p.name, digest[1])] = 3 * 8 * int(digest[2]) * int(digest[3])
        host = target.get("host") if p.name.startswith("sglang_active_") else None
        others = [h for h in ids if h != target.get("host")]
        if p.name.startswith("sglang_spare_") and len(others) == 1:
            host = others[0]
        ident = ids.get(host, {})
        offset = ident.get("remote_ns", 0) - ident.get("login_return_ns", 0) if {"remote_ns", "login_return_ns"} <= ident.keys() else None
        for event in events:
            if layout == "tp" and event["rank"] != 0 and "running" not in event:
                continue
            event["t_ns"] = event.pop("wall")
            event["t_ns"] = event["t_ns"] + anchor - offset if event["t_ns"] is not None and anchor is not None and offset is not None else None
            if "running" not in event or p.name.startswith("sglang_active_"):
                (running if "running" in event else prefill).append(event)
    members = {}
    for event in phases:
        key = f"{event['role']}:{event['rank']}:gen{event['generation']}"
        members.setdefault(key, {}).setdefault(event["phase"], []).append(event["t_ns"])
    intervals = {}
    boundaries = {"join_grow": ("spare_directive", "grow_done"), "rebuild": ("rebuild_start", "rebuilt_hashed"),
                  "digest_gate": ("gate_wait", "gate_done"), "recapture": ("recapture_start", "fence_released"),
                  "adopt": ("resume_member", "adoption_done"), "release_to_loop": ("fence_released", "resume_loop")}
    for key, times in members.items():
        intervals[key] = {name: (times[b][0] - times[a][0]) / NS if len(times.get(a, [])) == len(times.get(b, [])) == 1
                                 and times[b][0] >= times[a][0] else None for name, (a, b) in boundaries.items()}
    prefix = {}
    for name, lo, hi in (("before", stop_ns - 120 * NS if stop_ns is not None else None, stop_ns),
                         ("after", resume_ns, resume_ns + 120 * NS if resume_ns is not None else None)):
        rows = [r for r in prefill if r["t_ns"] is not None and lo is not None and lo <= r["t_ns"] and r["t_ns"] + NS <= hi]
        total = sum(r["new"] + r["cached"] for r in rows)
        prefix[name] = {"share": sum(r["cached"] for r in rows) / total if total else None,
                        "logged_tokens": total, "batches": len(rows), "clock_resolution_s": 1,
                        "unmapped_batches": sum(r["t_ns"] is None for r in prefill),
                        "boundary_batches_excluded": sum(r["t_ns"] is not None and lo is not None and
                            (r["t_ns"] < lo < r["t_ns"] + NS or r["t_ns"] < hi < r["t_ns"] + NS) for r in prefill)}
    resources = []
    gpu_keys = ("accumulator_bytes", "accumulator_dirty_bytes", "parity_device_bytes", "digest_step_plan_bytes", "digest_ref_plan_bytes")
    host_keys = ("host_log_bytes", "parity_mirror_host_bytes", "parity_host_bytes", "digest_slot_payload_bytes")
    for row in memory:
        fields = dict(row["fields"])
        rank = fields.get("rank")
        payload = digests.get((row["source"].rsplit(":", 1)[0], rank))
        if fields.get("digest_slot_bytes") == "0":
            payload = 0
        if payload is not None:
            fields["digest_slot_payload_bytes"] = str(payload)
        def total(keys):
            return sum(int(fields[k]) for k in keys) if all(str(fields.get(k, "")).isdigit() for k in keys) else None
        resources.append({"role": fields.get("role"), "rank": rank, "source": row["source"],
                          "unique_kv_bytes": total(("kv_protected_bytes",)), "kv_tokens": total(("kv_tokens",)),
                          "protection_gpu_bytes": total(gpu_keys),
                          "parity_host_bytes": total(host_keys), "reference_witness_bytes": total(("reference_host_bytes",))})
    active = [r for r in resources if r["role"] == "active"]
    full_copy = sum(r["unique_kv_bytes"] for r in active) if len(active) == 4 and {r["rank"] for r in active} == {"0", "1", "2", "3"} and all(
        r["unique_kv_bytes"] is not None for r in active) else None
    host_sum = sum(r["parity_host_bytes"] for r in active) if full_copy is not None and all(r["parity_host_bytes"] is not None for r in active) else None
    batches = {}
    for rank in sorted({r["rank"] for r in running if r["rank"] is not None}):
        lo = stop_ns - 60 * NS if stop_ns is not None else None
        rows = sorted((r for r in running if r["rank"] == rank and r["t_ns"] is not None
                       and lo is not None and r["t_ns"] < stop_ns), key=lambda r: r["t_ns"])
        # The last pre-window observation establishes the value at the left edge.
        # With no such observation, retain partial coverage and do not claim a
        # mean over the full 60 seconds. Hold each count to the next observation.
        anchors = [r for r in rows if r["t_ns"] <= lo]
        window = [r for r in rows if r["t_ns"] > lo]
        used = ([anchors[-1]] if anchors else []) + window
        values = {}
        for r in rows:
            if used and r["t_ns"] >= used[0]["t_ns"]:
                values.setdefault(r["t_ns"], set()).add(r["running"])
        conflicts = any(len(v) > 1 for v in values.values())
        integral = covered = 0
        for index, row in enumerate(used):
            end = used[index + 1]["t_ns"] if index + 1 < len(used) else stop_ns
            duration = max(0, end - max(lo, row["t_ns"]))
            integral += row["running"] * duration
            covered += duration
        observed = integral / covered if covered and not conflicts else None
        batches[str(rank)] = {
            "mean": observed if covered == 60 * NS else None,
            "observed_mean": observed, "coverage_s": covered / NS,
            "n": sum(lo <= r["t_ns"] < stop_ns for r in rows) if lo is not None else 0,
            "status": "conflicting same-second counts" if conflicts else
                      "complete" if covered == 60 * NS else "incomplete 60 s window",
            "sources": [r["source"] for r in used]}
    quiesce = [p for p in phases if p["phase"] == "quiesce" and p["host"] == target.get("host") and p["host"]]
    death = target.get("death_interval_ns", [])
    detect = None
    if quiesce and len(death) == 2 and min(p["t_ns"] for p in quiesce) >= death[1]:
        stamp = min(p["t_ns"] for p in quiesce)
        detect = {"lower_s": (stamp - death[1]) / NS, "upper_s": (stamp - death[0]) / NS,
                  "kind": "inferred", "definition": "victim-clock death interval to first survivor quiesce, includes barrier response",
                  "sources": [p["source"] for p in quiesce if p["t_ns"] == stamp] + ["target_stop.json"]}
    return {"phases": {"events": phases, "intervals_s": intervals, "clock": "member clock, no cross-host subtraction",
                       "detect_s": detect, "detect_status": "inferred death-to-quiesce bound" if detect else "no matched stop and quiesce marks",
                       "measured": list(boundaries), "inferred": ["detect_s"] if detect else [],
                       "stack_status": "intervals can overlap across members, not an additive wall-time partition"},
            "running_requests_per_rank": {"ranks": batches, "window_s": [-60, 0],
                                          "basis": "time-weighted mapped active decode counts, held to the next observation",
                                          "clock_resolution_s": 1,
                                          "unmapped": sum(r["t_ns"] is None for r in running)},
            "shared_pages_guarded": {"observed": max((r["protected"] for r in guarded), default=None), "evidence": guarded},
            "prefix_hit_share": prefix, "prefill_batches": prefill, "memory_inventory": memory,
            "resources": {"per_rank": resources, "analytic_full_kv_copy_host_bytes": full_copy,
                          "parity_over_full_copy": host_sum / full_copy if host_sum is not None and full_copy else None,
                          "copy_bandwidth_GB_s": None, "bandwidth_status": "requires measured bytes written per decode step"}}


def analytic_bandwidth(resources, decode, layout):
    """Ideal aligned-stripe copy volume at observed pre-stop decode token rates.

    This is a lower-bound traffic model, not a measurement of PCIe or the writer.
    Unique KV allocation divided by its recorded token capacity gives bytes/token.
    TP updates every rank. DP updates only the rank serving each request.
    """
    active = [r for r in resources["per_rank"] if r["role"] == "active"]
    if len(active) != 4 or any(not r.get("kv_tokens") or r["unique_kv_bytes"] is None for r in active):
        return {"parity": None, "full_copy": None, "status": "missing four-rank KV bytes or token capacity"}
    rates = []
    for rank in active:
        streams = [s for s in decode["streams"] if layout == "tp" or str(s["rank"]) == str(rank["rank"])]
        if not streams:
            return {"parity": None, "full_copy": None, "status": "missing per-rank decode window"}
        rates.append(rank["unique_kv_bytes"] / rank["kv_tokens"] * sum(1 / s["before_tpot_s"] for s in streams))
    return {"parity": max(rates) / 1e9, "full_copy": sum(rates) / 1e9, "per_rank_bytes_s": rates,
            "status": "analytic", "assumption": "aligned updated stripes, compact parity delta, no metadata or transfer overhead"}


def workload(reqs, stop, end):
    starts = [s for s, e in reqs.values()]
    first = min(s["t_ns"] for s in starts)
    return {"requests": len(reqs), "input_tokens": samples([s.get("prompt_len") for s in starts]),
            "output_tokens": samples([e.get("output_len") for s, e in reqs.values() if e]),
            "arrival_length_s": (end - first) / NS, "warmup_s": (stop - first) / NS,
            "post_stop_arrivals_s": (end - stop) / NS,
            "full_window": stop - first >= 300 * NS and end - stop >= 600 * NS}


def read_draw(d, method="ours", watermarks=None):
    d = Path(d)
    launch = launch_records(d)
    dj = js(d / "draw.json", {})
    meta = js(d / "launch_record.json", {})
    summary = js(d / "background.json") or js(d / "reference.json")
    client = js(d / "client.json", {})
    stop = (summary or {}).get("t_stop_ns", js(d / "target_stop.json", {}).get("login_t_send_ns"))
    ledger = d / "background.jsonl"
    b4 = js(d / "streams.json", {}) if method.lower() in ("b4", "b4k", "rs") else {}
    if b4 and summary is None and ledger.is_file() and stop is not None:
        resumes = [g["t_first"] for s in b4.get("streams", []) for g in s.get("segments", [])
                   if g.get("role") == "B" and g.get("t_first") is not None]
        try:
            summary = bg_load.read(ledger, stop, round(min(resumes) * NS) if resumes else None)
        except (OSError, ValueError, TypeError, KeyError):
            summary = {"t_stop_ns": stop, "t_resume_ns": round(min(resumes) * NS) if resumes else None}
    out = {"launch": launch, "decode": decode_windows(d, watermarks),
           "pause": pause_groups([], None, launch["layout"]) if method.lower() == "rs" else (
               b4_pauses(d, launch["layout"]) if method.lower() in ("b4", "b4k") else watermark_pauses(d, launch["layout"], watermarks)),
           "recomputed": recomputed(d, stop), "traffic": None}
    if method.lower() == "b4k":
        out["kv_recovery"] = b4k_tokens(d, stop)
        out["recomputed"] = {"tokens": out["kv_recovery"]["recomputed_tokens"],
                             "status": out["kv_recovery"]["status"], "per_request": out["kv_recovery"]["per_request"]}
        out["tier"] = tier_posture(launch)
        out["tier_io"] = tier_io(d)
        out["tier_binding"] = tier_binding(d, b4)
    else:
        rec = out["recomputed"]
        per_request = [dict(row, restored_tokens=0 if method.lower() in ("b3", "b4", "rs") else None)
                       for row in rec.get("per_request", [])]
        out["kv_recovery"] = {"recomputed_tokens": rec["tokens"], "restored_tokens": 0 if method.lower() in ("b3", "b4", "rs") else None,
                              "per_request": per_request, "status": rec["status"], "restored_basis": "zero by construction for B3 and B4"}
    out["closed_loop_cost"] = closed_loop_cost(d, method)
    out["server"] = server_measurements(d, stop, (summary or {}).get("t_resume_ns"), launch["layout"])
    out["request_phase_at_stop"] = request_phases(d, stop)
    out["recovery_phases"] = {"method": method, "reroute_requests": reroute_phases(d, stop),
        "reform": out["server"]["phases"], "reprefill_elapsed_s": out["recomputed"].get("elapsed_s"),
        "reprefill_status": out["recomputed"]["status"], "clock_note": "member intervals and client intervals kept separate"}
    wm = js(Path(watermarks or d) / "resume_watermarks.json", {}).get("streams", [])
    hits = [w["first_observed_after_stop"][1] for w in wm if w.get("timing", {}).get("ok") and w.get("first_observed_after_stop")]
    out["stop_to_first_token_s"] = min(hits) - stop / NS if hits and stop is not None else None
    if b4:
        firsts = [g["t_first"] for s in b4.get("streams", []) for g in s.get("segments", [])
                  if g.get("role") == "B" and g.get("t_first") is not None]
        out["stop_to_first_token_s"] = min(firsts) - stop / NS if firsts and stop is not None else None
    out["server"]["resources"]["spare_gpus_held"] = 0 if method.lower() == "c0" else 4
    resources = out["server"]["resources"]
    resources["copy_bandwidth_GB_s"] = analytic_bandwidth(resources, out["decode"], launch["layout"])
    resources["bandwidth_status"] = resources["copy_bandwidth_GB_s"]["status"]
    resources["spare_shared_N"] = [{"instances": n, "spare_gpus_per_instance": resources["spare_gpus_held"] / n,
                                     "analytic": True} for n in (1, 2, 4, 8, 16)]
    out["setup"] = setup_columns(d, launch, out["server"]["resources"])
    out["shape"] = shape_columns(d)
    try:
        verdict_text = (Path(watermarks or d) / "final_verdict.txt").read_text()
    except OSError:
        verdict_text = ""
    gate = re.search(r"(strict digest|B3 survivor digest) gate passed (\d+) of (\d+)", verdict_text)
    out["gate"] = {"kind": gate[1], "passed": int(gate[2]), "n": int(gate[3])} if gate else None
    if summary is not None and ledger.is_file() and stop is not None:
        try:
            arrivals = {}
            reqs = bg_load.load(ledger, arrivals)
            recorded_load = client.get("load") or ("sharegpt:" + str(client["rate"]) if finite(client.get("rate")) else None)
            traffic = {"draw": d.name, "model": launch["model"], "load": dj.get("load") or meta.get("load") or recorded_load or summary.get("load"),
                       "dataset": dj.get("dataset_sha256") or meta.get("dataset_sha256") or dj.get("dataset") or meta.get("dataset"),
                       "active_node": launch["nodes"]["active"], "stop_ns": stop, "resume_ns": summary.get("t_resume_ns"),
                       "end_ns": arrivals["t_ns"], "reqs": reqs}
            if b4:
                cell = b4.get("cell", {})
                kind = cell.get("workload")
                traffic["load"] = f"{kind}:{cell['rate']}" if cell.get("rate") is not None else kind
                traffic["dataset"] = cell.get("dataset_sha256") or cell.get("agentx_client_sha256") or traffic["dataset"]
            # A dataset family alone cannot bind a paired workload or tokenizer.
            traffic["load"] = canonical_load(traffic["load"])
            traffic["cohort_samples"] = cohort_samples(reqs, stop, summary.get("t_resume_ns"))
            traffic["cohorts"] = pooled_cohorts([traffic["cohort_samples"]], launch["model"], traffic["load"])
            traffic["eep"] = eep(reqs, stop, arrivals["t_ns"])
            traffic["workload"] = workload(reqs, stop, arrivals["t_ns"])
            traffic["workload"].update({k: meta.get(k) for k in ("dataset_source", "dataset_license", "arrival_process")})
            traffic["workload"]["label"] = "AgentX traces, short replay" if str(traffic["load"]).startswith("agentx") and traffic["workload"]["arrival_length_s"] < 900 else traffic["load"]
            if str(traffic["load"]).startswith("agentx"):
                traffic["workload"]["label"] += ", fixed-concurrency replay, one serial session per DP rank, synthetic content with real prefix structure"
            traffic["cost"] = cost(reqs, method)
            completed = sum(bg_load.lost_why(s, e) is None for s, e in reqs.values())
            elapsed = traffic["cost"]["gpu_s"] / traffic["cost"]["gpus"] if traffic["cost"].get("gpu_s") is not None else None
            traffic["achieved_request_rate"] = completed / elapsed if elapsed else None
            traffic["offered_rate"] = float(traffic["load"].split(":", 1)[1]) if str(traffic["load"]).startswith("sharegpt:") else None
            traffic["throughput_tok_s"] = summary.get("throughput_tok_s", {})
            chunks, chunk_errors = token_chunks(reqs)
            resume = summary.get("t_resume_ns")
            traffic["output_tok_s_per_gpu"] = {"before": count_tokens(chunks, stop - 120 * NS, stop) / 120 / traffic["cost"]["gpus"]
                                                if not chunk_errors and traffic["workload"]["warmup_s"] >= 120 else None,
                                                "after": count_tokens(chunks, resume, resume + 120 * NS) / 120 / traffic["cost"]["gpus"]
                                                if not chunk_errors and resume is not None and arrivals["t_ns"] >= resume + 120 * NS else None}
            traffic["pause"] = chunk_pauses(reqs, stop, js(d / "target_stop.json", {}).get("tp_rank"), launch["layout"])
            if b4:
                selected = {s["stream"] for s in b4.get("streams", []) if s.get("kind") == "traffic"}
                rows = [r for r in out["pause"]["streams"] if r["stream"] in selected]
                traffic["pause"] = pause_groups(rows, js(d / "target_stop.json", {}).get("tp_rank"), launch["layout"])
            traffic["reference"] = {"status": "no explicit C0 pair", "token_deficit": None, "failure_impact_s": None}
            if not b4 and method.lower() != "c0" and summary.get("t_resume_ns") is not None:
                chunks, _ = token_chunks(reqs)
                firsts = [t for t, n in chunks if n and t >= summary["t_resume_ns"]]
                if firsts:
                    out["stop_to_first_token_s"] = (min(firsts) - stop) / NS
                    out["first_token_clock"] = "first client traffic chunk at or after the recorded member resume"
            out["traffic"] = traffic
        except (OSError, ValueError, KeyError, TypeError) as e:
            out["traffic_error"] = f"{type(e).__name__}: {e}"
    out["server"]["phases"]["stop_to_first_client_token_s"] = out["stop_to_first_token_s"]
    out["server"]["phases"]["first_token_clock"] = out.get("first_token_clock", "client token receipt minus login stop send")
    if method.lower() == "b3":
        out["b3_pause"] = b3_pause_columns(d, out["pause"])
    if out["recomputed"].get("tokens") is None:
        out["recomputed"]["limit_code"] = "RECOMPUTE_REQUEST_ATTRIBUTION_UNAVAILABLE"
        out["kv_recovery"]["limit_code"] = "RECOMPUTE_REQUEST_ATTRIBUTION_UNAVAILABLE"
    return out


def setup_columns(d, launch, resources):
    d = Path(d)
    config = js(d / "model_config.json", {})
    weights = js(d / "checkpoint_metadata.json", {})
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (d / "model_config.json", d / "checkpoint_metadata.json") if p.is_file()}
    flags = {k: sorted({str(env["flags"][k]) for env in launch["environments"] if k in env["flags"]})
             for env in launch["environments"] for k in env["flags"]}
    incr = "1" in flags.get("GHOSTSERVE_DENSE_TP_DIGEST_INCR", [])
    audited = "1" in flags.get("GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE", [])
    cadence = flags.get("GHOSTSERVE_DENSE_TP_DIGEST_XCHECK_EVERY", flags.get("GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY"))
    ranks = {r["rank"] for r in resources["per_rank"] if r["role"] == "active"}
    spare = []
    for path in sorted(d.glob("sglang_spare_*.log")):
        with path.open(errors="replace") as stream:
            spare += [f"{path.name}:{n}" for n, line in enumerate(stream, 1)
                      if re.search(r"Load weight end|Finished loading weights|loading weights.*complete", line, re.I)]
    return {"model": launch["model"], "layout": launch["layout"], "build": launch["build"], "srt": launch["srt"],
            "parameters_total": weights.get("parameters_total", config.get("num_parameters")),
            "parameters_active": weights.get("parameters_active", config.get("num_active_parameters")),
            "model_config": config, "model_evidence_sha256": source,
            "max_context": config.get("max_position_embeddings"), "flags": flags, "features": launch["features"],
            "parity_group_G": len(ranks) if ranks else None, "unique_kv_per_rank": resources["per_rank"],
            "spare_weights": {"resident": True if spare else None, "sources": spare},
            "posture": "recorded per member", "FEAT": feature_limits(launch),
            "slo_tier1": slo_limits(launch["model"]), "slo_tier2": slo_limits(launch["model"], 2),
            "bounded_audit": {"incremental": incr, "nondecode_audit_observed": audited, "cadence_recorded": cadence,
                              "limit": "stray writes outside decode replay row tape within audit cadence" if incr else None},
            "status": "missing checkpoint metadata" if not source else "recorded"}


def feature_limits(launch):
    keys = ("decode_cuda_graphs", "prefill_cuda_graphs", "radix_cache", "overlap_schedule", "custom_all_reduce")
    off = sorted({key for feature in launch["features"].values() for key in keys if feature.get(key) is False})
    unknown = sorted({key for feature in launch["features"].values() for key in keys if feature.get(key) is None})
    return {"off": off, "unknown": unknown, "status": "FEAT" if off else "unknown" if unknown or not launch["features"] else "on",
            "speculative_reason": "dense proof excludes speculative decoding, Flash posture records it off when observed"}


def shape_columns(d):
    d = Path(d)
    dj, st = js(d / "draw.json", {}), js(d / "streams.json", {})
    streams = st.get("streams", [])
    return {"workload": dj.get("shape", st.get("cell", {}).get("workload")), "streams": len(streams),
            "input_tokens": samples([s.get("prompt_tokens", dj.get("prompt_tokens")) for s in streams]),
            "output_tokens": samples([s.get("n_ids") for s in streams]),
            "input_source": "streams.json prompt_tokens or draw.json tokenized prompt_tokens",
            "output_source": "streams.json n_ids, delivered client tokens"}


def series(d, columns):
    """Figure sidecar data from the counted draw, retaining client samples and phase sources."""
    traffic = columns.get("traffic")
    requests = []
    if traffic:
        for i, (start, end) in traffic["reqs"].items():
            requests.append({"id": i, "start_ns": start.get("t_ns"), "end": end,
                             "lost_reason": bg_load.lost_why(start, end)})
    return {"schema": "e39.h8.series.v1", "draw": Path(d).name, "requests": requests,
            "anchor_pauses": columns["pause"], "decode": columns["decode"],
            "traffic_pauses": traffic["pause"] if traffic else None,
            "stop_ns": traffic["stop_ns"] if traffic else js(Path(d) / "target_stop.json", {}).get("login_t_send_ns"),
            "eep": traffic["eep"] if traffic else None, "phases": columns["server"]["phases"]}


def write_series(columns, path):
    """Deterministic, hash-bound numeric evidence for the figure readers. Opt-in."""
    path = Path(path)
    series = {"schema": "e39.h8.series.v1", "pause": columns["pause"], "decode": columns["decode"],
              "phases": columns["server"]["phases"], "traffic": None}
    series.update({key: columns.get(key) for key in ("kv_recovery", "tier", "tier_io", "request_phase_at_stop", "recovery_phases", "b3_pause")})
    traffic = columns.get("traffic")
    if traffic:
        chunks, errors = token_chunks(traffic["reqs"])
        stop = traffic["stop_ns"]
        cohort = {r["i"]: name for name, rows in traffic.get("cohort_samples", {}).items() for r in rows}
        requests = [{"i": i, "start_ns": e["start_ns"] if e else s["t_ns"],
                     "cohort": cohort.get(i),
                     "completed": bg_load.lost_why(s, e) is None,
                     "ttft_s": e.get("ttft_s") if e else None, "itl_s": e.get("itl_s", []) if e else []}
                    for i, (s, e) in traffic["reqs"].items()]
        buckets = []
        for k in range(-12, max(0, (traffic["end_ns"] - stop) // (10 * NS))):
            lo, hi = stop + k * 10 * NS, stop + (k + 1) * 10 * NS
            ttft = [r["ttft_s"] for r in requests if r["completed"] and lo <= r["start_ns"] < hi]
            buckets.append({"start_s": k * 10, "ttft_s": samples(ttft),
                            "output_tok_s": count_tokens(chunks, lo, hi) / 10 if not errors else None})
        series["traffic"] = {"stop_ns": stop, "resume_ns": traffic.get("resume_ns"), "end_ns": traffic["end_ns"],
                             "eep": traffic.get("eep"), "pause": traffic.get("pause"), "token_chunks": chunks,
                             "requests": requests, "timeline_10s": buckets, "issues": errors}
    data = gzip.compress(json.dumps(series, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to replace a different series sidecar")
    else:
        with path.open("xb") as f:
            f.write(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "schema": series["schema"]}
