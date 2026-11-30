#!/usr/bin/env python3
"""No-fault pair receipt: C0 against one Mendset build, same tree, workload, level and pool. Standard library only.
Every number comes from the arm folders that harness/nofault/nf_arm.sh writes: the h11_longload.py ledger (load.jsonl,
its summary and the client rc), the node sample taken in the window (node_<host>.txt: nvidia-smi memory.used per GPU,
/dev/shm used, MemTotal and MemAvailable), the server logs copied from the lane folder ([E39_MEM] phase=armed and
[E37_ARM_CONTRACT] lines, the tree stamp, the NCCL transport lines) and arm.txt (the arm's key=value record).

Usage: nf_pair_h11.py pin <config.json>            print the pin python directory of the config's first instance
       nf_pair_h11.py receipt <pair dir> --warm-s 300 --arrivals-s 600 [--ranks 4] [--kind m|b4k]
       nf_pair_h11.py b4k-cell <cell.json>          the shell values of a B4K no-fault pair from its cell
B4K pairs (--kind b4k): M is the B4K arm (the tier on), C0 its control (the same pin and config, tier off), run side
by side. The armed-rank and arm-contract checks do not apply, the arm's tier_cleanup.json is attached.
Exit (receipt): 0 a valid pair, 1 a pair with reasons (written and printed), 2 refused (missing input).
"""
import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path

DEVICE_KEYS = ("accumulator_bytes", "accumulator_dirty_bytes", "parity_device_bytes", "digest_step_plan_bytes",
               "digest_ref_plan_bytes", "parity_tile_device_bytes", "parity_tile_bytes")
HOST_KEYS = ("host_log_bytes", "parity_host_bytes", "parity_mirror_host_bytes", "reference_host_bytes",
             "parity_bank_bytes", "parity_tmpfs_bytes", "parity_tile_host_bytes", "parity_verify_host_bytes",
             "parity_service_rss_bytes", "parity_service_peak_rss_bytes", "parity_service_rss_peak_bytes")
MEM = "[E39_MEM] phase=armed "
CONTRACT = "[E37_ARM_CONTRACT] satisfied"
TARGET = 0.90


def pct(xs, q):
    """Linear interpolation between closest ranks (numpy's default), None for an empty list."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def ratio(m, c):
    return m / c if m is not None and c not in (None, 0) else None


def pin_of(config):
    cmd = json.loads(Path(config).read_text())["instances"][0]["launch_cmd"]
    paths = [w.split("=", 1)[1] for w in shlex.split(cmd.split(" sglang serve ", 1)[0]) if w.startswith("PYTHONPATH=")]
    if len(paths) != 1:
        raise ValueError(f"{config}: one PYTHONPATH assignment required, found {len(paths)}")
    pin = paths[0].split(":")[0]
    if not pin.endswith("/python") or "${" in pin:
        raise ValueError(f"{config}: the first PYTHONPATH entry is not a pin python directory: {pin}")
    return pin


def kv_file(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def ledger(path):
    starts, ends, arrivals_end = {}, {}, None
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if r["ev"] == "start":
            starts[r["i"]] = r
        elif r["ev"] == "end":
            ends[r["i"]] = r
        elif r["ev"] == "arrivals_end":
            arrivals_end = r
    return starts, ends, arrivals_end


def load_metrics(arm_dir, warm_s, arrivals_s):
    starts, ends, arr = ledger(arm_dir / "load.jsonl")
    if not starts:
        return {"requests": 0}, ["no request in the ledger"]
    t0 = min(s["t_ns"] for s in starts.values())
    w0 = t0 + round(warm_s * 1e9)
    w1 = t0 + round((warm_s + arrivals_s) * 1e9)
    if arr is not None:
        w1 = min(w1, arr["t_ns"])
    window_s = (w1 - w0) / 1e9
    tokens, ttft, tpot, n_in, ok_in = 0, [], [], 0, 0
    for i, e in ends.items():
        if not e["success"]:
            continue
        prev = 0
        for t_ns, cum in e["chunks"]:
            if w0 <= t_ns < w1:
                tokens += cum - prev
            prev = cum
    for i, s in starts.items():
        if not w0 <= s["t_ns"] < w1:
            continue
        n_in += 1
        e = ends.get(i)
        if e is None or not e["success"]:
            continue
        ok_in += 1
        ttft.append(e["ttft_s"])
        if e["tpot_s"] is not None:
            tpot.append(e["tpot_s"])
    lost = sum(1 for e in ends.values() if not e["success"])
    unended = sum(1 for i in starts if i not in ends)
    summary_path = (arm_dir / "load.jsonl").with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    m = {"requests": len(starts), "t0_ns": t0, "window_start_ns": w0, "window_end_ns": w1, "window_s": window_s,
         "arrivals_end_by": arr["by"] if arr else None, "requests_started_in_window": n_in, "ok_in_window": ok_in,
         "output_tokens_in_window": tokens, "output_tok_per_s": tokens / window_s if window_s > 0 else None,
         "requests_per_s": ok_in / window_s if window_s > 0 else None,
         "ttft_p50_s": pct(ttft, 0.5), "ttft_p99_s": pct(ttft, 0.99), "tpot_p50_s": pct(tpot, 0.5),
         "tpot_p99_s": pct(tpot, 0.99), "lost": lost, "unended": unended,
         "all_sent_have_end": summary.get("all_sent_have_end")}
    why = []
    if lost or unended:
        why.append(f"lost {lost}, without an end record {unended}")
    if summary.get("all_sent_have_end") is not True:
        why.append("the client summary does not show every sent request ended (not drained)")
    if m["arrivals_end_by"] != "duration":
        why.append(f"arrivals ended by {m['arrivals_end_by']}, not by the registered duration")
    if window_s < arrivals_s - 5:
        why.append(f"measured window {window_s:.1f} s is shorter than the registered {arrivals_s} s")
    if ok_in == 0:
        why.append("no successful request started inside the window")
    return m, why


def server_lines(arm_dir):
    mem, contract, stamps, nccl = [], {"active": 0, "spare": 0}, [], {"plugin_lines": 0, "via_net_socket": 0, "via_net_other": 0}
    for name, role in (("sglang_active_X.log", "active"), ("sglang_spare_SX.log", "spare")):
        p = arm_dir / name
        if not p.exists():
            continue
        with p.open(errors="replace") as f:
            for line in f:
                if MEM in line and role == "active":
                    fields = dict(w.split("=", 1) for w in line.split(MEM, 1)[1].split() if "=" in w)
                    if fields.get("role") == "active":
                        mem.append(fields)
                if CONTRACT in line:
                    contract[role] += 1
                if role == "active":
                    if "NET/Plugin: Loaded net plugin" in line:
                        nccl["plugin_lines"] += 1
                    if "via NET/Socket" in line:
                        nccl["via_net_socket"] += 1
                    elif "via NET/" in line:
                        nccl["via_net_other"] += 1
    for name in ("singlestep_node_0.log",):
        p = arm_dir / name
        if p.exists():
            stamps += [m.group(1) for m in re.finditer(r"E37_TREE_STAMP active X sglang=(\S+)", p.read_text(errors="replace"))]
    sums = {}
    for k in DEVICE_KEYS + HOST_KEYS:
        vals = [int(x[k]) for x in mem if k in x and re.fullmatch(r"-?\d+", x[k])]
        if vals:
            sums[k] = sum(v for v in vals if v > 0)
    return {"e39_mem_active_ranks": sorted(int(x["rank"]) for x in mem), "e39_mem_sums": sums,
            "e39_mem_device_sum_bytes": sum(sums.get(k, 0) for k in DEVICE_KEYS),
            "arm_contract_lines": contract, "tree_stamps": stamps, "nccl": nccl}


def node_sample(path):
    gpu, shm, mem = [], None, None
    for line in Path(path).read_text().splitlines():
        w = line.split()
        if w[:1] == ["GPU"] and len(w) == 4:
            gpu.append((int(w[1]), int(w[2]), int(w[3])))
        elif w[:1] == ["SHM"] and len(w) == 3:
            shm = int(w[1])
        elif w[:1] == ["MEM"] and len(w) == 3:
            mem = (int(w[1]) - int(w[2])) * 1024
    if len(gpu) != 4 or shm is None or mem is None:
        raise ValueError(f"{path}: expected 4 GPU lines, one SHM line and one MEM line")
    return {"gpu_used_bytes": sum(u for _, u, _ in gpu) * 1048576, "gpu_used_mib": [u for _, u, _ in gpu],
            "shm_used_bytes": shm, "mem_used_bytes": mem}


def arm(arm_dir, warm_s, arrivals_s):
    meta = kv_file(arm_dir / "arm.txt")
    m, why = load_metrics(arm_dir, warm_s, arrivals_s)
    out = {"arm": meta, "load": m, "server": server_lines(arm_dir)}
    active = meta.get("active")
    try:
        out["node_active"] = node_sample(arm_dir / f"node_{active}.txt")
    except (OSError, ValueError) as exc:
        out["node_active"] = None
        why.append(f"active node sample unusable: {exc}")
    spare = meta.get("spare")
    if spare:
        try:
            out["node_spare"] = node_sample(arm_dir / f"node_{spare}.txt")
        except (OSError, ValueError) as exc:
            out["node_spare"] = None
            why.append(f"spare node sample unusable: {exc}")
    if meta.get("client_rc") != "0":
        why.append(f"client rc {meta.get('client_rc')}")
    return out, why


def b4k_cell(path):
    """Shell assignments for B4K: a fair-form B4K AgentX cell, validated by b4_cell."""
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "harness/baseline/core"))
    import b4_cell
    c = b4_cell.load(path, str(root))
    if c.get("method") != "B4K" or c.get("workload") != "agentx":
        raise ValueError("a B4K pair needs a B4K AgentX cell")
    level = int(str(c["load"]).split(":")[1])
    v = {"MCFG": c["topology"], "PIN": c["launch_env"]["PYTHONPATH"].split(":")[0], "BUILD": c["build"],
         "SUBP": c["subset"], "REGP": c["registered"], "LEVEL": level, "POINT": c["point"],
         "DL": c["matched_lane"], "MODEL": c["resolved"]["model"],
         "MK": __import__("b4k_tier").MODELS[c["resolved"]["model"]][0]}
    return "\n".join(f"{k}={shlex.quote(str(x))}" for k, x in v.items())


def receipt(pair_dir, warm_s, arrivals_s, ranks, kind="m"):
    pair_dir = Path(pair_dir)
    for a in ("C0", "M"):
        for f in ("arm.txt", "load.jsonl"):
            if not (pair_dir / a / f).exists():
                raise FileNotFoundError(f"{pair_dir / a / f} absent (the arm did not run its load)")
    c0, why_c = arm(pair_dir / "C0", warm_s, arrivals_s)
    m, why_m = arm(pair_dir / "M", warm_s, arrivals_s)
    why = [f"C0: {w}" for w in why_c] + [f"M: {w}" for w in why_m]
    if c0["arm"].get("srt") != m["arm"].get("srt") or c0["arm"].get("pin") != m["arm"].get("pin"):
        why.append("the two arms ran on different trees")
    if c0["server"]["e39_mem_active_ranks"]:
        why.append("C0 logged [E39_MEM] armed lines (protection on)")
    if kind == "b4k":
        if m["server"]["e39_mem_active_ranks"] or any(m["server"]["arm_contract_lines"].values()):
            why.append("the B4K arm logged armed protection lines")
        tier = pair_dir / "M" / "tier_cleanup.json"
        m["tier"] = json.loads(tier.read_text()) if tier.exists() else None
        if m["tier"] is None:
            why.append("M: no tier_cleanup.json (the tier was not finished)")
    if kind == "m" and m["server"]["e39_mem_active_ranks"] != list(range(ranks)):
        why.append(f"M armed ranks {m['server']['e39_mem_active_ranks']}, expected 0 to {ranks - 1}")
    want = {"active": ranks, "spare": ranks if m["arm"].get("spare") else 0}
    if kind == "m" and m["server"]["arm_contract_lines"] != want:
        why.append(f"M arm contract lines {m['server']['arm_contract_lines']}, expected {want}")
    for a, x in (("C0", c0), ("M", m)):
        pin = x["arm"].get("pin", "")
        if not x["server"]["tree_stamps"] or any(s != pin + "/sglang/__init__.py" for s in x["server"]["tree_stamps"]):
            why.append(f"{a}: the tree stamp {x['server']['tree_stamps']} does not name {pin}")
    lc, lm = c0["load"], m["load"]
    r = {k: ratio(lm.get(k), lc.get(k)) for k in ("output_tok_per_s", "requests_per_s", "ttft_p50_s", "ttft_p99_s",
                                                    "tpot_p50_s", "tpot_p99_s")}
    na, nc = m.get("node_active"), c0.get("node_active")
    mem = {"protection_gpu_bytes_measured": na["gpu_used_bytes"] - nc["gpu_used_bytes"] if na and nc else None,
           "protection_gpu_bytes_e39_mem": m["server"]["e39_mem_device_sum_bytes"],
           "parity_host_shm_bytes_measured": na["shm_used_bytes"] - nc["shm_used_bytes"] if na and nc else None,
           "host_mem_used_delta_bytes": na["mem_used_bytes"] - nc["mem_used_bytes"] if na and nc else None,
           "e39_mem_host_sums": {k: v for k, v in m["server"]["e39_mem_sums"].items() if k in HOST_KEYS},
           "spare_gpu_used_bytes": (m.get("node_spare") or {}).get("gpu_used_bytes")}
    out_ratio = r["output_tok_per_s"]
    return {"schema": "e39.h11.nf_pair.v1", "pair": pair_dir.name, "kind": kind, "warm_s": warm_s, "arrivals_s": arrivals_s,
            "ratios_m_over_c0": r, "memory": mem, "target_output_ratio": TARGET,
            "target": None if out_ratio is None else ("MET" if round(out_ratio, 9) >= TARGET else "MISS"),
            "valid": not why, "why": why, "C0": c0, "M": m}


def fmt(x, d=3):
    return "NA" if x is None else f"{x:.{d}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin")
    p.add_argument("config")
    p = sub.add_parser("receipt")
    p.add_argument("pair_dir")
    p.add_argument("--warm-s", type=float, required=True)
    p.add_argument("--arrivals-s", type=float, required=True)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--kind", choices=("m", "b4k"), default="m")
    p = sub.add_parser("b4k-cell")
    p.add_argument("cell")
    a = ap.parse_args(argv)
    if a.cmd == "pin":
        print(pin_of(a.config))
        return 0
    if a.cmd == "b4k-cell":
        print(b4k_cell(a.cell))
        return 0
    try:
        rec = receipt(a.pair_dir, a.warm_s, a.arrivals_s, a.ranks, a.kind)
    except (OSError, ValueError, KeyError) as exc:
        print(f"nf_pair_h11: REFUSED: {exc}", file=sys.stderr)
        return 2
    try:
        with (Path(a.pair_dir) / "receipt.json").open("x") as f:  # one receipt per pair folder, never overwritten
            json.dump(rec, f, indent=1, sort_keys=True)
            f.write("\n")
    except OSError as exc:
        print(f"nf_pair_h11: REFUSED: {exc}", file=sys.stderr)
        return 2
    r, mem = rec["ratios_m_over_c0"], rec["memory"]
    gib = lambda b: "NA" if b is None else f"{b / 2**30:.2f}"  # noqa: E731
    line = (f"pair={rec['pair']} valid={rec['valid']} target={rec['target']} output_ratio={fmt(r['output_tok_per_s'])} "
            f"tpot_p50_ratio={fmt(r['tpot_p50_s'])} tpot_p99_ratio={fmt(r['tpot_p99_s'])} "
            f"ttft_p50_ratio={fmt(r['ttft_p50_s'])} ttft_p99_ratio={fmt(r['ttft_p99_s'])} "
            f"protection_gpu_gib={gib(mem['protection_gpu_bytes_measured'])} "
            f"protection_gpu_gib_e39mem={gib(mem['protection_gpu_bytes_e39_mem'])} "
            f"parity_host_shm_gib={gib(mem['parity_host_shm_bytes_measured'])}")
    (Path(a.pair_dir) / "receipt.txt").write_text(line + "\n" + "".join(f"why: {w}\n" for w in rec["why"]))
    print(line)
    for w in rec["why"]:
        print("why:", w)
    return 0 if rec["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
