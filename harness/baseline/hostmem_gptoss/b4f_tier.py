#!/usr/bin/env python3
"""the fast-tier copy of b4k_tier.py. HiCache configuration, admission and the tier receipt.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shlex
import sys

import b4k_tier as K

ROOT = Path(os.environ.get("E39_REPO") or Path(__file__).resolve().parents[3])
FLASH = K.FLASH
Q30 = os.path.join(os.environ["MENDSET_MODELS"], "Qwen3-30B-A3B-Instruct-2507-yarn1m")
GOSS = os.path.join(os.environ["MENDSET_MODELS"], "gpt-oss-120b-yarn1m")
MODELS = {FLASH: ("flash", "FL"), Q30: ("q3moe", "Q30"), GOSS: ("goss", "GO")}
PAGES = {FLASH: 256}
PAGE_SIZE = 64
BUILDS = {"v18rc9e5a": ("v18rc9", "24e827689fd775b4"), "v18e": ("v18e", "c1952b23ddf667e0"),
          "v19d8cgo1": ("v19d8cgo1", "be29c67c7a3bbec1")}
H13 = ROOT / "harness/baseline/tier"
TIER_ENV = "E39_TIER_ADDR"
PROVIDERS = ("e39tier",)
TIER_CONNS = 8
BACKEND_CLASS = "E39TierFile"  # what the receiver reports as cached_tokens_details.storage_backend
FLASH_ALL = ("deepseek_v4_c4", "deepseek_v4_c4_indexer", "deepseek_v4_c128")
FLASH_TRAIL = ("swa", "deepseek_v4_c4_state", "deepseek_v4_c4_indexer_state")
FLASH_SW_PAGES = 1


def suffixes(model):
    """HiCacheFile.config_suffix of every rank that writes: V4 is rank-replicated under DP attention (is_mla_model, one
    suffix, cache_controller.py:605-634 of the pin), Qwen3-30B TP4 one suffix per TP rank."""
    m = "-".join(model.split("/"))
    return ["_" + m] if model == FLASH else ["_%s_%d_4" % (m, r) for r in range(4)]


def page_size(model):
    return PAGES.get(model, PAGE_SIZE)


def extra(model):
    return ('{"backend_name":"e39tier","module_path":"e39_tier_backend","class_name":"E39TierFile",'
            '"tier_addr":"env:%s","tier_conns":%d,"prefetch_threshold":%d,"enable_metadata_cache":false}'
            % (TIER_ENV, TIER_CONNS, page_size(model)))


def flags(model):
    f = K.flags(model)
    f["--hicache-storage-backend"] = "dynamic"
    f["--hicache-storage-backend-extra-config"] = extra(model)
    return f


def pin_ok(model, build, pythonpath):
    pin = BUILDS.get(build, (None,))[0]
    parts = pythonpath.split(os.pathsep)
    return (pin is not None and (model == FLASH) == (pin == "v18rc9")
            and str(K.PIN).replace("v18d", pin) in parts and str(H13) in parts)


def tier_topology(b4k_path):
    """The B4F topology: the B4K topology with only the storage backend and its extra config replaced."""
    cfg = K.validate_topology(b4k_path)
    inst = cfg["instances"][0]
    model = inst["model"]
    if model not in MODELS:
        raise ValueError("B4F is registered for Flash, Qwen3-30B and gpt-oss-120b only")
    args = shlex.split(inst["launch_cmd"])
    for key in ("--hicache-storage-backend", "--hicache-storage-backend-extra-config"):
        if args.count(key) != 1:
            raise ValueError("B4K topology lacks one " + key)
        args[args.index(key) + 1] = flags(model)[key]
    inst["launch_cmd"] = shlex.join(args)
    cfg["name"] = cfg["name"].replace("b4k", "b4f") if "b4k" in cfg["name"] else cfg["name"] + "_b4f"
    cfg["_comment_h13_b4f"] = ("B4F: " + Path(b4k_path).name + " with --hicache-storage-backend dynamic "
                               "and the E39TierFile extra config, nothing else changed. The draw supplies " + TIER_ENV + ".")
    return cfg


def validate_topology(path):
    cfg = json.loads(Path(path).read_text())
    inst = cfg["instances"][0]
    args = shlex.split(inst["launch_cmd"])
    model = inst.get("model")
    if (cfg.get("tp") != 4 or model not in MODELS or ("--enable-dp-attention" in args) != (model == FLASH)
            or len(cfg.get("instances", [])) != 1 or cfg.get("spares")):
        raise ValueError("B4F supports only the one-node Qwen3-30B TP4 and Flash DP4 C0 topologies")
    if "--hicache-size" in args or (model in PAGES and "--page-size" in args):
        raise ValueError("B4F sizes the host tier by --hicache-ratio, and V4 keeps its forced page size")
    if "--enable-hierarchical-cache" not in args:
        raise ValueError("B4F requires HiCache on both copies")
    for key, value in flags(model).items():
        if args.count(key) != 1 or args[args.index(key) + 1] != value:
            raise ValueError("B4F topology has a different " + key)
    forbidden = ("--disable-radix-cache", "--disable-cuda-graph", "--enable-lora", "--speculative-algorithm",
                 "--disaggregation-mode", "--enable-unified-memory")
    if any(flag in args for flag in forbidden):
        raise ValueError("B4F requires the non-PD C0 cache and graph posture")
    if any(x in inst["launch_cmd"] for x in ("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", TIER_ENV + "=", "MOONCAKE_")):
        raise ValueError("the tier address belongs to the draw, not the topology")
    return cfg


def validate_cell(cell):
    if cell.get("method") != "B4F":
        raise ValueError("a B4F cell has method B4F")
    validate_topology(cell["topology"])
    saved = K.validate_topology, K.pin_ok
    K.validate_topology, K.pin_ok = validate_topology, pin_ok  # shared checks, swapped for one call
    try:
        K.validate_cell(dict(cell, method="B4K"))
    finally:
        K.validate_topology, K.pin_ok = saved
    if any(k in cell["launch_env"] for k in (TIER_ENV, "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR")):
        raise ValueError("a registration cannot name a draw's tier")
    b = cell.get("b4f") or {}
    if b.get("provider") not in PROVIDERS or type(b.get("needed_bytes")) is not int or b["needed_bytes"] <= 0:
        raise ValueError("B4F cell needs b4f.provider and positive integer b4f.needed_bytes")
    if not b.get("needed_rule"):
        raise ValueError("B4F needed bytes carry their rule")


def validate_live(args, model):
    expected = {"enable_hierarchical_cache": True, "page_size": page_size(model),
                "hicache_storage_backend": "dynamic", "hicache_write_policy": "write_through",
                "hicache_storage_prefetch_policy": "wait_complete", "hicache_io_backend": "kernel",
                "hicache_mem_layout": "page_first", "hicache_ratio": 2.0,
                "served_model_name": model, "disable_cuda_graph": False, "disable_radix_cache": False}
    for key, value in expected.items():
        if args.get(key) != value:
            raise ValueError("live B4F server differs on " + key)
    ex = args.get("hicache_storage_backend_extra_config")
    if isinstance(ex, str):
        ex = json.loads(ex)
    if ex != json.loads(extra(model)):
        raise ValueError("live B4F extra config differs")


def server_record(text):
    """The start body's stdout: TIERSTART <pid> <starttime ticks> <ip> <port> <cap bytes>, then server.json."""
    lines = [x for x in text.splitlines() if x.strip()]
    head = next((x.split() for x in lines if x.startswith("TIERSTART ")), None)
    js = next((x for x in lines if x.startswith("{")), None)
    if not head or len(head) != 6 or not js:
        raise ValueError("tier start printed no TIERSTART line and server.json")
    rec = json.loads(js)
    pid, ticks, ip, port, cap = head[1:]
    if (str(rec.get("pid")) != pid or rec.get("bind") != f"{ip}:{port}" or not re.fullmatch(r"\d+", ticks)
            or not re.fullmatch(r"[0-9a-f]{32}", rec.get("nonce", "")) or int(cap) != rec.get("cap_bytes")):
        raise ValueError("tier start record disagrees with its server.json")
    rec.update(proc_start_ticks=int(ticks), addr=f"{ip}:{port}")
    return rec


def receipt(cell, server, at_stop, final, stop, admission):
    """tier_receipt.json, every value read from the tier itself (server.json, the two snapshots, the stop record)."""
    r = {"schema": "e39.b4f.tier.v1", "method": "B4F", "provider": "e39tier", "backend_class": BACKEND_CLASS,
         "transport": "TCP over hsn0 (Slingshot), standard library sockets, %d connections per rank" % TIER_CONNS,
         "medium": "host RAM of the receiver node (e39_tier_server.py)", "cell_sha256": cell.get("cell_sha256"),
         "page_size": page_size(cell["resolved"]["model"]) if "resolved" in cell else None,
         "served_model_name": (cell.get("resolved") or {}).get("model"), "server": server, "admission": admission,
         "snapshot_at_stop": at_stop, "snapshot_final": final, "stop": stop,
         "needed_bytes": (cell.get("b4f") or {}).get("needed_bytes")}
    ok = isinstance(at_stop, dict) and at_stop.get("nonce") == server.get("nonce") and server.get("nonce")
    r["snapshot_status"] = "present" if ok else "receipt missing"
    if isinstance(final, dict):
        r.update(tier_bytes=final.get("bytes"), tier_keys=final.get("keys"), evicted_keys=final.get("evicted_keys"),
                 refused_puts=final.get("refused_puts"), get_bytes=final.get("get_bytes"), peers=final.get("peers"))
    return r


def make_cell(b4k_cell_path, b4f_topology, needed_bytes, rule, name):
    c = json.loads(Path(b4k_cell_path).read_text())
    if c.get("method") != "B4K":
        raise ValueError("a B4F cell is made from a B4K cell")
    out = copy.deepcopy(c)
    src = Path(b4k_cell_path).resolve()
    out.update(method="B4F", cell=name, topology=str(b4f_topology), topology_sha256=K.sha(b4f_topology),
               registered_from=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
               b4f={"provider": "e39tier", "needed_bytes": int(needed_bytes), "needed_rule": rule})
    pp = out["launch_env"]["PYTHONPATH"].split(os.pathsep)
    out["launch_env"]["PYTHONPATH"] = os.pathsep.join(pp if str(H13) in pp else pp + [str(H13)])
    for k in [k for k in out if k.startswith("_comment")]:
        out[k.replace("_comment", "_comment_b4k_source")] = out.pop(k)
    out["_comment_h13_b4f"] = ("B4F from " + out["registered_from"] + ": the same pin, workload, stop "
                               "and receiver, with the tier replaced by the E39TierFile tier (" + Path(b4f_topology).name + ").")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("topology")
    p.add_argument("--b4k", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("validate-topology")
    p.add_argument("path")
    p = sub.add_parser("record", help="parse the start body's stdout into the server record")
    p.add_argument("--stdout", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("admit", help="cap = MemAvailable - 32 GiB + tier bytes, against the cell's needed bytes")
    p.add_argument("--cell", required=True)
    p.add_argument("--mem-available-kib", type=int, required=True)
    p.add_argument("--tier-bytes", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("receipt")
    for k in ("cell", "server", "at-stop", "final", "stop", "admission", "out"):
        p.add_argument("--" + k, required=True)
    a = ap.parse_args()

    def js(path):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None
    if a.command == "topology":
        if Path(a.out).exists():
            raise SystemExit("refused: " + a.out + " exists")
        Path(a.out).write_text(json.dumps(tier_topology(a.b4k), indent=1) + "\n")
        validate_topology(a.out)
    elif a.command == "validate-topology":
        validate_topology(a.path)
        print("ok")
    elif a.command == "record":
        Path(a.out).write_text(json.dumps(server_record(Path(a.stdout).read_text()), indent=1) + "\n")
    elif a.command == "admit":
        c = json.loads(Path(a.cell).read_text())
        need = c["b4f"]["needed_bytes"]
        cap = a.mem_available_kib * 1024 - (32 << 30) + a.tier_bytes
        rec = {"schema": "e39.b4f.admission.v1", "mem_available_bytes": a.mem_available_kib * 1024,
               "reserve_bytes": 32 << 30, "tier_bytes_at_admission": a.tier_bytes, "cap_bytes": cap,
               "needed_bytes": need, "needed_rule": c["b4f"]["needed_rule"], "admitted": cap >= need}
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
        print("admit" if rec["admitted"] else "not run: tier cap %d below needed %d" % (cap, need), cap, need)
        return 0 if rec["admitted"] else 2
    else:
        r = receipt(json.loads(Path(a.cell).read_text()), js(a.server) or {}, js(a.at_stop), js(a.final), js(a.stop),
                    js(a.admission))
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
        print(r["snapshot_status"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
