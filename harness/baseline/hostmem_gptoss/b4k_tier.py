#!/usr/bin/env python3
"""HiCache configuration and per-draw file-tier lifetime, with no server imports."""
import argparse
import copy
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

MODEL = "meta-llama/Llama-3.1-70B-Instruct"
FLASH = "deepseek-ai/DeepSeek-V4-Flash"
PAGE_SIZE = 64
TIER_ROOT = Path(os.environ["MENDSET_TIER"])
PIN = Path(os.environ["MENDSET_BUILDS"], "v18d", "python")
FLAGS = {
    "--page-size": "64",
    "--hicache-storage-backend": "file",
    "--hicache-write-policy": "write_through",
    "--hicache-storage-prefetch-policy": "wait_complete",
    "--hicache-io-backend": "kernel",
    "--hicache-mem-layout": "page_first",
    "--hicache-ratio": "2.0",
    "--served-model-name": MODEL,
    "--hicache-storage-backend-extra-config": '{"prefetch_threshold":64,"enable_metadata_cache":false}',
}

# Q3M and Flash require a measured storage restore before ShareGPT admission.
MODELS = {MODEL: ("l70b", "L70"), "Qwen/Qwen3-30B-A3B-Instruct-2507": ("q3moe", "Q3M"), FLASH: ("flash", "FL"), "zai-org/GLM-4.5-Air": ("g45a", "G45"),
          "gradientai/Llama-3-70B-Instruct-Gradient-1048k": ("gr", "GR"),
          "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8": ("q235", "Q235"),
          # the Qwen3-30B YaRN factor-4 overlay of every Q30.S1M arm, the Q3M allowance
          os.path.join(os.environ["MENDSET_MODELS"], "Qwen3-30B-A3B-Instruct-2507-yarn1m"): ("q3moe", "Q30"),
          os.path.join(os.environ["MENDSET_MODELS"], "gpt-oss-120b-yarn1m"): ("goss", "GO")}
# V4 forces 256-token pages on CUDA (arg_groups/overrides.py:795) and refuses --hicache-size
# (hybrid_cache/hybrid_pool_assembler.py:252), so Flash carries no --page-size flag.
PAGES = {FLASH: 256}
# Registered C0 pin directory of each build: dense, the dense M tree, the Flash M tree.
BUILDS = {"v18d": "v18d", "v18e": "v18e", "v19d3": "v19d3", "v18rc9e5a": "v18rc9", "v18rc9": "v18rc9",
          "v19d8cgo1": "v19d8cgo1"}  # every row names its one build


def page_size(model):
    return PAGES.get(model, PAGE_SIZE)


def flags(model):
    f = dict(FLAGS)
    f["--served-model-name"] = model
    f["--hicache-storage-backend-extra-config"] = (
        '{"prefetch_threshold":%d,"enable_metadata_cache":false}' % page_size(model))
    if model in PAGES:
        del f["--page-size"]
    return f


def pin_ok(model, build, pythonpath):
    pin = BUILDS.get(build)
    return (pin is not None and (model == FLASH) == (pin == "v18rc9")
            and str(PIN).replace("v18d", pin) in pythonpath.split(os.pathsep))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tier_topology(plain):
    cfg = copy.deepcopy(plain)
    if cfg.get("tp") != 4 or len(cfg.get("instances", [])) != 1 or cfg.get("spares"):
        raise ValueError("B4K needs the one-node TP4 C0 topology")
    inst = cfg["instances"][0]
    model = inst["load_client"]["model"] if inst.get("model_key") == "g45a" else inst["model"]
    if model not in MODELS:
        raise ValueError("B4K is registered only for L70, Q3M, GLM and Flash")
    key_name, label = MODELS[model]
    args = shlex.split(inst["launch_cmd"])
    if inst["model"] in PAGES and "--page-size" in args:
        raise ValueError("V4 forces its own page size, the C0 topology cannot set one")
    for key, value in flags(model).items():
        if key in args:
            args[args.index(key) + 1] = value
        else:
            args += [key, value]
    if "--enable-hierarchical-cache" not in args:
        args.append("--enable-hierarchical-cache")
    inst["launch_cmd"] = shlex.join(args)
    if model == "zai-org/GLM-4.5-Air":
        # Keep the C0 pin plus the wrapper's project imports, as in the measured control.
        token = "PYTHONPATH=" + str(PIN).replace("v18d", "v19d3") + ":${PYTHONPATH}"
        if token in args:
            inst["launch_cmd"] = inst["launch_cmd"].replace(shlex.quote(token), '"' + token + '"')
    cfg["name"] = "h8_b4k_" + key_name + "_c0"
    n = page_size(inst["model"])
    cfg["_comment_h8_b4k"] = (
        label + (" DP4 EP4" if inst["model"] == FLASH else " TP4") + " C0 plus HiCache file tier. Both copies use this "
        "topology and the same per-draw SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR. The runner supplies the directory. "
        "%d-token pages, write_through, wait_complete, %d-token prefetch threshold." % (n, n)
        + (" V4 forces the 256-token pages, so the topology carries no --page-size." if inst["model"] in PAGES else "")
    )
    return cfg


def validate_topology(path):
    cfg = json.loads(Path(path).read_text())
    inst = cfg["instances"][0]
    args = shlex.split(inst["launch_cmd"])
    model = inst["load_client"]["model"] if inst.get("model_key") == "g45a" else inst.get("model")
    if (cfg.get("tp") != 4 or model not in MODELS
            or ("--enable-dp-attention" in args) != (model == FLASH)):
        raise ValueError("B4K supports only L70 TP4, Q3M TP4, GLM TP4 and Flash DP4")
    if (("--hicache-size" in args)
            or (model in PAGES and "--page-size" in args)):
        raise ValueError("B4K sizes the host tier by --hicache-ratio, and V4 keeps its forced page size")
    if "--enable-hierarchical-cache" not in args:
        raise ValueError("B4K requires HiCache on both copies")
    for key, value in flags(model).items():
        if args.count(key) != 1 or args[args.index(key) + 1] != value:
            raise ValueError("B4K topology has a different " + key)
    forbidden = ("--disable-radix-cache", "--disable-cuda-graph", "--enable-lora",
                 "--speculative-algorithm", "--disaggregation-mode", "--enable-unified-memory")
    if any(flag in args for flag in forbidden):
        raise ValueError("B4K requires the non-PD L70 C0 cache and graph posture")
    if any("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=" in arg for arg in args):
        raise ValueError("the shared tier directory belongs to the draw, not the topology")
    return cfg


def validate_cell(cell):
    validate_topology(cell["topology"])
    if cell.get("matched_lane") not in ("G", "Q", "R"):
        raise ValueError("B4K requires the lane shared with its M, B3, B4 and C0 twins")
    sg_load = {"SGL": "low", "SGM": "medium", "SGH": "high"}
    model = cell["resolved"]["model"]
    contexts = ({"W4": ([0, 1, 2, 3], 131072), "W4K": ([0, 1, 2, 3], 258048), "W4H": ([0, 1, 2, 3], 520192),
                 "W4X": ([0, 1, 2, 3], 1040384),
                 "W4XL": ([0, 1, 2, 3], 1015808),
                 # synthetic low and medium, 1 and 2 busy ranks at 1M and 512K
                 "W4XL1": ([3], 1015808), "W4XL2": ([3, 0], 1015808), "W4H1": ([3], 520192), "W4H2": ([3, 0], 520192)}
                if model == FLASH else {"C32": ([0], 32768), "C128": ([0], 122880), "S256": ([0], 245760), "C256": ([0], 245760),
                                        "S320": ([0], 307200), "S1M": ([0], 983040),
                                        # Qwen3-30B 512K (491520, YaRN pool) and 256K (237568, native
                                        # pool), the contexts of the B4 twins. Q30 256K is not the 245760 S256.
                                        "S512": ([0], 491520), "Q30S256": ([0], 237568)})
    long_load = ({"AXL": "ax11:1", "AXM": "ax11:3", "AXH": "ax11:4", "LBL": "lb11:1", "LBM": "lb11:2", "LBH": "lb11:3",
                  "AX2": "ax11:2"}
                 if model == FLASH else {"AX": "ax11:1", "LB": "lb11:1", "AX2": "ax11:2", "LB2": "lb11:2"})
    if cell.get("point") not in (*sg_load, *contexts, *long_load):
        raise ValueError("B4K points are SGL, SGM, SGH and C32, C128, S256, C256, S320, S1M, S512, Q30S256, AX, LB (dense) "
                         "or W4, W4K, W4H, W4X, "
                         "AXL, AXM, AXH, LBL, LBM, LBH (Flash)")
    if cell["point"] in long_load:
        if cell.get("workload") != "agentx" or cell.get("load") != long_load[cell["point"]]:
            raise ValueError("B4K long-load points require the registered load of their M twin")
        if cell.get("warmup_s", 0) < 300 or cell.get("duration_s", 0) < 900:
            raise ValueError("B4K long loads need 300 s warmup and at least 900 s arrivals")
    elif cell["point"] in sg_load:
        if cell.get("workload") != "sharegpt" or cell.get("load") != sg_load[cell["point"]]:
            raise ValueError("B4K ShareGPT points require their own load from plain C0 capacity")
        if cell.get("warmup_s", 0) < 300 or cell.get("duration_s", 0) < 900:
            raise ValueError("B4K ShareGPT needs 300 s warmup and at least 900 s arrivals")
    elif (cell.get("workload") != "fixed"
          or (cell.get("ranks"), cell.get("input_tokens")) != contexts[cell["point"]]):
        raise ValueError("B4K context points need their registered streams and exact twin IDs")
    elif "stop_window" in cell:
        from b4_ready import window
        window(cell)
    elif cell.get("max_new") != 512:
        raise ValueError("B4K context output over 512 needs a registered stop window")
    if "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR" in cell["launch_env"]:
        raise ValueError("a registration cannot reuse another draw's tier")
    if cell.get("model_key") == "g45a" and cell.get("build") != "v19d3":
        raise ValueError("GLM B4K requires its measured v19d3 pin")
    if not pin_ok(model, cell.get("build"), cell["launch_env"]["PYTHONPATH"]):
        raise ValueError("B4K requires a registered C0 pin: v18d, v18e or v19d3 dense, v18rc9 Flash")


def validate_live(args, model=MODEL):
    expected = {"enable_hierarchical_cache": True, "page_size": page_size(model),
                "hicache_storage_backend": "file", "hicache_write_policy": "write_through",
                "hicache_storage_prefetch_policy": "wait_complete", "hicache_io_backend": "kernel",
                "hicache_mem_layout": "page_first", "hicache_ratio": 2.0,
                "served_model_name": model, "disable_cuda_graph": False, "disable_radix_cache": False}
    if model == "zai-org/GLM-4.5-Air":
        # Full-pool GLM recipe uses ratio 2.0 and the pinned parser default size 0.
        expected["hicache_size"] = 0
    for key, value in expected.items():
        if args.get(key) != value:
            raise ValueError("live B4K server differs on " + key)
    extra = args.get("hicache_storage_backend_extra_config")
    if isinstance(extra, str):
        extra = json.loads(extra)
    if extra != {"prefetch_threshold": page_size(model), "enable_metadata_cache": False}:
        raise ValueError("live B4K prefetch threshold or metadata cache differs")


def _safe_root(root):
    p = Path(root)
    if not p.is_absolute() or p != p.resolve() or not re.fullmatch(r"[A-Za-z0-9_./-]+", str(p)):
        raise ValueError("tier root must be absolute with no symlink or parent traversal")
    return p


def _draw_id(draw_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,180}", draw_id) or draw_id in (".", ".."):
        raise ValueError("invalid tier draw ID")
    return draw_id


def quota_room(root=TIER_ROOT):
    """Read this tier's project and pool quota, with a bounded site fallback."""
    root = _safe_root(root)
    fast_s = int(os.environ.get("B4K_QUOTA_FAST_TIMEOUT_S", "15"))
    fallback_s = int(os.environ.get("B4K_QUOTA_FALLBACK_TIMEOUT_S", "120"))
    if fast_s <= 0 or fallback_s < 120:
        raise ValueError("quota reads need a positive fast bound and fallback of at least 120 s")

    def read(command, timeout):
        return subprocess.run(command, capture_output=True, text=True, check=True,
                              timeout=timeout, env=dict(os.environ, LC_ALL="C")).stdout

    try:
        project = read(["lfs", "project", "-d", str(root)], fast_s).split()
        if (len(project) != 3 or not project[0].isdigit() or int(project[0]) == 0
                or project[1] != "P" or project[2] != str(root)):
            raise ValueError("tier has no inherited project quota identity")
        pool = read(["lfs", "getstripe", "-d", "--pool", str(root)], fast_s).strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", pool):
            raise ValueError("tier has no single readable storage pool")
        values = read(["lfs", "quota", "-q", "-p", project[0], "--pool", pool,
                       "--blocks", "--block-hardlimit", str(root)], fast_s).split()
        if len(values) != 2 or not all(re.fullmatch(r"\d+\*?", v) for v in values):
            raise ValueError("unreadable project pool quota")
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    else:
        used, hard = (Decimal(v.rstrip("*")) * 1024 for v in values)
        if hard <= 0 or used > hard:
            raise ValueError("allocation has no readable hard-limit room")
        return hard - used

    try:
        result = read(["quota", "-s"], fallback_s)
    except FileNotFoundError:  # no quota command at this site: the tier's filesystem bounds the room
        print("b4k_tier: no quota command, using the free space of the tier's filesystem", file=sys.stderr)
        return Decimal(shutil.disk_usage(root).free)
    rows = [line.split("|")[1:-1] for line in result.splitlines() if "|" in line]
    rows = [[part.strip() for part in row] for row in rows]
    rows = [row for row in rows if row and Path(row[0]).is_absolute()
            and (Path(row[0]) == root or Path(row[0]) in root.parents)]
    if len(rows) != 1 or len(rows[0]) != 7:
        raise ValueError("quota did not report one allocation containing the tier")

    def amount(value, upper):
        match = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGTPE])(?:i?B)?\*?", value)
        if not match:
            raise ValueError("unreadable allocation quota amount: " + value)
        number, unit = match.groups()
        # Human-readable quota is rounded. Widen by one displayed unit, never
        # overstate room by subtracting two rounded display values directly.
        step = Decimal(1).scaleb(-len(number.split(".")[1]) if "." in number else 0)
        bound = Decimal(number) + step if upper else max(Decimal(0), Decimal(number) - step)
        return bound * (1024 ** ("KMGTPE".index(unit) + 1))

    used = amount(rows[0][1], True)
    hard = amount(rows[0][3], False)
    if hard <= 0 or used > hard:
        raise ValueError("allocation has no readable hard-limit room")
    return hard - used


def projected_tib(model, point):
    if model not in MODELS:
        raise ValueError("unregistered B4K quota model")
    # Context draws conservatively use the low ShareGPT allowance.
    # Flash W4K and W4X keep one 0.29 TiB allowance. The W4 published
    # 5037386496 bytes for 4 x (131072 + 512) tokens, so 4 x (1040384 + 2816) tokens scale to about 0.04 TiB.
    # AXM: 12 sessions of at most 2 cycles of 196800 + 16 x 4096 tokens, about 6.3M tokens or 0.055 TiB at that rate.
    # the AXM draw published 197962962624 bytes (0.18 TiB, 3 sessions). AXH (4 sessions, about 0.24 TiB) and LBM
    # (2 streams per rank of 128K to 256K items with no reuse, about 0.2 TiB) take two levels for margin.
    # GR.S256.B4K published 81285611520 bytes, so S320 scales to about 0.09 TiB. Q3M.C128.B4K published 12431917056
    # bytes, so Q30 S1M scales to about 0.09 TiB. W4H sits under W4X (28096531200 bytes). LBL (1 stream per rank) sits under
    # the LBM draw (163093638912 bytes, 0.15 TiB), LBH (3) scales to about 0.22 TiB and takes two levels as AXH does.
    levels = {"C32": 1, "C128": 1, "S256": 1, "C256": 1, "S320": 1, "S1M": 1, "W4": 1, "W4K": 1, "W4H": 1, "W4X": 1, "W4XL": 1,
              "AXL": 1, "AXM": 1, "AXH": 2, "LBL": 1, "LBM": 2, "LBH": 2, "SGL": 1, "SGM": 2, "SGH": 3,
              "S512": 1, "Q30S256": 1, "W4XL1": 1, "W4XL2": 1, "W4H1": 1, "W4H2": 1, "AX2": 2}
    dense_load = {("Q235", "AX"): 2, ("Q235", "LB"): 3, ("GR", "AX"): 2, ("GR", "LB"): 5,
                  ("Q30", "AX"): 1, ("Q30", "LB"): 2, ("Q30", "AX2"): 2, ("Q30", "LB2"): 3,
                  ("Q3M", "AX"): 1, ("Q3M", "LB"): 2, ("Q3M", "AX2"): 2, ("Q3M", "LB2"): 3,
                  ("GO", "AX"): 1, ("GO", "LB"): 2}
    if (MODELS[model][1], point) in dense_load:
        return Decimal("0.29") * dense_load[MODELS[model][1], point]
    if model == "zai-org/GLM-4.5-Air":
        facts = json.loads((Path(__file__).resolve().parents[3] / "harness/data/E39/h10/g45a_model_facts.json").read_text())
        return Decimal(facts["b4k_quota"]["g45a_tib_per_level"]) * levels[point]
    # Flash takes the L70 allowance as an upper bound until its smoke measures one: at most 44032 KV bytes
    # per token (43 layers x 512 x 2, config.json) against 327680 for L70, at 0.385 of the L70 C0 rate.
    return Decimal("0.18" if MODELS[model][0] == "q3moe" else "0.29") * levels[point]


def prepare(draw_id, cell_sha256, placement, root=TIER_ROOT, model=MODEL, point="C128"):
    """Called only after the existing runner has proved both instances down."""
    root = _safe_root(root)
    root.mkdir(parents=True, exist_ok=True)
    draw = root / _draw_id(draw_id)
    # Atomic mkdir closes the empty-root/check/create race across all lanes.
    # A crashed admission leaves a visible blocker for manual investigation.
    admission = root / ".admit"
    admission.mkdir()
    try:
        if any(entry != admission for entry in root.iterdir()):
            raise ValueError("another B4K tier or unfinished wipe occupies the hold")
        if (projected_tib(model, point) + Decimal("0.15")) * (1024 ** 4) > quota_room(root):
            raise ValueError("B4K projected tier plus 0.15 TiB exceeds hard-limit room")
        draw.mkdir()
        receipt = {"schema": "e39.b4k.tier.v1", "draw_id": draw_id, "cell_sha256": cell_sha256,
                   "nonce": uuid.uuid4().hex, "root": str(root), "directory": str(draw / "pages"),
                   "placement": placement, "created_ns": time.time_ns(), "page_size": page_size(model),
                   "served_model_name": model, "write_policy": "write_through", "prefetch_policy": "wait_complete"}
        (draw / "owner.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
        (draw / "pages").mkdir()
        return receipt
    finally:
        admission.rmdir()


def verify_receipt(receipt):
    root = _safe_root(receipt["root"])
    draw = root / _draw_id(receipt["draw_id"])
    if receipt["directory"] != str(draw / "pages") or draw.is_symlink() or (draw / "pages").is_symlink():
        raise ValueError("tier receipt path differs or is a symlink")
    if (draw / "owner.json").is_symlink() or json.loads((draw / "owner.json").read_text()) != receipt:
        raise ValueError("tier owner differs from the draw receipt")
    return draw


def finish(receipt, down_confirmed):
    """Archive statistics, then remove only this draw after the runner's down proof."""
    if down_confirmed is not True:
        raise ValueError("cannot wipe a tier while either serving copy may still run")
    draw = verify_receipt(receipt)
    stats = {"schema": "e39.b4k.tier_cleanup.v1", "draw_id": receipt["draw_id"],
             "nonce": receipt["nonce"], "published_files": 0, "published_bytes": 0,
             "incomplete_files": 0, "incomplete_bytes": 0, "observed_ns": time.time_ns()}
    for entry in (draw / "pages").iterdir():
        if entry.is_symlink() or not entry.is_file():
            raise ValueError("unexpected object in the tier: " + entry.name)
        kind = "incomplete" if ".bin.tmp." in entry.name else "published" if entry.name.endswith(".bin") else None
        if kind:
            stats[kind + "_files"] += 1
            stats[kind + "_bytes"] += entry.stat().st_size
    if not re.fullmatch(r"[0-9a-f]{32}", receipt["nonce"]):
        raise ValueError("invalid tier nonce")
    tomb = draw.parent / (".wipe-" + receipt["nonce"])
    if tomb.exists() or tomb.is_symlink():
        raise ValueError("unfinished wipe already exists")
    draw.rename(tomb)
    shutil.rmtree(tomb)
    stats.update(wiped=True, both_copies_down=True, completed_ns=time.time_ns())
    return stats


TIER_FLAGS = ("--enable-hierarchical-cache", "--hicache-storage-backend", "--hicache-write-policy",
              "--hicache-storage-prefetch-policy", "--hicache-io-backend", "--hicache-mem-layout", "--hicache-ratio",
              "--hicache-storage-backend-extra-config")


def control_topology(path):
    cfg = validate_topology(path)
    inst = cfg["instances"][0]
    args, out, i = shlex.split(inst["launch_cmd"]), [], 0
    while i < len(args):
        if args[i] in TIER_FLAGS:
            i += 1 if args[i] == "--enable-hierarchical-cache" else 2
            continue
        out.append(args[i])
        i += 1
    inst["launch_cmd"] = shlex.join(out)
    cfg["name"] = cfg["name"] + "_tier_off"
    cfg["_comment_h12_b4k_control"] = ("B4K no-fault control: " + Path(path).name + " with the HiCache tier "
                                       "flags removed (" + " ".join(TIER_FLAGS) + "), the same pin, page size and pool.")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for key in ("cell", "draw-id", "placement", "receipt"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--root", default=str(TIER_ROOT))
    p = sub.add_parser("finish")
    p.add_argument("--receipt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--both-copies-down", action="store_true")
    p = sub.add_parser("nf-prepare", help="the tier of a B4K no-fault run, no fault and no receiver")
    for key in ("topology", "draw-id", "lane", "point", "receipt"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--root", default=str(TIER_ROOT))
    p = sub.add_parser("control", help="the B4K topology with the tier off, every other byte equal")
    p.add_argument("--topology", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "control":
        Path(a.out).write_text(json.dumps(control_topology(a.topology), indent=2) + "\n")
        return 0
    # A TERM from the runner's bound unwinds prepare, so its finally removes .admit.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if a.command == "prepare":
        import b4_cell
        cell = b4_cell.load(a.cell)
        placement = json.loads(Path(a.placement).read_text())
        if (cell.get("method") != "B4K" or placement.get("receiver_form") != "own"
                or placement.get("reserved_nodes") != 2 or placement.get("physical_lane") != cell["matched_lane"]):
            raise ValueError("B4K requires the matched lane's own spare")
        if Path(a.receipt).exists():
            raise ValueError("stale tier receipt")
        if cell["resolved"]["model"] != MODEL and cell["point"] in ("SGL", "SGM", "SGH"):
            from b4k_smoke import require_gate
            label = MODELS[cell["resolved"]["model"]][1]
            gate = Path(os.environ["MENDSET_RUNS"]) / ("baseline/ready/" + label + ".B4K.smoke.json")
            require_gate(gate, cell)
        if cell.get("model_key") == "g45a":
            from g45a_tier import prepare_check
            host_check = prepare_check(cell, placement)
        receipt = prepare(a.draw_id, cell["cell_sha256"], placement, a.root,
                          cell["resolved"]["model"], cell["point"])
        if cell.get("model_key") == "g45a":
            receipt["host_check"] = host_check
            (Path(receipt["directory"]).parent / "owner.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")
        Path(a.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt["directory"])
    elif a.command == "nf-prepare":  # the existing prepare on the lane's one root, the same quota admission
        cfg = validate_topology(a.topology)
        inst = cfg["instances"][0]
        model = inst["load_client"]["model"] if inst.get("model_key") == "g45a" else inst["model"]
        if Path(a.receipt).exists():
            raise ValueError("stale tier receipt")
        receipt = prepare(a.draw_id, sha(a.topology), {"no_fault": True, "physical_lane": a.lane}, a.root, model, a.point)
        Path(a.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt["directory"])
    else:
        receipt = json.loads(Path(a.receipt).read_text())
        result = finish(receipt, a.both_copies_down)
        Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
