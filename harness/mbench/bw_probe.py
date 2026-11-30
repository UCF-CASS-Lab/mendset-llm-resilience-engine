#!/usr/bin/env python
"""GPU bandwidth and NCCL communicator build probe (the NVL72 counterfactual inputs).

Runs as one task per GPU inside a Slurm step (bw_probe.sh sets the env). Rank from SLURM_PROCID, world from
SLURM_NTASKS, local rank from SLURM_LOCALID, nodes = world / local world. One node: peer copies, 4-rank all-reduce and
all-gather, pinned H2D and D2H per GPU, 4-rank communicator build. Two nodes: 8-rank all-reduce and all-gather, 2-rank
cross-node send/recv (rank 0 to rank L), 8-rank and 2-rank communicator build. Every measure has 3 repeats, the median
is printed. Communicators are built without device_id so no build is an ncclCommSplit of the world (a fresh init).
"""
import argparse, ctypes, json, os, re, socket, statistics, sys, time

MiB = 1 << 20
SIZES = [1 * MiB, 16 * MiB, 256 * MiB, 1024 * MiB]
REPEATS = 3


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output dir (shared FS)")
    p.add_argument("--tag", required=True, help="run label, e.g. one_node01 or two_node01_node02")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="login-node self-check, no GPU, no torch.distributed")
    return p.parse_args(argv)


def busbw(kind, nbytes, n, secs):
    """nccl-tests convention. all_reduce: size = buffer bytes. all_gather: size = output bytes. GB/s (1e9)."""
    alg = nbytes / secs / 1e9
    return alg * (2 * (n - 1) / n if kind == "all_reduce" else (n - 1) / n if kind == "all_gather" else 1.0)


def nccl_libs_from_maps(text):
    return sorted({l.split()[-1] for l in text.splitlines() if "libnccl" in l and "/" in l.split()[-1]})


def nccl_version(libs):
    for path in libs:
        if os.path.basename(path).startswith("libnccl.so"):
            v = ctypes.c_int()
            ctypes.CDLL(path).ncclGetVersion(ctypes.byref(v))  # same path, so dlopen returns the already loaded lib
            c = v.value
            return path, f"{c // 10000}.{c % 10000 // 100}.{c % 100}", c
    return None, None, None


VIA = re.compile(r"\bvia (\S+)")


def transport_summary(text):
    via = {}
    for m in VIA.finditer(text):
        via[m.group(1)] = via.get(m.group(1), 0) + 1
    keep = ("NET/Plugin", "Using network", "NCCL version", "Init COMPLETE", "NET/OFI", "Bootstrap")
    lines = [l.strip() for l in text.splitlines() if any(k in l for k in keep)]
    first = [l.strip() for l in text.splitlines() if "via NET/" in l][:2]
    return {"via_counts": via, "net_lines": lines[:12], "first_via_net_lines": first}


def med(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "all": xs}


def md_table(res):
    rows = ["| measure | size | median | min to max | n |", "|---|---|---|---|---|"]
    for name, d in sorted(res["measures"].items()):
        rows.append(f"| {name} | {d.get('size', '')} | {d['median']:.3f} {d['unit']} | "
                    f"{d['min']:.3f} to {d['max']:.3f} | {d['n']} |")
    head = [f"# bw_probe {res['tag']}", "", f"- hosts: {', '.join(res['hosts'])}", f"- world {res['world']}, "
            f"nodes {res['nodes']}, started {res['started']}", f"- NCCL loaded: {res['nccl_version']} from "
            f"`{res['nccl_lib']}`", f"- libnccl* in /proc/self/maps: {', '.join(res['nccl_maps'])}",
            f"- transport (rank 0, via counts): {json.dumps(res['transport'].get('via_counts', {}))}"]
    for l in res["transport"].get("first_via_net_lines", []) + res["transport"].get("net_lines", [])[:6]:
        head.append(f"  - `{l}`")
    return "\n".join(head + [""] + rows) + "\n"


def self_check():
    assert abs(busbw("all_reduce", 1e9, 4, 1.0) - 1.5) < 1e-9
    assert abs(busbw("all_gather", 1e9, 8, 1.0) - 0.875) < 1e-9
    assert abs(busbw("sendrecv", 2e9, 2, 1.0) - 2.0) < 1e-9
    maps = ("ffff-0 r-xp 0 00:00 1 /x/nvidia/nccl/lib/libnccl.so.2\nffff-1 r--p 0 00:00 1 /x/nvidia/nccl/lib/libnccl.so.2\n"
            "ffff-2 r-xp 0 00:00 1 /opt/aws-ofi/lib/libnccl-net.so\nffff-3 r-xp 0 00:00 1 /usr/lib/libc.so.6\n")
    assert nccl_libs_from_maps(maps) == ["/opt/aws-ofi/lib/libnccl-net.so", "/x/nvidia/nccl/lib/libnccl.so.2"]
    log = ("node1:1:2 [0] NCCL INFO NET/Plugin: Loaded net plugin Libfabric (v9)\n"
           "node1:1:2 [0] NCCL INFO Channel 00/0 : 3[3] -> 4[0] [send] via NET/Libfabric/0/GDRDMA\n"
           "node1:1:2 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM/read\n")
    t = transport_summary(log)
    assert t["via_counts"] == {"NET/Libfabric/0/GDRDMA": 1, "P2P/CUMEM/read": 1}, t
    assert len(t["first_via_net_lines"]) == 1 and t["net_lines"][0].endswith("(v9)")
    fake = {"tag": "dry", "hosts": ["h"], "world": 4, "nodes": 1, "started": "x", "nccl_version": "2.30.4",
            "nccl_lib": "/x/libnccl.so.2", "nccl_maps": ["/x/libnccl.so.2"], "transport": t,
            "measures": {"all_reduce_busbw": dict(med([1.0, 2.0, 3.0]), unit="GB/s", size="1 MiB")}}
    out = md_table(fake)
    assert "| all_reduce_busbw | 1 MiB | 2.000 GB/s | 1.000 to 3.000 | 3 |" in out, out
    print(out)
    print("SELF_CHECK_OK")


def numa_local_cpus(torch, dev):
    """Pin this process to the CPUs of the NUMA node of GPU dev, so the pinned host buffer is local to it."""
    try:
        p = torch.cuda.get_device_properties(dev)
        bus = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        node = int(open(f"/sys/bus/pci/devices/{bus}/numa_node").read())
        cpus = set()
        for part in open(f"/sys/devices/system/node/node{node}/cpulist").read().strip().split(","):
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
        use = cpus & os.sched_getaffinity(0)
        if use:
            os.sched_setaffinity(0, use)
        return {"pci": bus, "numa_node": node, "cpus_used": len(use), "pinned_local": bool(use)}
    except Exception as e:  # recorded, the measure still runs on the step's CPU set
        return {"error": repr(e), "pinned_local": False}


def main(a):
    import datetime
    import torch
    import torch.distributed as dist

    rank, world, local = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"]), int(os.environ["SLURM_LOCALID"])
    L = int(os.environ["SLURM_NTASKS_PER_NODE"].split("(")[0]) if "SLURM_NTASKS_PER_NODE" in os.environ else torch.cuda.device_count()
    nodes = world // L
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    sync = torch.cuda.synchronize
    M = {}
    started = datetime.datetime.now().isoformat(timespec="seconds")

    def slowest(x):  # the collective time is the slowest rank's time
        t = torch.tensor([x], device=dev, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.item()

    def put(name, xs, unit, size=""):
        M[name] = dict(med(xs), unit=unit, size=size)

    # (c) the world communicator: init_process_group to the first completed all-reduce (lazy NCCL init, no device_id)
    t0 = time.perf_counter()
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=180))
    x = torch.ones(1, device=dev)
    dist.all_reduce(x)
    sync()
    t_local = time.perf_counter() - t0
    # ranks start with import skew and early ranks wait in the rendezvous, so the last arriver (the min) is the build
    t_min = -slowest(-t_local)
    put(f"comm_build_world{world}_first_init_s", [t_min], "s")
    M[f"comm_build_world{world}_first_init_s"]["max_over_ranks_incl_start_skew"] = slowest(t_local)
    store = dist.distributed_c10d._get_default_store()

    def build(ranks):
        xs = []
        for _ in range(REPEATS):
            dist.all_reduce(x); sync()
            t0 = time.perf_counter()
            g = dist.new_group(ranks)
            if rank in ranks:
                dist.all_reduce(x, group=g); sync()
            dt = time.perf_counter() - t0
            xs.append(slowest(dt if rank in ranks else 0.0))
            if rank in ranks:
                dist.destroy_process_group(g)
        return xs

    put(f"comm_build_{world}rank_{nodes}node_s", build(list(range(world))), "s")
    pair = None
    if nodes == 2:
        pair = [0, L]
        put("comm_build_2rank_xnode_s", build(pair), "s")

    def coll(kind, group, n):
        for nb in SIZES:
            numel = nb // 4
            if kind == "all_reduce":
                buf = torch.ones(numel, device=dev)
                op = lambda: dist.all_reduce(buf, group=group)
            else:
                numel = numel // n * n  # the output a multiple of the world, so 12 and 24 ranks run, unchanged for powers of 2
                out = torch.empty(numel, device=dev)
                inp = torch.ones(numel // n, device=dev)
                op = lambda: dist.all_gather_into_tensor(out, inp, group=group)
            xs = []
            for _ in range(REPEATS):
                for _ in range(a.warmup):
                    op()
                sync(); dist.barrier(group=group, device_ids=[local]); sync()
                t0 = time.perf_counter()
                for _ in range(a.iters):
                    op()
                sync()
                xs.append(busbw(kind, numel * 4, n, slowest(time.perf_counter() - t0) / a.iters))
            put(f"{kind}_busbw_{n}rank_{nodes}node", xs, "GB/s", f"{nb // MiB} MiB")
            del op
            torch.cuda.empty_cache()

    coll("all_reduce", None, world)
    coll("all_gather", None, world)

    if nodes == 2:  # (b) 2-rank cross-node send/recv, rank 0 (node 0 GPU 0) to rank L (node 1 GPU 0)
        g = dist.new_group(pair)
        for nb in SIZES:
            xs = []
            buf = torch.ones(nb // 4, device=dev) if rank in pair else None
            for _ in range(REPEATS):
                dt = 0.0
                if rank in pair:
                    peer = pair[1] if rank == pair[0] else pair[0]
                    f = (lambda: dist.send(buf, peer, group=g)) if rank == pair[0] else (lambda: dist.recv(buf, peer, group=g))
                    for _ in range(a.warmup):
                        f()
                    sync(); dist.barrier(group=g, device_ids=[local]); sync()
                    t0 = time.perf_counter()
                    for _ in range(a.iters):
                        f()
                    sync()
                    dt = time.perf_counter() - t0
                dt = slowest(dt)
                xs.append(nb * a.iters / dt / 1e9)
            put("sendrecv_bw_2rank_xnode", xs, "GB/s", f"{nb // MiB} MiB")
            del buf
            torch.cuda.empty_cache()

    if nodes == 1:
        # (a) peer copies, all ordered GPU pairs, run by rank 0 alone while the others wait on the store (no GPU spin)
        if rank == 0:
            n = torch.cuda.device_count()
            nb = 1024 * MiB
            src = {i: torch.ones(nb // 4, device=f"cuda:{i}") for i in range(n)}
            dst = {i: torch.empty(nb // 4, device=f"cuda:{i}") for i in range(n)}
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    xs = []
                    for _ in range(REPEATS):
                        dst[j].copy_(src[i]); torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                        t0 = time.perf_counter()
                        for _ in range(5):
                            dst[j].copy_(src[i], non_blocking=True)
                        torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                        xs.append(nb * 5 / (time.perf_counter() - t0) / 1e9)
                    put(f"peer_copy_gpu{i}_to_gpu{j}", xs, "GB/s", "1024 MiB")
                    M[f"peer_copy_gpu{i}_to_gpu{j}"]["peer_access"] = torch.cuda.can_device_access_peer(i, j)
            del src, dst
            torch.cuda.empty_cache()
            store.set("peer_done", "1")
        else:
            store.wait(["peer_done"], datetime.timedelta(seconds=300))
        # (d) pinned H2D and D2H per GPU, one rank at a time, host buffer on the GPU's own NUMA node
        if rank > 0:
            store.wait([f"h2d_{rank - 1}"], datetime.timedelta(seconds=300))
        numa = numa_local_cpus(torch, local)
        nb = 1024 * MiB
        h = torch.ones(nb // 4, pin_memory=True)
        d = torch.empty(nb // 4, device=dev)
        for name, f in (("h2d", lambda: d.copy_(h, non_blocking=True)), ("d2h", lambda: h.copy_(d, non_blocking=True))):
            xs = []
            for _ in range(REPEATS):
                f(); sync()
                t0 = time.perf_counter()
                for _ in range(5):
                    f()
                sync()
                xs.append(nb * 5 / (time.perf_counter() - t0) / 1e9)
            put(f"{name}_pinned_gpu{local}", xs, "GB/s", "1024 MiB")
            M[f"{name}_pinned_gpu{local}"]["numa"] = numa
        del h, d
        store.set(f"h2d_{rank}", "1")

    # gather the results, the loaded NCCL and each rank's transport lines on rank 0
    maps = nccl_libs_from_maps(open("/proc/self/maps").read())
    lib, ver, code = nccl_version(maps)
    dbg = os.environ.get("NCCL_DEBUG_FILE", "").replace("%h", socket.gethostname().split(".")[0]).replace("%p", str(os.getpid()))
    try:
        tr = transport_summary(open(dbg).read()) if dbg else {"error": "NCCL_DEBUG_FILE unset"}
    except OSError as e:
        tr = {"error": repr(e)}
    mine = {"rank": rank, "host": socket.gethostname().split(".")[0], "measures": M, "nccl_maps": maps,
            "nccl_lib": lib, "nccl_version": ver, "nccl_version_code": code, "transport": tr}
    allr = [None] * world
    dist.all_gather_object(allr, mine)
    dist.barrier(device_ids=[local])
    dist.destroy_process_group()
    if rank != 0:
        return
    measures = {}
    for r in allr:  # per-GPU measures come from their own rank, collective measures are equal on every rank
        for k, v in r["measures"].items():
            if k.startswith(("h2d_", "d2h_")):
                measures[f"{r['host']}_{k}"] = v
            elif k not in measures or r["rank"] == 0:
                measures[k] = v
    res = {"tag": a.tag, "started": started, "world": world, "nodes": nodes, "hosts": sorted({r["host"] for r in allr}),
           "nccl_lib": lib, "nccl_version": ver, "nccl_maps": maps, "transport": tr,
           "transport_all_ranks": {r["rank"]: r["transport"] for r in allr},
           "nccl_versions_all_ranks": {r["rank"]: r["nccl_version"] for r in allr},
           "env": {k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "FI_", "GLOO_", "LD_LIBRARY_PATH"))},
           "torch": torch.__version__, "iters": a.iters, "warmup": a.warmup, "repeats": REPEATS, "measures": measures}
    base = os.path.join(a.out, f"bw_probe_{a.tag}")
    json.dump(res, open(base + ".json", "w"), indent=1, sort_keys=True)
    open(base + ".md", "w").write(md_table(res))
    print(md_table(res))
    print(f"BW_PROBE_DONE {base}.json")


if __name__ == "__main__":
    args = parse(sys.argv[1:])
    if args.dry_run:
        self_check()
    else:
        os.makedirs(args.out, exist_ok=True)
        main(args)
