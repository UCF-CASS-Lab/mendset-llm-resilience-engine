#!/usr/bin/env python3
"""
— standalone CROSS-NODE NCCL probes. ZERO SGLang.
"""
import argparse
import ctypes
import json
import os
import socket
import sys
import time

ncclResult_t = ctypes.c_int
ncclComm_t = ctypes.c_void_p
NCCL_SUCCESS = 0
NCCL_IN_PROGRESS = 7
NCCL_SHRINK_ABORT = 0x01
NCCL_REVOKE_DEFAULT = 0x00
NCCL_FLOAT32 = 7
NCCL_SUM = 0


class ncclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


def _resolve_libnccl():
    import torch  # noqa: F401 (forces the runtime libnccl to load)
    try:
        for line in open(f"/proc/{os.getpid()}/maps"):
            if "libnccl.so" in line:
                return line.split()[-1]
    except OSError:
        pass
    return "libnccl.so.2"


class Nccl:
    def __init__(self):
        self.lib = ctypes.CDLL(_resolve_libnccl())
        L = self.lib
        L.ncclGetErrorString.restype = ctypes.c_char_p
        L.ncclGetErrorString.argtypes = [ncclResult_t]
        L.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        L.ncclGetUniqueId.argtypes = [ctypes.POINTER(ncclUniqueId)]
        L.ncclCommInitRank.argtypes = [
            ctypes.POINTER(ncclComm_t), ctypes.c_int, ncclUniqueId, ctypes.c_int]
        L.ncclAllReduce.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_int, ncclComm_t, ctypes.c_void_p]
        L.ncclSend.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ncclComm_t, ctypes.c_void_p]
        L.ncclRecv.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
            ncclComm_t, ctypes.c_void_p]
        L.ncclGroupStart.argtypes = []
        L.ncclGroupEnd.argtypes = []
        L.ncclCommUserRank.argtypes = [ncclComm_t, ctypes.POINTER(ctypes.c_int)]
        L.ncclCommCount.argtypes = [ncclComm_t, ctypes.POINTER(ctypes.c_int)]
        L.ncclCommGetAsyncError.argtypes = [ncclComm_t, ctypes.POINTER(ncclResult_t)]
        L.ncclCommDestroy.argtypes = [ncclComm_t]
        L.ncclCommAbort.argtypes = [ncclComm_t]
        L.ncclCommRevoke.argtypes = [ncclComm_t, ctypes.c_int]
        L.ncclCommGetUniqueId.argtypes = [ncclComm_t, ctypes.POINTER(ncclUniqueId)]
        L.ncclCommShrink.argtypes = [
            ncclComm_t, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ncclComm_t), ctypes.c_void_p, ctypes.c_int]
        L.ncclCommGrow.argtypes = [
            ncclComm_t, ctypes.c_int, ctypes.POINTER(ncclUniqueId), ctypes.c_int,
            ctypes.POINTER(ncclComm_t), ctypes.c_void_p]

    def check(self, rc, what):
        if rc != NCCL_SUCCESS:
            msg = self.lib.ncclGetErrorString(rc).decode()
            raise RuntimeError(f"{what} -> ncclResult {rc} ({msg})")

    def version(self):
        v = ctypes.c_int()
        self.lib.ncclGetVersion(ctypes.byref(v))
        return v.value

    def get_unique_id(self):
        uid = ncclUniqueId()
        self.check(self.lib.ncclGetUniqueId(ctypes.byref(uid)), "ncclGetUniqueId")
        return uid

    def comm_init_rank(self, nranks, uid, rank):
        comm = ncclComm_t()
        self.check(self.lib.ncclCommInitRank(ctypes.byref(comm), nranks, uid, rank),
                   "ncclCommInitRank")
        return comm

    def all_reduce_f32(self, ptr, count, comm, stream):
        self.check(self.lib.ncclAllReduce(ctypes.c_void_p(ptr), ctypes.c_void_p(ptr),
                   count, NCCL_FLOAT32, NCCL_SUM, comm, ctypes.c_void_p(stream)),
                   "ncclAllReduce")

    def send_f32(self, ptr, count, peer, comm, stream):
        self.check(self.lib.ncclSend(ctypes.c_void_p(ptr), count, NCCL_FLOAT32, peer,
                   comm, ctypes.c_void_p(stream)), "ncclSend")

    def recv_f32(self, ptr, count, peer, comm, stream):
        self.check(self.lib.ncclRecv(ctypes.c_void_p(ptr), count, NCCL_FLOAT32, peer,
                   comm, ctypes.c_void_p(stream)), "ncclRecv")

    def group_start(self):
        self.check(self.lib.ncclGroupStart(), "ncclGroupStart")

    def group_end(self):
        self.check(self.lib.ncclGroupEnd(), "ncclGroupEnd")

    def user_rank(self, comm):
        r = ctypes.c_int()
        self.check(self.lib.ncclCommUserRank(comm, ctypes.byref(r)), "ncclCommUserRank")
        return r.value

    def count(self, comm):
        c = ctypes.c_int()
        self.check(self.lib.ncclCommCount(comm, ctypes.byref(c)), "ncclCommCount")
        return c.value

    def revoke(self, comm):
        self.check(self.lib.ncclCommRevoke(comm, NCCL_REVOKE_DEFAULT), "ncclCommRevoke")

    def poll_ready(self, comm, timeout=60.0, what="poll"):
        deadline = time.time() + timeout
        while True:
            err = ncclResult_t()
            self.check(self.lib.ncclCommGetAsyncError(comm, ctypes.byref(err)),
                       "ncclCommGetAsyncError")
            if err.value == NCCL_SUCCESS:
                return
            if err.value != NCCL_IN_PROGRESS:
                self.check(err.value, f"{what} async-state")
            if time.time() > deadline:
                raise TimeoutError(f"{what} stuck in ncclInProgress > {timeout}s")
            time.sleep(0.001)

    def shrink(self, comm, exclude, flags):
        arr = (ctypes.c_int * len(exclude))(*exclude)
        newcomm = ncclComm_t()
        self.check(self.lib.ncclCommShrink(comm, arr, len(exclude),
                   ctypes.byref(newcomm), None, flags), "ncclCommShrink")
        return newcomm

    def comm_get_unique_id(self, comm):
        uid = ncclUniqueId()
        self.check(self.lib.ncclCommGetUniqueId(comm, ctypes.byref(uid)),
                   "ncclCommGetUniqueId")
        return uid

    def grow(self, comm_or_none, nranks_total, uid, rank):
        newcomm = ncclComm_t()
        uidptr = ctypes.byref(uid) if uid is not None else None
        self.check(self.lib.ncclCommGrow(comm_or_none, nranks_total, uidptr, rank,
                   ctypes.byref(newcomm), None), "ncclCommGrow")
        return newcomm

    def abort(self, comm):
        try:
            self.lib.ncclCommAbort(comm)
        except Exception:
            pass

    def destroy(self, comm):
        try:
            self.lib.ncclCommDestroy(comm)
        except Exception:
            pass


def _hex(uid):
    return bytes(uid.internal).hex()


def _unhex(s):
    raw = bytes.fromhex(s)
    uid = ncclUniqueId()
    ctypes.memmove(ctypes.byref(uid), raw, 128)
    return uid


def _put(coord, key, value):
    tmp = os.path.join(coord, f".{key}.tmp")
    with open(tmp, "w") as f:
        f.write(value)
    os.rename(tmp, os.path.join(coord, key))


def _wait(coord, key, timeout=120.0):
    path = os.path.join(coord, key)
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise TimeoutError(f"coord key '{key}' not set within {timeout}s")
        time.sleep(0.003)
    with open(path) as f:
        return f.read()


def _write_result(coord, rank, out):
    with open(os.path.join(coord, f"rank{rank}.json"), "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def probe_A(rank, nodeid, host, coord, nccl, dev, vec):
    """Cross-node grow: rank0 (Node A) size-1 comm -> grow admit rank1 (Node B)."""
    import torch
    out = {"rank": rank, "nodeid": nodeid, "host": host, "probe": "A", "pass": False, "events": []}
    s = torch.cuda.current_stream().cuda_stream
    if rank == 0:
        uid = nccl.get_unique_id()
        comm = nccl.comm_init_rank(1, uid, 0)  # size-1 comm on Node A
        out["events"].append(f"init size-1 comm on {host} (count={nccl.count(comm)})")
        gid = nccl.comm_get_unique_id(comm)
        _put(coord, "A_grow_uid", _hex(gid))
        t0 = time.time()
        newcomm = nccl.grow(comm, 2, gid, -1)  # existing rank keeps rank 0
        nccl.poll_ready(newcomm, what="A-grow-survivor")
        out["grow_ms"] = (time.time() - t0) * 1e3
        out["grown_count"] = nccl.count(newcomm)
        out["my_rank_in_grown"] = nccl.user_rank(newcomm)
        out["events"].append(f"grew to count={out['grown_count']} in {out['grow_ms']:.1f} ms")
        t = torch.full((vec,), 3.0, device=dev, dtype=torch.float32)
        nccl.all_reduce_f32(t.data_ptr(), vec, newcomm, s)
        torch.cuda.synchronize()
        out["allreduce_value"] = t[0].item()
        out["pass"] = bool((t == 7.0).all().item())
        out["events"].append(f"cross-node all_reduce -> {t[0].item()} (expect 7.0)")
        nccl.abort(comm)
        nccl.destroy(newcomm)
    elif rank == 1:
        gid = _unhex(_wait(coord, "A_grow_uid"))
        t0 = time.time()
        newcomm = nccl.grow(None, 2, gid, 1)  # new rank joins at slot 1 (Node B)
        nccl.poll_ready(newcomm, what="A-grow-joiner")
        out["grow_ms"] = (time.time() - t0) * 1e3
        out["grown_count"] = nccl.count(newcomm)
        out["my_rank_in_grown"] = nccl.user_rank(newcomm)
        out["events"].append(f"joined grown comm at rank {out['my_rank_in_grown']} on {host}")
        t = torch.full((vec,), 4.0, device=dev, dtype=torch.float32)
        nccl.all_reduce_f32(t.data_ptr(), vec, newcomm, s)
        torch.cuda.synchronize()
        out["allreduce_value"] = t[0].item()
        out["pass"] = bool((t == 7.0).all().item())
        out["events"].append(f"cross-node all_reduce -> {t[0].item()} (expect 7.0)")
        nccl.destroy(newcomm)
    _write_result(coord, rank, out)


def probe_B(rank, nodeid, host, coord, nccl, dev, vec):
    """Cross-node p2p: Node A HOST buffer -> Node B GPU buffer, byte-correct (GPUDirect RDMA)."""
    import torch
    out = {"rank": rank, "nodeid": nodeid, "host": host, "probe": "B", "pass": False, "events": []}
    if rank == 0:
        uid = nccl.get_unique_id()
        _put(coord, "B_init_uid", _hex(uid))
    else:
        uid = _unhex(_wait(coord, "B_init_uid"))
    comm = nccl.comm_init_rank(2, uid, rank)
    out["events"].append(f"init 2-rank comm, my rank={nccl.user_rank(comm)} on {host}")
    s = torch.cuda.current_stream().cuda_stream
    # known pattern, reproducible on both sides
    idx = torch.arange(vec, dtype=torch.float32)
    pattern = idx * 0.5 + 1.0
    if rank == 0:
        # source is HOST (pinned) memory on Node A
        hsrc = torch.empty(vec, dtype=torch.float32, pin_memory=True)
        hsrc.copy_(pattern)
        out["events"].append("filled Node-A HOST pinned buffer with pattern; ncclSend")
        nccl.group_start(); nccl.send_f32(hsrc.data_ptr(), vec, 1, comm, s); nccl.group_end()
        torch.cuda.synchronize()
        out["pass"] = True  # send side: success if no NCCL error
    elif rank == 1:
        drecv = torch.zeros(vec, dtype=torch.float32, device=dev)  # Node B GPU memory
        nccl.group_start(); nccl.recv_f32(drecv.data_ptr(), vec, 0, comm, s); nccl.group_end()
        torch.cuda.synchronize()
        got = drecv.cpu()
        byte_exact = bool(torch.equal(got, pattern))
        nmismatch = int((got != pattern).sum().item())
        out["byte_exact"] = byte_exact
        out["mismatches"] = nmismatch
        out["sample_recv"] = got[:4].tolist()
        out["sample_expect"] = pattern[:4].tolist()
        out["pass"] = byte_exact
        out["events"].append(f"recv into Node-B GPU; byte_exact={byte_exact} mismatches={nmismatch}")
    nccl.destroy(comm)
    _write_result(coord, rank, out)


def probe_C(rank, nodeid, host, coord, nccl, dev, vec, kill_rank=1, n_active=2, spare_rank=2):
    """Full revoke/shrink/grow across nodes. Active pair on Node A, spare on Node B."""
    import torch
    out = {"rank": rank, "nodeid": nodeid, "host": host, "probe": "C", "role": None,
           "pass": False, "events": []}
    s = torch.cuda.current_stream().cuda_stream
    try:
        if rank < n_active:
            out["role"] = "active"
            if rank == 0:
                uid = nccl.get_unique_id()
                _put(coord, "C_uid_active", _hex(uid))
            else:
                uid = _unhex(_wait(coord, "C_uid_active"))
            comm = nccl.comm_init_rank(n_active, uid, rank)
            t = torch.full((vec,), float(rank + 1), device=dev, dtype=torch.float32)
            nccl.all_reduce_f32(t.data_ptr(), vec, comm, s)
            torch.cuda.synchronize()
            expect = sum(range(1, n_active + 1))
            out["active_allreduce_ok"] = bool((t == expect).all().item())
            out["events"].append(f"active all_reduce -> {t[0].item()} (expect {expect}) on {host}")
            if rank == kill_rank:
                _put(coord, "C_dead_rank", str(rank))
                out["role"] = "active-killed"
                out["pass"] = out["active_allreduce_ok"]
                _write_result(coord, rank, out)
                sys.stdout.flush()
                os._exit(0)  # simulated death; survivors NOT restarted
            # survivor
            out["role"] = "survivor"
            dead = int(_wait(coord, "C_dead_rank"))
            t0 = time.time(); nccl.revoke(comm); nccl.poll_ready(comm, what="revoke")
            t_rev = (time.time() - t0) * 1e3
            t1 = time.time(); shrunk = nccl.shrink(comm, [dead], NCCL_SHRINK_ABORT)
            nccl.poll_ready(shrunk, what="shrink"); t_shr = (time.time() - t1) * 1e3
            out["survivor_rank_in_shrunk"] = nccl.user_rank(shrunk)
            gid = nccl.comm_get_unique_id(shrunk)
            _put(coord, "C_grow_uid", _hex(gid))
            _put(coord, "C_spare_nccl_rank", "1")
            t2 = time.time(); newcomm = nccl.grow(shrunk, n_active, gid, -1)
            nccl.poll_ready(newcomm, what="grow"); t_grw = (time.time() - t2) * 1e3
            out["survivor_rank_in_grown"] = nccl.user_rank(newcomm)
            out["grown_count"] = nccl.count(newcomm)
            out["timings_ms"] = {"revoke": t_rev, "shrink": t_shr, "grow": t_grw,
                                 "reform_total": t_rev + t_shr + t_grw}
            out["events"].append(f"reform: revoke {t_rev:.0f} / shrink {t_shr:.0f} / grow {t_grw:.0f} ms; "
                                 f"survivor at grown rank {out['survivor_rank_in_grown']}")
            tv = torch.full((vec,), 3.0, device=dev, dtype=torch.float32)
            nccl.all_reduce_f32(tv.data_ptr(), vec, newcomm, s)
            torch.cuda.synchronize()
            out["final_allreduce_value"] = tv[0].item()
            out["final_allreduce_ok"] = bool((tv == 7.0).all().item())
            out["events"].append(f"GROWN cross-node all_reduce -> {tv[0].item()} (expect 7.0)")
            out["pass"] = out["active_allreduce_ok"] and out["final_allreduce_ok"]
            nccl.abort(comm); nccl.abort(shrunk); nccl.destroy(newcomm)
        elif rank == spare_rank:
            out["role"] = "spare"
            gid = _unhex(_wait(coord, "C_grow_uid"))
            assigned = int(_wait(coord, "C_spare_nccl_rank"))
            t0 = time.time(); newcomm = nccl.grow(None, n_active, gid, assigned)
            nccl.poll_ready(newcomm, what="grow-spare")
            out["spare_rank_in_grown"] = nccl.user_rank(newcomm)
            out["grow_ms"] = (time.time() - t0) * 1e3
            out["events"].append(f"spare grew in at rank {out['spare_rank_in_grown']} on {host} "
                                 f"in {out['grow_ms']:.1f} ms")
            tv = torch.full((vec,), 4.0, device=dev, dtype=torch.float32)
            nccl.all_reduce_f32(tv.data_ptr(), vec, newcomm, s)
            torch.cuda.synchronize()
            out["final_allreduce_value"] = tv[0].item()
            out["final_allreduce_ok"] = bool((tv == 7.0).all().item())
            out["events"].append(f"GROWN cross-node all_reduce -> {tv[0].item()} (expect 7.0)")
            out["pass"] = out["final_allreduce_ok"]
            nccl.destroy(newcomm)
        else:
            out["role"] = "idle-spare"
            _ = torch.ones(8, device=dev); torch.cuda.synchronize()
            out["events"].append(f"parked idle on {host}; did not interfere")
            out["pass"] = True
    except Exception as e:
        import traceback
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        out["pass"] = False
    _write_result(coord, rank, out)


def probe_D(rank, nodeid, host, coord, nccl, dev, vec):
    """WARM cross-node grow: both ranks pre-init CUDA and barrier BEFORE the timed grow, and the
    joiner signals it is at the grow call before the initiator starts its timer. So grow_ms is the
    PURE cross-node grow handshake, isolated from the peer's cold CUDA-init wait that inflates
    Probe A / Probe C's early-arriving rank to ~28 s. This is the recovery-floor number: in the real
    system the spare is a warm long-running process, exactly this case."""
    import torch
    out = {"rank": rank, "nodeid": nodeid, "host": host, "probe": "D", "pass": False, "events": []}
    s = torch.cuda.current_stream().cuda_stream
    try:
        # 1) warm CUDA on BOTH ranks (context + allocator + a real kernel + sync)
        _ = torch.ones(vec, device=dev, dtype=torch.float32) + 1.0
        torch.cuda.synchronize()
        # 1b) warm the NCCL + aws-ofi-nccl plugin on BOTH ranks with a LOCAL size-1 comm_init. This
        #     is the operation that pays the one-time ~28-31 s NCCL/OFI init at a process's FIRST
        #     NCCL call (Probe D v1 showed rank0, which did this implicitly, grew a cross-node peer
        #     in 14 ms while cold rank1's first-NCCL-call grow took 31 s). Kept alive (process exits
        #     after the probe); no cross-node comm to destroy. Models the real deployment: the spare
        #     is a warm process that initialized NCCL long before any fault.
        _warm_comm = nccl.comm_init_rank(1, nccl.get_unique_id(), 0)
        out["events"].append(f"NCCL plugin warmed via local size-1 comm on {host}")
        # 2) cross-process barrier: announce warm, wait for the peer's warm
        _put(coord, f"D_warm_{rank}", "1")
        _wait(coord, f"D_warm_{1 - rank}")
        out["events"].append("both ranks NCCL-warm + barriered")
        if rank == 0:
            uid = nccl.get_unique_id()
            comm = nccl.comm_init_rank(1, uid, 0)
            gid = nccl.comm_get_unique_id(comm)
            _put(coord, "D_grow_uid", _hex(gid))
            _wait(coord, "D_joiner_at_grow")  # joiner (warm) is already at its grow call
            t0 = time.time()
            newcomm = nccl.grow(comm, 2, gid, -1)
            nccl.poll_ready(newcomm, what="D-grow-survivor")
            out["grow_ms"] = (time.time() - t0) * 1e3
            out["grown_count"] = nccl.count(newcomm)
            t = torch.full((vec,), 3.0, device=dev, dtype=torch.float32)
            nccl.all_reduce_f32(t.data_ptr(), vec, newcomm, s)
            torch.cuda.synchronize()
            out["allreduce_value"] = t[0].item()
            out["pass"] = bool((t == 7.0).all().item())
            out["events"].append(f"WARM cross-node grow {out['grow_ms']:.1f} ms; all_reduce -> {t[0].item()} (expect 7.0)")
            nccl.abort(comm); nccl.destroy(newcomm)
        elif rank == 1:
            gid = _unhex(_wait(coord, "D_grow_uid"))
            _put(coord, "D_joiner_at_grow", "1")
            t0 = time.time()
            newcomm = nccl.grow(None, 2, gid, 1)
            nccl.poll_ready(newcomm, what="D-grow-joiner")
            out["grow_ms"] = (time.time() - t0) * 1e3
            out["grown_count"] = nccl.count(newcomm)
            t = torch.full((vec,), 4.0, device=dev, dtype=torch.float32)
            nccl.all_reduce_f32(t.data_ptr(), vec, newcomm, s)
            torch.cuda.synchronize()
            out["allreduce_value"] = t[0].item()
            out["pass"] = bool((t == 7.0).all().item())
            out["events"].append(f"WARM cross-node grow {out['grow_ms']:.1f} ms; all_reduce -> {t[0].item()} (expect 7.0)")
            nccl.destroy(newcomm)
        nccl.destroy(_warm_comm)  # explicit teardown of the warm-up comm (no leak on repeated runs)
    except Exception as e:
        import traceback
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        out["pass"] = False
    _write_result(coord, rank, out)


def aggregate(probe, coord, nranks):
    results = {}
    for r in range(nranks):
        p = os.path.join(coord, f"rank{r}.json")
        if os.path.exists(p):
            results[r] = json.load(open(p))
    print(f"\n===== PROBE {probe} aggregate ({len(results)}/{nranks} ranks reported) =====")
    hosts = set()
    for r in sorted(results):
        o = results[r]
        hosts.add(o.get("host"))
        print(f"  rank{r} [{o.get('role','-')}] host={o.get('host')} nodeid={o.get('nodeid')} pass={o.get('pass')}")
        for ev in o.get("events", []):
            print(f"      . {ev}")
        if o.get("error"):
            print(f"      !! {o['error']}")
        if o.get("timings_ms"):
            print(f"      timings_ms={o['timings_ms']}")
    cross_node = len(hosts) >= 2
    complete = len(results) == nranks
    allpass = complete and all(o.get("pass") for o in results.values())
    # probe-specific cross-node assertion
    if probe == "A":
        # the grown comm must span 2 hosts and both ranks see count==2 with value 7.0
        ok = allpass and cross_node and all(results[r].get("grown_count") == 2 for r in results)
    elif probe == "B":
        ok = allpass and cross_node and results.get(1, {}).get("byte_exact", False)
    elif probe == "C":
        surv = next((o for o in results.values() if o.get("role") == "survivor"), None)
        spare = next((o for o in results.values() if o.get("role") == "spare"), None)
        killed = next((o for o in results.values() if o.get("role") == "active-killed"), None)
        idle = next((o for o in results.values() if o.get("role") == "idle-spare"), None)
        # The GROWN comm members (survivor + spare) must sit on DIFFERENT nodes, else the
        # reform grow was intra-node and never exercised the cross-node CXI transport. The
        # generic cross_node flag above only checks that SOME rank was remote (a bystander),
        # which is too weak for this probe.
        grown_xnode = bool(surv and spare and surv.get("host") != spare.get("host"))
        # Enforce the FULL intended geometry, not just survivor != spare: the active TP pair
        # (survivor + killed) must be co-located (intra-node TP), and both spares (spare + idle)
        # on the OPPOSITE node. This rejects an unusual placement that satisfies survivor != spare
        # but does not model "intra-node TP pair, opposite-node spare".
        topo_ok = bool(
            surv and killed and spare and idle
            and surv.get("host") == killed.get("host")       # active pair intra-node
            and spare.get("host") == idle.get("host")        # spares co-located
            and surv.get("host") != spare.get("host"))       # spare on the opposite node
        print(f"  grown-comm cross-node (survivor host != spare host): {grown_xnode}")
        print(f"  intended topology (active pair intra-node, spares opposite): {topo_ok}")
        ok = (allpass and cross_node and grown_xnode and topo_ok
              and surv.get("final_allreduce_ok") and spare.get("final_allreduce_ok"))
    elif probe == "D":
        # warm cross-node grow: both span 2 hosts, count==2, value 7.0
        ok = allpass and cross_node and all(results[r].get("grown_count") == 2 for r in results)
        gms = [results[r].get("grow_ms") for r in sorted(results) if "grow_ms" in results[r]]
        print(f"  warm cross-node grow_ms per rank: {gms}")
    else:
        ok = False
    print(f"  hosts spanned: {sorted(hosts)} (cross_node={cross_node})")
    print(f"  PROBE {probe}: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--coord", required=True)
    ap.add_argument("--vec", type=int, default=65536)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--nranks", type=int, default=2)
    args = ap.parse_args()

    if args.aggregate:
        sys.exit(0 if aggregate(args.probe, args.coord, args.nranks) else 1)

    rank = int(os.environ["SLURM_PROCID"])
    nodeid = int(os.environ.get("SLURM_NODEID", "0"))
    localid = int(os.environ.get("SLURM_LOCALID", "0"))
    host = socket.gethostname()
    import torch
    torch.cuda.set_device(localid)
    dev = torch.device(f"cuda:{localid}")
    nccl = Nccl()
    if rank == 0:
        print(f"[rank0] torch {torch.__version__} runtime NCCL {nccl.version()} probe {args.probe}", flush=True)
    if args.probe == "A":
        probe_A(rank, nodeid, host, args.coord, nccl, dev, args.vec)
    elif args.probe == "B":
        probe_B(rank, nodeid, host, args.coord, nccl, dev, args.vec)
    elif args.probe == "C":
        probe_C(rank, nodeid, host, args.coord, nccl, dev, args.vec)
    elif args.probe == "D":
        probe_D(rank, nodeid, host, args.coord, nccl, dev, args.vec)


if __name__ == "__main__":
    main()
