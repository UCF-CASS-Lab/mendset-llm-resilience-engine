"""The catch-up decision, the exchange decision and the recovery fence (managers/dsv4_recovery_fence.py). Four members
run the real `_e39_kv_rebuild` on threads with a store fake and a blocking point-to-point fake, and the stopped rank's
log is removed. Every member must park or rebuild byte-exact in bounded time, never hang in a send or a receive.
"""
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from types import SimpleNamespace
from unittest import mock

import torch

sys.dont_write_bytecode = True  # the tree under test is imported by the child process and must stay unwritten
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)

from sglang.srt.managers import dsv4_failover as fo  # noqa: E402
from sglang.srt.managers import dsv4_reform as rf  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402

assert rf.__file__.startswith(RT), rf.__file__
try:
    from sglang.srt.managers import dsv4_recovery_fence as RFN  # noqa: E402
except ImportError:  # a tree without the recovery fence
    RFN = None

SHAPES = [(12, 8), (10, 16), (6, 8)]  # (rows, row bytes) per record
FAMS = ["c4", "swa", "c4"]
TP, MISSING, KEEPER, GEN = 4, 3, 0, 1
# the keeper-refusal log pattern, the victim being rank 3
KEEPER_REFUSAL_RX = re.compile(r"\[E39_KV_GATE\] PARK role=\S+ tag=0: (FileNotFoundError|RuntimeError\(.dsv4_parity: write "
                          r"log \S*rank3 has no valid blob|RuntimeError\(.catch-up has \d+ blobs)")
ENV_CLEAR = ("GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_DIGEST_CTRL", "GHOSTSERVE_DSV4_GATE_ATTRIB",
             "GHOSTSERVE_DSV4_PHASE_MARKS", "GHOSTSERVE_DSV4_PARITY_KEEPERS", "GHOSTSERVE_DSV4_GRAPHS_PREFAULT",
             "GHOSTSERVE_DSV4_GRAPHS_RECOVER", "GHOSTSERVE_DSV4_DP_SPLIT", "GHOSTSERVE_DSV4_COMMIT_BEHIND")


# ============================================================================================================ fakes


class Hb:
    """The coordination store (single-key operations, values round-tripped through JSON like the TCPStore's)."""

    def __init__(self):
        self.d, self.lock = {}, threading.Lock()

    def publish(self, k, v):
        with self.lock:
            self.d[k] = json.dumps(v)

    def get_json(self, k):
        with self.lock:
            v = self.d.get(k)
        return None if v is None else json.loads(v)


class Comm:
    def __init__(self, rank):
        self.rank, self.revoked, self.aborted = rank, False, False


class Net:
    """Point-to-point between the members, with the host semantics of NCCL's lazy connection (see the module text)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.q = {}
        self.sends = self.recvs = 0
        self.revoked_ranks = []
        self.illegal = []  # revoke calls on an aborted handle (a use after free in NCCL)

    @staticmethod
    def _dead(comm, what):
        raise RuntimeError(f"NCCL error: internal error (fake {what} on the revoked communicator of rank {comm.rank})")

    def send(self, comm, t, dst):
        msg = {"t": t.detach().reshape(-1).clone(), "taken": False}
        with self.cv:
            if comm.revoked:
                self._dead(comm, "send")
            self.q.setdefault((comm.rank, int(dst)), deque()).append(msg)
            self.sends += 1
            self.cv.notify_all()
            while not msg["taken"]:
                if comm.revoked:
                    try:
                        self.q[(comm.rank, int(dst))].remove(msg)
                    except ValueError:
                        pass
                    self._dead(comm, "send")
                self.cv.wait(0.005)

    def recv(self, comm, buf, src):
        with self.cv:
            while True:
                if comm.revoked:
                    self._dead(comm, "recv")
                dq = self.q.get((int(src), comm.rank))
                if dq:
                    msg = dq.popleft()
                    if msg["t"].numel() != buf.numel():
                        raise RuntimeError(f"size mismatch: sent {msg['t'].numel()}, receive {buf.numel()}")
                    buf.copy_(msg["t"].view(buf.dtype).reshape(buf.shape))
                    msg["taken"] = True
                    self.recvs += 1
                    self.cv.notify_all()
                    return
                self.cv.wait(0.005)


class Lib:
    """The NCCL library surface the fence uses."""

    def __init__(self, net):
        self.net = net

    def ncclCommRevoke(self, comm, flags=0):
        with self.net.cv:
            if comm.aborted:
                self.net.illegal.append(comm.rank)
                raise AssertionError(f"revoke of rank {comm.rank}'s communicator after its abort")
            comm.revoked = True
            self.net.revoked_ranks.append(comm.rank)
            self.net.cv.notify_all()

    def ncclCommAbort(self, comm):
        comm.aborted = True


class Pyn:
    """A member's pynccl communicator (send, recv, comm, nccl, disabled)."""

    def __init__(self, net, rank):
        self.net, self.comm, self.nccl, self.disabled = net, Comm(rank), Lib(net), False

    def send(self, t, dst):
        if not self.disabled:
            self.net.send(self.comm, t, dst)

    def recv(self, t, src):
        if not self.disabled:
            self.net.recv(self.comm, t, src)


class Ev:
    """torch.cuda.Event: every fake transfer has completed when its host call returned."""

    def record(self, *a, **k):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


class Log:
    """A survivor's own write log (`collect` as ShmLog: raises on a missing epoch). `short` returns one blob fewer
    WITHOUT raising (a lying log, so only the keeper's count check can see it)."""

    def __init__(self, blobs, short=False):
        self.b, self.short = blobs, short

    def collect(self, first, last):
        out = []
        for e in range(int(first), int(last) + 1):
            if e not in self.b:
                raise RuntimeError(f"dsv4_parity: write log fake has no valid blob for epoch {e}")
            out.append(self.b[e])
        return out[:-1] if self.short else out


def cpu_patches(setattr_fn, patch_to=False):
    setattr_fn(torch.cuda, "synchronize", lambda *a, **k: None)
    setattr_fn(torch.cuda, "Event", lambda *a, **k: Ev())
    setattr_fn(torch.cuda, "current_device", lambda: 0)
    setattr_fn(dp, "fold_errors", lambda dev: 0)
    if hasattr(rf, "_e39_cuda_dev"):
        setattr_fn(rf, "_e39_cuda_dev", lambda: torch.device("cpu"))
    if patch_to:  # a tree that builds its device inline: route its tensors to the CPU
        real_to = torch.Tensor.to

        def to(self, *a, **k):
            a = tuple(torch.device("cpu") if isinstance(x, torch.device) and x.type == "cuda" else x for x in a)
            if isinstance(k.get("device"), torch.device) and k["device"].type == "cuda":
                k["device"] = torch.device("cpu")
            return real_to(self, *a, **k)

        setattr_fn(torch.Tensor, "to", to)


def setenv(setenv_fn, delenv_fn, group_mb, ref=True):
    for v in ENV_CLEAR:
        delenv_fn(v)
    setenv_fn("GHOSTSERVE_DSV4_DP_PARITY", "1")
    if ref:
        setenv_fn("GHOSTSERVE_DSV4_PARITY_REF", "1")
    else:
        delenv_fn("GHOSTSERVE_DSV4_PARITY_REF")
    if group_mb:
        setenv_fn("GHOSTSERVE_DSV4_CATCHUP_GROUP_MB", str(group_mb))
    else:
        delenv_fn("GHOSTSERVE_DSV4_CATCHUP_GROUP_MB")


# ============================================================================================================ world


def _rand(g, rows, w):
    t = torch.randint(0, 256, (rows, w), dtype=torch.uint8, generator=g)
    t[0].zero_()  # the dummy row (parity and the gate exclude it)
    return t


def build_world(tmp, p=1, target=3, seed=11, dead_log="ok"):
    """Four ranks' records at the keeper's encode epoch P, the parity image of P, one logged delta blob per epoch per
    rank for P+1..C, the ranks' records at C (the stopped rank's are the reference). dead_log: "ok" a real ShmLog of
    rank 3, "removed", "torn" (one epoch's slot invalid)."""
    os.makedirs(str(tmp), exist_ok=True)
    g = torch.Generator()
    g.manual_seed(seed)
    recs = {r: [_rand(g, n, w) for n, w in SHAPES] for r in range(TP)}
    parity_p = [torch.zeros(n, w, dtype=torch.uint8) for n, w in SHAPES]
    for r in range(TP):
        for j in range(len(SHAPES)):
            parity_p[j] ^= recs[r][j]
    blobs = {r: {} for r in range(TP)}
    for e in range(p + 1, target + 1):
        for r in range(TP):
            j = int(torch.randint(0, len(SHAPES), (1,), generator=g))
            n, w = SHAPES[j]
            rows, _ = torch.sort(torch.randperm(n - 1, generator=g)[:2] + 1)
            new = torch.randint(0, 256, (2, w), dtype=torch.uint8, generator=g)
            delta = recs[r][j][rows] ^ new
            recs[r][j][rows] = new
            blobs[r][e] = dp.pack_deltas([(j, rows.to(torch.int64), delta)], device=torch.device("cpu"))
    parity_c = [torch.zeros(n, w, dtype=torch.uint8) for n, w in SHAPES]
    for r in range(TP):
        for j in range(len(SHAPES)):
            parity_c[j] ^= recs[r][j]
    prefix = os.path.join(str(tmp), f"ghostserve_e39_log_test_rank{MISSING}")
    if dead_log in ("ok", "torn"):
        log = dp.ShmLog(prefix, capacity=1 << 16, slots=16)
        for e in range(p + 1, target + 1):
            b = blobs[MISSING][e]
            off = log.reserve(int(b.numel()))
            log.begin(e, off, int(b.numel())).copy_(b)
            log.commit(e, off, int(b.numel()))
        if dead_log == "torn":
            log.idx[(p + 1) % log.slots, 3] = 0  # the slot of the first catch-up epoch is not valid
    dp.ReferenceImage(os.path.join(str(tmp), f"ref_rank{MISSING}"), SHAPES).write(target, recs[MISSING])
    return SimpleNamespace(p=p, target=target, recs=recs, parity_p=parity_p, parity_c=parity_c, blobs=blobs,
                           prefix=prefix)


def seed_store(hb, world):
    hb.publish(rf._MARKER_KEY, {"epoch": world.target})
    for r in range(TP):
        hb.publish(f"e39_host:{r}", {"host": "node-a", "log_prefix": world.prefix if r == MISSING else f"unused{r}"})


def build_members(world, hb, net, short_tag=None):
    ms = {}
    for r in range(TP):
        if r == MISSING:
            recs = [torch.full((n, w), 0xAB, dtype=torch.uint8) for n, w in SHAPES]  # the spare's pool before
            s = SimpleNamespace(_e37_cp_heartbeat=hb, ps=SimpleNamespace(tp_size=TP, tp_rank=MISSING, gpu_id=MISSING),
                                _e37_manifest=[SimpleNamespace(tensor=t, family=f) for t, f in zip(recs, FAMS)],
                                _e37_role="spare")
            ms[r] = [s, Pyn(net, r), "spare"]
            continue
        recs = [t.clone() for t in world.recs[r]]
        s = SimpleNamespace(_e37_cp_heartbeat=hb, ps=SimpleNamespace(tp_size=TP, tp_rank=r, gpu_id=r),
                            _e37_manifest=[SimpleNamespace(tensor=t, family=f) for t, f in zip(recs, FAMS)],
                            _e39_tape=SimpleNamespace(settle=lambda e: "settled"), _e39_chunk=4,
                            _e39_log=Log(world.blobs[r], short=(r == short_tag)), _e37_role="active")
        if r == KEEPER:
            st = dp.ParityStore(SHAPES)
            st.images = world.parity_p
            st.epoch = world.p
            s._e39_store = st
        ms[r] = [s, Pyn(net, r), "survivor"]
    return ms


def open_fences(ms):
    if not hasattr(rf, "_e39_fence_open"):
        return  # a tree without the fix: its members run unfenced, which is what the hang tests show
    for tag, (s, pyn, role) in ms.items():
        assert rf._e39_fence_open(s, pyn.nccl, pyn.comm, GEN, tag, role) is True
        s._e37_reformed = True  # set by the reform after the grow. The rebuild then requires the open fence


def run_members(ms, bound, only=None, kv=None):
    """Run `_e39_kv_rebuild` of every member (or `only` those) on its own thread; join within `bound` seconds.
    Returns {tag: (outcome, value, seconds)}: returned with its value, raised, or blocked with its innermost frames."""
    kv = kv or rf._e39_kv_rebuild
    res, t0 = {}, time.monotonic()

    def go(tag, s, pyn, role):
        try:
            res[tag] = ("returned", kv(s, pyn, GEN, MISSING, role), round(time.monotonic() - t0, 3))
        except BaseException as e:  # noqa: BLE001
            res[tag] = ("raised", repr(e), round(time.monotonic() - t0, 3))

    ths = {}
    for tag, (s, pyn, role) in ms.items():
        if only is not None and tag not in only:
            continue
        ths[tag] = threading.Thread(target=go, args=(tag, s, pyn, role), daemon=True, name=f"member-{tag}")
        ths[tag].start()
    end = t0 + bound
    for th in ths.values():
        th.join(max(0.0, end - time.monotonic()))
    frames = sys._current_frames()
    for tag, th in ths.items():
        if th.is_alive():
            st = traceback.extract_stack(frames.get(th.ident)) if th.ident in frames else []
            res[tag] = ("blocked", [f.name for f in st if f.name not in ("wait", "_wait_for_tstate_lock")][-5:], None)
    return res, ths


def release(ms, net):
    """Wake anything still blocked (a failed test must not leave threads in the fakes) and close open fences."""
    for s, pyn, _role in ms.values():
        f = getattr(s, "_e39_fence", None)
        if f is not None and RFN is not None and isinstance(f, RFN.RecoveryFence):
            f.close()
    with net.cv:
        for _s, pyn, _role in ms.values():
            pyn.comm.revoked = True
        net.cv.notify_all()


def gate_lines(text):
    return [ln for ln in text.splitlines() if "[E39_KV_GATE] PARK" in ln]


def _parked(s):
    return getattr(s, "_e37_parked_reason", None)


def _setup(monkeypatch, tmp_path, group_mb, dead_log="ok", short_tag=None, ref=True):
    setenv(monkeypatch.setenv, lambda v: monkeypatch.delenv(v, raising=False), group_mb, ref=ref)
    # a tree without `_e39_cuda_dev` builds its CUDA device inline: route its tensors to the CPU
    cpu_patches(monkeypatch.setattr, patch_to=not hasattr(rf, "_e39_cuda_dev"))
    monkeypatch.setattr(fo, "_e39_ref_prefix", lambda rank: os.path.join(str(tmp_path), f"ref_rank{int(rank)}"))
    world = build_world(tmp_path, dead_log=dead_log)
    hb, net = Hb(), Net()
    seed_store(hb, world)
    ms = build_members(world, hb, net, short_tag=short_tag)
    return world, hb, net, ms


def _need_fence():
    import pytest

    if RFN is None or not hasattr(rf, "_e39_fence_open"):
        pytest.fail(f"the tree under test ({RT}) has no recovery fence")


# ============================================================================================================ the hang reproduction


def _child_report(tree, group_mb, bound):
    """Run this file as a script in a child process against `tree` and return its JSON report."""
    env = dict(os.environ, E39_RT=tree, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--hang", str(group_mb), str(bound)], env=env,
                         capture_output=True, text=True, timeout=bound + 120)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("REPORT ")]
    assert line, f"no report from the child (rc {out.returncode}):\n{out.stdout[-3000:]}\n{out.stderr[-3000:]}"
    return json.loads(line[-1][len("REPORT "):])


def _hang_child(group_mb, bound):
    """The child process: the hang reproduction against the tree on E39_RT, the same fakes, report and exit (blocked daemon threads
    are left behind and end with the process)."""
    import tempfile

    tmp = tempfile.mkdtemp(prefix="e39_hang_")
    setenv(os.environ.__setitem__, lambda v: os.environ.pop(v, None), group_mb)
    cpu_patches(setattr, patch_to=True)
    fo._e39_ref_prefix = lambda rank: os.path.join(tmp, f"ref_rank{int(rank)}")
    lines = []

    class H(logging.Handler):
        def emit(self, rec):
            lines.append(rec.getMessage())

    logging.getLogger().addHandler(H())
    logging.getLogger().setLevel(logging.INFO)
    world = build_world(tmp, dead_log="removed")
    hb, net = Hb(), Net()
    seed_store(hb, world)
    ms = build_members(world, hb, net)
    fenced = hasattr(rf, "_e39_fence_open")
    if fenced:
        open_fences(ms)
    res, _ths = run_members(ms, bound)
    rep = {"tree": RT, "fenced": fenced, "result": {str(k): v for k, v in res.items()},
           "parked": {str(t): _parked(m[0]) for t, m in ms.items()}, "gate_lines": gate_lines("\n".join(lines)),
           "sends": net.sends, "recvs": net.recvs}
    sys.stdout.write("REPORT " + json.dumps(rep) + "\n")
    sys.stdout.flush()
    os._exit(0)


import pytest  # noqa: E402


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_hang_fixed_every_member_parks_in_the_child_harness(group_mb):
    """The child harness against the tree under test: every member parks within the bound."""
    _need_fence()
    rep = _child_report(RT, group_mb, bound=20.0)
    assert rep["fenced"] is True
    for t in ("0", "1", "2", "3"):
        assert rep["result"][t][0] == "returned" and rep["result"][t][1] is False, (t, rep["result"][t])
        assert rep["parked"][t], t
    assert rep["sends"] == 0 and rep["recvs"] == 0, "nobody sent: the refusal came before the first send"


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_hang_fixed_every_member_parks_with_the_keepers_reason(monkeypatch, tmp_path, caplog, group_mb):
    world, hb, net, ms = _setup(monkeypatch, tmp_path, group_mb, dead_log="removed")
    caplog.set_level(logging.INFO)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
        still_open = [t for t in range(TP) if getattr(ms[t][0], "_e39_fence", None) is not None]
    finally:
        release(ms, net)
    for t in range(TP):
        assert res[t][0] == "returned" and res[t][1] is False, (t, res[t])
        assert res[t][2] < 5.0, f"tp{t} parked after {res[t][2]} s"
    assert still_open == [], "every member's window ended with its park"
    reasons = {t: _parked(ms[t][0]) for t in range(TP)}
    assert "FileNotFoundError" in reasons[0]
    for t in (1, 2):
        assert "catch-up refused by the keeper: tp0: FileNotFoundError" in reasons[t], reasons[t]
    assert "FileNotFoundError" in reasons[MISSING] and "exchange decision" in reasons[MISSING], reasons[MISSING]
    assert net.sends == 0 and net.recvs == 0, "no member sent anything"
    dec = hb.get_json(f"e39_catchup:{GEN}:decision")
    assert dec["go"] is False and dec["why"].startswith("tp0: FileNotFoundError")
    # the expected outcome: the keeper's refusal on tag 0, a KV gate PARK and an engine park on every member
    lines = gate_lines(caplog.text)
    first0 = [ln for ln in lines if "tag=0:" in ln][0]
    assert KEEPER_REFUSAL_RX.search(first0), first0
    for t in range(TP):
        assert any(f"tag={t}" in ln for ln in lines), (t, lines)
    assert caplog.text.count("[E37_PARK] engine parked fail-closed") == TP
    assert hb.get_json(f"{RFN.K_PARK}:{GEN}") is not None and net.illegal == []


# ============================================================================================================ go path


def _go(monkeypatch, tmp_path, group_mb, fenced):
    world, hb, net, ms = _setup(monkeypatch, tmp_path, group_mb)
    try:
        if fenced:
            open_fences(ms)
        res, _ = run_members(ms, bound=30.0)
        for t in range(TP):
            res[t] = res[t] + (getattr(ms[t][0], "_e39_fence", None) is None,)  # the window ended (before release)
    finally:
        release(ms, net)
    return world, hb, net, ms, res


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_go_path_rebuilds_byte_perfect_and_matches_the_unfenced_order(monkeypatch, tmp_path, caplog, group_mb):
    """The go path: every member passes the gate, the spare's records are the stopped rank's at C byte for byte, the
    keeper's image is the parity of C, and the catch-up result (keeper image, spare pool, the rebuild lines) equals
    the unfenced order on the same world."""
    _need_fence()
    caplog.set_level(logging.INFO)
    world, hb, net, ms, res = _go(monkeypatch, tmp_path, group_mb, fenced=True)
    for t in range(TP):
        assert res[t][0] == "returned" and res[t][1] is True, (t, res[t])
        assert _parked(ms[t][0]) is None
        assert res[t][3] is True, "the window closed at the gate pass"
    spare = [r.tensor for r in ms[MISSING][0]._e37_manifest]
    assert all(torch.equal(a, b) for a, b in zip(spare, world.recs[MISSING]))
    keeper_img = ms[KEEPER][0]._e39_store.images
    assert all(torch.equal(a, b) for a, b in zip(keeper_img, world.parity_c))
    assert ms[KEEPER][0]._e39_store.epoch == world.target
    assert hb.get_json(f"e39_catchup:{GEN}:decision") == {"gen": GEN, "go": True}
    assert hb.get_json(f"e39_exchange:{GEN}:decision") == {"gen": GEN, "go": True}
    assert hb.get_json(f"{RFN.K_PARK}:{GEN}") is None and net.revoked_ranks == []
    fenced_lines = sorted(ln for ln in caplog.text.splitlines() if "[E39_REBUILD] tag=" in ln)
    want = (world.target - world.p) * TP
    assert any(f"parity=folded {want} blobs, parity {world.p} -> {world.target}" in ln for ln in fenced_lines)
    # the same world through the unfenced order
    caplog.clear()
    world2, hb2, net2, ms2, res2 = _go(monkeypatch, tmp_path / "unfenced", group_mb, fenced=False)
    assert all(res2[t][0] == "returned" and res2[t][1] is True for t in range(TP)), res2
    spare2 = [r.tensor for r in ms2[MISSING][0]._e37_manifest]
    assert all(torch.equal(a, b) for a, b in zip(spare2, spare))
    assert all(torch.equal(a, b) for a, b in zip(ms2[KEEPER][0]._e39_store.images, keeper_img))
    assert sorted(ln for ln in caplog.text.splitlines() if "[E39_REBUILD] tag=" in ln) == fenced_lines
    assert hb2.get_json(f"e39_catchup:{GEN}:decision") is None, "the unfenced order publishes no decision"


def test_catchup_results_equal_a_direct_fold(monkeypatch, tmp_path):
    """The keeper's image after the fenced catch-up equals a direct fold of every rank's blobs (the direct fold check)."""
    _need_fence()
    world, hb, net, ms, res = _go(monkeypatch, tmp_path, 256, fenced=True)
    ref = dp.ParityStore(SHAPES)
    ref.images = world.parity_p
    ref.absorb(world.target, [world.blobs[r][e] for r in range(TP) for e in range(world.p + 1, world.target + 1)])
    assert all(torch.equal(a, b) for a, b in zip(ms[KEEPER][0]._e39_store.images, ref.images))


# ============================================================================================================ refuse


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_refuse_torn_dead_log_parks_everyone_before_any_send(monkeypatch, tmp_path, caplog, group_mb):
    """The stopped rank's log has an invalid slot: the keeper's own read refuses (the second keeper-refusal pattern)."""
    world, hb, net, ms = _setup(monkeypatch, tmp_path, group_mb, dead_log="torn")
    caplog.set_level(logging.INFO)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    first0 = [ln for ln in gate_lines(caplog.text) if "tag=0:" in ln][0]
    assert KEEPER_REFUSAL_RX.search(first0) and "has no valid blob" in first0, first0
    for t in (1, 2):
        assert "catch-up refused by the keeper: tp0: RuntimeError('dsv4_parity: write log" in _parked(ms[t][0])


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_refuse_count_mismatch_parks_everyone_before_any_send(monkeypatch, tmp_path, caplog, group_mb):
    """A survivor's log returns one blob fewer without raising: the keeper's count check, made BEFORE any send
    (an older build made it after the transfer), refuses."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, group_mb, short_tag=2)
    caplog.set_level(logging.INFO)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    want = (world.target - world.p) * TP
    first0 = [ln for ln in gate_lines(caplog.text) if "tag=0:" in ln][0]
    assert f"catch-up has {want - 1} blobs, needs {want}" in first0 and KEEPER_REFUSAL_RX.search(first0), first0
    for t in (1, 2, MISSING):
        assert f"catch-up has {want - 1} blobs" in _parked(ms[t][0]), (t, _parked(ms[t][0]))


def test_refuse_group_size_disagreement(monkeypatch, tmp_path):
    """A survivor publishing another group size is refused before any send."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)

    def lying_publish(orig):
        def publish(k, v):
            if k == f"e39_catchup:{GEN}:2":
                v = dict(v, group_bytes=1 << 20)
            return orig(k, v)
        return publish

    monkeypatch.setattr(hb, "publish", lying_publish(hb.publish))
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    assert "catch-up group size of tp2 is 1048576" in _parked(ms[KEEPER][0])


# ============================================================================================================ timeout


def test_timeout_without_a_decision_parks_every_member(monkeypatch, tmp_path):
    """The keeper never decides (stuck before its decision): the survivors' bounded decision wait ends in a park,
    the spare follows on their park records, and the stuck keeper parks once its fence trips on them."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    monkeypatch.setattr(rf, "_E39_DECISION_S", 0.6)
    keeper_s = ms[KEEPER][0]

    def stuck(*a, **k):
        f = rf._e39_fence_of(keeper_s)
        while f is not None and f.tripped is None:
            time.sleep(0.01)
        raise RuntimeError("the keeper was stuck before its decision")

    monkeypatch.setattr(rf, "_e39_catchup_decide", stuck)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    for t in (1, 2):
        assert "catch-up decision: nothing within" in _parked(ms[t][0]), _parked(ms[t][0])
    assert "parked" in _parked(ms[MISSING][0]) or "failed" in _parked(ms[MISSING][0])
    assert "stuck" in _parked(keeper_s)


def test_fence_bound_ends_a_member_blocked_in_nccl(monkeypatch, tmp_path, caplog):
    """No member parks and no decision is missing, yet one member is blocked in an NCCL call (the spare's receive,
    after a go that no survivor follows): the fence's bound trips, publishes the park and revokes, the blocked call
    raises and the member parks."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    monkeypatch.setattr(RFN, "FENCE_S", 1.0)
    hb.publish(f"e39_exchange:{GEN}:decision", {"gen": GEN, "go": True})  # a go no survivor follows
    caplog.set_level(logging.INFO)
    try:
        open_fences({MISSING: ms[MISSING]})
        res, _ = run_members(ms, bound=10.0, only={MISSING})
    finally:
        release(ms, net)
    assert res[MISSING][0] == "returned" and res[MISSING][1] is False, res
    assert 0.9 <= res[MISSING][2] < 5.0
    assert net.revoked_ranks[:1] == [MISSING]
    rec = hb.get_json(f"{RFN.K_PARK}:{GEN}")
    assert rec["tag"] == MISSING and "bound of 1 s passed" in rec["why"]
    assert any("tag=3:" in ln and "NCCL error" in ln for ln in gate_lines(caplog.text))


# ============================================================================================================ abort


@pytest.mark.parametrize("group_mb", [256, 0], ids=["grouped_256MB", "ungrouped"])
def test_abort_on_park_wakes_members_already_sending(monkeypatch, tmp_path, caplog, group_mb):
    """Defence in depth (a failure after the go): the keeper's first catch-up receive raises, so it parks while ranks
    1 and 2 are ALREADY blocked in their sends to it. The keeper's park record makes their fences revoke their own
    communicators, the blocked sends raise, and they park (the park reason names the keeper's park)."""
    world, hb, net, ms = _setup(monkeypatch, tmp_path, group_mb)
    kpyn = ms[KEEPER][1]

    def failing_recv(t, src):
        deadline = time.monotonic() + 5.0
        while net.sends < 2 and time.monotonic() < deadline:  # both survivors are inside their sends
            time.sleep(0.005)
        raise RuntimeError("NCCL error: unhandled system error (fake, the keeper's first catch-up receive)")

    kpyn.recv = failing_recv
    caplog.set_level(logging.INFO)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 2 and net.recvs == 0, "both survivors were sending when the keeper parked"
    assert {0, 1, 2} <= set(net.revoked_ranks) and net.illegal == [], net.revoked_ranks
    for t in (1, 2):
        # the first park record a survivor's fence read is the keeper's or the spare's (which names the keeper's)
        why = _parked(ms[t][0])
        assert "(recovery fence: tp" in why and "unhandled system error" in why, why
        assert "revoked communicator" in why
    assert "unhandled system error" in _parked(ms[KEEPER][0])
    assert sum(1 for ln in caplog.text.splitlines() if "[E39_FENCE] tripped" in ln) >= 2


def test_abort_on_park_in_the_exchange(monkeypatch, tmp_path, caplog):
    """A survivor fails inside the exchange after the go (its third send raises): the spare, blocked in its receive
    from that survivor, is woken by its fence and parks. Every member parks within the bound."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    p1 = ms[1][1]
    real_send, calls = p1.send, {"n": 0}

    def send(t, dst):
        if int(dst) == MISSING:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("NCCL error: unhandled cuda error (fake, survivor 1 in the exchange)")
        return real_send(t, dst)

    p1.send = send
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert "unhandled cuda error" in _parked(ms[1][0])
    assert all(res[t][2] < 5.0 for t in range(TP)), res


# ============================================================================================================ fence


class _S(SimpleNamespace):
    pass


def _fence(hb, tag=1, role="survivor", nccl=None, bound=None):
    s = _S(_e37_cp_heartbeat=hb, ps=SimpleNamespace(tp_rank=tag))
    f = RFN.RecoveryFence(s, hb, GEN, tag, role, nccl, deadline_s=bound)
    s._e39_fence = f
    return s, f


def test_fence_local_park_publishes_first_revokes_and_closes():
    _need_fence()
    hb, net = Hb(), Net()
    c1, c2 = Comm(1), Comm(1)
    s, f = _fence(hb, nccl=Lib(net))
    f.add(c1)
    f.add(c2)
    f.add(c1)
    f.start()
    f.local_park("why not")
    assert c1.revoked and c2.revoked and net.revoked_ranks == [1, 1]
    rec = hb.get_json(f"{RFN.K_PARK}:{GEN}")
    assert rec["tag"] == 1 and rec["role"] == "survivor" and rec["why"] == "why not"
    assert f.closed and s._e39_fence is None
    f.local_park("again")  # idempotent
    assert net.revoked_ranks == [1, 1] and hb.get_json(f"{RFN.K_PARK}:{GEN}")["why"] == "why not"


def test_fence_monitor_revokes_on_a_peer_park_and_ignores_its_own_record():
    _need_fence()
    hb, net = Hb(), Net()
    c = Comm(2)
    s, f = _fence(hb, tag=2, nccl=Lib(net))
    f.add(c)
    f.start()
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 2, "role": "survivor", "why": "mine"})
    time.sleep(0.2)
    assert not c.revoked and f.tripped is None
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN + 1, "tag": 0, "role": "survivor", "why": "another generation"})
    time.sleep(0.2)
    assert not c.revoked and f.tripped is None
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 0, "role": "survivor", "why": "FileNotFoundError"})
    deadline = time.monotonic() + 3.0
    while not c.revoked and time.monotonic() < deadline:
        time.sleep(0.01)
    assert c.revoked and "tp0 (survivor) parked: FileNotFoundError" in f.tripped
    assert f.peer_tripped() == f.tripped
    with pytest.raises(RFN.RecoveryRefused, match="tp0 .survivor. parked"):
        f.check("a wait")
    assert f.close() == f.tripped  # a tripped fence never lets the gate pass


def test_fence_monitor_publishes_a_park_through_another_path():
    """A park that does not reach local_park (the park loop's own _e37_park after an exception) is published by the
    monitor, which revokes and ends the window."""
    _need_fence()
    hb, net = Hb(), Net()
    c = Comm(3)
    s, f = _fence(hb, tag=3, role="spare", nccl=Lib(net))
    f.add(c)
    f.start()
    time.sleep(0.1)
    fo._e37_park(s, "spare grow raised: RuntimeError('x')")
    deadline = time.monotonic() + 3.0
    while not c.revoked and time.monotonic() < deadline:
        time.sleep(0.01)
    rec = hb.get_json(f"{RFN.K_PARK}:{GEN}")
    assert c.revoked and rec["tag"] == 3 and "spare grow raised" in rec["why"]
    time.sleep(0.1)
    assert f.closed and s._e39_fence is None and f.peer_tripped() is None


def test_fence_forget_before_abort_is_never_revoked():
    _need_fence()
    hb, net = Hb(), Net()
    lib = Lib(net)
    grown, ordered = Comm(1), Comm(1)
    s, f = _fence(hb, nccl=lib)
    f.add(grown)
    f.add(ordered)
    f.forget(grown)
    lib.ncclCommAbort(grown)
    f.local_park("later park")  # a revoke of the aborted handle would be recorded as illegal by the fake
    assert ordered.revoked and not grown.revoked and net.illegal == []


def test_fence_close_without_a_trip_and_the_monitor_stops():
    _need_fence()
    hb = Hb()
    s, f = _fence(hb, nccl=Lib(Net()))
    f.start()
    th = f._thread
    assert f.close() is None and f.closed and s._e39_fence is None
    th.join(2.0)
    assert not th.is_alive()
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 0, "role": "survivor", "why": "late"})
    time.sleep(0.1)
    assert f.tripped is None, "a closed fence never trips"


def test_fence_bound_trips_publishes_and_revokes():
    _need_fence()
    hb, net = Hb(), Net()
    c = Comm(1)
    s, f = _fence(hb, nccl=Lib(net), bound=0.3)
    f.add(c)
    f.start()
    deadline = time.monotonic() + 3.0
    while not c.revoked and time.monotonic() < deadline:
        time.sleep(0.01)
    assert c.revoked and "bound of 0 s passed" in f.tripped
    assert hb.get_json(f"{RFN.K_PARK}:{GEN}")["tag"] == 1
    assert f.peer_tripped() is None, "this member's own bound is not another member's park"
    with pytest.raises(RFN.RecoveryRefused):
        f.check("a wait")


def test_park_hook_acts_only_on_an_open_recovery_fence(monkeypatch):
    _need_fence()
    calls = []
    monkeypatch.setattr(fo, "_e37_park", lambda s, why: calls.append(why))
    rf._park(SimpleNamespace(), "plain")  # no attribute
    m = mock.MagicMock()
    rf._park(m, "mock")  # an auto-attribute is not a fence
    assert calls == ["plain", "mock"] and not m._e39_fence.local_park.called
    hb = Hb()
    s, f = _fence(hb, nccl=Lib(Net()))
    rf._park(s, "inside")
    assert calls[-1] == "inside" and f.closed and hb.get_json(f"{RFN.K_PARK}:{GEN}")["why"] == "inside"
    rf._park(s, "after")  # closed: nothing more is published
    assert hb.get_json(f"{RFN.K_PARK}:{GEN}")["why"] == "inside"


def test_fence_open_is_a_noop_off_the_parity_posture(monkeypatch):
    _need_fence()
    monkeypatch.delenv("GHOSTSERVE_DSV4_DP_PARITY", raising=False)
    s = SimpleNamespace(_e37_cp_heartbeat=Hb())
    assert rf._e39_fence_open(s, Lib(Net()), Comm(0), GEN, 0, "survivor") is True
    assert not hasattr(s, "_e39_fence")
    rf._e39_fence_add(s, Comm(0))
    rf._e39_fence_forget(s, Comm(0))


def test_rebuild_after_a_reform_without_an_open_fence_parks(monkeypatch, tmp_path):
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    s = ms[1][0]
    s._e37_reformed = True
    assert rf._e39_kv_rebuild(s, ms[1][1], GEN, MISSING, "survivor") is False
    assert "no open recovery fence after the reform" in _parked(s)
    assert net.sends == 0


def test_fenced_wait_reads_refusals_failures_and_bounds():
    _need_fence()
    hb = Hb()
    s, f = _fence(hb, nccl=Lib(Net()))
    hb.publish("k", {"gen": GEN, "v": 1})
    assert rf._e39_fenced_wait(hb, f, GEN, "k", 1.0, "w")["v"] == 1
    hb.publish("dec", {"gen": GEN, "go": False, "why": "tp0: X"})
    with pytest.raises(RFN.RecoveryRefused, match="refused by the keeper: tp0: X"):
        rf._e39_fenced_wait(hb, f, GEN, "missing", 1.0, "w", refusal_key="dec")
    hb.publish("fail", {"gen": GEN, "why": "tp2: Y"})
    with pytest.raises(RFN.RecoveryRefused, match=r"a member failed \(tp2: Y\)"):
        rf._e39_fenced_wait(hb, f, GEN, "missing", 1.0, "w", fail_keys=("fail",))
    t0 = time.monotonic()
    with pytest.raises(RFN.RecoveryRefused, match="nothing within"):
        rf._e39_fenced_wait(hb, f, GEN, "missing", 0.2, "w")
    assert time.monotonic() - t0 < 1.0
    hb.publish("old", {"gen": GEN - 1})
    with pytest.raises(RFN.RecoveryRefused):
        rf._e39_fenced_wait(hb, f, GEN, "old", 0.1, "w")  # another generation's value is not this one


# ============================================================================================================ bounds and the go guard


def _seed_lengths(hb, tags=(1, 2), n=1, group_bytes=None):
    for t in tags:
        rec = {"gen": GEN, "lens": [8] * n}
        if group_bytes is not None:
            rec["group_bytes"] = group_bytes
        hb.publish(f"e39_catchup:{GEN}:{t}", rec)


class _SlowLog(Log):
    """The keeper's own write log whose collection takes `delay` seconds (its decision comes late)."""

    def __init__(self, blobs, delay):
        super().__init__(blobs)
        self.delay = delay

    def collect(self, first, last):
        time.sleep(self.delay)
        return super().collect(first, last)


def test_keeper_bound_starts_at_the_p_publish_so_a_late_go_is_refused(monkeypatch, tmp_path):
    """The keeper's bound is t_p + _E39_LENS_S where t_p is its P publish. A keeper whose own collection
    outlasts that bound refuses instead of publishing a go a waiting survivor may already have given up on (a
    bound measured from the decision's start would publish that go). Every member parks before any send."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    monkeypatch.setattr(rf, "_E39_LENS_S", 0.4)
    ms[KEEPER][0]._e39_log = _SlowLog(world.blobs[KEEPER], 0.8)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    d = hb.get_json(f"e39_catchup:{GEN}:decision")
    assert d["go"] is False and ("bound passed" in d["why"] or "nothing within 0 s" in d["why"]), d
    for t in (1, 2):
        assert "catch-up refused by the keeper" in _parked(ms[t][0]) or "parked" in _parked(ms[t][0])


def test_keeper_refuses_a_go_near_the_end_of_its_fence_window(monkeypatch, tmp_path):
    """With less than _E39_GO_MARGIN_S of the fence window left the keeper refuses the catch-up go (a
    follower's fence window ends about when the keeper's does), and every member parks before any send."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 0)
    monkeypatch.setattr(RFN, "FENCE_S", 20.0)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=20.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is False for t in range(TP)), res
    assert net.sends == 0
    d = hb.get_json(f"e39_catchup:{GEN}:decision")
    assert d["go"] is False and "of the fence window left" in d["why"], d


def test_go_guard_direct_catchup_and_exchange():
    """The two keeper go publishes, called directly: a passed t_p bound and a short fence window refuse
    (the exchange publishes its refusal), a fresh bound with a full window publishes go."""
    _need_fence()
    hb = Hb()
    _seed_lengths(hb)
    s, f = _fence(hb, tag=0, nccl=Lib(Net()))
    with pytest.raises(RFN.RecoveryRefused, match="keeper's bound passed"):
        rf._e39_catchup_decide(hb, f, GEN, 0, 3, 4, 0, 1, 2, 0, t_p=time.monotonic() - rf._E39_LENS_S - 1.0)
    assert hb.get_json(f"e39_catchup:{GEN}:decision") is None
    rf._e39_catchup_decide(hb, f, GEN, 0, 3, 4, 0, 1, 2, 0, t_p=time.monotonic())
    assert hb.get_json(f"e39_catchup:{GEN}:decision") == {"gen": GEN, "go": True}
    hb2 = Hb()
    _seed_lengths(hb2)
    _s2, f2 = _fence(hb2, tag=0, nccl=Lib(Net()), bound=20.0)
    with pytest.raises(RFN.RecoveryRefused, match="of the fence window left"):
        rf._e39_catchup_decide(hb2, f2, GEN, 0, 3, 4, 0, 1, 2, 0, t_p=time.monotonic())
    # the exchange: every member ready, the keeper's window short -> one refusal, no go
    hb3 = Hb()
    for r in (1, 2, 3):
        hb3.publish(f"e39_exchange:{GEN}:ready:{r}", {"gen": GEN})
    _s3, f3 = _fence(hb3, tag=0, nccl=Lib(Net()), bound=20.0)
    with pytest.raises(RFN.RecoveryRefused, match="of the fence window left"):
        rf._e39_exchange_fence(SimpleNamespace(), hb3, f3, GEN, 0, "survivor", 0, TP)
    d = hb3.get_json(f"e39_exchange:{GEN}:decision")
    assert d["go"] is False and "of the fence window left" in d["why"]
    # the exchange keeper's own bound passed (zero readiness bound) -> refusal
    hb4 = Hb()
    for r in (1, 2, 3):
        hb4.publish(f"e39_exchange:{GEN}:ready:{r}", {"gen": GEN})
    _s4, f4 = _fence(hb4, tag=0, nccl=Lib(Net()))
    with mock.patch.object(rf, "_E39_XREADY_S", -1.0):
        with pytest.raises(RFN.RecoveryRefused):
            rf._e39_exchange_fence(SimpleNamespace(), hb4, f4, GEN, 0, "survivor", 0, TP)
    assert hb4.get_json(f"e39_exchange:{GEN}:decision")["go"] is False


def test_no_go_is_published_or_accepted_after_a_peer_park():
    """Hang case 1 (probe_go_after_park): a peer's park record already visible stops the keeper's catch-up and
    exchange go publishes, and a non-keeper's acceptance of an exchange go."""
    _need_fence()
    hb = Hb()
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 3, "role": "spare", "why": "spare parked"})
    _seed_lengths(hb)
    _s, f = _fence(hb, tag=0, nccl=Lib(Net()))
    with pytest.raises(RFN.RecoveryRefused, match="catch-up decision: tp3 .spare. parked"):
        rf._e39_catchup_decide(hb, f, GEN, 0, 3, 4, 0, 1, 2, 0, t_p=time.monotonic())
    assert hb.get_json(f"e39_catchup:{GEN}:decision") is None
    for r in (1, 2, 3):
        hb.publish(f"e39_exchange:{GEN}:ready:{r}", {"gen": GEN})
    with pytest.raises(RFN.RecoveryRefused, match="exchange decision: tp3 .spare. parked"):
        rf._e39_exchange_fence(SimpleNamespace(), hb, f, GEN, 0, "survivor", 0, TP)
    assert hb.get_json(f"e39_exchange:{GEN}:decision")["go"] is False
    hb2 = Hb()
    hb2.publish(f"e39_exchange:{GEN}:decision", {"gen": GEN, "go": True})
    hb2.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 2, "role": "survivor", "why": "tp2 parked"})
    _s1, f1 = _fence(hb2, tag=1, nccl=Lib(Net()))
    with pytest.raises(RFN.RecoveryRefused, match="exchange go: tp2 .survivor. parked"):
        rf._e39_exchange_fence(SimpleNamespace(), hb2, f1, GEN, 1, "survivor", 0, TP)


def test_a_catchup_go_is_not_accepted_after_a_peer_park(monkeypatch, tmp_path):
    """Hang case 1: a survivor that finds a catch-up go AND a peer's park record refuses at the acceptance
    ('catch-up go') instead of entering its sends."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    s, pyn, _role = ms[1]
    hb.publish(f"e39_catchup:{GEN}:p", {"gen": GEN, "p": world.p})
    hb.publish(f"e39_catchup:{GEN}:decision", {"gen": GEN, "go": True})
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 2, "role": "survivor", "why": "tp2 parked first"})
    try:
        open_fences({1: ms[1]})
        with pytest.raises(RFN.RecoveryRefused, match="catch-up go: tp2 .survivor. parked"):
            rf._e39_log_catchup(s, pyn, GEN, MISSING, world.target, 1)
    finally:
        release(ms, net)
    assert net.sends == 0


def test_group_size_is_checked_when_the_keeper_does_not_group():
    """Hang case 3: an ungrouped keeper (cap 0) refuses a survivor that groups (and a grouped keeper one that does
    not publish its group size)."""
    _need_fence()
    hb = Hb()
    _seed_lengths(hb, group_bytes=256 << 20)
    _s, f = _fence(hb, tag=0, nccl=Lib(Net()))
    with pytest.raises(RuntimeError, match="catch-up group size of tp1 is 268435456, the keeper's is 0"):
        rf._e39_catchup_decide(hb, f, GEN, 0, 3, 4, 0, 1, 2, 0, t_p=time.monotonic())
    hb2 = Hb()
    _seed_lengths(hb2)
    _s2, f2 = _fence(hb2, tag=0, nccl=Lib(Net()))
    with pytest.raises(RuntimeError, match="catch-up group size of tp1 is None"):
        rf._e39_catchup_decide(hb2, f2, GEN, 0, 3, 4, 0, 1, 2, 256 << 20, t_p=time.monotonic())


def test_close_reads_a_park_record_of_the_last_poll_and_the_bound():
    """Hang case 2 (probe_close_race): a peer park published after the monitor's last poll still fails the gate at
    close, and so does a bound that passed since it."""
    _need_fence()
    hb = Hb()
    _s, f = _fence(hb, tag=3, role="spare", nccl=Lib(Net()))  # no monitor: the park lands after its last poll
    hb.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 0, "role": "survivor", "why": "keeper parked"})
    why = f.close()
    assert why is not None and "tp0 (survivor) parked: keeper parked" in why and f.peer_tripped() == why
    hb2 = Hb()
    _s2, f2 = _fence(hb2, tag=1, nccl=Lib(Net()), bound=0.001)
    time.sleep(0.01)
    assert "bound of 0 s passed" in (f2.close() or "")
    hb3 = Hb()
    _s3, f3 = _fence(hb3, tag=1, nccl=Lib(Net()))
    hb3.publish(f"{RFN.K_PARK}:{GEN}", {"gen": GEN, "tag": 1, "role": "survivor", "why": "own record"})
    assert f3.close() is None, "this member's own record is not a peer park"


class _BlockingHb(Hb):
    """A store whose reads block until released (a stalled TCPStore). Writes do not block."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.reads = 0

    def get_json(self, k):
        self.reads += 1
        self.gate.wait()
        return super().get_json(k)


def test_fence_bound_trips_before_a_stalled_store_read():
    """The monitor checks the bound before it reads the park record, so a store read that blocks does not
    hold back a bound that has passed (a monitor that read first would stay blocked)."""
    _need_fence()
    hb, net = _BlockingHb(), Net()
    c = Comm(1)
    s, f = _fence(hb, nccl=Lib(net), bound=0.001)
    f.add(c)
    try:
        f.start()
        deadline = time.monotonic() + 3.0
        while not c.revoked and time.monotonic() < deadline:
            time.sleep(0.01)
        assert c.revoked and "bound of 0 s passed" in (f.tripped or "")
        assert hb.reads == 0, "the bound tripped before any store read"
        assert json.loads(hb.d[f"{RFN.K_PARK}:{GEN}"])["tag"] == 1
    finally:
        hb.gate.set()
    f._thread.join(2.0)
    assert not f._thread.is_alive()


class _EvUntil:
    """A torch.cuda.Event that stays incomplete until `done()` holds (a queued transfer blocked on a peer)."""

    def __init__(self, done):
        self.done = done

    def record(self, *a, **k):
        pass

    def query(self):
        return bool(self.done())

    def synchronize(self):
        pass


def _publish_later(hb, key, rec, delay=0.1):
    th = threading.Thread(target=lambda: (time.sleep(delay), hb.publish(key, rec)), daemon=True)
    th.start()
    return th


def test_wait_stream_and_bounded_waiter_end_on_a_park_record(monkeypatch):
    """The K_PARK branches of _e39_wait_stream and _e39_bounded_waiter. The transfer stays incomplete until
    the communicator is revoked. Another member's park record ends both waits at once. A revoke (the transfer
    ends) returns normally."""
    _need_fence()
    hb, comm = Hb(), Comm(1)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: _EvUntil(lambda: comm.revoked))
    park = {"gen": GEN, "tag": 2, "role": "survivor", "why": "tp2 parked in the window"}
    _publish_later(hb, f"{RFN.K_PARK}:{GEN}", park)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=r"catch-up send of tp1: a member failed \(tp2 parked in the window\)"):
        rf._e39_wait_stream(hb, GEN, "catch-up send of tp1", timeout=10.0)
    assert time.monotonic() - t0 < 2.0
    hb2 = Hb()
    _publish_later(hb2, f"{RFN.K_PARK}:{GEN}", park)
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="parity rebuild exchange: a member failed"):
        rf._e39_bounded_waiter(hb2, GEN, [f"e39_catchup:{GEN}:fail", f"{RFN.K_PARK}:{GEN}"],
                               "parity rebuild exchange", timeout=10.0)()
    assert time.monotonic() - t0 < 2.0
    # another generation's record does not end the wait. The bound does
    hb3 = Hb()
    hb3.publish(f"{RFN.K_PARK}:{GEN}", dict(park, gen=GEN + 1))
    with pytest.raises(RuntimeError, match="not complete within"):
        rf._e39_bounded_waiter(hb3, GEN, [f"{RFN.K_PARK}:{GEN}"], "w", timeout=0.2)()
    # the revoke completes the transfer: both waits return
    comm.revoked = True
    rf._e39_wait_stream(Hb(), GEN, "w", timeout=1.0)
    rf._e39_bounded_waiter(Hb(), GEN, [f"{RFN.K_PARK}:{GEN}"], "w", timeout=1.0)()


def test_reader_is_not_the_keeper(monkeypatch, tmp_path):
    """The keeper (rank 0) is on another node than the stopped rank, so the lowest surviving rank on the
    stopped rank's node (rank 1) reads its log. The go path still rebuilds byte-perfect."""
    _need_fence()
    world, hb, net, ms = _setup(monkeypatch, tmp_path, 256)
    for r in range(TP):
        hb.publish(f"e39_host:{r}", {"host": "node-a" if r == KEEPER else "node-b",
                                     "log_prefix": world.prefix if r == MISSING else f"unused{r}"})
    calls = []
    real = dp.ShmLog

    def spy(prefix, *a, **k):
        calls.append((threading.current_thread().name, prefix))
        return real(prefix, *a, **k)

    monkeypatch.setattr(dp, "ShmLog", spy)
    try:
        open_fences(ms)
        res, _ = run_members(ms, bound=30.0)
    finally:
        release(ms, net)
    assert all(res[t][0] == "returned" and res[t][1] is True for t in range(TP)), res
    assert [n for n, pf in calls if pf == world.prefix] == ["member-1"], calls
    spare = [r.tensor for r in ms[MISSING][0]._e37_manifest]
    assert all(torch.equal(a, b) for a, b in zip(spare, world.recs[MISSING]))
    assert all(torch.equal(a, b) for a, b in zip(ms[KEEPER][0]._e39_store.images, world.parity_c))


def test_two_members_parking_trip_every_other_fence():
    """Two members park inside the window at about the same time: both revoke their own communicators, the
    third member's monitor trips on whichever record it reads, and its gate cannot pass."""
    _need_fence()
    hb, net = Hb(), Net()
    lib = Lib(net)
    comms, fences = {}, {}
    for t in (0, 1, 2):
        comms[t] = Comm(t)
        _s, fences[t] = _fence(hb, tag=t, nccl=lib)
        fences[t].add(comms[t])
    fences[0].start()
    ths = [threading.Thread(target=fences[t].local_park, args=(f"tp{t} failed",), daemon=True) for t in (1, 2)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(3.0)
    deadline = time.monotonic() + 3.0
    while not comms[0].revoked and time.monotonic() < deadline:
        time.sleep(0.01)
    assert comms[0].revoked and comms[1].revoked and comms[2].revoked and net.illegal == []
    rec = hb.get_json(f"{RFN.K_PARK}:{GEN}")
    assert rec["tag"] in (1, 2)
    assert re.search(r"tp[12] \(survivor\) parked: tp[12] failed", fences[0].tripped or ""), fences[0].tripped
    assert fences[0].close() == fences[0].tripped
    assert fences[1].closed and fences[2].closed


# ============================================================================================================ source


def _pos(src, needle):
    i = src.find(needle)
    assert i >= 0, needle
    return i


def test_the_fence_opens_at_the_grow_and_guards_every_abort_of_a_grown_communicator():
    """Order pins of the two production entry points (both run only after a fault)."""
    _need_fence()
    src = inspect.getsource(rf.e37_reform_entry)
    assert _pos(src, "grown = nccl.ncclCommGrow(shrunk, grow_world, uid, -1)") < _pos(
        src, '_e39_fence_open(scheduler, nccl, grown, gen, tp_rank, "survivor")') < _pos(
        src, 'nccl.poll_ready(grown, what="grow")') < _pos(src, "sg.all_done(hb, gen, sorted(list(survivors)")
    assert _pos(src, "_e39_order_by_split(scheduler, nccl, grown, tp_rank)") < _pos(
        src, "_e39_fence_add(scheduler, ordered)") < _pos(src, "pynccl.comm = ordered")
    assert _pos(src, "_e39_fence_forget(scheduler, grown)") < _pos(src, '_e39_abort_bounded(nccl, grown, "grown")')
    exc = src[_pos(src, 'logger.error(f"[E37_REFORM] failed: {e}", exc_info=True)'):]
    assert _pos(exc, "_f.local_park(") < _pos(exc, "_e39_abort_bounded(p.nccl, p.comm") < _pos(
        exc, "p.nccl.ncclCommAbort(p.comm)")
    sp = inspect.getsource(rf.e37_spare_grow)
    assert _pos(sp, "grown = nccl.ncclCommGrow(None, world, uid, slot)") < _pos(
        sp, '_e39_fence_open(scheduler, nccl, grown, gen, int(missing), "spare")') < _pos(
        sp, 'nccl.poll_ready(grown, what="grow-spare")')
    assert _pos(sp, "_e39_fence_forget(scheduler, grown)") < _pos(sp, '_e39_abort_bounded(nccl, grown, "grown")')
    kv = inspect.getsource(rf._e39_kv_rebuild)
    assert _pos(kv, "_e39_exchange_fence(") < _pos(kv, "dp.rebuild_exchange(")
    assert _pos(kv, "fence.close()") < _pos(kv, '[E39_KV_GATE] PASS role=')
    lc = inspect.getsource(rf._e39_log_catchup)
    assert _pos(lc, "_e39_catchup_decide(") < _pos(lc, "_e39_catchup_grouped(") < _pos(lc, "_e39_catchup_flat(")
    assert _pos(lc, '"catch-up decision"') < _pos(lc, "_e39_catchup_grouped(")


def test_the_serving_path_never_imports_the_fence():
    """The fence module is reachable only from dsv4_reform (imported after a fault, under the parity posture)."""
    _need_fence()
    srt = os.path.join(RT, "sglang", "srt")
    users = []
    for dirpath, _d, files in os.walk(srt):
        for fn in files:
            if fn.endswith(".py") and fn != "dsv4_recovery_fence.py":
                p = os.path.join(dirpath, fn)
                with open(p, errors="replace") as fh:
                    if "dsv4_recovery_fence" in fh.read():
                        users.append(os.path.relpath(p, srt))
    assert users == [os.path.join("managers", "dsv4_reform.py")], users


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--hang":
        _hang_child(int(sys.argv[2]), float(sys.argv[3]))
    print("usage: test_dsv4_recovery_fence.py --hang <group MB, 0 = ungrouped> <bound s>")
