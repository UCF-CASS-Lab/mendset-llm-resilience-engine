"""Commit-path options, each behind its own default-off flag (journal overlay copies, the fold mark epoch, the side fold
stream, rows on the schedule stream, masked error counters, in-place log, relaxed atomics). CPU only, streams and
events are fakes."""
import importlib.util
import json
import logging
import os
import random
import subprocess
import sys
from collections import deque
from types import SimpleNamespace

import pytest
import torch

sys.dont_write_bytecode = True  # the tree under test is loaded by path and must never gain a __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RT = os.environ["E39_RT"]
os.environ.setdefault("E39_RT", RT)
sys.path.insert(0, RT)

from sglang.srt.mem_cache import dsv4_fastser as F  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402
from sglang.srt.mem_cache import dsv4_survivor_copy as SC  # noqa: E402
from sglang.srt.managers import dsv4_vcb as V  # noqa: E402
from sglang.srt.managers import dsv4_failover as FO  # noqa: E402

assert F.__file__.startswith(RT), F.__file__

H1, H2, H3, H4, H5 = ("GHOSTSERVE_DSV4_JOURNAL_ASYNC_OVL", "GHOSTSERVE_DSV4_FOLD_MARK_EPOCH",
                      "GHOSTSERVE_DSV4_FOLD_SIDE", "GHOSTSERVE_DSV4_PARITY_ROWS_SCHED",
                      "GHOSTSERVE_DSV4_PARITY_MASKED_ERR")
G1, G2 = "GHOSTSERVE_DSV4_JOURNAL_ASYNC_ROWS", "GHOSTSERVE_DSV4_FOLD_CHECK_EVENT"
OTHER = ("GHOSTSERVE_DSV4_COMMIT_OVERLAP", "GHOSTSERVE_DSV4_COMMIT_BEHIND", "GHOSTSERVE_DSV4_PARITY_GPU_FOLD",
         "GHOSTSERVE_DSV4_PARITY_FAST", "GHOSTSERVE_DSV4_PARITY_CHUNK", "GHOSTSERVE_DSV4_PARITY_VERIFY_EVERY",
         "GHOSTSERVE_DSV4_GRAPHS_RECOVER", "GHOSTSERVE_DSV4_GRAPHS_PREFAULT", "GHOSTSERVE_DSV4_PARITY_GATHER",
         "GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_DIGEST_CTRL", "GHOSTSERVE_DSV4_PARITY_TORCH_FOLD",
         "GHOSTSERVE_DSV4_LOG_INPLACE", "GHOSTSERVE_DSV4_FOLD_RELAXED", "GHOSTSERVE_DSV4_DP_RESUME")


def _need(mod, name):
    if not hasattr(mod, name):
        pytest.skip(f"{name} is not in this tree")
    return getattr(mod, name)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for v in (H1, H2, H3, H4, H5, G1, G2) + OTHER:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_FAST", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_INCR", "1")
    monkeypatch.setattr(SC.time, "time", lambda: 1234.5)  # the snapshot's timestamp, fixed so blobs compare whole
    F._J2.__init__()
    F.jrows_set(None)
    yield
    F._J2.__init__()
    F.jrows_set(None)


# ------------------------------------------------------------------------------------------------ CUDA fakes


class Cuda:
    """Streams, events and the current stream as plain objects. LOG holds (stream, what, detail) in call order, so a
    test reads which stream each operation of the code under test was enqueued on, and in which order."""

    def __init__(self):
        self.log = []
        self.n = 0
        self.schedule = self.Stream("schedule")
        self.cur = self.schedule
        self.syncs = 0

    def Stream(self, name=None):
        cu = self

        class _S:
            def __init__(self, nm):
                self.name = nm

            def wait_event(self, ev):
                cu.log.append((self.name, "wait_event", getattr(ev, "tag", None)))

            def wait_stream(self, s):
                cu.log.append((self.name, "wait_stream", getattr(s, "name", s)))

            def __repr__(self):
                return f"<stream {self.name}>"

        if name is None:
            self.n += 1
            name = f"s{self.n}"
        return _S(name)

    def Event(self, *a, **k):
        cu = self

        class _E:
            def __init__(self):
                cu.n += 1
                self.tag = f"ev{cu.n}"
                self.stream = None
                self.synced = 0

            def record(self, stream=None):
                self.stream = stream or cu.cur
                cu.log.append((self.stream.name, "record", self.tag))

            def synchronize(self):
                self.synced += 1

            def query(self):
                return True

        return _E()

    def ctx(self, s):
        cu = self

        class _C:
            def __enter__(self):
                self.prev = cu.cur
                if s is not None:
                    cu.cur = s

            def __exit__(self, *a):
                cu.cur = self.prev
                return False

        return _C()


class FakeMod:
    """The fold (or L1) module: one int32 refusal counter on the host, and a torch XOR fold that logs the stream."""

    def __init__(self, cu, name):
        self.cu, self.name = cu, name
        self.err = torch.zeros(1, dtype=torch.int32)
        self.bump = 0

    def error_counter(self, dev):
        self.cu.log.append((self.cu.cur.name, f"{self.name}_counter", None))
        return self.err

    def xor_scatter_(self, buf, idx, data):
        self.cu.log.append((self.cu.cur.name, "fold", int(idx.numel())))
        for k in range(int(idx.numel())):
            buf[int(idx[k])] ^= data[k]
        self.err += self.bump


@pytest.fixture
def cuda(monkeypatch):
    cu = Cuda()
    real_zeros, real_empty = torch.zeros, torch.empty

    def zeros(*a, **k):
        k.pop("pin_memory", None)
        return real_zeros(*a, **k)

    def empty(*a, **k):
        k.pop("pin_memory", None)
        return real_empty(*a, **k)

    def sync(*a, **k):
        cu.syncs += 1

    monkeypatch.setattr(torch, "zeros", zeros)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "Event", cu.Event)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: cu.Stream())
    monkeypatch.setattr(torch.cuda, "stream", cu.ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: cu.cur)
    cu.gpu, cu.l1 = FakeMod(cu, "fold"), FakeMod(cu, "l1")
    monkeypatch.setattr(dp, "_GPU_MOD", cu.gpu)
    monkeypatch.setattr(dp, "_L1_MOD", cu.l1)
    return cu


class _Dev(torch.Tensor):
    """A host tensor that says it lives on the device, so the code under test takes its device-copy path on the CPU."""

    @property
    def is_cuda(self):
        return True


def _dev(t):
    return t.as_subclass(_Dev)


# ------------------------------------------------------------------------------------------------ journal harness


class _Req:
    def __init__(self, rid, idx, origin, out):
        self.rid, self.req_pool_idx, self.origin_input_ids, self.output_ids = rid, idx, list(origin), list(out)
        self.retraction_count = 0
        self.kv_committed_len = len(self.origin_input_ids) + len(self.output_ids) - 1

    def finished(self):
        return False


class _Alloc:
    def __init__(self, state, mapping):
        self._state = state
        self._pool = SimpleNamespace(full_to_swa_index_mapping=mapping, num_req_slots=9)

    def backup_state(self):
        return self._state

    def get_kvcache(self):
        return self._pool


def _sched(rt, gen, reqs, state=None, mapping=None):
    state = state if state is not None else [torch.tensor([1, 2, 3]), {"free": torch.tensor([4, 5])}]
    mapping = mapping if mapping is not None else torch.arange(32, dtype=torch.int64)
    return SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=rt, free_slots=[5, 3, 7], req_generation=gen),
                           running_batch=SimpleNamespace(reqs=reqs), last_batch=None, _e39_snaps={},
                           token_to_kv_pool_allocator=_Alloc(state, mapping), ps=SimpleNamespace(tp_rank=1))


def _blob(sched, epoch, pref=None, overlay=None):
    F.j2_begin(epoch)
    F.jrows_set(pref)
    try:
        snap = SC.host_adoption_snapshot(sched, epoch, j2=True, overlay=overlay)
    finally:
        F.jrows_set(None)
    F.j2_end()
    return F.dumps(snap)


def _overlay(reqs, kv):
    return {"req": {r.rid: {"kv_committed_len": kv[r.rid]} for r in reqs},
            "alloc": [torch.tensor([9, 8]), {"f": torch.tensor([7])}], "mapping": torch.arange(16),
            "free_slots": [3, 4]}


# ================================================================================================== H1


def test_h1_flag_off_is_the_plain_snapshot(cuda):
    ovl_on = _need(V, "ovl_host_enabled")
    assert not ovl_on()
    s = _sched(torch.zeros(4, 8, dtype=torch.int32), torch.zeros(4, dtype=torch.int64), [])
    s._e39_q_epochs = deque([5])
    s.token_to_kv_pool_allocator = _Alloc([_dev(torch.arange(4))], _dev(torch.arange(6)))
    V.ovl_pre_snapshot(s)
    assert "host" not in s._e39_pre, "flag unset: no pinned overlay copy, the plain snapshot"
    snap = V.ovl_finalize(s, 5, SimpleNamespace(reqs=[]))
    assert "host" not in snap
    assert not [t for t, _ok in FO._e39_h4_terms(None) if t.startswith("e39_h4h")]


def test_h1_overlay_host_copies_give_the_same_blob_and_keep_the_device_clones(cuda, monkeypatch):
    _need(V, "ovl_host_enabled")
    rt = torch.randint(0, 1 << 20, (6, 512), dtype=torch.int32)
    gen = torch.zeros(6, dtype=torch.int64)

    def build():
        reqs = [_Req("a", 1, range(40), [3]), _Req("b", 2, range(9), [1, 2])]
        state = [_dev(torch.arange(10, dtype=torch.int64)), {"free": _dev(torch.arange(5, dtype=torch.int32) * 3)},
                 torch.tensor([42])]
        s = _sched(rt, gen, reqs, state=state, mapping=_dev(torch.arange(64, dtype=torch.int64) * 7))
        # the mapping the overlay clones is the allocator's (the SWA allocator owns full_to_swa_index_mapping)
        s.token_to_kv_pool_allocator.full_to_swa_index_mapping = s.token_to_kv_pool_allocator._pool\
            .full_to_swa_index_mapping
        s._e39_q_epochs = deque([11])
        return s

    blobs = {}
    for flag in (False, True):
        if flag:
            monkeypatch.setenv(H1, "1")
        s = build()
        V.ovl_pre_snapshot(s)
        pre = s._e39_pre
        snap = V.ovl_finalize(s, 11, SimpleNamespace(reqs=s.running_batch.reqs))
        if flag:
            host = snap["host"]
            assert snap["alloc"] is pre["alloc"] and snap["mapping"] is pre["mapping"], "device clones kept"
            assert not isinstance(host["alloc"][0], _Dev) and torch.equal(host["alloc"][0], pre["alloc"][0])
            assert host["alloc"][2] is pre["alloc"][2], "a host tensor of the state is kept as it is"
            assert host["ev"] is not None and host["ev"].stream is cuda.schedule
            # the clones are changed after the copy: the journal reads the pinned copies, not the clones
            ev = host["ev"]
            saved = [t.clone() for t in (pre["alloc"][0], pre["mapping"])]
        blobs[flag] = _blob(s, 11, overlay=V.ovl_journal_overlay(snap))
        if flag:
            assert ev.synced == 1 and host["used"]
            pre["alloc"][0].add_(1)
            pre["mapping"].add_(1)
            again = _blob(s, 11, overlay=V.ovl_journal_overlay(snap))
            assert again == blobs[True], "the journal reads the host copies taken before the change"
            pre["alloc"][0].copy_(saved[0])
            pre["mapping"].copy_(saved[1])
        monkeypatch.delenv(H1, raising=False)
    assert blobs[True] == blobs[False]


def _l5_sched(rt, gen, reqs, chunk=128, every=0, last_verify=0):
    s = _sched(rt, gen, reqs)
    s._e39_q_epochs = deque()
    s._e39_chunk = chunk
    s._e39_last_verify = last_verify
    return s


class _FM:
    def __init__(self, kind):
        self.kind = kind

    def is_decode(self):
        return self.kind == "decode"

    def is_idle(self):
        return self.kind == "idle"

    def is_extend(self):
        return self.kind == "extend"


def test_h1_prefetch_only_under_l5_on_a_deferrable_step(cuda, monkeypatch):
    useful = _need(V, "jrows_useful")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_VERIFY_EVERY", "256")
    rt = torch.zeros(4, 64, dtype=torch.int32)
    s = _l5_sched(rt, torch.zeros(4, dtype=torch.int64), [])
    dec = SimpleNamespace(is_extend_in_batch=False, forward_mode=_FM("decode"))
    ext = SimpleNamespace(is_extend_in_batch=True, forward_mode=_FM("decode"))
    assert useful(s, 7, dec)
    assert not useful(s, 7, ext), "an extend anywhere: the commit is drained, never deferred"
    assert not useful(s, 256, dec), "a verify epoch: committed before the next prepare"
    s._e39_q_epochs = None
    assert not useful(s, 7, dec), "not the overlap loop (the V-CB0 step, the normal loop after the hand-over)"


def _sim_narrow(monkeypatch, epochs=70, extra=None):
    monkeypatch.setenv(G1, "1")
    monkeypatch.setenv(H1, "1")
    rng = random.Random(3)
    rt = torch.randint(0, 1 << 20, (8, 2048), dtype=torch.int32)
    gen = torch.zeros(8, dtype=torch.int64)
    specs = [("r1", 1, list(range(40)), [5]), ("r2", 2, list(range(300)), [6, 7]), ("r3", 3, [1, 2], [9])]
    ra = [_Req(*sp) for sp in specs]
    rb = [_Req(sp[0], sp[1], list(sp[2]), list(sp[3])) for sp in specs]
    sa, sb = _l5_sched(rt, gen, ra), _l5_sched(rt, gen, rb)
    P = {r.rid: r.kv_committed_len for r in ra}
    hist, prefs, stats = {}, {}, {"eq": 0, "narrow": 0, "whole": 0, "hit": 0, "miss": 0, "range_miss": 0}
    for E in range(1, epochs + 1):
        if extra is not None:
            extra(E, ra, rb, rt, gen, P)
        for r in ra:  # prepare(E): the next position of every running request, then its committed length grows
            rt[r.req_pool_idx, P[r.rid]] = rng.randrange(1 << 20)
            P[r.rid] += 1
        for rs in (ra, rb):
            for r in rs:
                r.kv_committed_len = P[r.rid]
        hist[E] = dict(P)
        rows = V.jrows_prefetch_narrow(sa, E)  # close(E)
        for _k, (_key, _rid, nar) in rows.items():
            stats["narrow" if nar.lo > 0 else "whole"] += 1
        prefs[E] = {"rows": rows, "ev": None}
        if E >= 2:  # process(E - 1) appends its token, then the journal of E - 1
            kv = hist[E - 1]
            for r_a, r_b in zip(ra, rb):
                while r_a.rid in kv and len(r_a.origin_input_ids) + len(r_a.output_ids) - 1 < kv[r_a.rid]:
                    tok = rng.randrange(150000)
                    r_a.output_ids.append(tok)
                    r_b.output_ids.append(tok)
            pref = prefs.pop(E - 1)
            # the journal of E - 1 holds the requests that ran at E - 1 (one that joined since is journaled from E on)
            ja, jb = [r for r in ra if r.rid in kv], [r for r in rb if r.rid in kv]
            sa.running_batch.reqs, sb.running_batch.reqs = ja, jb
            a = _blob(sa, E - 1, pref, _overlay(ja, kv))
            b = _blob(sb, E - 1, None, _overlay(jb, kv))
            sa.running_batch.reqs, sb.running_batch.reqs = ra, rb
            assert a == b, E - 1
            stats["eq"] += 1
            for k in ("hit", "miss", "range_miss"):
                stats[k] += int(pref.get(k, 0))
    assert not F.j2_poisoned()
    return stats


def test_h1_narrow_prefetch_blob_equals_the_blocking_reads(cuda, monkeypatch):
    _need(V, "jrows_prefetch_narrow")
    st = _sim_narrow(monkeypatch)
    assert st["eq"] == 69
    assert st["range_miss"] == 0 and st["miss"] == 0, st
    assert st["hit"] >= 3 * 69 - 3, st
    # entry 0 plus a short tail on every epoch but the first ones and the verify epochs (whole rows there)
    assert st["narrow"] >= 3 * (70 - 2 - 70 // 16 - 2), st
    assert st["whole"] >= 3 * (70 // 16), st


def test_h1_narrow_holds_little(cuda, monkeypatch):
    _need(V, "jrows_prefetch_narrow")
    monkeypatch.setenv(G1, "1")
    rt = torch.arange(3 * 4096, dtype=torch.int32).view(3, 4096).clone()
    r = _Req("x", 1, range(3000), [1])
    s = _l5_sched(rt, torch.zeros(3, dtype=torch.int64), [r])
    # the request's J2 row cache entries under the current key: entry 0 and [2997, 3000) are copied
    F.rows_record(r, rt, 1, 2998, 0)
    r.kv_committed_len = 3000
    rows = V.jrows_prefetch_narrow(s, 5)
    key, rid, nar = rows[1]
    assert key == (1, 0, 0) and rid == "x" and (nar.lo, nar.hi) == (2997, 3000) and nar.buf.numel() == 4
    assert nar.take(0, 1).tolist() == [4096] and nar.take(2997, 3000).tolist() == [4096 + 2997, 4096 + 2998, 4096 + 2999]
    assert nar.has(0, 1) and nar.has(2997, 3000) and not nar.has(0, 2998) and not nar.has(2990, 3000)
    rows16 = V.jrows_prefetch_narrow(s, 16)  # a verify epoch: the whole row
    assert rows16[1][2].lo == 0 and rows16[1][2].buf.numel() == 3000


def test_h1_narrow_fallbacks_are_byte_equal(cuda, monkeypatch):
    """A new request, a slot reallocated (new generation), a J2 reset (a rollback) and a check left pending: every
    read the narrowed prefetch cannot serve falls back to the blocking read, and the blobs stay equal."""
    _need(V, "jrows_prefetch_narrow")

    def extra(E, ra, rb, rt, gen, P):
        if E == 20:  # a new request joins (no cache: its prefetch is whole)
            for rs in (ra, rb):
                rs.append(_Req("r4", 4, list(range(17)), [9]))
            P["r4"] = 17
        if E == 33:  # r2's slot is reallocated and rewritten after its cache was built
            gen[2] += 1
            rt[2, :400] = torch.randint(0, 1 << 20, (400,), dtype=torch.int32)
        if E == 41:  # a rollback resets every J2 cache
            F.j2_reset()
        if E == 50:  # a check left pending (a journal that failed while verifying)
            F._J2.verify_pending = True

    st = _sim_narrow(monkeypatch, epochs=60, extra=extra)
    assert st["eq"] == 59
    assert st["miss"] >= 1 and st["range_miss"] >= 2, st  # the key change, the reset and the pending check


def test_h1_account_and_log_line(cuda, monkeypatch, caplog):
    acct = _need(V, "_jrows_account")
    caplog.set_level(logging.INFO)
    s = SimpleNamespace(ps=SimpleNamespace(tp_rank=2))
    for i in range(V._JROWS_LOG_EVERY):
        jr = None if i % 4 == 0 else {"hit": 3, "miss": 1 if i % 5 == 0 else 0, "range_miss": 0}
        acct(s, jr, {"host": {"used": i % 2 == 1}})
    st = s._e39_jrows_stats
    assert st["journals"] == 256 and st["no_prefetch"] == 64 and st["ovl_host"] == 128
    assert f"[E39_JROWS] rank=2 journals=256 hits={3 * 192}" in caplog.text


def test_h1_arm_line(cuda, monkeypatch, caplog):
    _need(V, "ovl_host_enabled")
    caplog.set_level(logging.INFO)
    recs = [torch.zeros(4, 8, dtype=torch.uint8)]
    s = SimpleNamespace(_e39_tape=dp.StepTape(recs, ["swa"]), ps=SimpleNamespace(tp_rank=3))
    V.arm(s)
    assert "[E39_JROWS]" not in caplog.text
    monkeypatch.setenv(H1, "1")
    monkeypatch.setenv(G1, "1")
    V.arm(s)
    assert "[E39_JROWS] armed rank=3 g1=1 j2=1 l5=0 ovl_host=1 narrow=1" in caplog.text
    assert s._e39_tape2._seg_idx is None


@pytest.mark.parametrize("g1,j2,l5,journal,want", [
    ("1", True, "1", True, set()),
    ("", True, "1", True, {"e39_h4h_h1_g1"}),
    ("1", False, "1", True, {"e39_h4h_h1_j2"}),
    ("1", True, "", True, {"e39_h4h_h1_l5"}),
    ("1", True, "1", False, {"e39_h4h_h1_journal"}),
    ("", False, "", False, {"e39_h4h_h1_g1", "e39_h4h_h1_j2", "e39_h4h_h1_l5", "e39_h4h_h1_journal"}),
])
def test_h1_arm_terms(monkeypatch, g1, j2, l5, journal, want):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H1, "1")
    if g1:
        monkeypatch.setenv(G1, g1)
    if not j2:
        monkeypatch.delenv("GHOSTSERVE_DSV4_JOURNAL_INCR")
    if l5:
        monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_OVERLAP", l5)
    if journal:
        monkeypatch.setenv("GHOSTSERVE_DSV4_DP_RESUME", "1")
    got = {t.split(":", 1)[0] for t, ok in terms() if not ok}
    assert got == want
    assert {t.split(":", 1)[0] for t, ok in FO._e39_h4_terms(None) if not ok} >= want


def test_h1_pop_process_commit_uses_the_prefetch_and_the_host_overlay(cuda, monkeypatch):
    """_pop_process_commit on the deferred path: the prefetch of the close it pops is set around the journal, the
    overlay carries the host copies, the journal bytes equal the plain journal, and the accounting counts it."""
    _need(V, "_jrows_account")
    rt = torch.randint(0, 1 << 20, (6, 1024), dtype=torch.int32)
    gen = torch.zeros(6, dtype=torch.int64)
    out = {}
    for flags in ((), (G1, H1)):
        for f in flags:
            monkeypatch.setenv(f, "1")
        reqs = [_Req("a", 1, range(30), [4]), _Req("b", 2, range(12), [8, 9])]
        for r in reqs:  # at the pre-prepare snapshot of E + 1: E's token is not processed yet, its KV is committed
            r.kv_committed_len = len(r.origin_input_ids) + len(r.output_ids)
        s = _l5_sched(rt, gen, reqs)
        s.token_to_kv_pool_allocator = _Alloc([_dev(torch.arange(6))], _dev(torch.arange(12)))
        s.token_to_kv_pool_allocator.full_to_swa_index_mapping = s.token_to_kv_pool_allocator._pool\
            .full_to_swa_index_mapping
        E = 7
        s._e39_q_epochs = deque([E])
        V.ovl_pre_snapshot(s)  # iteration E + 1 start
        for r in reqs:  # prepare(E + 1): the next position, then the committed length
            rt[r.req_pool_idx, r.kv_committed_len] = 5
        batch = SimpleNamespace(reqs=reqs)
        ev = cuda.Event()
        ev.record()
        s._e39_closed = {E: {"ev": ev}}
        s._e39_jrows = {E: {"rows": V.jrows_prefetch_narrow(s, E), "ev": ev}} if flags else {}
        s._e39_vcb_drained = False
        s._e39_q_defer = deque([True])
        s.result_queue = deque([(batch, None)])
        s._e39_stash = {}
        s._e37_token_gate = None
        s._e37_epoch = E - 1
        s._engine_paused = False
        s.process_batch_result = lambda b, r: [q.output_ids.append(1) for q in b.reqs]
        seen = {}

        def journal(sched, epoch, overlay=None, live_ok=False):
            seen["jrows"] = F._JROWS
            seen["host"] = (overlay or {}).get("host")
            seen["blob"] = _blob(sched, epoch, F._JROWS, overlay)

        monkeypatch.setattr(FO, "_e39_write_journal", journal)
        monkeypatch.setattr(FO, "e37_commit_step", lambda sch, b: setattr(sch, "_e37_epoch", E))
        for r in reqs:
            r.kv_committed_len += 1
        assert V._pop_process_commit(s) is True
        if flags:
            assert seen["jrows"] is not None and seen["host"] is not None and seen["host"]["used"]
            st = s._e39_jrows_stats
            assert st["journals"] == 1 and st["ovl_host"] == 1 and st["hits"] >= 2 and st["range_misses"] == 0
        else:
            assert seen["jrows"] is None and seen["host"] is None
        assert F._JROWS is None, "the prefetch never outlives its journal"
        out[bool(flags)] = seen["blob"]
        for f in flags:
            monkeypatch.delenv(f)
    assert out[True] == out[False]


# ================================================================================================== H2


class _Log:
    def __init__(self, capacity=1 << 20):
        self.capacity, self.live_bytes, self.commits, self.slots = capacity, 0, [], 16

    def reserve(self, n):
        return 0

    def begin(self, epoch, off, n):
        return torch.zeros(n, dtype=torch.uint8)

    def commit(self, epoch, off, n):
        self.commits.append(int(epoch))


class _RefuseAcc:
    """An accumulator whose fold refuses a row (bumps the fold counter), as a device fold of a bad row would."""

    def __init__(self, cu, refuse=True):
        self.cu, self.refuse = cu, refuse

    def fold_items(self, items):
        if items and self.refuse:
            self.cu.gpu.err[0] += 1

    def row_base(self, rec):
        return 0


def _g2_sched(cu):
    tape = SimpleNamespace(_l1=None, fast=False, deltas=[(0, torch.tensor([3]), torch.ones(1, 8, dtype=torch.uint8))],
                           shadow=None)
    return SimpleNamespace(_e39_closed={}, _e39_log=_Log(), _e39_vcb_stream=None, _e39_host_published=True,
                           _e39_fold_stream=cu.Stream("forward"), _e39_acc=_RefuseAcc(cu),
                           _e39_dirty={8: torch.zeros(16, dtype=torch.uint8)}, ps=SimpleNamespace(tp_rank=1),
                           _e39_tape=tape, _e39_tape2=None, _e39_dg=None, _e39_ref=None, _e37_manifest=[])


def _closed(cu, items=()):
    ev = cu.Event()
    ev.record(cu.Stream("forward"))
    return {"items": list(items), "blob": torch.zeros(8, dtype=torch.uint8), "ev": ev,
            "cnt": torch.zeros(2, dtype=torch.int32), "dev": torch.device("cuda", 0), "dg": None}


@pytest.mark.parametrize("h2", [False, True])
def test_h2_stale_mark_after_a_synchronous_fold(cuda, monkeypatch, h2):
    """Decode (log_finish marks epoch E - 1 with zero counters), then a tap step
    committed by the synchronous writer whose fold refuses a row, then an encode at E. With H2 off the check takes the stale
    mark and passes: the defect. With H2 the check refuses before the encode, as the device-wide check does."""
    monkeypatch.setenv(G2, "1")
    if h2:
        monkeypatch.setenv(H2, "1")
    monkeypatch.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: torch.zeros(8, dtype=torch.uint8))
    s = _g2_sched(cuda)
    E = 64
    s._e39_closed[E - 1] = _closed(cuda)
    V.log_finish(s, E - 1)
    assert s._e39_fold_mark is not None and cuda.gpu.err.item() == 0
    FO._e39_log_step(s, E, journal=False)
    assert cuda.gpu.err.item() == 1, "the synchronous fold refused a row"
    assert s._e39_log.commits == [E - 1, E]
    before = cuda.syncs
    if h2:
        with pytest.raises(RuntimeError, match="refused a row"):
            V.strict_fold_check(s, E)
        assert cuda.syncs == before + 1, "the device-wide path ran"
    else:
        V.strict_fold_check(s, E)  # the earlier defect, kept with the flag unset: the stale zero mark passes
        assert cuda.syncs == before


def test_h2_epoch_tie_alone_refuses_a_mark_of_another_epoch(cuda, monkeypatch):
    _need(V, "fold_mark_epoch_enabled")
    monkeypatch.setenv(G2, "1")
    monkeypatch.setenv(H2, "1")
    s = _g2_sched(cuda)
    s._e39_closed[9] = _closed(cuda)
    V.log_finish(s, 9)
    assert s._e39_fold_mark_epoch == 9
    cuda.gpu.err[0] = 1  # a later fold refused a row, and nothing cleared the mark (any path)
    with pytest.raises(RuntimeError, match="refused a row"):
        V.strict_fold_check(s, 10)


def test_h2_keeps_the_fresh_mark_without_a_device_synchronize(cuda, monkeypatch):
    _need(V, "fold_mark_epoch_enabled")
    monkeypatch.setenv(G2, "1")
    monkeypatch.setenv(H2, "1")
    s = _g2_sched(cuda)
    s._e39_closed[12] = _closed(cuda)
    V.log_finish(s, 12)
    before = cuda.syncs
    V.strict_fold_check(s, 12)  # the mark follows epoch 12's fold: G2's event path, no device-wide synchronize
    assert cuda.syncs == before
    s._e39_closed[13] = _closed(cuda)
    V.log_finish(s, 13)
    s._e39_fold_mark[1][0] = 1  # the counters copied after fold 13 say it refused a row
    with pytest.raises(RuntimeError, match="refused a row"):
        V.strict_fold_check(s, 13)
    assert cuda.syncs == before


@pytest.mark.parametrize("h2", [False, True])
def test_h2_rollback_clears_the_mark(cuda, monkeypatch, h2):
    if h2:
        _need(V, "fold_mark_epoch_enabled")
        monkeypatch.setenv(H2, "1")
    mark = (cuda.Event(), torch.zeros(2, dtype=torch.int32), cuda.schedule)
    s = SimpleNamespace(_e39_fold_mark=mark, _e39_fold_mark_epoch=7, _e39_stash={}, _e39_snaps={},
                        _e37_alloc_snapshot=None, _e37_epoch=7, _e39_orphan=None)
    ok, why = V.rollback_to(s, 6)
    assert not ok and "no host snapshot" in why
    assert (s._e39_fold_mark is None) == h2


def test_h2_arm_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H2, "1")
    assert [t for t, ok in terms() if not ok] == []
    monkeypatch.setenv(H2, "yes")
    assert any(t.startswith(f"e39_h4h_flag: {H2}") for t, ok in terms() if not ok)


# ================================================================================================== H3

SHAPES = [(12, 24), (12, 16), (12, 16), (24, 8)]  # (rows, width): two records share width 16 and their rows
GROUPS = [[0], [1, 2], [3]]
FAMS = ["swa", "c4", "c4_indexer", "c4_state"]


def _h3_sched(cu, tmp_path, name, seed=5):
    g = torch.Generator().manual_seed(seed)
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in SHAPES]
    tape = dp.StepTape(recs, FAMS)
    tape.set_segments(GROUPS)
    acc = dp.ParityStore(SHAPES, device="cpu")
    fwd = cu.Stream("forward")
    return SimpleNamespace(
        _e39_tape=tape, _e39_tape2=None, _e39_closed={}, _e39_dg=None, _e39_ref=None, ps=SimpleNamespace(tp_rank=1),
        _e39_target=3, _e39_log=dp.ShmLog(str(tmp_path / f"log_{name}"), capacity=1 << 18, slots=128),
        _e39_vcb_stream=None, _e39_host_published=True, _e39_fold_stream=fwd, forward_stream=fwd, _e39_acc=acc,
        _e39_dirty={w: torch.zeros(acc.buffer(w).shape[0], dtype=torch.uint8) for w in acc.widths},
        _e39_q_epochs=None, recs=recs)


def _rows4(a, b, c):
    """Rows per record for SHAPES: records 1 and 2 form one segment and get the SAME tensor object."""
    shared = torch.tensor(b, dtype=torch.int64)
    return [torch.tensor(a, dtype=torch.int64), shared, shared, torch.tensor(c, dtype=torch.int64)]


def _h3_step(cu, s, E, rng):
    """One fast step: rows known before the forward, the forward's writes, the close on the forward stream, the commit
    (log_finish) on the schedule stream, then the tape cleared as the commit's _e39_fold does."""
    n0, n12, n3 = rng.randrange(0, 4), rng.randrange(1, 5), rng.randrange(0, 3)
    r0 = torch.tensor(rng.sample(range(1, 12), n0), dtype=torch.int64)
    r12 = torch.tensor(rng.sample(range(1, 12), n12), dtype=torch.int64)
    r3 = torch.tensor(rng.sample(range(1, 24), n3), dtype=torch.int64)
    s._e39_tape.begin_fast(E, [r0, r12, r12, r3])
    for rec, rows in zip(s.recs, [r0, r12, r12, r3]):
        for r in rows.tolist():
            if rng.random() < 0.7:
                rec[r] = torch.tensor([rng.randrange(256) for _ in range(rec.shape[1])], dtype=torch.uint8)
    with cu.ctx(s.forward_stream):
        V.close_enqueue(s, E)
    V.log_finish(s, E)
    s._e39_tape.clear()
    s._e39_tape.epoch = None


def test_h3_off_is_the_default_and_on_gives_the_same_log_accumulator_and_dirty_flags(cuda, monkeypatch, tmp_path):
    _need(V, "fold_side_enabled")
    packs, recs = [], []
    real_pack = V.pack_async
    monkeypatch.setattr(V, "pack_async",
                        lambda items, dev: packs.append(cuda.cur.name) or real_pack(items, torch.device("cpu")))
    monkeypatch.setattr(V, "_rec_stream", lambda t, st: recs.append((None if t is None else id(t), st.name)))
    runs = {}
    for side in (False, True):
        if side:
            monkeypatch.setenv(H3, "1")
        cuda.log.clear()
        del packs[:]
        s = _h3_sched(cuda, tmp_path, f"side{int(side)}")
        rng = random.Random(11)
        for E in range(1, 21):
            _h3_step(cuda, s, E, rng)
        runs[side] = s
        folds = {st for st, what, _d in cuda.log if what == "fold"}
        if side:
            assert packs == [], "no pack on the forward stream (nor anywhere at the close)"
            assert folds == {s._e39_fold_side_stream.name}, folds
            assert s._e39_fold_side_stream.name != "forward" and s._e39_vcb_stream.name != "forward"
        else:
            assert packs == ["forward"] * 20 and folds == {"forward"}, (packs, folds)
        monkeypatch.delenv(H3, raising=False)
    a, b = runs[False], runs[True]
    for E in range(1, 21):
        x, y = a._e39_log.read(E), b._e39_log.read(E)
        assert x is not None and y is not None and torch.equal(x, y), E
    for w in a._e39_acc.widths:
        assert torch.equal(a._e39_acc.buffer(w), b._e39_acc.buffer(w)), w
        assert torch.equal(a._e39_dirty[w], b._e39_dirty[w]), w
    assert any(bool(a._e39_acc.buffer(w).any()) for w in a._e39_acc.widths), "the run folded real deltas"


def test_h3_stream_order_of_one_commit(cuda, monkeypatch, tmp_path):
    _need(V, "fold_side_enabled")
    monkeypatch.setenv(H3, "1")
    got = []
    monkeypatch.setattr(V, "_rec_stream", lambda t, st: got.append((t, st.name)))
    real_into = V.pack_into
    monkeypatch.setattr(V, "pack_into", lambda dst, items: cuda.log.append((cuda.cur.name, "pack_into", None))
                        or real_into(dst, items))
    s = _h3_sched(cuda, tmp_path, "order")
    rng = random.Random(4)
    _h3_step(cuda, s, 1, rng)
    cuda.log.clear()
    s._e39_tape.begin_fast(2, _rows4([3], [4, 5], [6]))
    for rec in s.recs:
        rec[4] ^= 1
    with cuda.ctx(s.forward_stream):
        V.close_enqueue(s, 2)
    fwd_ops = [(st, what) for st, what, _d in cuda.log]
    assert all(st == "forward" for st, _w in fwd_ops), fwd_ops
    assert not [w for _st, w in fwd_ops if w.endswith("_counter")], "no counter copy at the close"
    items = s._e39_closed[2]["items"]
    close_ev = s._e39_closed[2]["ev"].tag
    cuda.log.clear()
    got.clear()
    V.log_finish(s, 2)
    side, fold = s._e39_vcb_stream.name, s._e39_fold_side_stream.name
    on_side = [(w, d) for st, w, d in cuda.log if st == side]
    assert on_side[0] == ("wait_event", close_ev)
    assert [w for w, _d in on_side][1:] == ["pack_into", "wait_event", "fold_counter", "l1_counter", "record"], on_side
    done = on_side[-1][1]
    on_fold = [(w, d) for st, w, d in cuda.log if st == fold]
    assert on_fold[:2] == [("wait_stream", "schedule"), ("wait_event", done)], on_fold
    assert [w for w, _d in on_fold][2:] == ["fold"] * len(items) + ["record"], on_fold
    # the counter wait of this commit is on the previous side fold's event (epoch 1)
    assert on_side[2][1] != close_ev
    # record_stream: every item's index and bytes (and the bytes' base, the tape's `new`) with the fold stream
    ids = {(id(t), st) for t, st in got if t is not None}
    for _rec, idx, data in items:
        assert (id(idx), fold) in ids and (id(data), fold) in ids and (id(data._base), fold) in ids


@pytest.mark.parametrize("which", ["l1", "fold"])
def test_h3_counters_are_checked_before_the_log_commit(cuda, monkeypatch, tmp_path, which):
    _need(V, "fold_side_enabled")
    monkeypatch.setenv(H3, "1")
    s = _h3_sched(cuda, tmp_path, f"cnt_{which}")
    rng = random.Random(8)
    _h3_step(cuda, s, 1, rng)
    s._e39_tape.begin_fast(2, _rows4([3], [4], [6]))
    with cuda.ctx(s.forward_stream):
        V.close_enqueue(s, 2)
    getattr(cuda, "l1" if which == "l1" else "gpu").err[0] = 1
    with pytest.raises(RuntimeError, match="L1 gather refused" if which == "l1" else "device fold refused"):
        V.log_finish(s, 2)
    assert s._e39_log.read(1) is not None and s._e39_log.read(2) is None, "epoch 2's slot never became valid"


def test_h3_pack_into_equals_pack_deltas(cuda):
    pack_into = _need(V, "pack_into")
    g = torch.Generator().manual_seed(2)
    for trial in range(30):
        items = []
        for _k in range(trial % 5):
            n, w = int(torch.randint(0, 6, (1,), generator=g)), int(torch.randint(1, 40, (1,), generator=g))
            items.append((-1 if trial % 2 else trial, torch.randint(0, 1000, (n,), dtype=torch.int64, generator=g),
                          torch.randint(0, 256, (n, w), dtype=torch.uint8, generator=g)))
        ref = dp.pack_deltas(items, merge=False)
        dst = torch.full((V.packed_size(items) + 16,), 0xAB, dtype=torch.uint8)
        wrote = pack_into(dst[:V.packed_size(items)], items)
        assert wrote == ref.numel() == V.packed_size(items)
        assert torch.equal(dst[:wrote], ref) and bool((dst[wrote:] == 0xAB).all()), trial


def test_h3_arm_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H3, "1")
    bad = {t.split(":", 1)[0] for t, ok in terms() if not ok}
    assert bad == {"e39_h4h_h3_vcb", "e39_h4h_h3_gpu_fold"}
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_BEHIND", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GPU_FOLD", "1")
    assert [t for t, ok in terms() if not ok] == []
    monkeypatch.setenv(G2, "1")
    monkeypatch.setenv(H2, "1")  # G2 is armable only with H2, and still never with H3
    assert {t.split(":", 1)[0] for t, ok in terms() if not ok} == {"e39_h4h_h3_no_g2"}


def test_h3_with_g2_the_strict_check_stays_device_wide(cuda, monkeypatch, tmp_path):
    """Under H3 a G2 mark would sit on the fold stream: the check ignores it and synchronizes the whole device, so the
    encode never starts beside a replay on the forward stream."""
    _need(V, "fold_side_enabled")
    monkeypatch.setenv(H3, "1")
    monkeypatch.setenv(G2, "1")
    s = _h3_sched(cuda, tmp_path, "g2")
    _h3_step(cuda, s, 1, random.Random(1))
    assert s._e39_fold_mark[2] is s._e39_fold_side_stream
    before = cuda.syncs
    V.strict_fold_check(s, 1)
    assert cuda.syncs == before + 1


# ================================================================================================== H4

H4_SPEC = [("swa_page", 1), ("full_page", 1), ("full_page", 1), ("ring_swa", 2)]  # the row group of each SHAPES record


def _h4_sched(cu, seed=21):
    g = torch.Generator().manual_seed(seed)
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in SHAPES]
    tape = dp.StepTape(recs, FAMS)
    tape.set_segments(GROUPS)
    mapping = torch.randint(0, 48, (96,), dtype=torch.int64, generator=g)  # full slot -> swa slot (12 swa pages of 4)
    mapping[5] = -1  # a location with no sliding-window slot maps to the dummy row
    fwd = cu.Stream("forward")
    return SimpleNamespace(_e37_commit_armed=True, _engine_paused=False, _e39_tape=tape, _e39_tape2=None,
                           _e37_epoch=40, _e39_fast={"spec": H4_SPEC, "page_size": 8, "swa_page_size": 4},
                           token_to_kv_pool_allocator=_Alloc([], mapping), forward_stream=fwd, recs=recs)


def _h4_batch(seed):
    g = torch.Generator().manual_seed(seed)
    n = 3
    return SimpleNamespace(forward_mode=_FM("decode"), out_cache_loc=torch.randint(0, 96, (n,), generator=g),
                           req_pool_indices=torch.tensor([1, 2, 3]), seq_lens=torch.randint(2, 50, (n,), generator=g))


def _h4_launch(cu, s, batch, sched_rows):
    """The overlap loop's launch: (H4) rows on the schedule stream, then the pre-forward on the forward stream."""
    epoch = s._e37_epoch + 1
    if sched_rows:
        V.rows_sched(s, batch, epoch)
    with cu.ctx(s.forward_stream):
        FO.e37_pre_forward(s, batch)
    return epoch


def test_h4_rows_and_indices_from_the_schedule_stream_give_the_same_tape(cuda, monkeypatch):
    _need(V, "rows_sched")
    monkeypatch.setenv(H4, "1")
    got = []
    monkeypatch.setattr(V, "_rec_stream", lambda t, st: got.append((t, st.name)))
    for step in range(12):
        a, b = _h4_sched(cuda), _h4_sched(cuda)
        batch = _h4_batch(100 + step)
        ea = _h4_launch(cuda, a, batch, True)
        eb = _h4_launch(cuda, b, batch, False)
        assert ea == eb and a._e39_tape.fast and b._e39_tape.fast and a._e39_tape.epoch == ea
        assert getattr(a, "_e39_rows_pre", None) is None, "consumed in this launch"
        pre_idx = a._e39_tape._seg_idx
        assert pre_idx and b._e39_tape._seg_idx is None
        for x, y in zip(a._e39_tape._seg_open, b._e39_tape._seg_open):
            assert x[0] == y[0] and torch.equal(x[1], y[1]) and torch.equal(x[2], y[2]), "rows and undo bytes"
        rng = random.Random(step)
        for rec_a, rec_b in zip(a.recs, b.recs):  # the forward's writes, the same on both
            for r in range(rec_a.shape[0]):
                if rng.random() < 0.3:
                    v = torch.tensor([rng.randrange(256) for _ in range(rec_a.shape[1])], dtype=torch.uint8)
                    rec_a[r], rec_b[r] = v, v.clone()
        a._e39_tape.finish_fast()
        b._e39_tape.finish_fast()
        assert len(a._e39_tape.segment_deltas) == len(b._e39_tape.segment_deltas) > 0
        for (seg_i, rows, _old), (_r, ia, da), (_r2, ib, db) in zip(a._e39_tape._seg_open, a._e39_tape.segment_deltas,
                                                                   b._e39_tape.segment_deltas):
            assert ia is pre_idx[seg_i][1], "finish_fast used the index built on the schedule stream"
            assert torch.equal(ia, ib) and torch.equal(da, db)
        fwd = {id(t) for t, st in got if st == "forward"}
        for _seg_i, rows, _old in a._e39_tape._seg_open:
            assert id(rows) in fwd and id(pre_idx[_seg_i][1]) in fwd, "record_stream(forward_stream)"
        a._e39_tape.clear()
        assert a._e39_tape._seg_idx is None, "reset by clear()"
        del got[:]


def test_h4_off_computes_on_the_forward_stream_as_before(cuda, monkeypatch):
    _need(V, "rows_sched")
    s = _h4_sched(cuda)
    calls = []
    real = FO._e39_fast_rows
    monkeypatch.setattr(FO, "_e39_fast_rows", lambda sch, b: calls.append(cuda.cur.name) or real(sch, b))
    _h4_launch(cuda, s, _h4_batch(3), False)
    assert calls == ["forward"] and s._e39_tape._seg_idx is None and getattr(s, "_e39_rows_pre", None) is None
    monkeypatch.setenv(H4, "1")
    s2 = _h4_sched(cuda)
    del calls[:]
    _h4_launch(cuda, s2, _h4_batch(3), True)
    assert calls == ["schedule"], "with the flag: computed once, on the schedule stream"


def test_h4_a_slot_of_another_launch_is_never_used(cuda, monkeypatch):
    _need(V, "rows_sched")
    monkeypatch.setenv(H4, "1")
    s = _h4_sched(cuda)
    batch = _h4_batch(4)
    V.rows_sched(s, batch, 99)  # computed for another launch epoch
    stale = s._e39_rows_pre
    with cuda.ctx(s.forward_stream):
        FO.e37_pre_forward(s, batch)
    assert s._e39_rows_pre is None and s._e39_tape._seg_idx is None
    assert all(x[1] is not stale["rows"][0] for x in s._e39_tape._seg_open), "recomputed, not the stale rows"
    s._e39_tape.clear()
    s._e39_tape.epoch = None
    s._engine_paused = True
    V.rows_sched(s, batch, 41)
    assert s._e39_rows_pre is None, "the pre-forward would not take it: nothing computed"


def test_h4_a_failure_keeps_both_fallbacks(cuda, monkeypatch, caplog):
    _need(V, "rows_sched")
    monkeypatch.setenv(H4, "1")
    caplog.set_level(logging.WARNING)

    def boom(sch, b):
        raise RuntimeError("rows exploded")

    monkeypatch.setattr(FO, "_e39_fast_rows", boom)
    s = _h4_sched(cuda)
    _h4_launch(cuda, s, _h4_batch(5), True)
    assert not s._e39_tape.fast and s._e39_tape.epoch == 41, "the taps take the step"
    assert "fast rows failed at epoch 41" in caplog.text and "rows exploded" in caplog.text
    from sglang.srt.managers import dsv4_graphs_recover as gr

    class Stop(Exception):
        pass

    def fail_stop(site, detail):
        raise Stop(site)

    monkeypatch.setattr(gr, "fail_stop", fail_stop)
    monkeypatch.setenv("GHOSTSERVE_DSV4_GRAPHS_RECOVER", "1")
    s2 = _h4_sched(cuda)
    with pytest.raises(Stop, match="fast_rows_none"):
        _h4_launch(cuda, s2, _h4_batch(5), True)


def test_h4_secondary_tape_never_shares_the_indices(cuda):
    _need(V, "rows_sched")
    s = _h4_sched(cuda)
    s._e39_tape._seg_idx = {0: "stale"}
    s.ps = SimpleNamespace(tp_rank=0)
    V.arm(s)
    assert s._e39_tape2._seg_idx is None
    mine = {0: (None, None)}
    s._e39_tape.begin_fast(1, [None] * 4, seg_idx=mine)
    s._e39_tape.clear()
    assert mine == {0: (None, None)}, "rebound, never mutated in place"


def test_h4_is_placed_after_the_drain_and_before_the_forward_wait():
    _need(V, "rows_sched")
    src = open(V.__file__).read()
    loop = src[src.index("def overlap_loop"):]
    drain = loop.index("s._e39_orphan = None\n        result = None")
    call = loop.index("rows_sched(s, batch, epoch)")
    wait = loop.index("s.forward_stream.wait_stream(s.schedule_stream)")
    assert drain < call < wait


def test_h4_arm_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H4, "1")
    assert {t.split(":", 1)[0] for t, ok in terms() if not ok} == {"e39_h4h_h4_l5", "e39_h4h_h4_fast"}
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_OVERLAP", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_FAST", "1")
    assert [t for t, ok in terms() if not ok] == []


# ================================================================================================== H5


def _interp():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("the kernels run on the CPU only under TRITON_INTERPRET=1")
    pytest.importorskip("triton")


@pytest.mark.parametrize("width", [64, 36, 4096])
def test_h5_masked_fold_equals_the_fold(width):
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg

    _need(pg, "_kernel_masked")
    g = torch.Generator().manual_seed(width)
    base = torch.randint(0, 256, (20, width), dtype=torch.uint8, generator=g)
    idx = torch.tensor([3, 7, 3, 19, 25, -1, 0, 7, 40], dtype=torch.int64)  # repeats, and three rows outside
    data = torch.randint(0, 256, (idx.numel(), width), dtype=torch.uint8, generator=g)
    err = pg.error_counter("cpu")
    out = {}
    for masked in (False, True):
        buf = base.clone()
        e0 = int(err.item())
        pg.xor_scatter_(buf, idx, data, masked=masked)
        out[masked] = (buf, int(err.item()) - e0)
    assert torch.equal(out[True][0], out[False][0])
    assert out[True][1] == out[False][1] == 3, "each refused row counted once, by its first program only"
    want = base.clone()
    for k, r in enumerate(idx.tolist()):
        if 0 <= r < 20:
            want[r] ^= data[k]
    assert torch.equal(out[True][0], want)


def test_h5_masked_gather_equals_the_gather(monkeypatch):
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_l1 as pl

    _need(pl, "_kernels_masked")
    g = torch.Generator().manual_seed(9)
    recs = [torch.randint(0, 256, (n, 64), dtype=torch.uint8, generator=g) for n in (10, 6, 10)]
    rows = torch.tensor([1, 5, 9, 12, -2, 0], dtype=torch.int64)  # 9 is outside record 1, 12 and -2 outside all
    err = pl.error_counter("cpu")
    out = {}
    for masked in (False, True):
        if masked:
            monkeypatch.setenv(H5, "1")
        seg = pl.SegmentGather(recs)
        a = torch.zeros((3, rows.numel(), 64), dtype=torch.uint8)
        b = torch.zeros_like(a)
        e0 = int(err.item())
        seg.gather(rows, a)
        seg.gather_xor(rows, a, b)
        out[masked] = (a, b, int(err.item()) - e0)
    assert torch.equal(out[True][0], out[False][0]) and torch.equal(out[True][1], out[False][1])
    assert out[True][2] == out[False][2] == 2 * (2 * 3 + 1), "refusals counted as before (two launches)"


def test_h5_warm_compiles_every_alignment_and_changes_nothing():
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg

    warm = _need(pg, "warm_masked")
    buf = torch.randint(0, 256, (8, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    before, e0 = buf.clone(), int(pg.error_counter("cpu").item())
    assert warm(buf) == 4
    assert torch.equal(buf, before) and int(pg.error_counter("cpu").item()) == e0
    assert warm(torch.zeros(4, 7, dtype=torch.uint8)) == 0, "a width the kernel does not fold: nothing to warm"


def test_h5_arm_warm_and_loader():
    loader = _need(dp, "_gpu")
    mod = loader()
    assert mod is dp._GPU_MOD and hasattr(mod, "warm_masked") and mod.__name__ == "dsv4_parity_gpu_sibling"
    # The arm warm is now EXECUTED by the fold-warm tests of the fix section


def test_h5_arm_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H5, "1")
    assert [t for t, ok in terms() if not ok] == []
    monkeypatch.setenv(H5, "on")
    assert [t.split(":", 1)[0] for t, ok in terms() if not ok] == ["e39_h4h_flag"]


_JIT = r'''
import importlib.util, json, os, re, sys
sys.dont_write_bytecode = True
out = {"key": {}, "compile": {}, "sass": {}, "triton": None, "errors": []}
try:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    out["triton"] = triton.__version__

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    base = os.path.join(os.environ["E39_RT_CHECK"], "sglang/srt/mem_cache")
    # the production module names (dsv4_parity loads both by path under these names)
    pg = load("dsv4_parity_gpu_sibling", os.path.join(base, "dsv4_parity_gpu.py"))
    pl = load("dsv4_parity_l1_sibling", os.path.join(base, "dsv4_parity_l1.py"))
    out["key"]["dev.fold"] = pg._kernel().cache_key
    out["key"]["dev.gather"] = pl._kernels().cache_key
    out["key"]["dev.fold_m"] = pg._kernel_masked().cache_key
    out["key"]["dev.gather_m"] = pl._kernels_masked().cache_key
    if hasattr(pl, "_multi_kernel"):
        out["key"]["dev.multi"] = pl._multi_kernel().cache_key
    sig_f = {"par": "*i64", "idx": "*i64", "dat": "*i64", "err": "*i32", "n_words": "i32", "n_rows": "i32"}
    sig_g = {"tab": "*i64", "lim": "*i64", "rows": "*i64", "old": "*i64", "out": "*i64", "err": "*i32", "n": "i32",
             "n_words": "i32"}
    sig_m = {"table": "*i64", "err": "*i32", "old": "*i64", "body": "*i64"}
    todo = [("fold", pg._kernel(), sig_f, {"BLOCK": 256}),
            ("fold_m", pg._kernel_masked(), sig_f, {"BLOCK": 256}),
            ("gather", pl._kernels(), sig_g, {"HAS_OLD": True, "WORD": 8, "BLOCK": 256}),
            ("gather_m", pl._kernels_masked(), sig_g, {"HAS_OLD": True, "WORD": 8, "BLOCK": 256})]
    if hasattr(pl, "_multi_kernel"):
        for has_old in (False, True):
            todo.append(("multi_old%d" % int(has_old), pl._multi_kernel(), sig_m,
                         {"NSEG": 8, "F": pl.MULTI_F, "HAS_OLD": has_old, "BLOCK": 256}))
    if hasattr(pg, "_kernel_relaxed"):
        out["key"]["dev.fold_r"] = pg._kernel_relaxed(False).cache_key
        out["key"]["dev.fold_rm"] = pg._kernel_relaxed(True).cache_key
        todo.append(("fold_r", pg._kernel_relaxed(False), sig_f, {"BLOCK": 256}))
        todo.append(("fold_rm", pg._kernel_relaxed(True), sig_f, {"BLOCK": 256}))
    for name, fn, sig, cons in todo:
        attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(sig) if sig[n].startswith("*")}
        try:
            c = triton.compile(ASTSource(fn, signature=sig, constexprs=cons, attrs=attrs),
                               target=GPUTarget("cuda", 90, 32), options=dict(num_warps=4, num_stages=1))
            out["compile"][name] = len(c.asm["cubin"]) > 0
            ops = [ln.split("\t")[-1].strip().rstrip(";") for ln in c.asm["sass"].splitlines() if "\t" in ln]
            out["sass"][name] = {"n": len(ops),
                                 "membar": sum(1 for o in ops if "MEMBAR" in o),
                                 "atomg_add": sum(1 for o in ops if re.search(r"ATOMG\.E\.ADD", o)),
                                 "redg_add": sum(1 for o in ops if re.search(r"REDG\.E\.ADD", o)),
                                 "cctl": sum(1 for o in ops if "CCTL" in o),
                                 "atomg_xor": sum(1 for o in ops if re.search(r"ATOMG\.E\.XOR", o)),
                                 "redg_xor": sum(1 for o in ops if re.search(r"REDG\.E\.XOR", o)),
                                 "xor_any": sum(1 for o in ops if re.search(r"(ATOMG|REDG|ATOM|RED)\.E\.XOR", o))}
        except Exception as ex:
            out["compile"][name] = repr(ex)[:300]
except Exception:
    import traceback
    out["errors"].append(traceback.format_exc()[-1500:])
print("CHILD_REPORT " + json.dumps(out))
'''


@pytest.fixture(scope="module")
def jit(tmp_path_factory):
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["E39_RT_CHECK"] = RT
    env["TRITON_CACHE_DIR"] = str(tmp_path_factory.mktemp("tcache"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, "-c", _JIT], env=env, capture_output=True, text=True, timeout=900)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHILD_REPORT ")]
    assert line, (p.stdout[-2000:], p.stderr[-2000:])
    return json.loads(line[-1][len("CHILD_REPORT "):])


def test_h5_offline_sm90_compile_and_the_counter_tail(jit):
    names = ("fold", "fold_m", "gather", "gather_m")
    assert all(jit["compile"].get(k) is True for k in names), jit["compile"]
    s = jit["sass"]
    # flag off: every program ends in a fenced counter atomic (MEMBAR, ATOMG.E.ADD, CCTL). Masked: one predicated,
    # unfenced reduction, taken only by a program that refuses a row
    for k in ("fold", "gather"):
        on, off = s[k + "_m"], s[k]
        assert off["atomg_add"] == 1 and on["atomg_add"] == 0 and on["redg_add"] == 1, (k, off, on)
        assert on["membar"] == off["membar"] - 1 and on["cctl"] == off["cctl"] - 1, (k, off, on)
        assert on["n"] < off["n"], (k, off, on)


# ================================================================================================== H6


def _h6_tape(monkeypatch, recs, inplace, shadow=False):
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    if inplace:
        monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    else:
        monkeypatch.delenv("GHOSTSERVE_DSV4_LOG_INPLACE", raising=False)
    t = dp.StepTape(recs, FAMS)
    t.set_segments(GROUPS)
    if shadow:
        t.shadow = dp.StepTape(recs, FAMS)
    return t


def _h6_rows(rng, bad):
    """Rows for SHAPES (records 1 and 2 share one tensor): some segments empty, and with `bad` rows outside a record."""
    def pick(limit, k):
        out = rng.sample(range(1, limit), k)
        if bad and out:
            out[0] = limit + 5
        return out
    return _rows4(pick(12, rng.randrange(0, 4)), pick(12, rng.randrange(1, 5)), pick(24, rng.randrange(0, 3)))


def test_h6_tape_equals_the_l1_tape(monkeypatch):
    _interp()
    _need(dp.StepTape, "_begin_multi")
    g = torch.Generator().manual_seed(6)
    base = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in SHAPES]
    ra, rb = [r.clone() for r in base], [r.clone() for r in base]
    a, b = _h6_tape(monkeypatch, ra, True), _h6_tape(monkeypatch, rb, False)
    assert a._multi is not None and b._multi is None
    err = dp._l1().error_counter("cpu")
    rng = random.Random(12)
    for E in range(1, 31):
        bad = E % 7 == 3
        rows = _h6_rows(rng, bad)
        before = [r.clone() for r in ra]
        e0 = int(err.item())
        a.begin_fast(E, rows)
        e1 = int(err.item())
        b.begin_fast(E, rows)
        e2 = int(err.item())
        assert e1 - e0 == e2 - e1, "the same refusals in the begin pass"
        assert [x[0] for x in a._seg_open] == [x[0] for x in b._seg_open]
        for x, y in zip(a._seg_open, b._seg_open):
            assert x[1] is y[1] and torch.equal(x[2], y[2]), ("old", E)
        for rec_a, rec_b, rr in zip(ra, rb, rows):  # the forward's writes, inside the step's rows (the superset)
            for r in rr.tolist():
                if 0 <= r < rec_a.shape[0] and rng.random() < 0.7:
                    v = torch.tensor([rng.randrange(256) for _ in range(rec_a.shape[1])], dtype=torch.uint8)
                    rec_a[r], rec_b[r] = v, v.clone()
        e0 = int(err.item())
        a.finish_fast()
        e1 = int(err.item())
        b.finish_fast()
        e2 = int(err.item())
        assert e1 - e0 == e2 - e1, "the same refusals in the close pass"
        assert len(a.segment_deltas) == len(b.segment_deltas)
        for (_x, ia, da), (_y, ib, db) in zip(a.segment_deltas, b.segment_deltas):
            assert torch.equal(ia, ib) and torch.equal(da, db), ("delta", E)
        blob = dp.pack_deltas(b.segment_deltas, merge=False)
        dst = torch.zeros(blob.numel(), dtype=torch.uint8)
        assert V.pack_body_into(dst, a.segment_deltas, a.inplace_body()) == blob.numel()
        assert torch.equal(dst, blob), ("one-copy pack", E)
        if E % 5 == 0 and not bad:  # a rollback of this step: both restore the same bytes
            assert a.settle(E - 1) == "restored" and b.settle(E - 1) == "restored"
            assert all(torch.equal(x, y) for x, y in zip(ra, rb))
            assert fast_equal(before, ra)
            assert a._inpl is None
        else:
            a.clear()
            b.clear()
        a.epoch = b.epoch = None


def fast_equal(x, y):
    """Equal outside the rows a write can reach only through padding (row 0 of every record, the dummy rows)."""
    return all(torch.equal(p[1:], q[1:]) for p, q in zip(x, y))


def test_h6_shadow_deltas_equal(monkeypatch):
    _interp()
    _need(dp.StepTape, "_begin_multi")
    g = torch.Generator().manual_seed(7)
    base = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in SHAPES]
    ra, rb = [r.clone() for r in base], [r.clone() for r in base]
    a, b = _h6_tape(monkeypatch, ra, True, shadow=True), _h6_tape(monkeypatch, rb, False, shadow=True)
    rows = _rows4([2, 5], [3], [7, 9])
    a.begin_fast(1, rows)
    b.begin_fast(1, rows)
    for rec_a, rec_b in zip(ra, rb):
        rec_a[3] ^= 9
        rec_b[3] ^= 9
    a.finish_fast()
    b.finish_fast()
    assert len(a.deltas) == len(b.deltas) > 0
    for (x0, x1, x2), (y0, y1, y2) in zip(a.deltas, b.deltas):
        assert x0 == y0 and x1 is y1 and torch.equal(x2, y2)


def test_h6_refuses_what_it_cannot_lay_out(monkeypatch):
    _interp()
    pl = dp._l1()
    _need(pl, "MultiGather")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    t = dp.StepTape([torch.zeros(6, 12, dtype=torch.uint8)], ["swa"])
    with pytest.raises(ValueError, match="multiple of 8"):
        t.set_segments([[0]])
    sg = pl.SegmentGather([torch.zeros(6, 16, dtype=torch.uint8)])
    with pytest.raises(ValueError, match="one row-base tensor"):
        pl.MultiGather([sg], [])
    mg = pl.MultiGather([sg], [torch.zeros(1, dtype=torch.int64)])
    with pytest.raises(ValueError, match="contiguous int64"):
        mg.plan([torch.tensor([1, 2], dtype=torch.int32)])
    idle = mg.plan([None])
    assert idle["programs"] == 0 and idle["used"] == [] and idle["body_words"] == 0, "an idle step launches nothing"
    with pytest.raises(RuntimeError, match="in-place body"):
        V.pack_body_into(torch.zeros(64, dtype=torch.uint8),
                         [(-1, torch.tensor([1]), torch.zeros(1, 16, dtype=torch.uint8))], torch.zeros(5, dtype=torch.int64))


def test_h6_warm_fold(monkeypatch):
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg

    warm = _need(pg, "warm_fold")
    buf = torch.randint(0, 256, (8, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    before = buf.clone()
    assert warm(buf) == 4 and torch.equal(buf, before)


class _L1Proxy:
    """The real L1 module, with its counter read at the (fake) CUDA device answered by the CPU counter."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, k):
        return getattr(self._real, k)

    def error_counter(self, dev):
        return self._real.error_counter("cpu")


def test_h6_close_and_commit_one_launch_per_pass_and_the_same_log(cuda, monkeypatch, tmp_path):
    _interp()
    _need(V, "pack_body_into")
    monkeypatch.setattr(dp, "_L1_MOD", None)
    real = dp._l1()
    monkeypatch.setattr(dp, "_L1_MOD", _L1Proxy(real))
    launches = []

    def wrap(get, what):
        def outer():
            k = get()

            class _K:
                def __getitem__(self, grid):
                    def run(*a, **kw):
                        launches.append((cuda.cur.name, what, bool(kw.get("HAS_OLD"))))
                        return k[grid](*a, **kw)
                    return run
            return _K()
        return outer

    monkeypatch.setattr(real, "_kernels", wrap(real._kernels, "single"))
    monkeypatch.setattr(real, "_multi_kernel", wrap(real._multi_kernel, "multi"))
    into = []
    real_into = V.pack_into
    monkeypatch.setattr(V, "pack_into", lambda dst, items: into.append(1) or real_into(dst, items))
    real_pack = V.pack_async
    monkeypatch.setattr(V, "pack_async", lambda items, dev: real_pack(items, torch.device("cpu")))
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    runs = {}
    for mode in ("off", "h3", "h3h6"):
        monkeypatch.delenv(H3, raising=False)
        monkeypatch.delenv("GHOSTSERVE_DSV4_LOG_INPLACE", raising=False)
        if mode != "off":
            monkeypatch.setenv(H3, "1")
        if mode == "h3h6":
            monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
        s = _h3_sched(cuda, tmp_path, mode)
        del launches[:], into[:]
        rng = random.Random(21)
        for E in range(1, 13):
            n0 = len(launches)
            n12 = rng.randrange(1, 4)
            rows = _rows4(rng.sample(range(1, 12), rng.randrange(0, 3)), rng.sample(range(1, 12), n12),
                          rng.sample(range(1, 24), rng.randrange(1, 3)))
            with cuda.ctx(s.forward_stream):
                s._e39_tape.begin_fast(E, rows)
            for rec in s.recs:
                for r in rng.sample(range(1, rec.shape[0]), 2):
                    rec[r] ^= rng.randrange(1, 256)
            with cuda.ctx(s.forward_stream):
                V.close_enqueue(s, E)
            V.log_finish(s, E)
            s._e39_tape.clear()
            s._e39_tape.epoch = None
            step = launches[n0:]
            assert all(st == "forward" for st, _w, _h in step), step
            if mode == "h3h6":
                assert [(w, h) for _st, w, h in step] == [("multi", False), ("multi", True)], step
            else:
                used = sum(1 for x in rows[:1] + rows[1:2] + rows[3:] if x.numel())
                assert [w for _st, w, _h in step] == ["single"] * (2 * used), step
        if mode == "h3h6":
            assert into == [], "the one-copy pack of the body, never the per-item copies"
        runs[mode] = s
    for mode in ("h3", "h3h6"):
        for E in range(1, 13):
            x, y = runs["off"]._e39_log.read(E), runs[mode]._e39_log.read(E)
            assert x is not None and y is not None and torch.equal(x, y), (mode, E)
        for w in runs["off"]._e39_acc.widths:
            assert torch.equal(runs["off"]._e39_acc.buffer(w), runs[mode]._e39_acc.buffer(w)), (mode, w)
            assert torch.equal(runs["off"]._e39_dirty[w], runs[mode]._e39_dirty[w]), (mode, w)


def test_h6_hand_over_and_arm_never_share_the_step_buffers(monkeypatch):
    _interp()
    _need(dp.StepTape, "_begin_multi")
    recs = [torch.randint(0, 256, s, dtype=torch.uint8) for s in SHAPES]
    t = _h6_tape(monkeypatch, recs, True)
    s = SimpleNamespace(_e39_tape=t, ps=SimpleNamespace(tp_rank=0))
    t._inpl = ("stale",)
    V.arm(s)
    assert s._e39_tape2._inpl is None and s._e39_tape2._multi is t._multi
    t._inpl = None
    t.begin_fast(4, _rows4([1], [2], [3]))
    t.finish_fast()
    body = t.inplace_body()
    V.hand_over(s, 4)
    assert t._inpl is None and s._e39_tape2._seg_open
    # the handed-over items still hold the step's body (a dtype view shares its storage, which record_stream marks)
    for _r, idx, data in s._e39_tape2.segment_deltas:
        assert idx.untyped_storage().data_ptr() == data.untyped_storage().data_ptr() == \
            body.untyped_storage().data_ptr()


def test_h4_with_h6_leaves_the_indices_to_the_kernel(cuda, monkeypatch):
    _interp()
    _need(dp.StepTape, "_begin_multi")
    monkeypatch.setattr(dp, "_L1_MOD", None)  # the real L1 module (the fixture's fake has no SegmentGather)
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    monkeypatch.setenv(H4, "1")
    s = _h4_sched(cuda)
    batch = _h4_batch(8)
    V.rows_sched(s, batch, 41)
    pre = s._e39_rows_pre
    assert pre["rows"] is not None and pre["seg_idx"] is None, "no index computed for the in-place close"
    with cuda.ctx(s.forward_stream):
        FO.e37_pre_forward(s, batch)
    t = s._e39_tape
    assert t.fast and t._inpl is not None and t._seg_idx is None
    assert t._seg_open and all(x[1] is pre["rows"][GROUPS[x[0]][0]] for x in t._seg_open), "the schedule rows"
    t.finish_fast()
    for (seg_i, rows, _old), (_r, idx, _d) in zip(t._seg_open, t.segment_deltas):
        want = (t._segments[seg_i][2].view(-1, 1) + rows.view(1, -1)).reshape(-1)
        assert torch.equal(idx, want)


def test_h6_arm_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    assert {t.split(":", 1)[0] for t, ok in terms() if not ok} == {"e39_h4h_h6_l1", "e39_h4h_h6_h3", "e39_h4h_h6_l5"}
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_OVERLAP", "1")
    monkeypatch.setenv(H3, "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_BEHIND", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GPU_FOLD", "1")
    assert [t for t, ok in terms() if not ok] == []


def test_h6_offline_sm90_compile(jit):
    if "dev.multi" not in jit["key"]:
        pytest.skip("no H6 kernel in this tree")
    for k in ("multi_old0", "multi_old1"):
        assert jit["compile"].get(k) is True, jit["compile"]
        sass = jit["sass"][k]
        assert sass["atomg_add"] == 0 and sass["redg_add"] == 1 and sass["membar"] == 0, (k, sass)


def test_h1_close_takes_the_narrow_prefetch_only_when_useful(cuda, monkeypatch, tmp_path):
    _need(V, "jrows_useful")
    monkeypatch.setenv(G1, "1")
    real_pack = V.pack_async
    monkeypatch.setattr(V, "pack_async", lambda items, dev: real_pack(items, torch.device("cpu")))
    rt = torch.arange(4 * 64, dtype=torch.int32).view(4, 64).clone()
    req = _Req("q", 2, range(20), [1])
    F.rows_record(req, rt, 2, 19, 0)  # a J2 row cache of 19 entries under the current key
    req.kv_committed_len = 21
    dec = SimpleNamespace(is_extend_in_batch=False, forward_mode=_FM("decode"))
    ext = SimpleNamespace(is_extend_in_batch=True, forward_mode=_FM("decode"))
    for h1, q, batch, want in ((False, None, None, "whole"), (True, deque(), dec, "narrow"),
                               (True, None, dec, None), (True, deque(), ext, None)):
        if h1:
            monkeypatch.setenv(H1, "1")
        s = _h3_sched(cuda, tmp_path, f"g1_{h1}_{want}_{batch is ext}")
        s.req_to_token_pool = SimpleNamespace(req_to_token=rt, req_generation=torch.zeros(4, dtype=torch.int64))
        s.running_batch = SimpleNamespace(reqs=[req])
        s._e39_q_epochs, s._e39_chunk, s._e39_last_verify = q, 128, 0
        s._e39_tape.begin_fast(3, _rows4([1], [2], [3]))
        with cuda.ctx(s.forward_stream):
            V.close_enqueue(s, 3, batch=batch)
        ent = (getattr(s, "_e39_jrows", None) or {}).get(3)
        if want is None:
            assert ent is None
        else:
            buf = ent["rows"][2][2]
            if want == "whole":
                assert torch.is_tensor(buf) and buf.numel() == 21, "G1 alone: the whole-row prefetch"
            else:
                assert (buf.lo, buf.hi, buf.buf.numel()) == (18, 21, 4)
            assert ent["ev"] is s._e39_closed[3]["ev"]
        monkeypatch.delenv(H1, raising=False)


# ================================================================================================== H7

H7 = "GHOSTSERVE_DSV4_FOLD_RELAXED"


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("width", [64, 36, 4096])
def test_h7_relaxed_fold_equals_the_fenced_fold(monkeypatch, masked, width):
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg

    _need(pg, "_kernel_relaxed")
    monkeypatch.delenv(H7, raising=False)
    g = torch.Generator().manual_seed(width + int(masked))
    base = torch.randint(0, 256, (20, width), dtype=torch.uint8, generator=g)
    idx = torch.tensor([3, 7, 3, 19, 25, -1, 0, 7, 40, 3], dtype=torch.int64)  # repeats, three rows outside
    data = torch.randint(0, 256, (idx.numel(), width), dtype=torch.uint8, generator=g)
    err = pg.error_counter("cpu")
    out = {}
    for relaxed in (False, True):
        if relaxed:
            monkeypatch.setenv(H7, "1")
        buf = base.clone()
        e0 = int(err.item())
        pg.xor_scatter_(buf, idx, data, masked=masked)
        out[relaxed] = (buf, int(err.item()) - e0)
    assert torch.equal(out[True][0], out[False][0]) and out[True][1] == out[False][1] == 3


def test_h7_accumulator_and_absorb_equal_the_fenced_fold(monkeypatch):
    """The accumulator (fold_items, one call per commit) and the keeper's absorb of packed blobs, relaxed against
    fenced, over a stream of steps whose items repeat rows within and across steps."""
    _interp()
    _need(dp._gpu(), "_kernel_relaxed")
    shapes = [(12, 24), (12, 16), (12, 16), (24, 8)]
    stores = {}
    for relaxed in (False, True):
        if relaxed:
            monkeypatch.setenv(H7, "1")
        else:
            monkeypatch.delenv(H7, raising=False)
        acc = dp.ParityStore(shapes, device="cpu")
        keeper = dp.ParityStore(shapes, device="cpu")
        g = torch.Generator().manual_seed(77)
        for E in range(1, 25):
            items = []
            for w, rows in ((24, 12), (16, 24), (8, 24)):
                n = int(torch.randint(1, 6, (1,), generator=g))
                idx = torch.randint(1, rows, (n,), dtype=torch.int64, generator=g)
                items.append((-1, idx, torch.randint(0, 256, (n, w), dtype=torch.uint8, generator=g)))
            acc.fold_items(items)
            keeper.absorb(E, [dp.pack_deltas(items, merge=False)], heads=[dp.blob_head(items)])
        stores[relaxed] = (acc, keeper)
    for w in stores[False][0].widths:
        assert torch.equal(stores[False][0].buffer(w), stores[True][0].buffer(w)), ("accumulator", w)
        assert torch.equal(stores[False][1].buffer(w), stores[True][1].buffer(w)), ("keeper", w)
        assert bool(stores[True][0].buffer(w).any())


def test_h7_arm_warm_and_terms(monkeypatch):
    terms = _need(FO, "_e39_h4h_terms")
    monkeypatch.setenv(H7, "1")
    assert [t.split(":", 1)[0] for t, ok in terms() if not ok] == ["e39_h4h_h7_gpu_fold"]
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GPU_FOLD", "1")
    assert [t for t, ok in terms() if not ok] == []
    monkeypatch.setenv(H7, "on")
    assert "e39_h4h_flag" in {t.split(":", 1)[0] for t, ok in terms() if not ok}


def test_h7_warm_selects_the_relaxed_fold(monkeypatch):
    _interp()
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg

    _need(pg, "_kernel_relaxed")
    seen = []
    real = pg._kernel_relaxed
    monkeypatch.setattr(pg, "_kernel_relaxed", lambda m: seen.append(bool(m)) or real(m))
    monkeypatch.setenv(H7, "1")
    buf = torch.randint(0, 256, (8, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    before = buf.clone()
    assert pg.warm_fold(buf) == 4 and torch.equal(buf, before)
    assert seen == [False] * 4
    monkeypatch.setenv(H5, "1")
    del seen[:]
    assert pg.warm_fold(buf) == 4 and seen == [True] * 4, "with H5 the relaxed fold with the masked counter"


def test_h7_offline_sm90_no_fence_per_word(jit):
    if "dev.fold_r" not in jit["key"]:
        pytest.skip("no H7 kernel in this tree")
    k, s = jit["key"], jit["sass"]
    assert len({k["dev.fold"], k["dev.fold_m"], k["dev.fold_r"], k["dev.fold_rm"]}) == 4
    assert jit["compile"].get("fold_r") is True and jit["compile"].get("fold_rm") is True, jit["compile"]
    fenced, r, rm = s["fold"], s["fold_r"], s["fold_rm"]
    assert fenced["atomg_xor"] >= 1 and fenced["membar"] == fenced["atomg_xor"] + 1, fenced  # a fence per XOR word
    assert r["xor_any"] == fenced["xor_any"] and r["membar"] == 1, r  # only the earlier counter's fence is left
    assert rm["xor_any"] == fenced["xor_any"] and rm["membar"] == 0 and rm["cctl"] == 0, rm
    assert rm["n"] < r["n"] < fenced["n"], (fenced["n"], r["n"], rm["n"])


# ================================================================================================== the G1 and G2 values


@pytest.mark.parametrize("flag", [G1, G2])
def test_g1_and_g2_flag_values_are_bound_at_arm(monkeypatch, flag):
    terms = _need(FO, "_e39_h4h_terms")
    assert [t for t, ok in terms() if not ok] == [], "unset: no term, the default contract"
    monkeypatch.setenv(flag, "1")
    if flag == G2:  # G2 alone keeps the stale-mark path and is refused, with H2 it arms
        assert [t.split(":", 1)[0] for t, ok in terms() if not ok] == ["e39_h4g_g2_h2"]
        monkeypatch.setenv(H2, "1")
    assert not [t for t, ok in terms() if not ok and t.startswith("e39_h4g")]
    for bad in ("0", "yes", " 1", "2", "true"):
        monkeypatch.setenv(flag, bad)
        assert [t for t, ok in terms() if not ok] == [f"e39_h4g_flag: {flag} must be 1 or unset"], bad
        assert any(t.startswith("e39_h4g_flag") for t, ok in FO._e39_h4_terms(None) if not ok)


# ================================================================================================== H1 at the journal blob


def test_h1_journal_blob_equals_the_flag_off_journal(cuda, monkeypatch):
    _need(V, "jrows_prefetch_narrow")
    rt = torch.randint(0, 1 << 20, (6, 1024), dtype=torch.int32)
    gen = torch.zeros(6, dtype=torch.int64)
    sp = SimpleNamespace(temperature=0.7, top_p=0.9, top_k=20, max_new_tokens=500, ignore_eos=False,
                         stop_token_ids=[2], skip_special_tokens=True, spaces_between_special_tokens=True,
                         no_stop_trim=False)

    def build():
        reqs = [_Req("a", 1, range(60), [4]), _Req("b", 2, range(15), [8, 9])]
        for r in reqs:
            r.kv_committed_len = len(r.origin_input_ids) + len(r.output_ids)  # at the pre-prepare snapshot
            r.sampling_params, r.eos_token_ids = sp, [1]
            r.surr_and_decode_ids = list(r.output_ids)
            r.read_offset, r.decoded_text, r.stream = 3, "x", True
        s = _l5_sched(rt, gen, reqs)
        s.token_to_kv_pool_allocator = _Alloc([_dev(torch.arange(6)), {"f": _dev(torch.arange(3) * 5)}],
                                              _dev(torch.arange(40)))
        s.token_to_kv_pool_allocator.full_to_swa_index_mapping = s.token_to_kv_pool_allocator._pool\
            .full_to_swa_index_mapping
        return s

    sa, sb = build(), build()
    rng = random.Random(5)
    prefs, hits, used = {}, 0, 0
    for E in range(1, 41):
        # iteration E + 1: the pre-prepare snapshot of E, prepare(E + 1), the close of E + 1 (its prefetch), then
        # process(E) and the journal of E
        toks = [rng.randrange(150000) for _ in sa.running_batch.reqs]
        for s, flags in ((sa, True), (sb, False)):
            for f in (G1, H1):
                if flags:
                    monkeypatch.setenv(f, "1")
                else:
                    monkeypatch.delenv(f, raising=False)
            s._e39_q_epochs = deque([E])
            V.ovl_pre_snapshot(s)
            for r in s.running_batch.reqs:
                if s is sa:
                    rt[r.req_pool_idx, r.kv_committed_len] = rng.randrange(1 << 20)
                r.kv_committed_len += 1
            if flags:
                prefs[E + 1] = {"rows": V.jrows_prefetch_narrow(s, E + 1), "ev": None}
            for r, tok in zip(s.running_batch.reqs, toks):
                r.output_ids.append(tok)
                r.surr_and_decode_ids.append(tok)
            snap = V.ovl_finalize(s, E, SimpleNamespace(reqs=s.running_batch.reqs))
            pref = prefs.pop(E, None) if flags else None
            F.jrows_set(pref)
            try:
                blob = FO._e39_journal_blob(s, E, overlay=V.ovl_journal_overlay(snap))
            finally:
                F.jrows_set(None)
            if flags:
                a = blob
                hits += int((pref or {}).get("hit", 0))
                used += int(bool(snap.get("host", {}).get("used")))
            else:
                assert blob == a, E
    for f in (G1, H1):
        monkeypatch.delenv(f, raising=False)
    assert hits >= 2 * 38 and used == 40, (hits, used)
    assert not F.j2_poisoned()


# ================================================================================================== the real omit_live injection


def _omit_gate(monkeypatch, tmp_path):
    sys.path.insert(0, HERE)
    import test_dsv4_commit_gate as harness

    for v in harness.GATE_VARS + harness.H4_VARS + ("GHOSTSERVE_DSV4_DIGEST_LANES", "GHOSTSERVE_DSV4_PARITY_TARGET",
                                                    "GHOSTSERVE_DSV4_PARITY_KEEPERS", "GHOSTSERVE_DSV4_PARITY_REF"):
        monkeypatch.delenv(v, raising=False)
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(monkeypatch, tmp_path, ctrl="omit_live:5", role="survivor")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_LANES", "1")
    stopped = [r.clone() for r in recs]
    tape = SimpleNamespace(fast=True, _segments=[(8, [1], None)], _seg_open=[(0, torch.tensor([4]), None)])
    tgt = SimpleNamespace(ps=SimpleNamespace(tp_rank=harness.MISSING), _e39_target=harness.MISSING, _e39_tape=tape,
                          _e37_manifest=[SimpleNamespace(tensor=t, family=f, layer_id=0) for t, f in zip(stopped, fams)])
    return harness, rf, fo, s, hb, recs, fams, parks, stopped, tgt


def _omit_commit(harness, rf, fo, hb, recs, fams, stopped):
    from sglang.srt.mem_cache import dsv4_digest as dg

    # the stopped rank committed its single-lane digest of its own pool, the survivors rebuild from parity (no flip)
    dg.DigestSlots(fo._e39_digest_prefix(harness.MISSING), lanes=1).write(harness.EPOCH,
                                                                           harness._digests(stopped, fams)[:, :1])
    d = harness._digests(recs, fams)
    hb.publish(f"{rf._K_E39_DNEW}:{harness.GEN}", {"gen": harness.GEN, "epoch": harness.EPOCH, "by": 1,
                                                    "digests": d[:, :1].tolist(), "fp": fo._e39_digest_fp(harness.KEYS),
                                                    "lanes": 1})


def test_omit_live_real_injection_logs_applied_and_parks_single_lane(monkeypatch, tmp_path, caplog):
    """The REAL omit_live injection (`_e39_digest_control_omit` on the target's live row)
    logs APPLIED, flips exactly one byte, writes the application evidence, fires once, and the single-lane gate then
    qualifies it from that evidence and parks by the digest."""
    harness, rf, fo, s, hb, recs, fams, parks, stopped, tgt = _omit_gate(monkeypatch, tmp_path)
    caplog.set_level(logging.INFO)
    fo._e39_digest_control_omit(tgt, 4)  # before the requested epoch: nothing
    assert "omit_live" not in caplog.text and fo._e39_ctrl_evidence_load(harness.MISSING) is None
    assert all(torch.equal(a, b) for a, b in zip(stopped, recs))
    fo._e39_digest_control_omit(tgt, 6)
    assert "[E39_DIGEST_CTRL] omit_live APPLIED: flipped one byte of record 1 family=swa" in caplog.text
    assert "row 4 at epoch 6" in caplog.text
    diff = [(j, (a != b).nonzero().tolist()) for j, (a, b) in enumerate(zip(stopped, recs)) if not torch.equal(a, b)]
    assert diff == [(1, [[4, 0]])], diff
    ev = fo._e39_ctrl_evidence_load(harness.MISSING)
    assert (ev["applied_epoch"], ev["record"], ev["row"], ev["requested"], ev["rank"]) == (6, 1, 4, 5, harness.MISSING)
    fo._e39_digest_control_omit(tgt, 7)  # once only
    assert caplog.text.count("omit_live APPLIED") == 1 and int((stopped[1] != recs[1]).sum()) == 1
    _omit_commit(harness, rf, fo, hb, recs, fams, stopped)
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), harness.GEN, harness.MISSING, "survivor") is False
    line = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]
    assert "ctrl=omit_live applied=True rec=1 row=4 applied_epoch=6 mismatched=[1]" in line
    assert "ctrl_outcome=parked_by_digest" in line
    assert parks and "differs from the reference" in parks[0]


def test_omit_live_waiting_is_not_applied_and_parks_single_lane(monkeypatch, tmp_path, caplog):
    """The single-lane NOT APPLIED case: the control was requested but the target never wrote a protected row (no fast
    step), so the real injection only waits, writes no evidence and flips nothing, and the gate parks it NOT APPLIED
    even though the data agree."""
    harness, rf, fo, s, hb, recs, fams, parks, stopped, tgt = _omit_gate(monkeypatch, tmp_path)
    caplog.set_level(logging.INFO)
    tgt._e39_tape.fast = False
    fo._e39_digest_control_omit(tgt, 6)
    assert "omit_live WAITING: no protected row written at epoch 6" in caplog.text
    assert "APPLIED" not in caplog.text and fo._e39_ctrl_evidence_load(harness.MISSING) is None
    assert all(torch.equal(a, b) for a, b in zip(stopped, recs))
    _omit_commit(harness, rf, fo, hb, recs, fams, stopped)
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), harness.GEN, harness.MISSING, "survivor") is False
    assert parks and "NOT APPLIED" in parks[0], parks




class _BadBases:
    """A segment's row bases whose use fails like a device allocation would."""

    def view(self, *a):
        raise torch.cuda.OutOfMemoryError("simulated: an index allocation failed")


@pytest.mark.parametrize("grec", [False, True])
@pytest.mark.parametrize("where", ["index", "record_stream"])
def test_h4_any_failure_of_the_moved_computation_reaches_the_fallbacks(cuda, monkeypatch, caplog, grec, where):
    """A failure anywhere in rows_sched (an index allocation, a record_stream) is carried to the
    pre-forward, which takes the taps (graphs recovery off) or fails stop (graphs recovery on), never escapes."""
    _need(V, "_seg_rows")
    monkeypatch.setenv(H4, "1")
    caplog.set_level(logging.WARNING)
    s = _h4_sched(cuda)
    t = s._e39_tape
    if where == "index":
        t._segments = [(w, recs, _BadBases()) if i == 1 else (w, recs, b) for i, (w, recs, b) in enumerate(t._segments)]
    else:
        calls = []

        def rec_stream(x, st):
            calls.append(1)
            if len(calls) == 3:  # after the rows, on the first index
                raise RuntimeError("simulated: record_stream failed")

        monkeypatch.setattr(V, "_rec_stream", rec_stream)
    batch = _h4_batch(9)
    V.rows_sched(s, batch, 41)  # never raises
    pre = s._e39_rows_pre
    assert pre is not None and pre["err"] is not None and pre["rows"] is None and pre["seg_idx"] is None
    if grec:
        from sglang.srt.managers import dsv4_graphs_recover as gr

        class Stop(Exception):
            pass

        def fail_stop(site, detail):
            raise Stop(site)

        monkeypatch.setattr(gr, "fail_stop", fail_stop)
        monkeypatch.setenv("GHOSTSERVE_DSV4_GRAPHS_RECOVER", "1")
        with pytest.raises(Stop, match="fast_rows_none"):
            with cuda.ctx(s.forward_stream):
                FO.e37_pre_forward(s, batch)
    else:
        with cuda.ctx(s.forward_stream):
            FO.e37_pre_forward(s, batch)
        assert not t.fast and t.epoch == 41, "the taps take the step"
        assert "fast rows failed at epoch 41" in caplog.text
    assert s._e39_rows_pre is None


def _stream_factory(handles, prios):
    class _S:
        def __init__(self, h):
            self.cuda_stream, self.name = h, f"h{h}"

        def wait_event(self, ev):
            pass

        def wait_stream(self, s):
            pass

    it = iter(handles)

    def factory(*a, **k):
        prios.append(k.get("priority"))
        return _S(next(it))

    factory.priority_range = lambda: (0, -5)
    return factory, _S


def test_h3_fold_stream_is_drawn_at_arm_and_redrawn_away_from_aliases(cuda, monkeypatch, caplog):
    """The fold stream is drawn at arm at the lowest priority and redrawn while it aliases the
    forward or the side stream, the four handles are in the arm line, and the first side fold redraws it once if
    it aliases the schedule stream (drawn after the arm), then keeps it."""
    _need(V, "_arm_fold_stream")
    monkeypatch.setenv(H3, "1")
    prios = []
    factory, _S = _stream_factory([200, 100, 200, 300, 400], prios)
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    caplog.set_level(logging.INFO)
    s = SimpleNamespace(_e39_tape=dp.StepTape([torch.zeros(4, 8, dtype=torch.uint8)], ["swa"]),
                        ps=SimpleNamespace(tp_rank=2), forward_stream=_S(100))
    V.arm(s)
    assert s._e39_vcb_stream.cuda_stream == 200 and s._e39_fold_side_stream.cuda_stream == 300
    assert prios == [None, 0, 0, 0], "the side stream as before, every fold draw at the lowest priority"
    line = [ln for ln in caplog.text.splitlines() if "[E39_V17H] armed" in ln][0]
    assert "forward=0x64 schedule=none vcb_side=0xc8 fold=0x12c fold_priority=0 fold_redraws=2" in line, line
    cur = _S(300)  # the schedule stream the event loop drew: the fold stream's handle
    fs = V._fold_stream(s, cur)
    assert fs.cuda_stream == 400
    assert "fold stream checked rank=2 forward=0x64 schedule=0x12c vcb_side=0xc8 fold=0x190 redraws=1" in caplog.text
    assert V._fold_stream(s, cur) is fs and caplog.text.count("fold stream checked") == 1


def test_fold_stream_draw_gives_up_loudly(monkeypatch):
    _need(V, "_draw_fold_stream")
    factory, _S = _stream_factory([7] * 100, [])
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    with pytest.raises(RuntimeError, match="no fold stream distinct"):
        V._draw_fold_stream([_S(7)])


def _cpu_store(monkeypatch):
    real = dp.ParityStore

    class CPUStore(real):
        def __init__(self, shapes, pin=False, device=None):
            super().__init__(shapes, pin=False, device=("cpu" if device is not None else None))

        def enable_host_mirror(self, every):
            self.mirror_every_asked = every

    monkeypatch.setattr(dp, "ParityStore", CPUStore)


def _warm_lines(caplog):
    return [ln for ln in caplog.text.splitlines() if "[E39_PARITY] fold warmed" in ln]


@pytest.mark.parametrize("flag", [None, H5, "GHOSTSERVE_DSV4_FOLD_RELAXED"])
def test_fold_warm_on_the_non_chunked_keeper(monkeypatch, caplog, flag):
    """The real `_e39_arm_parity` of a non-chunked GPU-fold keeper warms the fold the
    flags select on the keeper's store (and nothing without a flag)."""
    _interp()
    _need(FO, "_e39_warm_folds")
    from sglang.srt.layers.attention.dsv4 import compressor_v2

    monkeypatch.setattr(compressor_v2.CompressorBackendMixin, "_e39_tapped", True, raising=False)
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GPU_FOLD", "1")
    if flag:
        monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 40, 1 << 40))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _cpu_store(monkeypatch)
    recs = [torch.zeros(s, dtype=torch.uint8) for s in SHAPES]
    man = [SimpleNamespace(tensor=r, family=f, layer_id=0, compress_layer_id=j, device_ptr=r.data_ptr())
           for j, (r, f) in enumerate(zip(recs, FAMS))]
    s = SimpleNamespace(_e37_manifest=man, ps=SimpleNamespace(tp_size=2, tp_rank=0),
                        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: SimpleNamespace()))
    caplog.set_level(logging.INFO)
    FO._e39_arm_parity(s)
    assert s._e39_chunk == 0 and s._e39_store is not None and s._e39_store.mirror_every_asked == 16
    lines = _warm_lines(caplog)
    if flag is None:
        assert lines == []
        return
    nw = len(s._e39_store.widths)
    assert len(lines) == 1 and "where=keeper" in lines[0] and f"buffers={nw} launches={4 * nw}" in lines[0], lines
    assert ("masked=1" in lines[0]) == (flag == H5) and ("relaxed=1" in lines[0]) == (flag != H5)


@pytest.mark.parametrize("flag", [None, H5, "GHOSTSERVE_DSV4_LOG_INPLACE", "GHOSTSERVE_DSV4_FOLD_RELAXED"])
def test_fold_warm_on_the_chunk_accumulator(monkeypatch, tmp_path, caplog, flag):
    """The real `_e39_arm_chunk` warms the selected fold on the accumulator (one common warm for H5, H6 and H7)."""
    _interp()
    _need(FO, "_e39_warm_folds")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_CHUNK", "16")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_LOG_MB", "1")
    if flag:
        monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 40, 1 << 40))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: SimpleNamespace(cudaHostRegister=lambda *a: 0))
    monkeypatch.setattr(FO, "_e39_log_prefix", lambda rank: str(tmp_path / f"log_rank{int(rank)}"))
    real_zeros = torch.zeros

    def zeros(*a, **k):
        if str(k.get("device", "")).startswith("cuda"):
            k["device"] = "cpu"
        return real_zeros(*a, **k)

    monkeypatch.setattr(torch, "zeros", zeros)
    _cpu_store(monkeypatch)
    s = SimpleNamespace(_e39_fast={}, _e39_gpu_fold=True, ps=SimpleNamespace(tp_rank=1),
                        _e39_tape=SimpleNamespace(_multi=None, _segments=[0, 1, 2]))
    caplog.set_level(logging.INFO)
    FO._e39_arm_chunk(s, SHAPES)
    lines = _warm_lines(caplog)
    if flag is None:
        assert lines == [] and "in-place log armed" not in caplog.text
        return
    nw = len(s._e39_acc.widths)
    assert len(lines) == 1 and "where=accumulator" in lines[0] and f"launches={4 * nw}" in lines[0], lines
    assert ("in-place log armed rank=1 multi=False segments=3" in caplog.text) == (flag == "GHOSTSERVE_DSV4_LOG_INPLACE")




def _sim_l5(cuda, monkeypatch, tmp_path, mode):
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    for f in (H3, "GHOSTSERVE_DSV4_LOG_INPLACE"):
        monkeypatch.delenv(f, raising=False)
    if mode in ("h3", "h3h6"):
        monkeypatch.setenv(H3, "1")
    if mode == "h3h6":
        monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    s = _h3_sched(cuda, tmp_path, "sim_" + mode)
    V.arm(s)
    prim = s._e39_tape

    def launch(E):
        rng = random.Random(1000 + E)
        rows = _rows4(rng.sample(range(1, 12), rng.randrange(0, 3)), rng.sample(range(1, 12), rng.randrange(1, 4)),
                      rng.sample(range(1, 24), rng.randrange(1, 3)))
        with cuda.ctx(s.forward_stream):
            prim.begin_fast(E, rows)
        for rec, rr in zip(s.recs, rows):
            for r in rr.tolist():
                rec[r] ^= rng.randrange(1, 256)
        with cuda.ctx(s.forward_stream):
            V.close_enqueue(s, E)

    def commit(E):
        V.log_finish(s, E)
        t = V.tape_of(s, E)
        t.clear()
        t.epoch = None

    def encode(E):
        V.strict_fold_check(s, E)
        cuda.log.append((cuda.cur.name, "acc_read", E))
        for w in s._e39_acc.widths:
            s._e39_acc.buffer(w).zero_()
            s._e39_dirty[w].zero_()
        cuda.log.append((cuda.cur.name, "reset", E))

    launch(1)
    V.hand_over(s, 1)
    for E in (1, 2, 3):
        launch(E + 1)
        commit(E)
        if E == 2:
            encode(E)
        V.hand_over(s, E + 1)
    commit(4)  # a drain: the next batch is an extend, so commit 4 runs before any launch
    prim.begin(5)  # the tap step 5 through the synchronous writer
    rows = torch.tensor([2, 7])
    prim.before(0, rows)
    s.recs[0][2] ^= 5
    s.recs[0][7] ^= 9
    prim.after()
    cuda.log.append(("host", "tap_step", 5))
    FO._e39_log_step(s, 5, journal=False)
    prim.clear()
    prim.epoch = None
    launch(6)
    V.hand_over(s, 6)
    for E in (6, 7, 8):
        launch(E + 1)
        commit(E)
        if E == 7:
            encode(E)
        V.hand_over(s, E + 1)
    cuda.log.append(("host", "settle", 8))
    V.settle_tapes(s, 8)  # step 9 is launched and closed, never committed: restored
    cuda.log.append(("host", "rollback", 8))
    V.rollback_to(s, 8)
    return s


def _last(log, i, pred):
    for j in range(i - 1, -1, -1):
        if pred(log[j]):
            return j
    return -1


@pytest.mark.parametrize("mode", ["h3", "h3h6"])
def test_h3_rests_on_four_synchronizes(cuda, monkeypatch, tmp_path, mode):
    """With H3 on, every read of the accumulator (the encode), every synchronous-writer fold (a tap
    step), the rollback and the settle come after a device-wide synchronize that follows the last side fold. A future
    edit that made the log step or the strict check event based would fail here."""
    _interp()
    _need(V, "_fold_stream")
    monkeypatch.setattr(dp, "_L1_MOD", None)
    monkeypatch.setattr(dp, "_L1_MOD", _L1Proxy(dp._l1()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: cuda.log.append(("device", "sync", None)))
    real_pack = dp.pack_deltas
    monkeypatch.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: real_pack(items, merge=merge))
    s = _sim_l5(cuda, monkeypatch, tmp_path, mode)
    log = cuda.log
    fold_stream = s._e39_fold_side_stream.name
    side = lambda e: e[1] == "fold" and e[0] == fold_stream  # noqa: E731
    sync = lambda e: e[1] == "sync"  # noqa: E731
    reads = [i for i, e in enumerate(log) if e[1] == "acc_read"]
    assert len(reads) == 2
    for i in reads:
        f = _last(log, i, side)
        assert f >= 0 and _last(log, i, sync) > f, "the strict check synchronized after the last side fold"
    tap = [i for i, e in enumerate(log) if e[1] == "tap_step"][0]
    tap_fold = next(i for i in range(tap, len(log)) if log[i][1] == "fold")
    assert log[tap_fold][0] == "schedule", "the synchronous writer folds on the commit's own stream"
    assert _last(log, tap_fold, sync) > max(_last(log, tap_fold, side), tap), "log step synchronized first"
    for what in ("settle", "rollback"):
        i = [k for k, e in enumerate(log) if e[1] == what][0]
        nxt = [k for k, e in enumerate(log) if k > i and e[1] in ("settle", "rollback")]
        end = nxt[0] if nxt else len(log)
        assert any(log[k][1] == "sync" for k in range(i, end)), what
    resets = [i for i, e in enumerate(log) if e[1] == "reset"]
    for i in resets:  # the next side fold waits for the stream the reset ran on
        nf = next(k for k in range(i, len(log)) if side(log[k]))
        assert any(log[k][0] == fold_stream and log[k][1] == "wait_stream" and log[k][2] == "schedule"
                   for k in range(i, nf))


def test_h3_and_h6_equal_the_flag_off_run_in_the_l5_order(cuda, monkeypatch, tmp_path):
    _interp()
    _need(V, "_fold_stream")
    monkeypatch.setattr(dp, "_L1_MOD", None)
    monkeypatch.setattr(dp, "_L1_MOD", _L1Proxy(dp._l1()))
    real_pack = dp.pack_deltas
    monkeypatch.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: real_pack(items, merge=merge))
    real_async = V.pack_async
    monkeypatch.setattr(V, "pack_async", lambda items, dev: real_async(items, torch.device("cpu")))
    runs = {m: _sim_l5(cuda, monkeypatch, tmp_path, m) for m in ("off", "h3", "h3h6")}
    base = runs["off"]
    for m in ("h3", "h3h6"):
        s = runs[m]
        for E in range(1, 9):
            x, y = base._e39_log.read(E), s._e39_log.read(E)
            assert x is not None and y is not None and torch.equal(x, y), (m, E)
        for w in base._e39_acc.widths:
            assert torch.equal(base._e39_acc.buffer(w), s._e39_acc.buffer(w)), (m, w)
            assert torch.equal(base._e39_dirty[w], s._e39_dirty[w]), (m, w)
        assert all(torch.equal(a, b) for a, b in zip(base.recs, s.recs)), m
    assert any(bool(base._e39_acc.buffer(w).any()) for w in base._e39_acc.widths)
    assert base._e39_log.read(5) is not None, "the tap step's slot is in the log"


def test_h6_plan_made_on_the_schedule_stream(cuda, monkeypatch):
    """Under H4 and H6 the plan and its table copy are made in rows_sched on the schedule stream,
    the table carries record_stream(forward), and the pre-forward's begin uses that very plan (no second plan)."""
    _interp()
    _need(V, "_seg_rows")
    monkeypatch.setattr(dp, "_L1_MOD", None)
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    monkeypatch.setenv("GHOSTSERVE_DSV4_LOG_INPLACE", "1")
    monkeypatch.setenv(H4, "1")
    got = []
    monkeypatch.setattr(V, "_rec_stream", lambda t, st: got.append((t, st.name)))
    s = _h4_sched(cuda)
    plans = []
    real_plan = s._e39_tape._multi.plan
    monkeypatch.setattr(s._e39_tape._multi, "plan", lambda rows: plans.append(cuda.cur.name) or real_plan(rows))
    batch = _h4_batch(8)
    V.rows_sched(s, batch, 41)
    pre = s._e39_rows_pre
    assert pre["multi_plan"] is not None and pre["seg_idx"] is None and plans == ["schedule"]
    assert any(t is pre["multi_plan"]["table"] and st == "forward" for t, st in got)
    with cuda.ctx(s.forward_stream):
        FO.e37_pre_forward(s, batch)
    assert plans == ["schedule"], "the begin used the schedule-stream plan"
    assert s._e39_tape._inpl[0] is pre["multi_plan"]
    # a plan built from other row tensors is never used: the begin rebuilds it
    t = s._e39_tape
    t.clear()
    t.epoch = None
    rows = _rows4([1], [2], [3])
    t.begin_fast(42, rows, multi_plan=pre["multi_plan"])
    assert t._inpl[0] is not pre["multi_plan"] and plans[-1] == "schedule" and len(plans) == 2
