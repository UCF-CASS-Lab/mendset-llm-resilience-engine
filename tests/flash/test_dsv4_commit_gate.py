"""Commit-path and recovery-gate tests: the grouped catch-up, the live controls at the real gate, the pre-call samples,
the phase marks and their parser. CPU only, CUDA calls are fakes and the transport is an in-process queue."""
import importlib.util
import logging
import os
import re
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)
from sglang.srt.mem_cache import dsv4_digest as dg  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402

assert dg.__file__.startswith(RT), dg.__file__
KEYS = ((0x1234_5678_9ABC_DEF % dg.P61, 0x0FED_CBA9_8765_4321 % dg.P61),
        (987_654_321_987_654_321 % dg.P61, 3_141_592_653_589_793))

GATE_VARS = ("GHOSTSERVE_DSV4_N2_SAMPLE", "GHOSTSERVE_DSV4_MEMLOG", "GHOSTSERVE_DSV4_PHASE_MARKS",
             "GHOSTSERVE_DSV4_GATE_ATTRIB")
H4_VARS = ("GHOSTSERVE_DSV4_DIGEST_KERNEL", "GHOSTSERVE_DSV4_DIGEST_FAST_VARIANT", "GHOSTSERVE_DSV4_DIGEST_TILE",
           "GHOSTSERVE_DSV4_DIGEST_CTRL", "GHOSTSERVE_DSV4_R7_LOG", "GHOSTSERVE_DSV4_CATCHUP_GROUP_MB",
           "GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY")


def _fo():
    from sglang.srt.managers import dsv4_failover as fo

    return fo


def _rf():
    from sglang.srt.managers import dsv4_reform as rf

    return rf


def _need(mod, name):
    if not hasattr(mod, name):
        pytest.skip(f"{name} is not in this tree")
    return getattr(mod, name)


@pytest.fixture
def clean_env(monkeypatch):
    for v in GATE_VARS + H4_VARS + ("GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_COMMIT_OVERLAP",
                                    "GHOSTSERVE_DSV4_PARITY_TARGET", "GHOSTSERVE_DSV4_PARITY_CHUNK",
                                    "GHOSTSERVE_DSV4_PARITY_KEEPERS", "GHOSTSERVE_DSV4_GRAPHS_RECOVER",
                                    "GHOSTSERVE_DSV4_PARITY_REF"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def _bad(terms):
    return [t for t, ok in terms if not ok]


# ================================================================== arm terms (the new flags)


def test_h4d_terms_empty_with_every_variable_unset(clean_env):
    fo = _fo()
    h4d = _need(fo, "_e39_h4d_terms")
    sa = SimpleNamespace(tp_size=4)
    assert h4d(sa) == [] and fo._e39_h4_terms(sa) == [] and fo._e39_h4_terms() == []
    clean_env.setenv("GHOSTSERVE_DSV4_PARITY_CHUNK", "16")  # the earlier posture: its arming is unchanged
    assert h4d(sa) == []


@pytest.mark.parametrize("target,ok", [("1", True), ("3", True), ("0", False), ("4", False), ("999", False),
                                       ("-1", False), ("x", False), ("", False), ("2", False)])
@pytest.mark.parametrize("ctrl", ["flip_live", "omit_live:7"])
def test_target_must_name_an_eligible_rank(clean_env, ctrl, target, ok):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", ctrl)
    clean_env.setenv("GHOSTSERVE_DSV4_PARITY_KEEPERS", "0,2")  # rank 2 is a keeper: never a target
    if target:
        clean_env.setenv("GHOSTSERVE_DSV4_PARITY_TARGET", target)
    bad = _bad(fo._e39_h4d_terms(SimpleNamespace(tp_size=4)))
    assert (not any("e39_h4d_target_range" in t for t in bad)) == ok, bad


def test_target_term_absent_without_a_live_control(clean_env):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    clean_env.setenv("GHOSTSERVE_DSV4_PARITY_TARGET", "999")
    assert fo._e39_h4d_terms(SimpleNamespace(tp_size=4)) == []
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "flip")  # the earlier controls keep their behaviour
    assert fo._e39_h4d_terms(SimpleNamespace(tp_size=4)) == []


@pytest.mark.parametrize("chunk,grp,ok,present", [
    (None, None, True, False), ("16", None, True, False), ("64", None, False, True), ("128", None, False, True),
    ("64", "256", True, True), ("16", "256", True, True), (None, "256", True, True), ("64", "256MB", False, True),
    ("64", "0", False, True), ("64", "-5", False, True), ("64", " ", False, True)])
def test_catchup_group_mb_terms(clean_env, chunk, grp, ok, present):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    if chunk is not None:
        clean_env.setenv("GHOSTSERVE_DSV4_PARITY_CHUNK", chunk)
    if grp is not None:
        clean_env.setenv("GHOSTSERVE_DSV4_CATCHUP_GROUP_MB", grp)
    terms = [(t, o) for t, o in fo._e39_h4d_terms(None) if "group_mb" in t]
    assert bool(terms) == present
    assert all(o for _, o in terms) == ok


@pytest.mark.parametrize("val,ok", [("64", True), ("1", True), ("0", False), ("abc", False), ("-3", False),
                                    ("", False)])
def test_xcheck_every_term(clean_env, val, ok):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY", val)
    assert fo._e39_h4d_terms(None) == [], "no faster plan: the period is not an arm term"
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    terms = [(t, o) for t, o in fo._e39_h4d_terms(None) if "xcheck_every" in t]
    assert len(terms) == 1 and terms[0][1] == ok
    clean_env.delenv("GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY")
    assert not [t for t, _ in fo._e39_h4d_terms(None) if "xcheck_every" in t], "unset: the default 64 applies"


def test_new_flag_values_and_prerequisites(clean_env):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    for f in GATE_VARS:
        clean_env.setenv(f, "2")
        assert any(f in t for t in _bad(fo._e39_h4d_terms(None))), f
        clean_env.delenv(f)
    clean_env.setenv("GHOSTSERVE_DSV4_N2_SAMPLE", "1")
    assert any("e39_h4d_n2_graphs" in t for t in _bad(fo._e39_h4d_terms(None)))
    clean_env.setenv("GHOSTSERVE_DSV4_GRAPHS_RECOVER", "1")
    assert _bad(fo._e39_h4d_terms(None)) == []
    clean_env.setenv("GHOSTSERVE_DSV4_GATE_ATTRIB", "1")
    assert any("e39_h4d_gate_attrib_digest" in t for t in _bad(fo._e39_h4d_terms(None)))
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    assert _bad(fo._e39_h4d_terms(None)) == []
    clean_env.setenv("GHOSTSERVE_DSV4_MEMLOG", "1")
    clean_env.setenv("GHOSTSERVE_DSV4_PHASE_MARKS", "1")
    assert _bad(fo._e39_h4d_terms(None)) == []


def test_posture_terms_pass_the_rank_count(clean_env):
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    src = open(fo.__file__).read()
    assert "terms += _e39_h4_terms(sa)" in src, "the posture terms give the digest-option terms the server args (tp)"


# ================================================================== the cross-check schedule


def test_xcheck_due_offset_phase_and_first_written(clean_env):
    fo = _fo()
    due = _need(fo, "_e39_xcheck_due")
    s = SimpleNamespace()
    none = [(-1, torch.empty(0, dtype=torch.int64), torch.empty(0, 8, dtype=torch.uint8))]
    some = [(-1, torch.tensor([5]), torch.zeros(1, 8, dtype=torch.uint8))]
    assert not due(s, 3, none), "no written row yet and off phase"
    assert not due(s, 64, none), "at k = 64 the check never lands on an encode epoch (phase every // 2)"
    assert due(s, 32, none)
    assert due(s, 5, some), "the first commit with a written row"
    assert not due(s, 6, some), "only once"
    assert due(s, 96, none) and not due(s, 128, none)
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY", "1")
    assert all(due(s, e, none) for e in range(1, 5))
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_XCHECK_EVERY", "0")
    assert not due(SimpleNamespace(), 5, some)


# ------------------------------------------------------------------ CUDA fakes for the commit writers


class _Ev:
    def record(self, *a):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class _Stream:
    def wait_event(self, *a):
        pass

    def wait_stream(self, *a):
        pass


class _Ctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _cpu_cuda(monkeypatch, vcb=None):
    real_zeros, real_empty = torch.zeros, torch.empty

    def zeros(*a, **k):
        k.pop("pin_memory", None)
        return real_zeros(*a, **k)

    def empty(*a, **k):
        k.pop("pin_memory", None)
        return real_empty(*a, **k)

    monkeypatch.setattr(torch, "zeros", zeros)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda *a, **k: _Ctx())
    monkeypatch.setattr(dp, "_GPU_MOD", None)
    monkeypatch.setattr(dp, "_L1_MOD", None)
    if vcb is not None:
        monkeypatch.setattr(vcb, "pack_async", lambda items, dev: real_zeros(8, dtype=torch.uint8))


class _Plan:
    def __init__(self, out):
        self.out = out

    def run(self):
        return self.out.clone()


class _Slots:
    def __init__(self):
        self.writes = []

    def write(self, epoch, d, live=None):
        self.writes.append((int(epoch), d.clone(), live))


class _Log:
    def __init__(self):
        self.capacity, self.live_bytes, self.commits, self.slots = 1 << 20, 0, [], 16

    def reserve(self, n):
        return 0

    def begin(self, epoch, off, n):
        return torch.zeros(n, dtype=torch.uint8)

    def commit(self, epoch, off, n):
        self.commits.append(int(epoch))


class _Tape:
    def __init__(self, epoch, items):
        self.fast, self.epoch, self.segment_deltas, self._l1, self.shadow = True, epoch, items, None, None

    def finish_fast(self):
        pass


class _Acc:
    def fold_items(self, items):
        pass

    def row_base(self, rec):
        return 0


def _commit_sched(epoch, same):
    a = torch.arange(6, dtype=torch.int64).view(3, 2)
    b = a.clone() if same else a + 1
    return SimpleNamespace(
        _e39_tape=_Tape(epoch, []), _e39_closed={}, _e39_dg={"plan": _Plan(a), "slots": _Slots(), "ref_plan": _Plan(b)},
        _e39_log=_Log(), _e39_vcb_stream=None, _e39_host_published=True, _e39_fold_stream=None, _e39_acc=_Acc(),
        _e39_dirty={}, ps=SimpleNamespace(tp_rank=1), _e39_ref=None, _e39_target=3, _e37_manifest=[]), a


@pytest.mark.parametrize("same", [True, False])
def test_close_and_log_finish_cross_check(clean_env, caplog, same):
    fo = _fo()
    _need(fo, "_e39_xcheck_due")
    from sglang.srt.managers import dsv4_vcb as vcb

    _cpu_cuda(clean_env, vcb)
    caplog.set_level(logging.INFO)
    epoch = 32  # the offset phase of the default period 64
    s, a = _commit_sched(epoch, same)
    vcb.close_enqueue(s, epoch)
    assert "xchk" in s._e39_closed[epoch], "the check runs at the offset phase"
    if same:
        vcb.log_finish(s, epoch)
        assert s._e39_log.commits == [epoch] and s._e39_dg["slots"].writes[0][0] == epoch
        assert f"xcheck epoch={epoch} fast equals reference" in caplog.text
    else:
        with pytest.raises(RuntimeError, match="XCHECK MISMATCH"):
            vcb.log_finish(s, epoch)
        assert s._e39_log.commits == [] and s._e39_dg["slots"].writes == [], "fails closed before slot and commit"


def test_close_skips_the_check_off_phase_and_without_the_reference_plan(clean_env):
    fo = _fo()
    _need(fo, "_e39_xcheck_due")
    from sglang.srt.managers import dsv4_vcb as vcb

    _cpu_cuda(clean_env, vcb)
    s, _a = _commit_sched(64, False)
    vcb.close_enqueue(s, 64)
    assert "xchk" not in s._e39_closed[64]
    vcb.log_finish(s, 64)  # no check: the (mismatching) reference plan never ran, the commit goes through
    assert s._e39_log.commits == [64]
    s2, _a = _commit_sched(32, False)
    s2._e39_dg.pop("ref_plan")  # the flag-unset posture: no reference plan, no check, the earlier close
    vcb.close_enqueue(s2, 32)
    assert "xchk" not in s2._e39_closed[32]


def _log_step_sched(epoch, same):
    s, a = _commit_sched(epoch, same)
    s._e39_tape = _Tape(epoch, [])
    s._e39_log_pinned = True
    return s, a


@pytest.mark.parametrize("same", [True, False])
def test_synchronous_writer_cross_check(clean_env, caplog, same):
    fo = _fo()
    _need(fo, "_e39_xcheck_due")
    _cpu_cuda(clean_env)
    clean_env.setattr(dp, "fold_errors", lambda dev: 0)
    clean_env.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: torch.zeros(8, dtype=torch.uint8))
    caplog.set_level(logging.INFO)
    epoch = 32
    s, _a = _log_step_sched(epoch, same)
    if same:
        fo._e39_log_step(s, epoch, journal=False)
        assert s._e39_log.commits == [epoch] and s._e39_dg["slots"].writes[0][0] == epoch
        assert f"xcheck epoch={epoch} fast equals reference writer=log_step" in caplog.text
    else:
        with pytest.raises(RuntimeError, match="XCHECK MISMATCH"):
            fo._e39_log_step(s, epoch, journal=False)
        assert s._e39_log.commits == [] and s._e39_dg["slots"].writes == []


def test_synchronous_writer_unchanged_without_the_reference_plan(clean_env):
    fo = _fo()
    _cpu_cuda(clean_env)
    clean_env.setattr(dp, "fold_errors", lambda dev: 0)
    clean_env.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: torch.zeros(8, dtype=torch.uint8))
    s, _a = _log_step_sched(32, False)
    s._e39_dg.pop("ref_plan")
    fo._e39_log_step(s, 32, journal=False)
    assert s._e39_log.commits == [32]


# ================================================================== the grouped catch-up


class _Net:
    def __init__(self):
        self.q = {}


class _Nccl:
    """In-process point-to-point transport: send enqueues a copy, recv pops the oldest message of that pair and
    refuses a size mismatch (a real NCCL receive of the wrong size would hang or corrupt)."""

    def __init__(self, tag, net):
        self.tag, self.net, self.disabled = tag, net, False

    def send(self, t, dst):
        self.net.q.setdefault((self.tag, dst), []).append(t.clone())

    def recv(self, buf, src):
        msg = self.net.q[(src, self.tag)].pop(0)
        assert msg.numel() == buf.numel(), f"send {msg.numel()} bytes, receive {buf.numel()}"
        buf.copy_(msg)


class _Hb:
    def __init__(self):
        self.d = {}

    def publish(self, k, v):
        self.d[k] = v

    def get_json(self, k):
        return self.d.get(k)


def _blob(width_rows, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    items = []
    for rec, (w, n) in enumerate(width_rows):
        rows = torch.tensor(sorted(set(int(x) for x in torch.randint(1, n, (3,), generator=g))), dtype=torch.int64)
        items.append((rec, rows, torch.randint(0, 256, (rows.numel(), w), dtype=torch.uint8, generator=g)))
    return dp.pack_deltas(items, device=torch.device("cpu"))


SHAPES = [(12, 8), (10, 16)]  # (rows, width) per record
WR = [(8, 12), (16, 10)]      # (width, rows) for the blob builder


def _catchup(monkeypatch, cap, drop_one=False, store=None, keeper_hook=None):
    rf = _rf()
    grouped = _need(rf, "_e39_catchup_grouped")
    monkeypatch.setattr(rf, "_e39_wait_stream", lambda hb, gen, what, timeout=300.0: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(dp, "fold_errors", lambda dev: 0)
    tp, keeper, missing, p, target, gen = 4, 0, 3, 0, 3, 7
    net, hb, cpu = _Net(), _Hb(), torch.device("cpu")
    blobs = {r: [_blob(WR, 100 * r + e) for e in range(p + 1, target + 1)] for r in range(tp)}
    for s in (1, 2):  # the other survivors send first (in-process, the keeper's receives then find the messages)
        mine = blobs[s][:-1] if (drop_one and s == 2) else blobs[s]
        grouped(SimpleNamespace(), _Nccl(s, net), hb, gen, s, keeper, missing, tp, p, target, mine, cpu, cap)
    st = store if store is not None else dp.ParityStore(SHAPES)
    ks = SimpleNamespace(_e39_store=st)
    if keeper_hook is not None:
        keeper_hook()  # installed after the blobs and the senders, so only the keeper's allocations are seen
    out = grouped(ks, _Nccl(keeper, net), hb, gen, keeper, keeper, missing, tp, p, target,
                  blobs[0] + blobs[3], cpu, cap)  # the keeper reads the stopped rank's log (it is the reader here)
    return st, out, blobs, net


@pytest.mark.parametrize("cap", [1, 40, 100, 10 ** 6])
def test_grouped_catchup_transport_equals_a_direct_fold(clean_env, cap):
    st, out, blobs, net = _catchup(clean_env, cap)
    ref = dp.ParityStore(SHAPES)
    ref.absorb(3, [b for r in range(4) for b in blobs[r]])
    assert st.epoch == 3 and all(torch.equal(a, b) for a, b in zip(st.images, ref.images))
    assert all(not v for v in net.q.values()), "every send was received"
    assert "folded 12 blobs" in out


def test_grouped_catchup_refuses_a_missing_blob(clean_env):
    with pytest.raises(RuntimeError, match="catch-up has 11 blobs, needs 12"):
        _catchup(clean_env, 40, drop_one=True)


class _RecStore:
    """Records every absorb (epoch, blob count, mirror flag) and folds into a real CPU store."""

    def __init__(self):
        self.real, self.calls = dp.ParityStore(SHAPES), []

    def absorb(self, epoch, blobs, heads=None, mirror=True):
        self.calls.append((int(epoch), len(blobs), mirror))
        self.real.absorb(epoch, blobs, heads)

    @property
    def epoch(self):
        return self.real.epoch


def test_grouped_catchup_ticks_the_mirror_once_at_the_target(clean_env):
    st = _RecStore()
    _catchup(clean_env, 40, store=st)
    inter, last = st.calls[:-1], st.calls[-1]
    assert inter and all(m is False and e == 0 for e, _n, m in inter), "intermediate folds never tick the mirror"
    assert last == (3, 0, True), "one final absorb at the target epoch, after the count check, ticks it once"


def test_absorb_mirror_flag_on_a_device_store(clean_env):
    st = dp.ParityStore(SHAPES, device=torch.device("cpu"))  # a device store (the mirror path is taken)
    ticks = []
    clean_env.setattr(st, "_maybe_mirror", lambda: ticks.append(1))
    b = _blob(WR, 5)
    st.absorb(0, [b], mirror=False)
    assert ticks == []
    st.absorb(1, [])
    assert ticks == [1], "the default keeps the mirror tick"


def test_grouped_catchup_releases_each_group_before_the_next(clean_env):
    live, peak = [], [0]
    real_empty = torch.empty

    def empty(*a, **k):
        n_alive = sum(1 for w in live if w() is not None)
        t = real_empty(*a, **k)
        if t.dtype == torch.uint8 and t.dim() == 1 and t.numel() > 0:
            peak[0] = max(peak[0], n_alive)
            live.append(weakref.ref(t))
        return t

    _catchup(clean_env, 40, keeper_hook=lambda: clean_env.setattr(torch, "empty", empty))
    assert len(live) >= 4, "several receive groups were allocated"
    assert peak[0] == 0, f"a previous group buffer was still alive at the next allocation ({peak[0]})"


# ================================================================== controls at the real gate


def _digests(recs, fams):
    skips = [min(dp.dummy_row_count(f, 128), int(dp.as_bytes(r).shape[0])) for f, r in zip(fams, recs)]
    return dg._full_digest_torch([dp.as_bytes(r) for r in recs], skips, KEYS)


class _TorchPlan:
    def __init__(self, recs, fams):
        self.recs, self.fams = recs, fams

    def run(self):
        return _digests(self.recs, self.fams)


GEN, EPOCH, MISSING = 5, 9, 3


def _gate_setup(monkeypatch, tmp_path, ctrl=None, attrib=False, role="spare"):
    rf, fo = _rf(), _fo()
    _need(rf, "_e39_ctrl_qualify")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "tgate")
    if ctrl:
        monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", ctrl)
    if attrib:
        monkeypatch.setenv("GHOSTSERVE_DSV4_GATE_ATTRIB", "1")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(dp, "rebuild_exchange",
                        lambda *a, **k: {"records": 3, "bytes": 0, "seconds": 0.0})
    monkeypatch.setattr(fo, "_e39_digest_plan", lambda recs, fams, keys, step_path=False: _TorchPlan(recs, fams))
    monkeypatch.setattr(fo, "_e39_digest_prefix", lambda rank: str(tmp_path / f"dg_rank{int(rank)}"))
    monkeypatch.setattr(fo, "_e39_ref_prefix", lambda rank: str(tmp_path / f"ref_rank{int(rank)}"))
    parks = []
    monkeypatch.setattr(rf, "_park", lambda s, why: parks.append(why))
    fams = ["c4", "swa", "c4"]
    recs = [torch.zeros(12, 8, dtype=torch.uint8) for _ in fams]
    for i, r in enumerate(recs):
        r[1:, :] = (torch.arange(11 * 8, dtype=torch.int64).view(11, 8) * (i + 3) % 251).to(torch.uint8)
    hb = _Hb()
    hb.publish(rf._MARKER_KEY, {"epoch": EPOCH})
    hb.publish(f"e39_dg_keys:tgate", {"keys": dg.keys_to_wire(KEYS)})
    tag = MISSING if role == "spare" else 1
    tape = SimpleNamespace(settle=lambda e: "kept")
    s = SimpleNamespace(_e37_cp_heartbeat=hb, ps=SimpleNamespace(tp_size=4, tp_rank=tag),
                        _e37_manifest=[SimpleNamespace(tensor=r, family=f) for r, f in zip(recs, fams)],
                        _e39_tape=tape, _e39_dg_fp=fo._e39_digest_fp(KEYS), _e37_role=role)
    return rf, fo, s, hb, recs, fams, parks


def _publish_committed(rf, fo, hb, recs, fams, live=None, omit=None):
    d = {"gen": GEN, "epoch": EPOCH, "by": 1, "digests": _digests(recs, fams).tolist(), "fp": fo._e39_digest_fp(KEYS)}
    if live is not None:
        d["live"] = list(live)
    if omit is not None:
        d["omit"] = omit
    hb.publish(f"{rf._K_E39_DREF}:{GEN}", d)


def _omit_evidence(**over):
    ev = {"ctrl": "omit_live", "rank": MISSING, "requested": 5, "applied_epoch": 6, "record": 1, "row": 4,
          "family": "swa"}
    ev.update(over)
    return ev


def _stopped_pool_with_flip(recs, j=1, row=4):
    stopped = [r.clone() for r in recs]
    stopped[j][row, 0] ^= 1
    return stopped


def test_no_control_pass_keeps_the_plain_gate_line(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path)
    _publish_committed(rf, fo, hb, recs, fams)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is True
    line = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]
    assert line.endswith("committed_present=True rebuilt_present=True"), "no field appended with the flags unset"
    assert set(hb.get_json(f"{rf._K_E39_DNEW}:{GEN}")) == {"gen", "digests", "epoch", "fp"}, "the plain payload"
    assert parks == []


def test_attrib_names_the_mismatched_records(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, attrib=True)
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 2, 7), fams)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "mismatched=[2]" in caplog.text
    att = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_ATTRIB]" in ln]
    assert len(att) == 1 and "[E39_DIGEST_ATTRIB] scanned" in att[0], att
    assert "step_plan_vs_reference_on_rebuilt=[] " in att[0] and "step_plan_on_rebuilt_vs_committed=[2] " in att[0]
    assert parks and "differs from the reference" in parks[0]


def test_omit_live_applied_parks_by_the_digest_on_the_injected_record(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs), fams, omit=_omit_evidence())
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    gate = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]
    assert "ctrl=omit_live applied=True rec=1 row=4 applied_epoch=6 mismatched=[1]" in gate
    assert "injected_in_mismatch=True ctrl_outcome=parked_by_digest" in gate
    assert parks and "differs from the reference" in parks[0], "the normal digest park"


@pytest.mark.parametrize("omit,why", [
    (None, "no application record"),
    (_omit_evidence(applied_epoch=10), "outside [requested 5, recovery epoch 9]"),
    (_omit_evidence(applied_epoch=4), "outside [requested 5, recovery epoch 9]"),
    (_omit_evidence(rank=2), "applied on rank 2"),
    (_omit_evidence(requested=6), "applied for requested epoch 6"),
    (_omit_evidence(ctrl="flip_live"), "is for control 'flip_live'"),
    ({"rank": "x"}, "malformed application record"),
])
def test_omit_live_without_valid_evidence_parks_not_applied(clean_env, tmp_path, caplog, omit, why):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs), fams, omit=omit)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert len(parks) == 1 and "omit_live NOT APPLIED" in parks[0] and why in parks[0], parks
    assert hb.get_json(f"{rf._K_E39_GATE}:{GEN}:{MISSING}")["ok"] is False


def test_case_unapplied_omit_live_no_longer_passes(clean_env, tmp_path):
    # omit_live:5, recovery epoch 9, no application: the gate used to return True
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _publish_committed(rf, fo, hb, recs, fams)  # digests agree: nothing was flipped
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert parks and "NOT APPLIED" in parks[0]


def test_omit_live_applied_but_gate_passes_is_a_failed_safety_control(clean_env, tmp_path):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _publish_committed(rf, fo, hb, recs, fams, omit=_omit_evidence())  # a digest that missed the flip
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert parks and "APPLIED but the digest gate PASSED" in parks[0]


def test_omit_live_mismatch_on_another_record_is_named(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 2, 3), fams, omit=_omit_evidence())
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "ctrl_outcome=parked_other_record" in caplog.text and "injected_in_mismatch=False" in caplog.text


def test_flip_live_applied_parks_by_the_digest(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="flip_live")
    _publish_committed(rf, fo, hb, recs, fams, live=(1, 5))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    dn = hb.get_json(f"{rf._K_E39_DNEW}:{GEN}")
    assert dn["ctrl_applied"] == {"ctrl": "flip_live", "record": 1, "row": 5, "epoch": EPOCH}
    assert "ctrl=flip_live applied=True rec=1 row=5" in caplog.text and "ctrl_outcome=parked_by_digest" in caplog.text


def test_flip_live_without_a_live_row_parks_not_applied(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="flip_live")
    _publish_committed(rf, fo, hb, recs, fams)  # no live row published
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "flip_live NOT APPLIED" in caplog.text and parks


def test_flip_live_qualify_refuses_an_inconsistent_record():
    rf = _rf()
    q = _need(rf, "_e39_ctrl_qualify")
    dw = {"live": [1, 5], "digests": [[1, 1]] * 3}
    for ap, why in [(None, "no application record"), ({"record": 1, "row": 5, "epoch": 8}, "applied for epoch 8"),
                    ({"record": 2, "row": 5, "epoch": EPOCH}, "applied at (2, 5)"),
                    ({"record": "a", "row": 5, "epoch": EPOCH}, "malformed")]:
        r = q("flip_live", dw, {"ctrl_applied": ap, "digests": [[1, 1]] * 3}, EPOCH, MISSING, True, [])
        assert r["outcome"] == "not_applied" and why in r["why"], (ap, r)


def test_survivor_publishes_the_omit_evidence_and_the_gate_qualifies(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5", role="survivor")
    stopped = _stopped_pool_with_flip(recs)
    dg.DigestSlots(fo._e39_digest_prefix(MISSING)).write(EPOCH, _digests(stopped, fams))
    assert fo._e39_ctrl_evidence_write(MISSING, _omit_evidence())
    hb.publish(f"{rf._K_E39_DNEW}:{GEN}", {"gen": GEN, "digests": _digests(recs, fams).tolist(), "epoch": EPOCH,
                                           "fp": fo._e39_digest_fp(KEYS)})  # the spare's rebuilt digest
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(1, _Net()), GEN, MISSING, "survivor") is False
    dw = hb.get_json(f"{rf._K_E39_DREF}:{GEN}")
    assert dw["omit"]["applied_epoch"] == 6 and dw["by"] == 1
    assert "ctrl_outcome=parked_by_digest" in caplog.text


def test_survivor_dref_payload_unchanged_without_a_control(clean_env, tmp_path):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, role="survivor")
    dg.DigestSlots(fo._e39_digest_prefix(MISSING)).write(EPOCH, _digests(recs, fams))
    hb.publish(f"{rf._K_E39_DNEW}:{GEN}", {"gen": GEN, "digests": _digests(recs, fams).tolist(), "epoch": EPOCH,
                                           "fp": fo._e39_digest_fp(KEYS)})
    assert rf._e39_kv_rebuild(s, _Nccl(1, _Net()), GEN, MISSING, "survivor") is True
    assert set(hb.get_json(f"{rf._K_E39_DREF}:{GEN}")) == {"gen", "epoch", "by", "digests", "fp"}


def test_omit_live_application_writes_its_evidence_before_the_applied_line(clean_env, tmp_path):
    fo = _fo()
    _need(fo, "_e39_ctrl_evidence_write")
    clean_env.setattr(fo, "_e39_digest_prefix", lambda rank: str(tmp_path / f"dg_rank{int(rank)}"))
    recs = [torch.zeros(20, 8, dtype=torch.uint8) for _ in range(4)]
    fams = ["c4", "c4", "swa", "c128_state"]
    tape = dp.StepTape(recs, fams, c128_ring=4)
    tape.set_segments([[0, 1], [2], [3]])
    man = [SimpleNamespace(tensor=r, family=f, layer_id=i) for i, (r, f) in enumerate(zip(recs, fams))]
    s = SimpleNamespace(_e39_tape=tape, _e37_manifest=man, ps=SimpleNamespace(tp_rank=3), _e39_target=3)
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:5")
    order = []
    real_write = fo._e39_ctrl_evidence_write
    clean_env.setattr(fo, "_e39_ctrl_evidence_write", lambda r, rec: (order.append("evidence"), real_write(r, rec))[1])
    clean_env.setattr(fo.logger, "warning", lambda msg, *a, **k: order.append("applied" if "APPLIED" in msg else "w"))
    shared = torch.tensor([3, 4])
    tape.begin_fast(6, [shared, shared, torch.tensor([7]), None])
    fo._e39_digest_control_omit(s, 6)
    assert order.index("evidence") < order.index("applied")
    ev = fo._e39_ctrl_evidence_load(3)
    assert ev["ctrl"] == "omit_live" and ev["applied_epoch"] == 6 and ev["requested"] == 5 and ev["rank"] == 3
    assert int(dp.as_bytes(recs[ev["record"]])[ev["row"], 0]) == 1


def test_evidence_loader_refuses_garbage(clean_env, tmp_path):
    fo = _fo()
    _need(fo, "_e39_ctrl_evidence_load")
    clean_env.setattr(fo, "_e39_digest_prefix", lambda rank: str(tmp_path / f"dg_rank{int(rank)}"))
    assert fo._e39_ctrl_evidence_load(3) is None
    open(fo._e39_ctrl_evidence_path(3), "w").write("{not json")
    assert fo._e39_ctrl_evidence_load(3) is None
    open(fo._e39_ctrl_evidence_path(3), "w").write("[1, 2]")
    assert fo._e39_ctrl_evidence_load(3) is None


# ================================================================== the variant on the arm line


def test_arm_line_names_the_variant():
    fo = _fo()
    _need(fo, "_e39_h4d_terms")
    assert "variant={getattr(plan, 'variant', '')}" in open(fo.__file__).read()


# ================================================================== N2


class _FakeLib:
    """The driver calls of the sampler. `block`, when set, is a threading.Event the query waits on (a query that does
    not return until the test releases it)."""

    def __init__(self, rc=600, ctx_rc=0, block=None):
        self.rc, self.ctx_rc, self.block, self.calls = rc, ctx_rc, block, []

    def cuCtxSetCurrent(self, ctx):
        self.calls.append(("ctx", threading.current_thread().name))
        return self.ctx_rc

    def cuEventQuery(self, h):
        self.calls.append(("query", threading.current_thread().name))
        if self.block is not None:
            self.block.wait(10.0)
        return self.rc


class _RawEv:
    cuda_event = 0xABC


def _gr():
    from sglang.srt.managers import dsv4_graphs_recover as gr

    return gr


def _ps():
    spec = importlib.util.spec_from_file_location("h4ps", os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_split.py"))
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    return ps


@pytest.fixture
def n2_state(monkeypatch):
    """The replay state of one latched generation and FRESH persistent samplers on a fake driver."""
    gr = _gr()
    _need(gr, "N2_WAIT_BUDGET_S")  # the persistent samplers
    monkeypatch.setitem(gr._STATE, "last_replay_done", _RawEv())
    monkeypatch.setitem(gr._STATE, "replay_seq", 41)
    monkeypatch.setitem(gr._STATE, "latched_gen", 2)
    monkeypatch.setitem(gr._N2, "samplers", {})
    monkeypatch.setitem(gr._N2, "lib", None)
    monkeypatch.setitem(gr._N2, "ctx", None)
    return gr


def _prepare(gr, lib):
    assert gr.n2_prepare(lib=lib, ctx=0x1) is True
    return lib


def test_n2_samplers_start_at_arm_and_set_the_context_once(monkeypatch, n2_state):
    gr = n2_state
    lib = _prepare(gr, _FakeLib())
    names = sorted(s["thread"].name for s in gr._N2["samplers"].values())
    assert names == ["e39-n2-sampler-0", "e39-n2-sampler-1"] and all(s["thread"].is_alive()
                                                                    for s in gr._N2["samplers"].values())
    assert sorted(lib.calls) == [("ctx", "e39-n2-sampler-0"), ("ctx", "e39-n2-sampler-1")], "context set at arm only"
    assert gr.n2_prepare(lib=_FakeLib(), ctx=0x1) is True and gr._N2["lib"] is lib, "idempotent once prepared"
    assert gr._join_release_helpers(bound_s=0.05) == [], "the samplers are not release helpers"


def test_n2_prepare_refuses_when_a_sampler_cannot_set_the_context(monkeypatch, n2_state):
    gr = n2_state
    assert gr.n2_prepare(lib=_FakeLib(ctx_rc=201), ctx=0x1) is False
    assert gr.n2_pre_call("revoke")["error"] == "sampler not prepared"


def test_n2_pending_sample_before_the_entry(monkeypatch, n2_state, caplog):
    gr = n2_state
    lib = _prepare(gr, _FakeLib(rc=600))
    monkeypatch.setattr(gr, "N2_WAIT_BUDGET_S", 2.0)  # a loaded login node must not turn this into a timeout case
    rec = gr.n2_pre_call("torch_abort")
    e0 = time.time_ns()
    assert rec["timeout"] is False and rec["rc"] == 600 and rec["seq"] == 41 and rec["latched_gen"] == 2
    assert ("query", "e39-n2-sampler-0") in lib.calls, "the torch-abort sampler answered"
    assert rec["t_decision_ns"] <= rec["q0_ns"] <= rec["q1_ns"] <= e0
    caplog.set_level(logging.INFO)
    gr.log_n2(rec, e0, time.time_ns(), None)
    line = [ln for ln in caplog.text.splitlines() if "[E39_N2]" in ln][0]
    assert "label=torch_abort seq=41 latched_gen=2" in line and "pending=True" in line
    assert "complete_before_entry=True" in line and "timeout=False" in line and "sample_error=None" in line
    assert f"t_decision_ns={rec['t_decision_ns']}" in line and "precall_us=" in line and "wait_budget_us=" in line
    latch = ("[2026-09-29 05:00:00 DP1 TP1 EP1] [E39_GRAPHS_RECOVER] latched gen=2 replay_seq=41 replay_in_flight=True "
             f"t_latch_ms=1 t_latch_ns={rec['t_decision_ns'] - 1000}")
    entry = "[2026-09-29 05:00:00 DP1 TP1 EP1] [E37_REFORM] entry tp_rank=1 gen=2 dead_tp=3 leader=False"
    out = _ps().parse([latch, entry, "[2026-09-29 05:00:00 DP1 TP1 EP1] " + line[line.index("[E39_N2]"):]])
    assert out["n2"][0]["all"], out["n2"][0]
    assert out["n2"][0]["precall_ns"] == e0 - rec["t_decision_ns"]


def test_n2_the_release_path_starts_no_thread_and_waits_only_its_budget(monkeypatch, n2_state, caplog):
    """The whole pre-call interval is bounded by the wait budget plus scheduling, and no thread
    is started on the release path (Thread.start waits for the new thread without a bound)."""
    gr = n2_state
    block = threading.Event()
    _prepare(gr, _FakeLib(rc=600, block=block))
    starts = []
    real_start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", lambda self: (starts.append(self.name), real_start(self))[1])
    budget = gr.N2_WAIT_BUDGET_S
    waits = []
    try:
        rec = gr.n2_pre_call("revoke")  # the query blocks: the budget runs out
        e0 = time.time_ns()
        waits.append(e0 - rec["t_decision_ns"])
        assert rec["timeout"] is True and rec["rc"] is None
        rec2 = gr.n2_pre_call("revoke")  # the sampler is still blocked: refused at once, no wait
        waits.append(time.time_ns() - rec2["t_decision_ns"])
        assert rec2["error"] == "sampler busy" and rec2["timeout"] is None
    finally:
        block.set()
    assert starts == [], f"threads started on the release path: {starts}"
    assert waits[0] >= budget * 1e9, "the release waited the budget for a blocked query"
    # the budget is a wait budget, not a guarantee: 25 ms of scheduling allowance on a shared login node
    assert waits[0] <= budget * 1e9 + 25e6, f"pre-call interval {waits[0] / 1e6:.2f} ms, budget {budget * 1e3} ms"
    assert waits[1] <= 25e6
    time.sleep(0.05)
    caplog.set_level(logging.INFO)
    gr.log_n2(rec, e0, time.time_ns(), None)
    assert "complete_before_entry=False" in caplog.text and "timeout=True" in caplog.text
    assert rec["q0_ns"] < e0 < rec["q1_ns"], "the late answer straddles the entry stamp"


@pytest.mark.parametrize("setup,err", [("no_event", "no replay event"), ("not_prepared", "sampler not prepared"),
                                       ("no_handle", "event never recorded")])
def test_n2_errors_are_recorded_never_raised(monkeypatch, n2_state, setup, err):
    gr = n2_state
    if setup != "not_prepared":
        _prepare(gr, _FakeLib())
    if setup == "no_event":
        monkeypatch.setitem(gr._STATE, "last_replay_done", None)
    if setup == "no_handle":
        monkeypatch.setitem(gr._STATE, "last_replay_done", SimpleNamespace(cuda_event=0))
    rec = gr.n2_pre_call("revoke")
    assert rec["error"] == err and rec["rc"] is None


def test_n2_prepare_fails_closed_without_a_driver(monkeypatch, n2_state):
    gr = n2_state
    import ctypes

    def boom(*a, **k):
        raise OSError("libcuda.so.1: cannot open shared object file")

    monkeypatch.setattr(ctypes, "CDLL", boom)
    assert gr.n2_prepare() is False


def test_n2_samples_sit_just_before_each_release_call_and_log_after():
    rf = _rf()
    src = open(rf.__file__).read()
    if "n2_pre_call" not in src:
        pytest.skip("N2 is not in this tree")
    for label, call in (("revoke", "p.nccl.ncclCommRevoke(p.comm)"),
                        ("torch_abort", "c10d._abort_process_group(scheduler.tp_group.device_group)")):
        i_pre = src.index(f'n2_pre_call("{label}")')
        i_entry = src.index("_e0 = time.time_ns() if _n2 is not None else None", i_pre)
        i_call = src.index(call, i_entry)
        i_log = src.index("log_n2(_n2, _e0, _r0, _err)", i_call)
        i_probe = src.index(f'log_release_probe("{label}"', i_call)
        assert i_pre < i_entry < i_call < i_probe < i_log, label


@pytest.mark.parametrize("lead", ["0", "0.05"])
def test_n2_through_the_real_release_both_calls_sampled_and_issued(monkeypatch, n2_state, caplog, lead):
    """_wd_unblock with graphs recovery, the data-parallel concurrent release and N2 on (the probe tests' fakes):
    both release calls are issued, each preceded by one sample on the sampler thread and followed by one [E39_N2] line
    after the existing probe line, and the phase mark of the release start is logged."""
    gr = n2_state
    rf = _rf()
    import torch.distributed.distributed_c10d as c10d

    for k, v in (("GHOSTSERVE_DSV4_GRAPHS_RECOVER", "1"), ("GHOSTSERVE_DSV4_DP_PARITY", "1"),
                 ("GHOSTSERVE_DSV4_UNBLOCK_TORCH_LEAD_S", lead), ("GHOSTSERVE_DSV4_N2_SAMPLE", "1"),
                 ("GHOSTSERVE_DSV4_PHASE_MARKS", "1")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(gr, "latch_verdict", lambda g: None)
    monkeypatch.setattr(gr, "wait_no_launch", lambda bound_s=0.5: True)
    monkeypatch.setattr(gr, "N2_WAIT_BUDGET_S", 2.0)
    lib = _prepare(gr, _FakeLib(rc=600))
    aborted, revoked = [], []
    monkeypatch.setattr(c10d, "_abort_process_group", lambda g: aborted.append(g))
    p = SimpleNamespace(nccl=SimpleNamespace(ncclCommRevoke=lambda c: revoked.append(c)), comm="OLD")
    monkeypatch.setattr(rf, "_pynccl", lambda s: p)
    s = SimpleNamespace(_e37_comm_lock=threading.Lock(), tp_group=SimpleNamespace(device_group="PG"),
                        _e37_reforming=True, _e37_reformed=False, _e37_peer_dead={"gen": 1}, _e37_second_verdict=None,
                        _e37_surgery_comm=None, ps=SimpleNamespace(tp_rank=2), _e37_role="active")
    caplog.set_level(logging.INFO)
    rf._wd_unblock(s, pre_surgery_gen=1)
    assert aborted == ["PG"] and revoked == ["OLD"], "both release calls issued"
    assert sorted(c for c in lib.calls if c[0] == "query") == [("query", "e39-n2-sampler-0"),
                                                               ("query", "e39-n2-sampler-1")]
    lines = caplog.text.splitlines()
    n2 = [ln for ln in lines if "[E39_N2]" in ln]
    assert sorted(re.search(r"label=(\w+)", ln).group(1) for ln in n2) == ["revoke", "torch_abort"]
    assert all("pending=True" in ln and "complete_before_entry=True" in ln and "call_error=None" in ln for ln in n2)
    for label in ("revoke", "torch_abort"):
        i_probe = next(i for i, ln in enumerate(lines) if f"{label} probe call_entry_ms" in ln)
        i_n2 = next(i for i, ln in enumerate(lines) if f"[E39_N2] label={label}" in ln)
        assert i_probe < i_n2, "the existing after-call probe first, the N2 line after it"
    assert any("[E39_PHASE] phase=release_start" in ln for ln in lines)


def test_n2_flag_unset_takes_no_sample(monkeypatch, n2_state):
    gr = n2_state
    monkeypatch.delenv("GHOSTSERVE_DSV4_N2_SAMPLE", raising=False)
    assert gr.n2_on() is False
    monkeypatch.setenv("GHOSTSERVE_DSV4_N2_SAMPLE", "1")
    assert gr.n2_on() is True


# ================================================================== the memory line


def test_plan_bytes_counts_each_tensor_once():
    fo = _fo()
    pb = _need(fo, "_e39_plan_bytes")
    inner = SimpleNamespace(pw=torch.zeros(2, 10, dtype=torch.int64), rmeta=torch.zeros(3, 12, dtype=torch.int64),
                            _records=[torch.zeros(1000, dtype=torch.uint8)], run=lambda: None)
    outer = SimpleNamespace(plan=inner, pw=inner.pw, items=torch.zeros(5, 4, dtype=torch.int64), run=lambda: None)
    assert pb(inner) == (20 + 36) * 8
    assert pb(outer) == (20 + 36 + 20) * 8, "the shared power table once, the pool records never"
    assert pb(None) == 0


def test_mem_line_fields(clean_env, caplog):
    fo = _fo()
    _need(fo, "_e39_mem_line")
    store = dp.ParityStore(SHAPES)
    acc = dp.ParityStore(SHAPES)
    man = [SimpleNamespace(tensor=torch.zeros(r, w, dtype=torch.uint8), family="c4") for r, w in SHAPES]
    plan = SimpleNamespace(pw=torch.zeros(4, dtype=torch.int64), run=lambda: None)
    s = SimpleNamespace(max_total_num_tokens=131072, _e37_manifest=man,
                        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(graph_mem_usage=0.56)),
                        _e39_store=store, _e39_acc=acc, _e39_dirty={8: torch.zeros(12, dtype=torch.uint8)},
                        _e39_dg={"plan": plan, "ref_plan": None}, _e39_log=SimpleNamespace(capacity=1 << 20, slots=272),
                        _e39_log_pinned=True, _e39_ref=None, _e39_journal=object(),
                        ps=SimpleNamespace(tp_rank=2, gpu_id=2))
    caplog.set_level(logging.INFO)
    fo._e39_mem_line(s, "active")
    line = [ln for ln in caplog.text.splitlines() if "[E39_MEM]" in ln][0]
    for kv in ("phase=armed", "role=active", "rank=2", "kv_tokens=131072", f"kv_protected_bytes={12 * 8 + 10 * 16}",
               "graph_capture_gib=0.560", f"graph_capture_bytes={int(0.56 * (1 << 30))}",
               f"parity_host_bytes={store.nbytes}", "parity_device_bytes=0", f"accumulator_bytes={acc.nbytes}",
               "accumulator_dirty_bytes=12", "digest_step_plan_bytes=32", "digest_ref_plan_bytes=0",
               f"host_log_bytes={(1 << 20) + 32 * 272}", "journal_slots=2", "reference_host_bytes=0"):
        assert kv in line, kv


def test_mem_line_never_raises(clean_env, caplog):
    fo = _fo()
    _need(fo, "_e39_mem_line")
    caplog.set_level(logging.INFO)
    fo._e39_mem_line(SimpleNamespace(), "spare")  # nothing armed, no ps: logged as not logged, never raised
    assert "[E39_MEM] not logged" in caplog.text


def test_mem_line_only_under_its_flag():
    fo = _fo()
    _need(fo, "_e39_mem_line")
    src = open(fo.__file__).read()
    assert 'if os.environ.get("GHOSTSERVE_DSV4_MEMLOG") == "1":' in src


# ================================================================== phase marks and their parser


def test_phase_mark_off_logs_nothing_on_logs_ns(clean_env, caplog):
    rf = _rf()
    mark = _need(rf, "_e39_mark")
    s = SimpleNamespace(ps=SimpleNamespace(tp_rank=1), _e37_role="active")
    caplog.set_level(logging.INFO)
    mark(s, "reform_entry", 3, dead_tp=2)
    assert "[E39_PHASE]" not in caplog.text
    clean_env.setenv("GHOSTSERVE_DSV4_PHASE_MARKS", "1")
    mark(s, "reform_entry", 3, dead_tp=2)
    line = [ln for ln in caplog.text.splitlines() if "[E39_PHASE]" in ln][0]
    assert "phase=reform_entry role=active tp_rank=1 gen=3 t_ns=" in line and "dead_tp=2" in line


def test_quiesce_mark_only_under_the_flag(clean_env, caplog):
    fo = _fo()
    _need(_rf(), "_e39_mark")
    clean_env.delenv("GHOSTSERVE_DSV4_GRAPHS_PREFAULT", raising=False)
    s = SimpleNamespace(ps=SimpleNamespace(tp_rank=2), _e37_role="active")
    caplog.set_level(logging.INFO)
    fo._e37_quiesce(s, "test reason")
    assert s._engine_paused and "[E39_PHASE]" not in caplog.text
    clean_env.setenv("GHOSTSERVE_DSV4_PHASE_MARKS", "1")
    fo._e37_quiesce(s, "test reason")
    assert "[E39_PHASE] phase=quiesce role=active tp_rank=2" in caplog.text


def test_phase_split_parser_segments_sum_to_the_span():
    spec = importlib.util.spec_from_file_location("h4ps2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_split.py"))
    ps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    lines = ["[2026-09-29 05:00:00 DP1 TP1 EP1] [E39_PHASE] phase=reform_entry role=active tp_rank=1 gen=2 t_ns=1000000",
             "[2026-09-29 05:00:00 DP1 TP1 EP1] [E39_PHASE] phase=drain_done role=active tp_rank=1 gen=2 t_ns=4000000",
             "[2026-09-29 05:00:01 DP1 TP1 EP1] [E39_PHASE] phase=gate_done role=active tp_rank=1 gen=2 t_ns=9500000",
             "[2026-09-29 05:00:01 DP3 TP3 EP3] [E39_PHASE] phase=grow_done role=spare tp_rank=3 gen=2 t_ns=7000000",
             "[2026-09-29 05:00:01 DP3 TP3 EP3] [E39_MEM] phase=armed role=active rank=3 kv_tokens=131072 x=None"]
    out = ps.parse(lines)
    a = out["phases"]["active:1"]
    assert [sg["ms"] for sg in a["segments"]] == [3.0, 5.5] and a["span_ms"] == a["segments_sum_ms"] == 8.5
    assert out["phases"]["spare:3"]["span_ms"] == 0.0
    assert out["mem"][0]["kv_tokens"] == 131072 and out["mem"][0]["x"] is None


def test_phase_marks_are_in_the_recovery_path():
    rf = _rf()
    src = open(rf.__file__).read()
    if "_e39_mark(" not in src:
        pytest.skip("phase marks are not in this tree")
    for ph in ("reform_entry", "drain_done", "rollback_done", "surgery_start", "shrink_done", "proceed", "grow_done",
               "remap_done", "allreduce_ok", "rebuild_start", "catchup_done", "exchange_start", "exchange_done",
               "gate_wait", "gate_done", "resume_member", "resume_go", "recapture_start", "fence_released",
               "resume_loop", "spare_directive", "release_start"):
        assert f'"{ph}"' in src, ph


# ================================================================== Triton 3.6 JIT dependency keys


_JIT_CHECK = r'''
import json, os, sys
sys.path.insert(0, os.environ["E39_RT_CHECK"])
out = {"cache_key": {}, "compile": {}, "triton": None, "errors": []}
try:
    import triton
    from triton.runtime.jit import JITFunction
    out["triton"] = triton.__version__
    from sglang.srt.mem_cache import dsv4_digest as dg, dsv4_digest_fast as f, dsv4_parity as dp
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg, dsv4_parity_l1 as pl
    found = {}
    for mod in (f, dg, dp, pg, pl):
        for k, v in vars(mod).items():
            if isinstance(v, JITFunction):
                found[mod.__name__ + "." + k] = v
    for name, got in (("dsv4_digest._triton_kernel", dg._triton_kernel()),
                      ("dsv4_digest._full_kernels", dg._full_kernels()),
                      ("dsv4_parity_gpu._kernel", pg._kernel()), ("dsv4_parity_l1._kernels", pl._kernels())):
        for i, v in enumerate(got if isinstance(got, tuple) else (got,)):
            if isinstance(v, JITFunction):
                found[name + "[%d]" % i] = v
    for name, fn in sorted(found.items()):
        try:
            out["cache_key"][name] = bool(fn.cache_key)
        except Exception as e:
            out["cache_key"][name] = repr(e)[:200]
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    widths = [149760, 37440, 8448, 1728, 4096, 1024, 2048]  # the Flash record widths in bytes
    ptr = lambda names: {n: "*i64" for n in names}
    specs = []
    tiles = tuple(sorted(((w // 4, *f.tile_for(w // 4, "grouped3"), True) for w in widths), reverse=True))
    sig = ptr(("items", "rmeta", "pw", "rp", "part", "ranges"))
    sig.update(counts="*i32", counters="*i32", out="*i64", item_offset="i32", nitems="i32")
    for cached in (False, True):
        table = tuple(t if t[4] == cached else (0, 1, 1, 1, False, False) for t in tiles)
        specs.append(("grouped3-cache%d" % int(cached), f._work_scan, sig,
                      dict(MAX_M=37440, MAX_R=8576, SPECS=table, PERSISTENT=False, FUSED=False, FB=256)))
    sig_w = ptr(("items", "rmeta", "pw", "rp", "part"))
    sig_w.update(item_offset="i32", partial_offset="i32")
    for w in widths:
        rows, block, _b, _c = f.tile_for(w // 4, "adaptive")
        specs.append(("adaptive-m%d" % (w // 4), f._whole_rows, sig_w,
                      dict(MAX_M=37440, MAX_R=8576, M=w // 4, ROWS=rows, BLOCK=block, HINTS=True)))
    specs.append(("finish", f._finish, ptr(("ranges", "rmeta", "part", "out")), dict(FB=256)))
    for name, fn, s, cons in specs:
        attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(s) if s[n].startswith("*")}
        try:
            c = triton.compile(ASTSource(fn, signature=s, constexprs=cons, attrs=attrs),
                               target=GPUTarget("cuda", 90, 32), options=dict(num_warps=4, num_stages=1))
            out["compile"][name] = len(c.asm["cubin"]) > 0
        except Exception as e:
            out["compile"][name] = repr(e)[:300]
except Exception as e:
    out["errors"].append(repr(e)[:300])
print("E39_JIT_CHECK " + json.dumps(out))
'''


@pytest.fixture(scope="module")
def jit_check(tmp_path_factory):
    """Run the Triton checks in a child process WITHOUT TRITON_INTERPRET (under the interpreter @triton.jit makes an
    interpreted function, which has no JIT dependency key and no compiler), against the tree under test."""
    import json
    import subprocess

    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["E39_RT_CHECK"] = RT
    env["TRITON_CACHE_DIR"] = str(tmp_path_factory.mktemp("tcache"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, "-c", _JIT_CHECK], env=env, capture_output=True, text=True, timeout=900)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("E39_JIT_CHECK ")]
    assert lines, f"the check did not report (rc {p.returncode}): {p.stderr[-2000:]}"
    return json.loads(lines[-1][len("E39_JIT_CHECK "):])


def test_every_jit_function_has_a_cache_key_under_this_triton(jit_check):
    # the grouped3 kernels of an earlier build crashed at launch under Triton 3.6.0: the JIT dependency finder refused
    # triton.next_power_of_2 inside _cached_rows. Computing the cache key is exactly that check, without a GPU.
    ck = jit_check["cache_key"]
    assert not jit_check["errors"], jit_check["errors"]
    assert any(k.endswith("_cached_rows") for k in ck) and any(k.endswith("_work_scan") for k in ck)
    assert len(ck) >= 16, sorted(ck)
    bad = {k: v for k, v in ck.items() if v is not True}
    assert not bad, f"triton {jit_check['triton']}: {bad}"


def test_offline_sm90_compile_of_the_step_kernels(jit_check):
    """The per-step kernels of the fast plan compiled for SM90 without a GPU (the Flash widths, both launches of the
    grouped3 variant, the adaptive whole-row kernel per width, the fold)."""
    comp = jit_check["compile"]
    assert len(comp) == 10, sorted(comp)
    bad = {k: v for k, v in comp.items() if v is not True}
    assert not bad, f"triton {jit_check['triton']}: {bad}"




def test_provenance_is_judged_apart_from_equality():
    rf = _rf()
    prov = _need(rf, "_e39_gate_provenance")
    d = [[1, 2], [3, 4], [5, 6]]
    good = {"digests": d, "epoch": EPOCH, "fp": "k"}
    assert prov(good, dict(good), 3, EPOCH) == (True, "")
    for dw, dn, why in [(None, good, "missing"), (good, dict(good, digests=d[:2]), "not both of 3"),
                        (good, dict(good, digests=[[1, 2], [3], [5, 6]]), "not a pair"),
                        (good, dict(good, epoch=EPOCH - 1), "the recovery epoch is"),
                        (good, dict(good, fp="other"), "fingerprints differ"),
                        (dict(good, fp=None), dict(good, fp=None), "fingerprints differ or are absent")]:
        ok, w = prov(dw, dn, 3, EPOCH)
        assert not ok and why in w, (why, w)
    # unequal digests are comparable: provenance says nothing about equality
    assert prov(good, dict(good, digests=[[9, 9], [3, 4], [5, 6]]), 3, EPOCH)[0] is True


def test_omit_live_with_extra_mismatches_is_not_credited(clean_env, tmp_path, caplog):
    # Injected record 1, mismatches [1, 2]
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _need(rf, "_e39_gate_provenance")
    stopped = _stopped_pool_with_flip(_stopped_pool_with_flip(recs), 2, 3)
    _publish_committed(rf, fo, hb, stopped, fams, omit=_omit_evidence())
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    gate = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]
    assert "mismatched=[1, 2]" in gate and "ctrl_outcome=parked_extra_records" in gate
    assert "mismatch_exact=False provenance_ok=True" in gate and "parked_by_digest" not in caplog.text
    assert parks and "differs from the reference" in parks[0], "it still parks (the digest gate)"


def test_omit_live_with_unequal_fingerprints_is_not_credited(clean_env, tmp_path, caplog):
    # Mismatch [1] but the committed and rebuilt digests use different keys
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _need(rf, "_e39_gate_provenance")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs), fams, omit=_omit_evidence())
    hb.d[f"{rf._K_E39_DREF}:{GEN}"]["fp"] = "not-the-rebuilt-keys"
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    gate = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]
    assert "mismatched=[1]" in gate and "ctrl_outcome=parked_provenance" in gate and "provenance_ok=False" in gate
    ctl = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_CTRL] omit_live outcome=" in ln][0]
    assert "fingerprints differ" in ctl
    assert parks and "differs from the reference" in parks[0]


def test_flip_live_with_extra_mismatches_is_not_credited(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="flip_live")
    _need(rf, "_e39_gate_provenance")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 0, 2), fams, live=(1, 5))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "mismatched=[0, 1]" in caplog.text and "ctrl_outcome=parked_extra_records" in caplog.text


class _StepPlan:
    """The per-step plan of the attribution scan: the torch digest, with record `skew` perturbed when the step plan is
    asked for (a kernel that disagrees with the reference on that record)."""

    def __init__(self, recs, fams, skew):
        self.recs, self.fams, self.skew = recs, fams, skew

    def run(self):
        d = _digests(self.recs, self.fams)
        if self.skew is not None:
            d[self.skew, 0] += 1
        return d


@pytest.mark.parametrize("selector", ["kernel", "tile"])
@pytest.mark.parametrize("skew", [None, 0])
def test_attribution_runs_for_both_alternate_plans_and_reports_the_sets(clean_env, tmp_path, caplog, selector,
                                                                          skew):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, attrib=True)
    _need(rf, "_e39_gate_provenance")
    if selector == "kernel":
        clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    else:
        clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_TILE", "4x512x8x4")
    calls = []

    def plan(recs_, fams_, keys, step_path=False):
        calls.append(step_path)
        return _StepPlan(recs_, fams_, skew if step_path else None)

    clean_env.setattr(fo, "_e39_digest_plan", plan)
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 2, 7), fams)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert calls == [False, True], "the reference plan hashed the rebuilt pool, then the attribution scan ran"
    att = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_ATTRIB]" in ln]
    assert len(att) == 1 and "scanned step_plan=_StepPlan" in att[0], att
    by_kernel = "[0]" if skew == 0 else "[]"
    vs_commit = "[0, 2]" if skew == 0 else "[2]"
    assert f"step_plan_vs_reference_on_rebuilt={by_kernel} " in att[0]
    assert f"step_plan_on_rebuilt_vs_committed={vs_commit} " in att[0]


def test_attribution_runs_after_the_gate_key_and_the_park(clean_env, tmp_path, caplog):
    # The scan never delays the spare's gate publication and park
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, attrib=True)
    _need(rf, "_e39_gate_provenance")
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    order = []
    real_attrib = rf._e39_gate_attrib_fast
    clean_env.setattr(rf, "_park", lambda sch, why: (order.append(("park", why)), parks.append(why)))
    clean_env.setattr(rf, "_e39_gate_attrib_fast", lambda *a: (
        order.append(("attrib", hb.get_json(f"{rf._K_E39_GATE}:{GEN}:{MISSING}"))), real_attrib(*a)))
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 2, 7), fams)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert [o[0] for o in order] == ["park", "attrib"]
    assert order[1][1] is not None and order[1][1]["ok"] is False, "the gate key was published before the scan"
    assert "[E39_DIGEST_ATTRIB] scanned" in caplog.text


def test_gate_done_mark_on_a_control_park(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, ctrl="omit_live:5")
    _need(rf, "_e39_gate_provenance")
    clean_env.setenv("GHOSTSERVE_DSV4_PHASE_MARKS", "1")
    _publish_committed(rf, fo, hb, recs, fams)  # nothing applied
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "[E39_PHASE] phase=gate_done" in caplog.text and "ctrl_outcome=not_applied" in caplog.text


def test_omit_live_record_write_failure_undoes_the_flip_and_logs_no_applied(clean_env, tmp_path, caplog):
    fo = _fo()
    _need(fo, "_e39_ctrl_evidence_clear")
    recs = [torch.zeros(20, 8, dtype=torch.uint8) for _ in range(4)]
    fams = ["c4", "c4", "swa", "c128_state"]
    tape = dp.StepTape(recs, fams, c128_ring=4)
    tape.set_segments([[0, 1], [2], [3]])
    man = [SimpleNamespace(tensor=r, family=f, layer_id=i) for i, (r, f) in enumerate(zip(recs, fams))]
    s = SimpleNamespace(_e39_tape=tape, _e37_manifest=man, ps=SimpleNamespace(tp_rank=3), _e39_target=3)
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:5")
    clean_env.setattr(fo, "_e39_ctrl_evidence_write", lambda r, rec: False)
    shared = torch.tensor([3, 4])
    tape.begin_fast(6, [shared, shared, torch.tensor([7]), None])
    caplog.set_level(logging.INFO)
    fo._e39_digest_control_omit(s, 6)
    assert all(int(r.sum()) == 0 for r in recs), "the flip was undone"
    assert not getattr(s, "_e39_ctrl_done", False), "retried at the next epoch"
    assert "omit_live APPLIED" not in caplog.text and "the flip undone" in caplog.text


def test_stale_control_record_removed_at_arm(clean_env, tmp_path):
    fo = _fo()
    _need(fo, "_e39_ctrl_evidence_clear")
    clean_env.setattr(fo, "_e39_digest_prefix", lambda rank: str(tmp_path / f"dg_rank{int(rank)}"))
    s = SimpleNamespace(ps=SimpleNamespace(tp_rank=3), _e39_target=3)
    open(fo._e39_ctrl_evidence_path(3), "w").write("{}")
    fo._e39_ctrl_evidence_clear(s)
    assert os.path.exists(fo._e39_ctrl_evidence_path(3)), "no omit_live control: nothing touched"
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:5")
    fo._e39_ctrl_evidence_clear(SimpleNamespace(ps=SimpleNamespace(tp_rank=2), _e39_target=3))
    assert os.path.exists(fo._e39_ctrl_evidence_path(3)), "only the target rank clears its own record"
    fo._e39_ctrl_evidence_clear(s)
    assert not os.path.exists(fo._e39_ctrl_evidence_path(3))
    fo._e39_ctrl_evidence_clear(s)  # absent: no error


@pytest.mark.parametrize("val,ok", [("1024", True), ("1025", False), ("1000000", False)])
def test_group_mb_upper_bound(clean_env, val, ok):
    fo = _fo()
    _need(fo, "_E39_GROUP_MB_MAX")
    clean_env.setenv("GHOSTSERVE_DSV4_CATCHUP_GROUP_MB", val)
    assert all(o for t, o in fo._e39_h4d_terms(None) if "group_mb" in t) == ok


class _Fn:
    def __init__(self, f):
        self.f = f

    def __call__(self, *a):
        return self.f(*a)


class _Driver:
    """A fake libcuda for the production branch of n2_prepare (ctypes.CDLL replaced): settable restype and argtypes,
    and the out-parameters written through byref."""

    def __init__(self, dev):
        self.cuCtxGetCurrent = _Fn(lambda p: (setattr(p._obj, "value", 0x77), 0)[1])
        self.cuCtxGetDevice = _Fn(lambda p: (setattr(p._obj, "value", dev), 0)[1])
        self.cuCtxSetCurrent = _Fn(lambda c: 0)
        self.cuEventQuery = _Fn(lambda h: 600)


@pytest.mark.parametrize("dev,expect,ok", [(3, 3, True), (3, 2, False), (0, None, True)])
def test_n2_prepare_checks_the_contexts_device(monkeypatch, n2_state, dev, expect, ok):
    gr = n2_state
    import ctypes

    monkeypatch.setattr(ctypes, "CDLL", lambda name: _Driver(dev))
    assert gr.n2_prepare(expect_dev=expect) is ok
    assert bool(gr._N2["samplers"]) is ok


def test_n2_job_keeps_the_event_alive_during_the_query(monkeypatch, n2_state):
    gr = n2_state
    block = threading.Event()
    _prepare(gr, _FakeLib(rc=600, block=block))
    ev = gr._STATE["last_replay_done"]
    try:
        rec = gr.n2_pre_call("torch_abort")
        assert rec["timeout"] is True
        monkeypatch.setitem(gr._STATE, "last_replay_done", _RawEv())  # a replay after the recapture replaces it
        assert gr._N2["samplers"]["torch_abort"]["job"][3] is ev, "the query's Event stays referenced"
    finally:
        block.set()
    for _ in range(200):
        if not gr._N2["samplers"]["torch_abort"]["busy"]:
            break
        time.sleep(0.01)
    assert gr._N2["samplers"]["torch_abort"]["job"] is None and rec["rc"] == 600


def test_attribution_skips_without_an_alternate_plan(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = _gate_setup(clean_env, tmp_path, attrib=True)
    _need(rf, "_e39_gate_provenance")
    _publish_committed(rf, fo, hb, _stopped_pool_with_flip(recs, 2, 7), fams)
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, _Nccl(MISSING, _Net()), GEN, MISSING, "spare") is False
    assert "[E39_DIGEST_ATTRIB] skipped: keys kept=True alternate step plan=False" in caplog.text


# ---- the N2 parser, strict

_P = "[2026-09-29 05:00:00 DP1 TP1 EP1] "
_LATCH = _P + "[E39_GRAPHS_RECOVER] latched gen=2 replay_seq=41 replay_in_flight=True t_latch_ms=1 t_latch_ns=999999900000"
_ENTRY = _P + "[E37_REFORM] entry tp_rank=1 gen=2 dead_tp=3 leader=False detect_to_entry_ms=9"


def _n2_line(caplog, gr, **over):
    q0 = 1_000_000_000_000
    rec = {"label": "torch_abort", "seq": 41, "latched_gen": 2, "graphs_gen": 0, "rc": 600, "q0_ns": q0,
           "q1_ns": q0 + 1_000, "t_decision_ns": q0 - 50_000, "timeout": False, "error": None,
           "thread": "e39-torch-abort"}
    entry = over.pop("entry_ns", q0 + 60_000)
    call_error = over.pop("call_error", None)
    rec.update(over)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        gr.log_n2(rec, entry, entry + 10_000, call_error)
    line = [ln for ln in caplog.text.splitlines() if "[E39_N2]" in ln][-1]
    return _P + line[line.index("[E39_N2]"):]


@pytest.mark.parametrize("over,lines,ok,check", [
    ({}, "LE", True, None),
    ({"entry_ns": 1_000_000_000_000 + 20_000_000}, "LE", True, None),
    ({"entry_ns": 1_000_000_000_000 + 20_000_040}, "LE", False, "within_bound"),  # rounded to 20000.0 us before
    ({"latched_gen": 999}, "LE", False, "on_latch_sequence"),
    ({"seq": 40}, "LE", False, "on_latch_sequence"),
    ({}, "L", False, "verdict_generation"),
    ({}, "E", False, "on_latch_sequence"),
    ({"rc": 0}, "LE", False, "pending"),
    ({"rc": None}, "LE", False, "fields_present"),
    ({"q1_ns": 1_000_000_000_000 - 5}, "LE", False, "ordered"),
    ({"entry_ns": 1_000_000_000_000 + 500}, "LE", False, "ordered"),  # the answer came after the entry stamp
    ({"error": "sampler busy"}, "LE", False, "error_free"),
    ({"call_error": "RuntimeError('x')"}, "LE", False, "error_free"),
    ({"timeout": True}, "LE", False, "not_timed_out"),  # The checker reads timeout too
    ({"q0_ns": 999_999_800_000}, "LE", False, "after_latch"),  # the observation precedes the latch
])
def test_n2_parser_recomputes_from_the_raw_integers(caplog, over, lines, ok, check):
    gr = _gr()
    _need(gr, "N2_WAIT_BUDGET_S")
    ps = _ps()
    n2 = _n2_line(caplog, gr, **dict(over))
    ctx = ([_LATCH] if "L" in lines else []) + ([_ENTRY] if "E" in lines else [])
    out = ps.parse(ctx + [n2])["n2"][0]
    assert out["all"] is ok, out
    if check:
        assert out["checks"][check] is False, out


def test_n2_parser_rejects_a_tampered_or_rankless_line(caplog):
    gr = _gr()
    _need(gr, "N2_WAIT_BUDGET_S")
    ps = _ps()
    n2 = _n2_line(caplog, gr)
    out = ps.parse([_LATCH, _ENTRY, n2.replace("pending=True", "pending=False")])["n2"][0]
    assert not out["all"] and not out["checks"]["logged_fields_consistent"]
    out = ps.parse([_LATCH, _ENTRY, n2.replace(" q1_ns=", " q1x_ns=")])["n2"][0]
    assert not out["all"] and not out["checks"]["fields_present"]
    out = ps.parse([_LATCH, _ENTRY, n2[len(_P):]])["n2"][0]  # no TP prefix and no tp_rank field: rank unknown
    assert not out["all"] and not out["checks"]["rank_known"]
    two = _ENTRY.replace("gen=2", "gen=3")
    out = ps.parse([_LATCH, _ENTRY, two, n2])["n2"][0]  # two verdict generations on one rank: ambiguous
    assert not out["all"] and not out["checks"]["verdict_generation"]
    old = _LATCH.replace(" t_latch_ns=999999900000", "")  # a latch line without its integer stamp: no evidence
    out = ps.parse([old, _ENTRY, n2])["n2"][0]
    assert not out["all"] and not out["checks"]["after_latch"]
    out = ps.parse([_LATCH, _LATCH, _ENTRY, n2])["n2"][0]  # a duplicated latch line: ambiguous, rejected
    assert not out["all"] and not out["checks"]["on_latch_sequence"]
    assert "diagnostic" in ps.parse([_LATCH, _ENTRY, n2])["n2_status"]
