"""The replay sample around the release calls and the phase-drill sites (managers/dsv4_graphs_recover.py and
dsv4_reform.py). CPU only, fakes for the event and the scheduler.
"""
import contextlib
import inspect
import logging
import os
import re
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)
from sglang.srt.managers import dsv4_failover as F  # noqa: E402
from sglang.srt.managers import dsv4_graphs_recover as G  # noqa: E402
from sglang.srt.managers import dsv4_reform as R  # noqa: E402

assert G.__file__.startswith(RT), G.__file__
pytestmark = pytest.mark.skipif(not hasattr(G, "replay_sample"), reason="runtime without the replay sample")


class _Ev:
    def __init__(self, done=None, exc=None):
        self.done, self.exc = done, exc

    def query(self):
        if self.exc is not None:
            raise self.exc
        return self.done


@pytest.fixture
def state(monkeypatch):
    saved = dict(G._STATE)
    import torch

    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    yield G._STATE
    G._STATE.clear()
    G._STATE.update(saved)


def _lines(caplog):
    return [r.getMessage() for r in caplog.records]


def test_sample_reports_in_flight_with_its_own_times_and_does_not_log(state, caplog):
    state.update(last_replay_done=_Ev(done=False), replay_seq=103, replay_dev=2)
    with caplog.at_level(logging.DEBUG):
        s = G.replay_sample()
    assert s["seq"] == 103 and s["in_flight"] is True
    assert s["q0_ms"] is not None and s["q1_ms"] >= s["q0_ms"]
    assert _lines(caplog) == []  # sampling never logs


def test_sample_false_none_unknown_device_and_failure_never_raise_nor_change_state(state):
    state.update(last_replay_done=_Ev(done=True), replay_seq=7, replay_dev=0)
    assert G.replay_sample()["in_flight"] is False
    state.pop("last_replay_done")
    assert G.replay_sample()["in_flight"] is None
    state.update(last_replay_done=_Ev(done=False), replay_seq=8)
    state.pop("replay_dev")
    assert G.replay_sample()["in_flight"] == "device unknown"  # no query on a guessed device
    state.update(last_replay_done=_Ev(exc=RuntimeError("sticky")), replay_seq=5, replay_dev=1, latched_gen=3,
                 graphs_gen=2)
    before = dict(state)
    assert G.replay_sample()["in_flight"] == "query failed: RuntimeError('sticky')"
    assert dict(state) == before


def test_latch_queries_on_the_event_device(state, caplog, monkeypatch):
    used = []
    import torch

    monkeypatch.setattr(torch.cuda, "device", lambda d: (used.append(d), contextlib.nullcontext())[1])
    monkeypatch.setattr(G, "_arm_backstop", lambda: None)
    state.update(last_replay_done=_Ev(done=False), replay_seq=84, replay_dev=1, latched_gen=0)
    with caplog.at_level(logging.WARNING):
        assert G.latch(1) is True
    assert used == [1]  # Never device 0 by default on a watchdog thread
    assert "latched gen=1 replay_seq=84 replay_in_flight=True" in _lines(caplog)[0]


def test_log_release_probe_has_every_field_and_never_raises(state, caplog, monkeypatch):
    with caplog.at_level(logging.WARNING):
        G.log_release_probe("revoke", 1001.0, 1450.0, {"seq": 9, "in_flight": True, "q0_ms": 1450.2, "q1_ms": 1450.6})
    m = _lines(caplog)[0]
    assert m == ("[E39_GRAPHS_RECOVER] revoke probe call_entry_ms=1001 call_return_ms=1450 error=None after_seq=9 "
                 "after_in_flight=True after_q_ms=[1450,1451]")
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # A failed call carries its error
        G.log_release_probe("revoke", 1001.0, 1002.0, {"seq": 9, "in_flight": True}, error="NCCLError('x')")
    assert "error=NCCLError('x') after_seq=9" in _lines(caplog)[0]

    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(G.logger, "warning", _boom)
    G.log_release_probe("revoke", None, None, None)  # must not raise


def test_no_cuda_call_precedes_a_release_and_the_log_follows_it_in_a_finally():
    src = inspect.getsource(R._wd_unblock)
    assert "_b = _gr_probe.replay_sample()" not in src  # No sample before the call
    c = src.find("_c0 = time.time() * 1000")
    r = src.find("p.nccl.ncclCommRevoke(p.comm)", c)
    f = src.find("finally:", r)
    lg = src.find('_gr_probe.log_release_probe("revoke", _c0, _c1, _gr_probe.replay_sample()', f)
    assert -1 not in (c, r, f, lg) and c < r < f < lg
    a = src.find("c10d._abort_process_group(scheduler.tp_group.device_group)")
    assert src.rfind("_c0 = time.time() * 1000", 0, a) > r
    assert src.find('_gr_probe.log_release_probe("torch_abort", _c0, _c1, _gr_probe.replay_sample()', a) > a
    # the probe module is bound only under the graphs recovery flag
    assert src.find("_gr_probe = None") < src.find('GHOSTSERVE_DSV4_GRAPHS_RECOVER") == "1"') < src.find("_gr_probe = _gr")


def test_phase_list_accepts_the_two_new_sites(monkeypatch):
    for ph in ("post_release", "in_encode"):
        monkeypatch.setenv("GHOSTSERVE_DSV4_PHASE_DELAY", f"{ph}:0.5")
        assert F._parse_phase_delay() == (ph, 0.5)
    monkeypatch.setenv("GHOSTSERVE_DSV4_PHASE_DELAY", "post_relase:0.5")  # a misspelling is refused at init
    with pytest.raises(RuntimeError):
        F._parse_phase_delay()


def test_phase_rank_parse(monkeypatch):
    monkeypatch.delenv("GHOSTSERVE_DSV4_PHASE_DELAY_RANK", raising=False)
    assert F._parse_phase_delay_rank() is None
    monkeypatch.setenv("GHOSTSERVE_DSV4_PHASE_DELAY_RANK", "2")
    monkeypatch.delenv("GHOSTSERVE_DSV4_PHASE_DELAY", raising=False)
    with pytest.raises(RuntimeError):  # a rank without a delay is refused
        F._parse_phase_delay_rank()
    monkeypatch.setenv("GHOSTSERVE_DSV4_PHASE_DELAY", "in_encode:3")
    assert F._parse_phase_delay_rank() == 2
    monkeypatch.setenv("GHOSTSERVE_DSV4_PHASE_DELAY_RANK", "-1")
    with pytest.raises(RuntimeError):
        F._parse_phase_delay_rank()


def _sched(rank, sel, drained=False):
    return SimpleNamespace(_e37_phase_delay=("in_encode", 1.5), _e37_phase_delay_rank=sel,
                           ps=SimpleNamespace(tp_rank=rank), _e39_vcb_drained=drained)


def test_every_rank_logs_reached_and_only_the_selected_rank_sleeps(monkeypatch, caplog):
    slept = []
    monkeypatch.setattr(F.time, "sleep", lambda s: slept.append(s))
    monkeypatch.delenv("GHOSTSERVE_DSV4_GRAPHS_RECOVER", raising=False)
    with caplog.at_level(logging.INFO):
        F._phase_delay(_sched(1, 2), "in_encode", 48)  # not the selected rank: reached only
        F._phase_delay(_sched(2, 2), "in_encode", 48)  # the selected rank: reached, sleeping, slept
        F._phase_delay(_sched(2, 2), "post_release", 48)  # another phase: nothing
    m = _lines(caplog)
    assert slept == [1.5]
    assert m[0].startswith("[E37_PHASE_DELAY] in_encode epoch=48 rank=1: reached replay_seq=None drained=False t_ms=")
    assert m[1].startswith("[E37_PHASE_DELAY] in_encode epoch=48 rank=2: reached replay_seq=None drained=False t_ms=")
    assert m[2].startswith("[E37_PHASE_DELAY] in_encode epoch=48 rank=2: sleeping 1.500s t_ms=")
    assert m[3].startswith("[E37_PHASE_DELAY] in_encode epoch=48 rank=2: slept t_ms=")
    assert len(m) == 4


def test_unset_rank_means_every_rank_sleeps(monkeypatch, caplog):
    slept = []
    monkeypatch.setattr(F.time, "sleep", lambda s: slept.append(s))
    with caplog.at_level(logging.INFO):
        F._phase_delay(_sched(0, None), "in_encode", 3)
        F._phase_delay(_sched(3, None), "in_encode", 3)
    assert slept == [1.5, 1.5]


def test_phase_delay_absent_is_a_no_op(monkeypatch, caplog):
    monkeypatch.setattr(F.time, "sleep", lambda s: pytest.fail("slept without a delay"))
    with caplog.at_level(logging.INFO):
        F._phase_delay(SimpleNamespace(_e37_phase_delay=None), "in_encode", 1)
        F._phase_delay(SimpleNamespace(), "post_release")
    assert _lines(caplog) == []


def _pos(src, needle):
    i = src.find(needle)
    assert i >= 0, needle
    return i


def test_post_release_site_sits_after_the_release_and_before_the_publish():
    src = inspect.getsource(F.e37_commit_step)
    assert _pos(src, "scheduler.output_streamer.stream_output(") < _pos(src, '_phase_delay(scheduler, "post_release", epoch)')
    assert _pos(src, '_phase_delay(scheduler, "post_release", epoch)') < _pos(src, "scheduler._e37_epoch = epoch")
    a = _pos(src, '_phase_delay(scheduler, "in_barrier_window", epoch)')
    b = _pos(src, "_MARKER_KEY,")
    c = _pos(src, '_phase_delay(scheduler, "post_barrier_pre_launch", epoch)')
    d = _pos(src, "gate.drain()")
    assert a < b < c < d


def test_in_encode_site_and_gather_entry_mark_sit_before_the_gather():
    src = inspect.getsource(F._e39_encode)
    a = _pos(src, 'f"encode allocation at epoch {epoch}")')
    b = _pos(src, '_phase_delay(scheduler, "in_encode", epoch)')
    g = _pos(src, "gather entered")
    c = _pos(src, "all_gather_into_tensor(gathered, mine)")
    assert a < b < g < c


# ---- the pre-surgery release, exactly once per verdict generation ----------------

class _Nccl:
    def __init__(self):
        self.revoked = []

    def ncclCommRevoke(self, c):
        self.revoked.append(c)


def _unblock_env(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_GRAPHS_RECOVER", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DP_PARITY", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_UNBLOCK_TORCH_LEAD_S", "0")
    monkeypatch.setattr(G, "latch_verdict", lambda g: None)
    monkeypatch.setattr(G, "wait_no_launch", lambda bound_s=0.5: True)
    import torch.distributed.distributed_c10d as c10d

    aborted = []
    monkeypatch.setattr(c10d, "_abort_process_group", lambda g: aborted.append(g))
    nccl = _Nccl()
    p = SimpleNamespace(nccl=nccl, comm="OLD")
    monkeypatch.setattr(R, "_pynccl", lambda s: p)
    return nccl, aborted


def _usched(**kw):
    import threading

    s = SimpleNamespace(_e37_comm_lock=threading.Lock(), tp_group=SimpleNamespace(device_group="PG"),
                        _e37_reforming=False, _e37_reformed=False, _e37_peer_dead={"gen": 1},
                        _e37_second_verdict=None, _e37_surgery_comm=None, ps=SimpleNamespace(tp_rank=5))
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_in_flux_without_a_generation_still_releases_nothing(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched(_e37_reforming=True)
    R._wd_unblock(s)
    assert nccl.revoked == [] and aborted == [] and getattr(s, "_e39_unblocked_gen", None) is None


def test_pre_surgery_release_revokes_the_old_comm_once_and_records_the_generation(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched(_e37_reforming=True)
    R._wd_unblock(s, pre_surgery_gen=1)
    assert nccl.revoked == ["OLD"] and aborted == ["PG"] and s._e39_unblocked_gen == 1
    R._wd_unblock(s, pre_surgery_gen=1)  # the second caller of the same generation (either thread) releases nothing
    assert nccl.revoked == ["OLD"] and aborted == ["PG"]


def test_watchdog_first_release_records_the_generation_so_the_entry_call_is_a_no_op(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched()  # pre-reform: the watchdog's ordinary release
    R._wd_unblock(s)
    assert nccl.revoked == ["OLD"] and s._e39_unblocked_gen == 1
    s._e37_reforming = True
    R._wd_unblock(s, pre_surgery_gen=1)  # the reform entry's call
    assert nccl.revoked == ["OLD"]


def test_post_reform_unblock_records_no_generation(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched(_e37_reforming=True, _e37_reformed=True, _e37_second_verdict={"gen": 2})
    # a real second verdict after the reform (the watchdog passes its generation): the grown communicator is released,
    # nothing recorded. Without the matching generation the same call releases nothing
    R._wd_unblock(s)
    assert nccl.revoked == []
    R._wd_unblock(s, call_gen=2)
    assert nccl.revoked == ["OLD"] and getattr(s, "_e39_unblocked_gen", None) is None


def test_reform_entry_releases_before_its_drain_and_the_watchdog_same_generation_branch_comes_first():
    src = inspect.getsource(R.e37_reform_entry)
    g = _pos(src, 'if os.environ.get("GHOSTSERVE_DSV4_GRAPHS_RECOVER") == "1":')
    u = _pos(src, "_wd_unblock(scheduler, pre_surgery_gen=gen)")
    d = src.find("torch.cuda.synchronize()", u)
    assert g < u < d
    w = inspect.getsource(R._watchdog_loop)
    same = _pos(w, "already consumed by the main thread's reform")
    second = _pos(w, "flagging \"\n                f\"second-verdict park")  if "flagging \"\n" in w else _pos(w, "second-verdict park")
    assert same < second
    blk = w[w.rfind("if (", 0, same): second]
    assert "_e37_second_verdict" not in blk and "pre_surgery_gen=gen" in blk


def test_watchdog_same_generation_is_the_same_fault_at_every_stage():
    w = inspect.getsource(R._watchdog_loop)
    blk = w[_pos(w, "_own = ("): _pos(w, "already consumed by the main thread's reform")]
    # before and after the reform, by either record of the reform's generation
    assert '_e37_reformed", False)' in blk and "_e39_reform_gen" in blk and "gen in _own" in blk
    after = w[_pos(w, "_own = ("): _pos(w, "_wd_unblock(scheduler, pre_surgery_gen=gen)")]
    assert "the fault this reform already handled" in after and "_e37_second_verdict" not in after
    # this branch is checked before the second-verdict branch
    assert _pos(w, "_own = (") < _pos(w, "second-verdict park")


def test_reform_entry_records_its_generation_before_the_release():
    src = inspect.getsource(R.e37_reform_entry)
    assert _pos(src, "scheduler._e39_reform_gen = gen") < _pos(src, "_wd_unblock(scheduler, pre_surgery_gen=gen)")


def test_drills_that_can_never_fire_are_refused_at_init():
    src = inspect.getsource(F)
    assert "PHASE_DELAY=in_encode needs lever A2" in src
    assert "PHASE_DELAY=post_release has no site in the FF1 commit step" in src


# ---- the caller's generation, never a later read of the verdict state -----------

def test_a_delayed_call_latches_its_own_generation_not_one_above_the_installed_graphs(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    latched = []
    monkeypatch.setattr(G, "latch_verdict", lambda g: latched.append(g))
    # after the resume: the reform cleared _e37_peer_dead, the graphs of generation 1 are installed
    s = _usched(_e37_reforming=True, _e37_reformed=True, _e37_peer_dead=None, _e39_reform_gen=1, _e39_unblocked_gen=1)
    R._wd_unblock(s, call_gen=1)
    assert latched == []
    assert nccl.revoked == [] and aborted == []  # and the grown communicator is never touched for generation 1
    # the same delayed call when the first release failed (nothing recorded): it latches ITS generation, never
    # installed + 1 (an earlier build read a cleared state and passed None), and still releases nothing after the reform
    s = _usched(_e37_reforming=True, _e37_reformed=True, _e37_peer_dead=None, _e39_reform_gen=1)
    R._wd_unblock(s, call_gen=1)
    assert latched == [1] and nccl.revoked == [] and aborted == []


def test_the_reforms_own_generation_after_the_reform_releases_nothing_even_unrecorded(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched(_e37_reforming=True, _e37_reformed=True, _e39_reform_gen=1)  # no _e39_unblocked_gen (a failed release)
    R._wd_unblock(s, call_gen=1)
    assert nccl.revoked == [] and aborted == []


def test_a_real_second_verdict_after_the_reform_still_releases_the_grown_communicator(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    s = _usched(_e37_reforming=True, _e37_reformed=True, _e39_reform_gen=1, _e39_unblocked_gen=1,
                _e37_second_verdict={"gen": 2})
    R._wd_unblock(s, call_gen=2)
    assert nccl.revoked == ["OLD"] and getattr(s, "_e39_unblocked_gen") == 1  # nothing recorded after the reform


def test_a_failed_revoke_is_recorded_with_its_error_and_never_retried(monkeypatch, caplog):
    # An earlier build left a failed revoke unrecorded, so a late same-generation call could
    # revoke again, even the grown communicator. Every finished attempt is recorded now, the probe carries the error.
    nccl, aborted = _unblock_env(monkeypatch)
    calls = []

    def _fail(c):
        calls.append(c)
        raise RuntimeError("revoke failed")

    nccl.ncclCommRevoke = _fail
    s = _usched()
    with caplog.at_level(logging.WARNING):
        R._wd_unblock(s, call_gen=1)
        R._wd_unblock(s, pre_surgery_gen=1)  # the entry's release: nothing retried
    assert s._e39_unblocked_gen == 1 and calls == ["OLD"]
    m = _lines(caplog)
    assert any("revoke probe" in x and "error=RuntimeError('revoke failed')" in x for x in m)
    assert any("recorded although the pynccl revoke did not return cleanly" in x for x in m)


def test_every_watchdog_release_passes_the_generation_it_decided_on():
    w = inspect.getsource(R._watchdog_loop)
    calls = re.findall(r"_wd_unblock\(scheduler[^)]*\)", w)
    assert calls and all("call_gen=gen" in c or "pre_surgery_gen=gen" in c for c in calls), calls


def test_the_encode_drill_marks_the_gather_enqueued_after_the_call():
    src = inspect.getsource(F._e39_encode)
    assert _pos(src, "all_gather_into_tensor(gathered, mine)") < _pos(src, "gather enqueued") < _pos(
        src, "torch.cuda.synchronize()")


# ---- every interleaving of the reform entry, the watchdog and the surgery ----------------

def _race_env(monkeypatch):
    nccl, aborted = _unblock_env(monkeypatch)
    p = R._pynccl(None)
    s = _usched()

    def entry():  # the reform entry's release decision, as e37_reform_entry makes it (order pinned by the source test)
        s._e37_reforming = True
        s._e39_reform_gen = 1
        if s.__dict__.get("_e39_unblocked_gen") != 1 and s.__dict__.get("_e39_release_inflight_gen") != 1:
            R._wd_unblock(s, pre_surgery_gen=1)

    def surgery():  # the reform's surgery, split as in the real code: the shrink and grow run
        with s._e37_comm_lock:  # under the comm lock, the swap to the grown communicator and the reformed flag after it
            pass
        p.comm = "GROWN"
        s._e37_reformed = True
        s._e37_peer_dead = None  # consumed at the end of the reform

    return nccl, s, entry, surgery


def test_a_failed_first_revoke_then_a_late_same_generation_call_never_touches_the_grown_comm(monkeypatch):
    nccl, s, entry, surgery = _race_env(monkeypatch)
    orig = nccl.ncclCommRevoke
    first = [True]

    def _flaky(c):
        if first[0]:
            first[0] = False
            nccl.revoked.append(c)
            raise RuntimeError("NCCL error: invalid argument")
        orig(c)

    nccl.ncclCommRevoke = _flaky
    entry()  # the entry's own release, whose revoke raises
    # the surgery's locked part ends, the grown communicator is swapped in, and BEFORE the reformed flag is set,
    # the watchdog's delayed same-generation calls arrive
    with s._e37_comm_lock:
        pass
    R._pynccl(None).comm = "GROWN"
    R._wd_unblock(s, pre_surgery_gen=1)
    R._wd_unblock(s, call_gen=1)
    s._e37_reformed = True
    R._wd_unblock(s, call_gen=1)
    assert nccl.revoked == ["OLD"], nccl.revoked  # Revoked GROWN here


@pytest.mark.parametrize("order", ["watchdog_first", "main_first", "watchdog_after_reform", "both_before_surgery"])
def test_exactly_one_release_of_the_old_comm_and_none_of_the_grown_in_every_order(monkeypatch, order):
    nccl, s, entry, surgery = _race_env(monkeypatch)
    if order == "watchdog_first":
        R._wd_unblock(s, call_gen=1)  # the watchdog's plain release, before the main thread reaches the verdict
        entry()
        surgery()
        R._wd_unblock(s, call_gen=1)  # a duplicate delayed past the reform
    elif order == "main_first":
        entry()
        R._wd_unblock(s, pre_surgery_gen=1)  # the watchdog's same-generation branch
        surgery()
        R._wd_unblock(s, call_gen=1)  # a plain call decided before the reform, delayed past it
    elif order == "watchdog_after_reform":
        entry()
        surgery()
        R._wd_unblock(s, call_gen=1)
        R._wd_unblock(s, pre_surgery_gen=1)
    else:
        R._wd_unblock(s, pre_surgery_gen=1)
        entry()
        R._wd_unblock(s, call_gen=1)
        surgery()
    assert nccl.revoked == ["OLD"], nccl.revoked


def test_the_entry_skips_its_release_while_one_is_in_progress(monkeypatch):
    nccl, s, entry, surgery = _race_env(monkeypatch)
    s._e39_release_inflight_gen = 1  # the watchdog holds the lock mid-release
    entry()
    assert nccl.revoked == []  # the entry went straight to its drain (the overlap), the watchdog's release completes it


def test_a_plain_call_after_the_reform_without_a_second_verdict_releases_nothing(monkeypatch):
    nccl, s, entry, surgery = _race_env(monkeypatch)
    entry()
    surgery()
    R._wd_unblock(s, call_gen=None)
    R._wd_unblock(s, call_gen=7)
    assert nccl.revoked == ["OLD"]
    s._e37_second_verdict = {"gen": 2}  # a real second fault
    R._wd_unblock(s, call_gen=2)
    assert nccl.revoked == ["OLD", "GROWN"]


def test_a_verdict_without_a_generation_parks_before_any_release():
    src = inspect.getsource(R.e37_reform_entry)
    assert _pos(src, "a death verdict without a generation") < _pos(src, "_wd_unblock(scheduler, pre_surgery_gen=gen)")
    assert _pos(src, "_e39_release_inflight_gen") < _pos(src, "_wd_unblock(scheduler, pre_surgery_gen=gen)")
