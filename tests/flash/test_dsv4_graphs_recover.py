"""the graph lifecycle helpers (managers/dsv4_graphs_recover.py) with fake runners. No GPU."""
import importlib.util
import os
import sys
import types

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.environ["E39_RT"], "sglang/srt/managers/dsv4_graphs_recover.py")


def _mod():
    spec = importlib.util.spec_from_file_location("dsv4_graphs_recover_t", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod()


class FakeGraph:
    def __init__(self):
        self.was_reset = False

    def reset(self):
        self.was_reset = True


class FakeBackend:
    def __init__(self, n):
        self._graphs = {i: FakeGraph() for i in range(n)}
        self._outputs = {i: object() for i in range(n)}
        self.cleaned = False

    def cleanup(self):
        self._graphs.clear()
        self._outputs.clear()
        self.cleaned = True


class FakeRunner:
    def __init__(self, sizes):
        self.capture_bs = list(sizes)
        self.backend = FakeBackend(len(sizes))


def test_teardown_resets_every_graph_and_drops_the_runner():
    r = FakeRunner([1, 2, 4, 8])
    graphs = list(r.backend._graphs.values())
    backend = r.backend
    mr = types.SimpleNamespace(decode_cuda_graph_runner=r, graph_shared_output=object())
    keep = mr.graph_shared_output
    assert G.teardown_decode_graphs(mr) == [1, 2, 4, 8]
    assert mr.decode_cuda_graph_runner is None and all(g.was_reset for g in graphs) and backend.cleaned
    assert mr.graph_shared_output is keep
    assert G.teardown_decode_graphs(mr) == []


def test_barrier_rebound_restores_the_class_method():
    class Coord:
        def barrier(self):
            return "gloo"

    c = Coord()
    calls = []
    with G.barrier_rebound(c, lambda: calls.append(1)):
        c.barrier()
    assert calls == [1] and c.barrier() == "gloo" and "barrier" not in vars(c)


def test_reset_input_pool_zeroes_the_canonical_tensors(monkeypatch):
    pool = {("out_cache_loc", 8, torch.int64, "cpu"): torch.arange(1, 9),
            ("req_pool_indices", 4, torch.int64, "cpu"): torch.tensor([5, 6, 7, 8])}
    fake = types.ModuleType("sglang.srt.model_executor.input_buffers")
    fake._forward_input_buffer_pool = pool
    pkg = types.ModuleType("sglang.srt.model_executor")
    pkg.input_buffers = fake
    for name, mod in (("sglang", types.ModuleType("sglang")), ("sglang.srt", types.ModuleType("sglang.srt")),
                      ("sglang.srt.model_executor", pkg), ("sglang.srt.model_executor.input_buffers", fake)):
        monkeypatch.setitem(sys.modules, name, mod)
    assert G.reset_input_pool() == 2
    assert all(int(t.abs().sum()) == 0 for t in pool.values())


def test_choose_sizes_follows_r7():
    cap = [1, 2, 4, 8, 16, 32]
    assert G.choose_sizes([], cap) == [1]
    assert G.choose_sizes([3, 3, 3, 5, 5, 12], cap) == [1, 4, 8, 16]
    assert G.choose_sizes([8] * 10, cap) == [1, 8]
    assert G.choose_sizes([40], cap) == [1]  # beyond the largest captured size: eager for that batch, not captured
    with pytest.raises(ValueError):
        G.choose_sizes([1], [])


def test_recapture_refuses_an_installed_runner_and_bad_sizes():
    mr = types.SimpleNamespace(decode_cuda_graph_runner=object())
    with pytest.raises(RuntimeError):
        G.recapture_decode_graphs(mr, [1], lambda: None)
    mr.decode_cuda_graph_runner = None
    with pytest.raises(ValueError):
        G.recapture_decode_graphs(mr, [], lambda: None)


class FakeStore:
    def __init__(self):
        import threading
        self.d, self.lock = {}, threading.Lock()

    def check(self, keys):
        with self.lock:
            return all(k in self.d for k in keys)

    def get(self, k):
        with self.lock:
            return self.d[k]


class FakeHB:
    def __init__(self, store):
        self.store = store

    def publish(self, k, v):
        import json
        with self.store.lock:
            self.store.d[k] = json.dumps(v).encode()


def _wait_key(hb, key, gen, timeout):
    import json
    import time as _t
    end = _t.monotonic() + timeout
    while _t.monotonic() < end:
        if hb.store.check([key]):
            return json.loads(hb.store.get(key).decode())
        _t.sleep(0.002)
    return None


def _members(monkeypatch, tp, fail_tag=None):
    """Run recapture_member on tp threads, each with its own module state (a fresh module per member)."""
    import threading
    store = FakeStore()
    out, revoked = {}, {}
    monkeypatch.setenv("GHOSTSERVE_DSV4_GRAPHS_POOLCHECK", "0")  # the fake has no pool (the check runs on GPUs)

    def one(tag):
        m = _mod()

        class _Stopped(Exception):
            pass

        def _fs(site, detail=""):
            raise _Stopped(site)

        m.fail_stop = _fs  # a member's exit is recorded as its outcome, never taken in the test process
        m._STATE["launch_sizes"] = [1, 2, 4, 8, 16]

        def fake_recapture(mr, sizes, barrier):
            barrier()
            if tag == fail_tag:
                raise RuntimeError("capture failed")
            barrier()
            return {"sizes": sorted(sizes), "ms": 1.0, "pool_tensors_reset": 0}

        m.recapture_decode_graphs = fake_recapture
        sched = types.SimpleNamespace(_e37_launch_id="L1", tp_worker=types.SimpleNamespace(model_runner=None))
        cuda = types.SimpleNamespace(synchronize=lambda: None)
        monkeypatch.setattr(torch, "cuda", cuda, raising=False)
        try:
            out[tag] = m.recapture_member(sched, FakeHB(store), _wait_key, gen=1, tag=tag, tp=tp,
                                          revoke_new=lambda: revoked.setdefault(tag, True))
        except _Stopped as e:
            out[tag] = f"stopped:{e}"
        out[("state", tag)] = dict(m._STATE)

    ts = [threading.Thread(target=one, args=(t,)) for t in range(tp)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    return out, revoked


def test_recapture_all_members_install(monkeypatch):
    out, revoked = _members(monkeypatch, 4)
    assert all(out[t] is True for t in range(4)) and not revoked
    assert all(out[("state", t)]["graphs_gen"] == 1 and out[("state", t)]["latched_gen"] == 1 for t in range(4))


def test_one_member_failing_parks_everyone_and_revokes(monkeypatch):
    out, revoked = _members(monkeypatch, 4, fail_tag=2)
    assert all(out[t] is False for t in range(4))
    assert all(out[("state", t)]["graphs_gen"] == 0 for t in range(4))  # nobody installed
    assert set(revoked) == {0, 1, 2, 3}  # every member's watcher revoked its own new communicator


def test_launch_intent_orders_the_release_after_an_enqueue_or_before_a_refusal():
    """the release waits while a launch is between its latch read and its enqueue."""
    import threading
    import time as _t

    m = _mod()
    events = []
    m.begin_launch()
    assert m.may_replay()  # the launcher read the latch before it was set

    def releaser():
        m.latch(1)
        m.wait_no_launch(bound_s=2.0)
        events.append("released")

    th = threading.Thread(target=releaser)
    th.start()
    _t.sleep(0.05)
    events.append("enqueued")  # the launch completes its enqueue
    m.end_launch()
    th.join(5)
    assert events == ["enqueued", "released"]
    m.begin_launch()
    with pytest.raises(m.E39Latched):  # a later launcher sees the latch and does not launch
        m.check_replay()
    assert m._STATE["launching"] is False and m.wait_no_launch(bound_s=0.01)


def test_latch_verdict_always_latches_above_the_installed_graphs():
    """a verdict after a resume at ANY coordinator generation stops the replays."""
    m = _mod()
    assert m.latch_verdict(3) and m.install_graphs(3) and m.may_replay()
    # the coordinator increments the generation for EVERY verdict (harness/start/ghostserve_coordinator.py), so a new
    # fault after the resume carries a higher generation and latches; a lower or equal one is the recovered fault
    # arriving late and is ignored
    m.latch_verdict(2)
    assert m.may_replay()
    m.latch_verdict(4)
    assert not m.may_replay()
    m2 = _mod()
    assert m2.latch_verdict(None) and m2._STATE["latched_gen"] == 1
    import faulthandler
    faulthandler.cancel_dump_traceback_later()


def test_latch_never_moves_backwards_under_threads():
    """concurrent latches end at the maximum generation."""
    import threading
    m = _mod()
    ts = [threading.Thread(target=m.latch, args=(g,)) for g in (1, 5, 2, 4, 3) for _ in range(20)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    assert m._STATE["latched_gen"] == 5 and not m.install_graphs(4) and m.install_graphs(5)
    import faulthandler
    faulthandler.cancel_dump_traceback_later()


def test_a_member_refusing_install_parks_everyone(monkeypatch):
    """a newer latch on one member after the positive decision parks every member."""
    import threading
    store = FakeStore()
    out, revoked = {}, {}
    monkeypatch.setenv("GHOSTSERVE_DSV4_GRAPHS_POOLCHECK", "0")

    def one(tag):
        m = _mod()

        class _Stopped(Exception):
            pass

        def _fs(site, detail=""):
            raise _Stopped(site)

        m.fail_stop = _fs  # a member's exit is recorded as its outcome, never taken in the test process
        m._STATE["launch_sizes"] = [1, 2, 4, 8]

        def fake_recapture(mr, sizes, barrier):
            barrier()
            if tag == 1:
                m._STATE["latched_gen"] = 2  # a newer verdict arrives on member 1 during its capture
            return {"sizes": sorted(sizes), "ms": 1.0, "pool_tensors_reset": 0}

        m.recapture_decode_graphs = fake_recapture
        sched = types.SimpleNamespace(_e37_launch_id="L2", tp_worker=types.SimpleNamespace(model_runner=None))
        monkeypatch.setattr(torch, "cuda", types.SimpleNamespace(synchronize=lambda: None), raising=False)
        try:
            out[tag] = m.recapture_member(sched, FakeHB(store), _wait_key, gen=1, tag=tag, tp=3,
                                          revoke_new=lambda: revoked.setdefault(tag, True))
        except _Stopped as e:
            out[tag] = f"stopped:{e}"

    ts = [threading.Thread(target=one, args=(t,)) for t in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(300)
    # nobody resumes; the members that installed without a clean release exit, the refusing
    # member revokes its new communicator and parks
    assert not any(v is True for v in out.values()), out
    assert out[1] is False and out[0] == "stopped:release" and out[2] == "stopped:release", out
    assert 1 in revoked
    import faulthandler
    faulthandler.cancel_dump_traceback_later()


def test_a_late_latch_for_the_recovered_fault_never_rearms():
    """after the release, a delayed call for the SAME verdict is ignored, and the backstop
    is armed only together with a new latch, under the generation lock."""
    import faulthandler
    m = _mod()
    assert m.latch_verdict(3) and m.install_graphs(3) and m.release_done(3) and m.may_replay()
    assert not m.latch_verdict(3) and not m.latch_verdict(2) and m.may_replay()  # the same or an older fault
    assert m.latch_verdict(4) and not m.may_replay()  # a new fault
    faulthandler.cancel_dump_traceback_later()


def test_abort_helpers_are_joined_by_name():
    """a bounded abort thread (e39-abort-poisoned-parent) is seen by the helper join."""
    import threading
    m = _mod()
    ev = threading.Event()
    th = threading.Thread(target=ev.wait, name="e39-abort-poisoned-parent", daemon=True)
    th.start()
    assert m._join_release_helpers(bound_s=0.2) == ["e39-abort-poisoned-parent"]
    ev.set()
    th.join(2)
    assert m._join_release_helpers(bound_s=0.2) == []
