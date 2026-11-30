"""CPU test of the no-fault graphs probe module sglang/srt/managers/dsv4_graphs_probe.py,
the contract term names every condition and is satisfied only when all hold,
the guard fail-stops only on the active role under the flag, decode steps are classified by wall time, and a change
of the decode runner's capture mode after the arm fail-stops.
"""
import types

import pytest

from sglang.srt.managers import dsv4_graphs_probe as gp

GOOD_ENV = {
    "GHOSTSERVE_DSV4_GRAPHS_PREFAULT": "1", "GHOSTSERVE_DSV4_DP_PARITY": "1", "GHOSTSERVE_DSV4_PARITY_FAST": "1",
    "GHOSTSERVE_DSV4_PARITY_LEAD": "0", "GHOSTSERVE_HB_AUTOTRIGGER": "0", "GHOSTSERVE_FAST_DEATH": "0",
}


class Exited(Exception):
    pass


@pytest.fixture
def env(monkeypatch):
    for k in list(GOOD_ENV) + ["GHOSTSERVE_DSV4_PARITY_SHADOW", "GHOSTSERVE_CP_ROLE"]:
        monkeypatch.delenv(k, raising=False)
    for k, v in GOOD_ENV.items():
        monkeypatch.setenv(k, v)

    def fake_exit(code):
        raise Exited(code)

    monkeypatch.setattr(gp.os, "_exit", fake_exit)
    monkeypatch.setattr(gp, "_runner_classes", lambda: (FakeDecodeRunner, FakeEagerRunner))
    return monkeypatch


class FakeDecodeRunner:
    def __init__(self, mode):
        self.capture_hidden_mode = mode


class FakeEagerRunner:
    pass


def sched(decode_backend="full", prefill_backend="disabled", dec=True, pre="eager", mode="NULL"):
    """pre: 'eager' (what a disabled prefill backend installs), None, or 'graph' (a prefill graph runner)."""
    cfg = types.SimpleNamespace(decode=types.SimpleNamespace(backend=decode_backend),
                                prefill=types.SimpleNamespace(backend=prefill_backend))
    pre_obj = {"eager": FakeEagerRunner(), None: None, "graph": object()}[pre]
    mr = types.SimpleNamespace(decode_cuda_graph_runner=FakeDecodeRunner(mode) if dec else None,
                               prefill_cuda_graph_runner=pre_obj)
    return types.SimpleNamespace(server_args=types.SimpleNamespace(cuda_graph_config=cfg),
                                 tp_worker=types.SimpleNamespace(model_runner=mr))


class Mode:
    def __init__(self, decode):
        self.d = decode

    def is_decode(self):
        return self.d


def batch(bs, decode=True):
    return types.SimpleNamespace(forward_mode=Mode(decode), seq_lens=types.SimpleNamespace(shape=(bs,)))


def test_contract_all_conditions(env):
    s = sched()
    ok, text = gp.contract_term(s)
    assert ok and "FAIL" not in text and s._e39_graphs_mode == "NULL"
    assert gp.contract_term(sched(pre=None))[0]  # a None prefill runner is also eager


def test_runner_classes_import():
    dec_cls, eager_cls = gp._runner_classes()  # the real classes exist where the module expects them
    assert dec_cls.__name__ == "DecodeCudaGraphRunner" and eager_cls.__name__ == "EagerRunner"


@pytest.mark.parametrize("key,value", [
    ("GHOSTSERVE_DSV4_PARITY_FAST", "0"), ("GHOSTSERVE_DSV4_DP_PARITY", "0"), ("GHOSTSERVE_DSV4_PARITY_SHADOW", "1"),
    ("GHOSTSERVE_DSV4_PARITY_LEAD", "1"), ("GHOSTSERVE_HB_AUTOTRIGGER", "1"), ("GHOSTSERVE_FAST_DEATH", "1"),
])
def test_contract_env_refusals(env, key, value):
    env.setenv(key, value)
    ok, text = gp.contract_term(sched())
    assert not ok and "FAIL" in text


def test_contract_lead_must_be_explicit(env):
    env.delenv("GHOSTSERVE_DSV4_PARITY_LEAD")
    assert not gp.contract_term(sched())[0]


@pytest.mark.parametrize("kw", [dict(decode_backend="disabled"), dict(prefill_backend="breakable"), dict(dec=False),
                                dict(pre="graph")])
def test_contract_graph_refusals(env, kw):
    ok, text = gp.contract_term(sched(**kw))
    assert not ok and "FAIL" in text


def test_guard_roles_and_flag(env):
    with pytest.raises(Exited):
        gp.guard("park", "x")
    env.setenv("GHOSTSERVE_CP_ROLE", "spare")
    gp.guard("park", "x")  # the spare keeps its normal behaviour
    env.delenv("GHOSTSERVE_CP_ROLE")
    env.delenv("GHOSTSERVE_DSV4_GRAPHS_PREFAULT")
    gp.guard("park", "x")  # flag off: no effect


def test_classify_steps(env):
    s = sched()
    assert gp.contract_term(s)[0]
    clock = iter([0.0, 0.012, 1.0, 1.15, 2.0, 2.0])
    env.setattr(gp.time, "monotonic", lambda: next(clock))
    for _ in range(2):
        gp.mark_pre(s, batch(8))
        gp.mark_commit(s, batch(8))
    gp.mark_pre(s, batch(3, decode=False))  # an extend step is not counted
    gp.mark_commit(s, batch(3, decode=False))
    st = s._e39_graphs_stats
    assert (st["replay_like"], st["eager_like"], st["steps"], st["max_bs"]) == (1, 1, 2, 8)


def test_require_fast(env):
    gp.require_fast(batch(4), rows=[None])  # rows present: nothing to do
    gp.require_fast(batch(4, decode=False), rows=None)  # an extend step runs eager with the taps
    with pytest.raises(Exited):
        gp.require_fast(batch(4), rows=None)  # a decode step without rows would be fail-open under a replay
    broken = types.SimpleNamespace(forward_mode=None)
    with pytest.raises(Exited):
        gp.require_fast(broken, rows=None)  # an unreadable mode counts as decode
    env.setenv("GHOSTSERVE_CP_ROLE", "spare")
    gp.require_fast(batch(4), rows=None)  # the spare keeps its behaviour


def test_recapture_fail_stops(env):
    s = sched()
    assert gp.contract_term(s)[0]
    s.tp_worker.model_runner.decode_cuda_graph_runner.capture_hidden_mode = "FULL"
    gp.mark_pre(s, batch(1))
    with pytest.raises(Exited):
        gp.mark_commit(s, batch(1))


def test_replaced_runner_fail_stops(env):
    s = sched()
    assert gp.contract_term(s)[0]
    s.tp_worker.model_runner.decode_cuda_graph_runner = FakeDecodeRunner("NULL")  # same mode, new runner
    gp.mark_pre(s, batch(1))
    with pytest.raises(Exited):
        gp.mark_commit(s, batch(1))


@pytest.mark.parametrize("fn", ["_e37_park", "_e37_quiesce"])
def test_park_and_quiesce_hooks(env, fn):
    from sglang.srt.managers import dsv4_failover as fo

    s = types.SimpleNamespace(_engine_paused=False)
    with pytest.raises(Exited):
        getattr(fo, fn)(s, "probe test")  # flag on, active role: fail-stop before any state change
    assert s._engine_paused is False
    env.delenv("GHOSTSERVE_DSV4_GRAPHS_PREFAULT")
    getattr(fo, fn)(s, "probe test")  # flag off: the old behaviour
    assert s._engine_paused is True


def test_note_result_exact_counts(env):
    s = sched()
    assert gp.contract_term(s)[0]
    gp.note_result(s, batch(8), types.SimpleNamespace(can_run_cuda_graph=True))
    gp.note_result(s, batch(8), types.SimpleNamespace(can_run_cuda_graph=False))
    gp.note_result(s, batch(8, decode=False), types.SimpleNamespace(can_run_cuda_graph=False))  # extend: not counted
    st = s._e39_graphs_stats
    assert (st["graph"], st["eager"]) == (1, 1)
    assert st.get("force_report") is None or st["force_report"] in (True, False)


class IdleMode:
    def is_decode(self):
        return False

    def is_idle(self):
        return True


def test_idle_and_eager_report(env, caplog):
    s = sched()
    assert gp.contract_term(s)[0]
    gp.note_result(s, types.SimpleNamespace(forward_mode=IdleMode()), types.SimpleNamespace(can_run_cuda_graph=True))
    assert s._e39_graphs_stats["idle"] == 1
    clock = iter([0.0, 0.2])
    env.setattr(gp.time, "monotonic", lambda: next(clock))
    gp.mark_pre(s, batch(3))
    gp.note_result(s, batch(3), types.SimpleNamespace(can_run_cuda_graph=False))  # an eager decode step
    with caplog.at_level("INFO", logger=gp.logger.name):
        gp.mark_commit(s, batch(3))
    assert any("steps graph=0 eager=1 idle=1" in r.getMessage() for r in caplog.records)  # reported at once
