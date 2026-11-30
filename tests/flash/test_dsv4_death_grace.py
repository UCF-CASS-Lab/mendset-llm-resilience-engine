"""CPU test of the death grace (sglang/srt/managers/dsv4_failover.py `_e39_death_grace` and its
call in `e37_run_step`): off by default;
with GHOSTSERVE_DSV4_DEATH_GRACE_S set, a forward exception waits for the dead-peer flag (set here by another thread,
as the watchdog does from the verdict) and the existing rollback runs; with no verdict the SAME exception is re-raised
after the grace; a malformed or infinite value never breaks or hangs the normal rollback; a sticky CUDA error is never
waited on; nothing waits without a live watchdog thread.
"""
import threading
import time
import types

import pytest

from sglang.srt.managers import dsv4_failover as fo

TORN = TypeError("empty(): argument 'size' failed to unpack the object at pos 1 with error "
                 "\"Overflow when unpacking long long\"")


class AliveThread:
    def is_alive(self):
        return True


def sched(wd=True):
    return types.SimpleNamespace(_e37_peer_dead=None, _e37_wd_thread=AliveThread() if wd else None,
                                 _e37_commit_armed=True, _e37_in_forward=False, _e37_last_step=None)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", raising=False)
    s = sched()
    t = time.monotonic()
    fo._e39_death_grace(s, TORN)
    assert time.monotonic() - t < 0.05 and s._e37_peer_dead is None


@pytest.mark.parametrize("raw", ["3s", "nan", "-1", "0"])
def test_bad_or_zero_values_mean_off(monkeypatch, raw):
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", raw)
    t = time.monotonic()
    fo._e39_death_grace(sched(), TORN)  # must not raise, must not wait
    assert time.monotonic() - t < 0.05


def test_infinite_value_is_capped(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "inf")
    monkeypatch.setattr(fo.time, "sleep", lambda s: None)
    clock = iter([0.0] + [i * 1.0 for i in range(1, 40)])
    monkeypatch.setattr(fo.time, "monotonic", lambda: next(clock))
    fo._e39_death_grace(sched(), TORN)  # returns after the 10 s cap on the fake clock, no hang


def test_waits_for_the_verdict(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "3")
    s = sched()
    threading.Timer(0.3, lambda: setattr(s, "_e37_peer_dead", {"dead_tp_rank": 1})).start()
    t = time.monotonic()
    fo._e39_death_grace(s, TORN)
    assert s._e37_peer_dead is not None and 0.25 < time.monotonic() - t < 1.0


def test_sticky_cuda_error_is_not_waited_on(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "3")
    t = time.monotonic()
    fo._e39_death_grace(sched(), RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert time.monotonic() - t < 0.05


def test_no_watchdog_no_wait(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "3")
    t = time.monotonic()
    fo._e39_death_grace(sched(wd=False), TORN)
    assert time.monotonic() - t < 0.05


@pytest.fixture
def step(monkeypatch):
    """e37_run_step with its collaborators replaced: the pre-forward hook and the step record are no-ops, the forward
    raises TORN, and the rollback is counted."""
    calls = {"rollback": 0}
    monkeypatch.setattr(fo, "e37_pre_forward", lambda s, b: None)
    monkeypatch.setattr(fo, "_is_commit_step", lambda b: False)
    monkeypatch.setattr(fo, "_e39_log_raise_frame", lambda e: None)
    monkeypatch.setattr(fo, "_case1_rollback", lambda s: calls.__setitem__("rollback", calls["rollback"] + 1))

    def make(flag_after=None):
        s = sched()

        def run_batch(batch):
            raise TORN
        s.run_batch = run_batch
        if flag_after is not None:
            threading.Timer(flag_after, lambda: setattr(s, "_e37_peer_dead", {"dead_tp_rank": 1})).start()
        return s
    return make, calls


def test_call_site_rolls_back_when_the_flag_arrives(monkeypatch, step):
    make, calls = step
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "3")
    assert fo.e37_run_step(make(flag_after=0.2), batch=object()) is True
    assert calls["rollback"] == 1


def test_call_site_reraises_the_same_exception_without_a_verdict(monkeypatch, step):
    make, calls = step
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "0.3")
    with pytest.raises(TypeError) as ei:
        fo.e37_run_step(make(), batch=object())
    assert ei.value is TORN and calls["rollback"] == 0


def test_call_site_malformed_value_with_the_flag_set_still_rolls_back(monkeypatch, step):
    make, calls = step
    monkeypatch.setenv("GHOSTSERVE_DSV4_DEATH_GRACE_S", "3s")
    s = make()
    s._e37_peer_dead = {"dead_tp_rank": 1}
    assert fo.e37_run_step(s, batch=object()) is True
    assert calls["rollback"] == 1
