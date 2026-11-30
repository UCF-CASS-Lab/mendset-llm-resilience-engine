"""CPU test of the bounded waiter the parity rebuild calls after every record (sglang/srt/
managers/dsv4_reform.py `_e39_bounded_waiter`), after the fix: a completed event returns without any
store read, a short wait costs about a millisecond (not a 10 ms slice), a member's failure key is still seen within
about 50 ms, and the deadline still fires.
"""
import time
import types

import pytest

from sglang.srt.managers import dsv4_reform as rf


class FakeEvent:
    ready_after = 0  # queries before the event reports done

    def __init__(self):
        self.n = 0

    def record(self):
        pass

    def query(self):
        self.n += 1
        return self.n > FakeEvent.ready_after


class FakeHB:
    def __init__(self, fail_at=None):
        self.reads, self.fail_at, self.t0 = 0, fail_at, time.monotonic()

    def get_json(self, key):
        self.reads += 1
        if self.fail_at is not None and time.monotonic() - self.t0 >= self.fail_at:
            return {"gen": 7, "why": "test failure"}
        return None


@pytest.fixture
def fake_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    return FakeEvent


def test_done_event_returns_without_store_reads(fake_cuda):
    fake_cuda.ready_after = 0
    hb = FakeHB()
    rf._e39_bounded_waiter(hb, 7, ["k1", "k2"], "test")()
    assert hb.reads == 0


def test_short_wait_is_cheap(fake_cuda):
    fake_cuda.ready_after = 3
    hb = FakeHB()
    t = time.monotonic()
    for _ in range(50):  # fifty records
        rf._e39_bounded_waiter(hb, 7, ["k1"], "test")()
    per_record = (time.monotonic() - t) / 50
    assert per_record < 0.004, per_record  # was about 0.0085 with the 10 ms slice
    assert hb.reads == 0  # no pass lasted 50 ms


def test_member_failure_is_seen(fake_cuda):
    fake_cuda.ready_after = 10 ** 9  # never done
    hb = FakeHB(fail_at=0.02)
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="a member failed"):
        rf._e39_bounded_waiter(hb, 7, ["k1"], "test", timeout=5.0)()
    assert time.monotonic() - t < 0.5


def test_deadline(fake_cuda):
    fake_cuda.ready_after = 10 ** 9
    with pytest.raises(RuntimeError, match="not complete within"):
        rf._e39_bounded_waiter(FakeHB(), 7, ["k1"], "test", timeout=0.2)()
