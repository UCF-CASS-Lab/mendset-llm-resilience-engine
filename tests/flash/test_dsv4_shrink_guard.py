"""CPU test of the guard (sglang/srt/managers/dsv4_shrink_guard.py, designed in
test_plan step 0): eight ranks as threads, a dict-backed control-plane
store and a fake NCCL whose async state, shrink and init are scripted. Asserts every rank reaches the SAME verdict,
that a failing or hanging helper releases every peer in bounded time, and that the post-call ack fails fast when a
peer failed. Also checks that no Flash topology turns the guard on.
"""
import glob
import json
import os
import threading
import time

import pytest

from sglang.srt.managers import dsv4_shrink_guard as sg

N = 8
SURVIVORS = [r for r in range(N) if r != 5]
LEADER = 0


class FakeHB:
    def __init__(self):
        self.d, self.lock = {}, threading.Lock()

    def publish(self, key, obj):
        with self.lock:
            self.d[key] = json.loads(json.dumps(obj))

    def get_json(self, key):
        with self.lock:
            return self.d.get(key)


class FakeNccl:
    def __init__(self, states):
        self.states = states

    def ncclCommGetAsyncError(self, comm):
        return self.states[comm]


def _vote_all(states, monkeypatch, fresh=True, silent=()):
    monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_POLL_S", "0.2")
    if fresh:
        monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_FRESH", "1")
    else:
        monkeypatch.delenv("GHOSTSERVE_DSV4_SHRINK_FRESH", raising=False)
    hb, nccl, out = FakeHB(), FakeNccl(states), {}

    def run(r):
        if r in silent:
            return  # this survivor never votes
        out[r] = sg.shrink_vote(hb, 1, SURVIVORS, r == LEADER, r, nccl, r)

    ths = [threading.Thread(target=run, args=(r,)) for r in SURVIVORS]
    [t.start() for t in ths]
    [t.join(timeout=120) for t in ths]
    return out, hb


def test_clean_parents_vote_shrink(monkeypatch):
    out, _ = _vote_all({r: 0 for r in range(N)}, monkeypatch)
    assert set(out) == set(SURVIVORS) and set(out.values()) == {"shrink"}


def test_one_poisoned_parent_votes_fresh_everywhere_or_park_without_fresh(monkeypatch):
    states = {r: 0 for r in range(N)}
    states[2] = 2  # the sticky ncclSystemError on TP2
    out, hb = _vote_all(states, monkeypatch, fresh=True)
    assert set(out.values()) == {"fresh"} and hb.get_json("e39_shrink_go:1")["bad"] == [2]
    out, _ = _vote_all(states, monkeypatch, fresh=False)
    assert set(out.values()) == {"park"}


def test_a_missing_vote_parks_every_voter(monkeypatch):
    t0 = time.time()
    out, hb = _vote_all({r: 0 for r in range(N)}, monkeypatch, silent=(3,))
    assert set(out.values()) == {"park"} and hb.get_json("e39_shrink_go:1")["absent"] == [3]
    assert time.time() - t0 < 60


def test_test_hook_reports_poison(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_TEST_BAD_RANK", "4")
    out, hb = _vote_all({r: 0 for r in range(N)}, monkeypatch)
    assert set(out.values()) == {"fresh"} and hb.get_json("e39_shrink_ready:1:4")["state"] == 2


def test_a_raising_helper_releases_every_peer_fast(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_TIMEOUT_S", "30")
    hb, out, stop = FakeHB(), {}, threading.Event()

    def blocking():
        stop.wait(60)  # a survivor stuck in the collective shrink
        return "never"

    def raising():
        time.sleep(0.3)
        raise RuntimeError("init.cc:2925 -> 2")

    def run(r):
        t0 = time.time()
        comm, why = sg.bounded_nccl(-1, hb, 7, r, "shrink", raising if r == 2 else blocking)
        out[r] = (comm, why, time.time() - t0)

    import torch

    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    ths = [threading.Thread(target=run, args=(r,)) for r in SURVIVORS]
    [t.start() for t in ths]
    [t.join(timeout=60) for t in ths]
    stop.set()
    assert all(out[r][0] is None for r in SURVIVORS)
    assert "raised on tp2" in out[2][1]
    assert all("peer failure in shrink" in out[r][1] for r in SURVIVORS if r != 2)
    assert max(out[r][2] for r in SURVIVORS) < 0.3 + 2.0  # every peer within about one poll of the failure key
    assert not sg.all_done(hb, 7, SURVIVORS, 0, "shrink")  # the ack fails fast on the published failure


def test_a_hanging_helper_returns_at_the_bound(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_TIMEOUT_S", "0.5")
    hb, stop = FakeHB(), threading.Event()
    t0 = time.time()
    comm, why = sg.bounded_nccl(-1, hb, 9, 1, "fresh", lambda: stop.wait(60))
    stop.set()
    assert comm is None and "within the bound" in why and time.time() - t0 < 3
    assert hb.get_json("e39_shrink_fail:9:fresh") is not None  # the bound itself wakes the peers


def test_success_and_the_ack(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    hb = FakeHB()
    comm, why = sg.bounded_nccl(-1, hb, 3, 0, "shrink", lambda: "child")
    assert comm == "child" and why == ""
    done = {}
    ths = [threading.Thread(target=lambda r=r: done.__setitem__(r, sg.all_done(hb, 3, SURVIVORS, r, "shrink")))
           for r in SURVIVORS]
    [t.start() for t in ths]
    [t.join(timeout=60) for t in ths]
    assert all(done[r] for r in SURVIVORS)


def test_guard_is_off_unless_both_flags_and_no_flash_topology_sets_it(monkeypatch):
    monkeypatch.delenv("GHOSTSERVE_DSV4_SHRINK_GUARD", raising=False)
    assert not sg.guard_on()
    monkeypatch.setenv("GHOSTSERVE_DSV4_SHRINK_GUARD", "1")
    monkeypatch.delenv("GHOSTSERVE_DSV4_DP_PARITY", raising=False)
    assert not sg.guard_on()
    monkeypatch.setenv("GHOSTSERVE_DSV4_DP_PARITY", "1")
    assert sg.guard_on()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in glob.glob(os.path.join(os.path.dirname(repo), "configs", "*flash_*.json")):
        if "_graphs_recover" in os.path.basename(p):
            continue  # graphs recovery requires the guard with the fresh communicator
        assert "GHOSTSERVE_DSV4_SHRINK_GUARD" not in open(p).read(), p
