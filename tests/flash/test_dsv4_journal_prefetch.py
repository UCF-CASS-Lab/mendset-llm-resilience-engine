"""The journal row prefetch (GHOSTSERVE_DSV4_JOURNAL_ASYNC_ROWS), the event-based strict fold check
(GHOSTSERVE_DSV4_FOLD_CHECK_EVENT) and the launch lane-count agreement."""
import os
import random
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)
from sglang.srt.mem_cache import dsv4_fastser as F  # noqa: E402
from sglang.srt.mem_cache import dsv4_survivor_copy as SC  # noqa: E402
from sglang.srt.managers import dsv4_vcb as V  # noqa: E402
from sglang.srt.managers import dsv4_failover as FO  # noqa: E402

assert F.__file__.startswith(RT), F.__file__
if not hasattr(F, "jrows_set"):
    pytest.skip("the tree under test has no journal row prefetch", allow_module_level=True)

G1_VAR, G2_VAR, LANE_VAR = "GHOSTSERVE_DSV4_JOURNAL_ASYNC_ROWS", "GHOSTSERVE_DSV4_FOLD_CHECK_EVENT", \
    "GHOSTSERVE_DSV4_DIGEST_LANES"


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_FAST", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_INCR", "1")
    for v in (G1_VAR, G2_VAR, LANE_VAR):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(SC.time, "time", lambda: 1234.5)  # the snapshot's timestamp, fixed so blobs compare whole
    F._J2.__init__()
    F.jrows_set(None)
    yield
    F._J2.__init__()
    F.jrows_set(None)


class _Req:
    def __init__(self, rid, idx, origin, out):
        self.rid, self.req_pool_idx, self.origin_input_ids, self.output_ids = rid, idx, origin, out
        self.retraction_count = 0
        self.kv_committed_len = len(origin) + len(out) - 1


class _Alloc:
    def __init__(self, mapping):
        self._pool = SimpleNamespace(full_to_swa_index_mapping=mapping, num_req_slots=9)

    def backup_state(self):
        return [torch.tensor([1, 2, 3]), {"free": torch.tensor([4, 5])}]

    def get_kvcache(self):
        return self._pool


def _sched(rt, gen, reqs):
    return SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=rt, free_slots=[5, 3, 7], req_generation=gen),
                           running_batch=SimpleNamespace(reqs=reqs),
                           token_to_kv_pool_allocator=_Alloc(torch.arange(32, dtype=torch.int64)))


def _twins(specs):
    """Two independent request sets with the same content: the J2 cache lives on the Req, so each path keeps its own."""
    return [_Req(*s) for s in specs], [_Req(s[0], s[1], list(s[2]), list(s[3])) for s in specs]


def _blob(sched, epoch, pref=None):
    F.j2_begin(epoch)
    F.jrows_set(pref)
    try:
        snap = SC.host_adoption_snapshot(sched, epoch, j2=True)
    finally:
        F.jrows_set(None)
    F.j2_end()
    return F.dumps(snap)


def _step(reqs, rng, rt):
    for r in reqs:
        v = rng.randrange(150000)
        r.output_ids.append(v)
        r.kv_committed_len = len(r.origin_input_ids) + len(r.output_ids) - 1


# ------------------------------------------------------------------------------------------------ G1


def test_g1_off_by_default():
    assert not F.jrows_enabled()
    assert F._JROWS is None
    assert V._jrows_for(SimpleNamespace(), 5) is None  # no prefetch store: the plain journal


def test_g1_prefetch_blob_equals_the_plain_journal_over_many_steps():
    rng = random.Random(7)
    rt = torch.randint(0, 1 << 20, (6, 4096), dtype=torch.int32)
    gen = torch.zeros(6, dtype=torch.int64)
    specs = [("req-b", 2, [10, 11, 12], [7]), ("req-a", 1, list(range(300)), [5, 6, 8])]
    ra, rb = _twins(specs)
    sa, sb = _sched(rt, gen, ra), _sched(rt, gen, rb)
    hits = 0
    for epoch in range(1, 120):
        _step(ra, random.Random(epoch), rt)
        _step(rb, random.Random(epoch), rt)
        pref = {"rows": V.jrows_prefetch(sa), "ev": None}  # the close of this epoch
        # the next decode prepare writes the next position of every row (index P), after the close, before the journal
        for r in ra:
            rt[r.req_pool_idx, r.kv_committed_len] = rng.randrange(1 << 20)
        a = _blob(sa, epoch, pref)
        b = _blob(sb, epoch)
        assert a == b, epoch
        hits += pref.get("hit", 0)
    assert hits >= 2 * 119  # every request of every epoch was served from the prefetch
    assert not F.j2_poisoned()


def test_g1_changed_row_new_request_finished_request_fall_back():
    rng = random.Random(11)
    rt = torch.randint(0, 1 << 20, (8, 2048), dtype=torch.int32)
    gen = torch.zeros(8, dtype=torch.int64)
    specs = [("r1", 1, list(range(40)), [1]), ("r2", 2, list(range(9)), [2, 3]), ("r3", 3, [4, 5], [6])]
    ra, rb = _twins(specs)
    sa, sb = _sched(rt, gen, ra), _sched(rt, gen, rb)
    for epoch in range(1, 5):  # warm the J2 caches on both paths
        _step(ra, random.Random(epoch), rt)
        _step(rb, random.Random(epoch), rt)
        assert _blob(sa, epoch, {"rows": V.jrows_prefetch(sa), "ev": None}) == _blob(sb, epoch)
    epoch = 5
    _step(ra, random.Random(epoch), rt)
    _step(rb, random.Random(epoch), rt)
    pref = {"rows": V.jrows_prefetch(sa), "ev": None}
    # r1: its slot is reallocated after the close (new generation) and rewritten: the prefetch must not serve it
    gen[1] += 1
    rt[1, :64] = torch.randint(0, 1 << 20, (64,), dtype=torch.int32)
    # r2 finishes (its slot released), r4 is new (never prefetched)
    for rs in (ra, rb):
        rs[1].req_pool_idx = None
        rs.append(_Req("r4", 4, list(range(17)), [9]))
    # r3: a prefetch shorter than what the journal needs (a copy truncated by hand) must fall back
    k3, rid3, buf3 = pref["rows"][3]
    pref["rows"][3] = (k3, rid3, buf3[:1].clone())
    a = _blob(sa, epoch, pref)
    b = _blob(sb, epoch)
    assert a == b
    assert pref.get("miss", 0) >= 2  # r1 (key) and r4 (absent)
    # a later epoch on the reused state still agrees
    epoch = 6
    _step(ra, random.Random(epoch), rt)
    _step(rb, random.Random(epoch), rt)
    assert _blob(sa, epoch, {"rows": V.jrows_prefetch(sa), "ev": None}) == _blob(sb, epoch)


def test_g1_rows_record_is_served_from_the_prefetch_on_a_hit():
    # the race argument says rows [:P] do not change between the close and the journal, and a hit reads the pinned copy
    rt = torch.arange(0, 100, dtype=torch.int32).view(1, 100).clone()
    o = _Req("x", 0, list(range(10)), [1])
    buf = rt[0, :11].clone()
    pref = {"rows": {0: ((0, 0, 0), "x", buf), }, "ev": None}
    rt[0, :11] = -1  # the device row, if it were read, would give different bytes
    F.jrows_set(pref)
    try:
        rec = F.rows_record(o, rt, 0, 11, 0)
    finally:
        F.jrows_set(None)
    assert bytes(rec.record["data"]) == buf.numpy().tobytes()
    assert pref["hit"] == 1


def test_g1_wait_is_the_close_event_only_once():
    calls = []
    ev = SimpleNamespace(synchronize=lambda: calls.append(1))
    rt = torch.arange(0, 64, dtype=torch.int32).view(2, 32).clone()
    a, b = _Req("a", 0, [1, 2, 3], [4]), _Req("b", 1, [5, 6], [7])
    pref = {"rows": {0: ((0, 0, 0), "a", rt[0, :3].clone()), 1: ((1, 0, 0), "b", rt[1, :2].clone())}, "ev": ev}
    F.jrows_set(pref)
    try:
        F.rows_record(a, rt, 0, 3, 0)
        F.rows_record(b, rt, 1, 2, 0)
    finally:
        F.jrows_set(None)
    assert calls == [1]


def test_g1_jrows_for_only_on_the_deferred_path_of_the_same_close():
    ev = object()
    s = SimpleNamespace(_e39_jrows={7: {"rows": {}, "ev": ev}}, _e39_vcb_drained=False,
                        _e39_closed={7: {"ev": ev}})
    assert V._jrows_for(s, 7) is not None
    s = SimpleNamespace(_e39_jrows={7: {"rows": {}, "ev": ev}}, _e39_vcb_drained=True, _e39_closed={7: {"ev": ev}})
    assert V._jrows_for(s, 7) is None and 7 not in s._e39_jrows  # drained: the plain read, the entry dropped
    s = SimpleNamespace(_e39_jrows={7: {"rows": {}, "ev": ev}}, _e39_vcb_drained=False,
                        _e39_closed={7: {"ev": object()}})
    assert V._jrows_for(s, 7) is None  # a different close (a relaunched epoch): never used


# ------------------------------------------------------------------------------------------------ G2


class _Ev:
    def __init__(self):
        self.n = 0

    def synchronize(self):
        self.n += 1


def _g2_env(monkeypatch):
    syncs, waits = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: syncs.append(1))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(wait_stream=waits.append))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return syncs, waits


def test_g2_parks_on_a_nonzero_counter_without_a_device_synchronize(monkeypatch):
    monkeypatch.setenv(G2_VAR, "1")
    syncs, waits = _g2_env(monkeypatch)
    ev = _Ev()
    s = SimpleNamespace(_e39_fold_mark=(ev, torch.tensor([1, 0], dtype=torch.int32), "fs"))
    with pytest.raises(RuntimeError, match="refused a row"):
        V.strict_fold_check(s, 9)
    s = SimpleNamespace(_e39_fold_mark=(ev, torch.tensor([0, 2], dtype=torch.int32), "fs"))
    with pytest.raises(RuntimeError, match="refused a row"):
        V.strict_fold_check(s, 9)
    assert syncs == [] and ev.n == 2 and waits == ["fs", "fs"]


def test_g2_passes_on_zero_counters_without_a_device_synchronize(monkeypatch):
    monkeypatch.setenv(G2_VAR, "1")
    syncs, waits = _g2_env(monkeypatch)
    ev = _Ev()
    s = SimpleNamespace(_e39_fold_mark=(ev, torch.tensor([0, 0], dtype=torch.int32), "fs"))
    V.strict_fold_check(s, 9)
    assert syncs == [] and ev.n == 1 and waits == ["fs"]


def test_g2_off_or_no_mark_is_the_plain_synchronize(monkeypatch):
    syncs, waits = _g2_env(monkeypatch)
    from sglang.srt.mem_cache import dsv4_parity as dp

    monkeypatch.setattr(dp, "fold_errors", lambda dev: 0)
    s = SimpleNamespace(_e39_fold_mark=(_Ev(), torch.tensor([1, 0], dtype=torch.int32), "fs"))
    V.strict_fold_check(s, 3)  # flag unset: the mark is ignored, the plain synchronize and counter read run
    assert syncs == [1] and waits == []
    monkeypatch.setenv(G2_VAR, "1")
    V.strict_fold_check(SimpleNamespace(), 3)  # flag on, no fold yet: the plain path
    assert syncs == [1, 1]
    monkeypatch.setattr(dp, "fold_errors", lambda dev: 1)
    with pytest.raises(RuntimeError, match="refused a row"):
        V.strict_fold_check(SimpleNamespace(), 3)




class _HB:
    def __init__(self):
        self.d = {}

    def publish(self, k, v):
        self.d[k] = v

    def get_json(self, k):
        return self.d.get(k)


def test_g3_two_lane_record_is_the_plain_keys_record(monkeypatch):
    hb = _HB()
    FO._e39_digest_keys(hb, create=True)
    (rec,) = hb.d.values()
    assert list(rec) == ["keys"]
    monkeypatch.setenv(LANE_VAR, "2")
    hb2 = _HB()
    FO._e39_digest_keys(hb2, create=True)
    assert list(next(iter(hb2.d.values()))) == ["keys"]
    assert FO._e39_digest_keys(hb2, create=False, timeout_s=0.5) is not None


def test_g3_single_lane_record_carries_the_count_and_readers_agree(monkeypatch):
    monkeypatch.setenv(LANE_VAR, "1")
    hb = _HB()
    FO._e39_digest_keys(hb, create=True)
    (rec,) = hb.d.values()
    assert rec["lanes"] == 1
    assert FO._e39_digest_keys(hb, create=False, timeout_s=0.5) is not None


def test_g3_mismatch_refuses_both_ways(monkeypatch):
    hb = _HB()
    FO._e39_digest_keys(hb, create=True)  # rank 0 at two lanes
    monkeypatch.setenv(LANE_VAR, "1")
    with pytest.raises(RuntimeError, match="lane count mismatch"):
        FO._e39_digest_keys(hb, create=False, timeout_s=0.5)
    hb1 = _HB()
    FO._e39_digest_keys(hb1, create=True)  # rank 0 at one lane
    monkeypatch.delenv(LANE_VAR)
    with pytest.raises(RuntimeError, match="lane count mismatch"):
        FO._e39_digest_keys(hb1, create=False, timeout_s=0.5)


def test_g3_spare_refuses_before_publishing_its_digest(monkeypatch, tmp_path):
    # the gate harness publishes a two-lane keys record, the spare runs one lane: it parks, no rebuilt digest
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_dsv4_commit_gate as harness

    for v in harness.GATE_VARS + harness.H4_VARS + ("GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_COMMIT_OVERLAP",
                                                    "GHOSTSERVE_DSV4_PARITY_TARGET", "GHOSTSERVE_DSV4_PARITY_CHUNK",
                                                    "GHOSTSERVE_DSV4_PARITY_KEEPERS", "GHOSTSERVE_DSV4_GRAPHS_RECOVER",
                                                    "GHOSTSERVE_DSV4_PARITY_REF"):
        monkeypatch.delenv(v, raising=False)
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(monkeypatch, tmp_path)
    monkeypatch.setenv(LANE_VAR, "1")
    assert rf._e39_kv_rebuild(s, harness._Nccl(harness.MISSING, harness._Net()), harness.GEN, harness.MISSING,
                              "spare") is False
    assert hb.get_json(f"{rf._K_E39_DNEW}:{harness.GEN}") is None
    assert parks and "lane count mismatch" in parks[0]


def test_g3_arm_refuses_on_a_mismatch(monkeypatch):
    hb = _HB()
    FO._e39_digest_keys(hb, create=True)
    monkeypatch.setenv(LANE_VAR, "1")
    s = SimpleNamespace(_e37_cp_heartbeat=hb, ps=SimpleNamespace(tp_rank=2))
    with pytest.raises(RuntimeError, match="lane count mismatch"):
        FO._e39_arm_digest(s, [], [])
