"""the incremental request journal (mem_cache/dsv4_fastser.py, GHOSTSERVE_DSV4_JOURNAL_INCR=1)."""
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

assert F.__file__.startswith(RT), F.__file__


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_FAST", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_INCR", "1")
    F._J2.__init__()
    yield
    F._J2.__init__()


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _rt(x):
    return F.loads(F.dumps({"v": x}))["v"]


class _O:
    """A request stand-in that carries the J2 cache (as a Req does)."""

    def __init__(self, rid="r"):
        self.rid = rid
        self.retraction_count = 0


def test_enabled_needs_both_flags(monkeypatch):
    assert F.j2_enabled()
    monkeypatch.setenv("GHOSTSERVE_DSV4_JOURNAL_FAST", "0")
    assert not F.j2_enabled()


def test_ints_grow_truncate_regrow_equal_the_list():
    o = _O()
    rng = random.Random(1)
    seq = [rng.randrange(150000) for _ in range(50)]
    for epoch in range(1, 400):
        F.j2_begin(epoch)
        op = rng.random()
        if op < 0.8:
            seq.append(rng.randrange(150000))
        elif op < 0.9 and len(seq) > 2:
            del seq[-rng.randrange(1, 3):]  # a rollback truncation
            seq.append(rng.randrange(150000))  # and a resumed, possibly different, token
        else:
            seq[-1] = seq[-1] + 1  # the resumed token at the same position differs
        got = _rt(F.ints_record(o, "oo", seq))
        assert got == seq, epoch
        F.j2_end()
    assert F._J2.incr_encodes > 0 and not F.j2_poisoned()


def test_first_element_change_forces_a_full_encode():
    o = _O()
    F.j2_begin(1)
    F.ints_record(o, "oi", [1, 2, 3])
    b = [9, 2, 3, 4]
    assert _rt(F.ints_record(o, "oi", b)) == b


def test_empty_then_growing():
    o, s = _O(), []
    for i in range(5):
        F.j2_begin(i + 1)
        assert _rt(F.ints_record(o, "oo", s)) == s
        s.append(i)


def test_a_reused_rid_is_a_new_object_and_never_meets_the_old_cache():
    old, new = _O("r"), _O("r")
    F.j2_begin(1)
    F.ints_record(old, "oi", [1, 2, 3, 4, 9, 11])
    live = [1, 7, 7, 7, 9, 11]  # same length, first and last element
    assert _rt(F.ints_record(new, "oi", live)) == live


def test_reset_invalidates_every_cache():
    o = _O()
    F.j2_begin(1)
    F.ints_record(o, "oi", [1, 2, 3])
    F._J2.__dict__  # noqa: B018
    getattr(o, F._ATTR)["oi"][1][8:16] = (5).to_bytes(8, "little", signed=True)  # a wrong cache
    F.j2_reset()
    assert _rt(F.ints_record(o, "oi", [1, 2, 3])) == [1, 2, 3]


def test_tripwire_catches_a_wrong_cache_and_poisons():
    o = _O()
    F.j2_begin(1)
    s = [1, 2, 3]
    F.ints_record(o, "oo", s)
    getattr(o, F._ATTR)["oo"][1][8:16] = (7).to_bytes(8, "little", signed=True)  # corrupt a middle element
    F.j2_begin(F.VERIFY_EVERY)
    with pytest.raises(F.J2CacheError):
        F.ints_record(o, "oo", s + [4])
    assert F.j2_poisoned() and not F.j2_enabled()


def test_the_check_stays_pending_until_a_journal_completes():
    o = _O()
    F.j2_begin(F.VERIFY_EVERY)
    F.ints_record(o, "oo", [1, 2])
    # the journal raised before j2_end: the next epoch still checks
    F.j2_begin(F.VERIFY_EVERY + 1)
    assert F._J2.verify
    F.j2_end()
    F.j2_begin(F.VERIFY_EVERY + 2)
    assert not F._J2.verify


def test_tripwire_passes_on_a_good_cache():
    o, s = _O(), list(range(100))
    for e in range(1, 3 * F.VERIFY_EVERY):
        F.j2_begin(e)
        s.append(e)
        assert _rt(F.ints_record(o, "oo", s)) == s
        F.j2_end()
    assert not F.j2_poisoned()


def test_rows_record_grows_and_equals_the_row():
    o = _O()
    rt = torch.randint(0, 1 << 20, (4, 256), dtype=torch.int32)
    for n in [0, 1, 5, 5, 9, 100, 3, 50, 256]:
        F.j2_begin(n + 1)
        got = _rt(F.rows_record(o, rt, 2, n))
        assert _same(got, rt[2, :n].clone())


def test_rows_reused_slot_with_new_contents_is_reread():
    # a request retracted and readmitted into the same slot, same length, new contents
    o = _O()
    rt = torch.arange(4 * 64, dtype=torch.int64).reshape(4, 64)
    F.j2_begin(1)
    F.rows_record(o, rt, 1, 10)
    rt[1, :12] = torch.arange(500, 512)
    o.retraction_count += 1
    assert _same(_rt(F.rows_record(o, rt, 1, 12)), rt[1, :12].clone())
    rt[1, :12] = torch.arange(900, 912)  # a changed committed entry without any key change: head or tail differ
    assert _same(_rt(F.rows_record(o, rt, 1, 12)), rt[1, :12].clone())


def test_rows_new_slot_generation_is_reread():
    o = _O()
    rt = torch.arange(4 * 64, dtype=torch.int64).reshape(4, 64)
    F.j2_begin(1)
    F.rows_record(o, rt, 1, 10, slot_gen=3)
    rt[1, 1:9] = -5
    assert _same(_rt(F.rows_record(o, rt, 1, 10, slot_gen=4)), rt[1, :10].clone())


def test_rows_tripwire_catches_a_changed_committed_entry():
    o = _O()
    rt = torch.arange(4 * 64, dtype=torch.int64).reshape(4, 64)
    F.j2_begin(1)
    F.rows_record(o, rt, 1, 10)
    rt[1, 3] = -1  # a middle entry: only the periodic check sees it
    F.j2_begin(F.VERIFY_EVERY)
    with pytest.raises(F.J2CacheError):
        F.rows_record(o, rt, 1, 11)
    assert F.j2_poisoned()


def test_container_subclass_refused():
    class L(list):
        pass

    with pytest.raises(TypeError):
        F.dumps({"x": L([1, 2])})


def test_reserved_array_key_refused():
    with pytest.raises(ValueError):
        F.dumps({"x": {F._AKEY: True, "data": b""}})


class _Req:
    def __init__(self, rid, idx, origin, out):
        self.rid, self.req_pool_idx, self.origin_input_ids, self.output_ids = rid, idx, origin, out
        self.retraction_count = 0


class _Alloc:
    def __init__(self, mapping):
        self._pool = SimpleNamespace(full_to_swa_index_mapping=mapping, num_req_slots=9)

    def backup_state(self):
        return [torch.tensor([1, 2, 3]), {"free": torch.tensor([4, 5])}]

    def get_kvcache(self):
        return self._pool


def test_snapshot_j2_loads_equal_to_j1_over_many_steps():
    rt = torch.randint(0, 1 << 20, (4, 4096), dtype=torch.int32)
    reqs = [_Req("req-b", 2, [10, 11, 12], [7]), _Req("req-a", 1, list(range(300)), [5, 6, 8])]
    sched = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=rt, free_slots=[5, 3, 7]),
                            running_batch=SimpleNamespace(reqs=reqs),
                            token_to_kv_pool_allocator=_Alloc(torch.arange(32, dtype=torch.int64)))
    rng = random.Random(3)
    for epoch in range(1, 200):
        for r in reqs:
            r.output_ids.append(rng.randrange(150000))
        if epoch == 70:
            reqs[1].output_ids.pop()  # a rollback on one request
        F.j2_begin(epoch)
        a = F.loads(F.dumps(SC.host_adoption_snapshot(sched, epoch, j2=True)))
        F.j2_end()
        b = F.loads(F.dumps(SC.host_adoption_snapshot(sched, epoch, j2=False)))
        a.pop("time"), b.pop("time")
        assert _same(a, b), epoch
    assert not F.j2_poisoned()


def test_a_request_id_equal_to_the_marker_string_still_journals():
    # flag-off compatibility for an odd request id
    rec = {"stream": {F._AKEY: {"x": 1}}, "req_extras": {F._AKEY: {"sampling": [1]}}}
    assert F.loads(F.dumps(rec)) == rec


def test_poisoned_journal_refuses_every_slot(tmp_path):
    from sglang.srt.mem_cache import dsv4_parity as dp

    j = dp.JournalSlots(str(tmp_path / "j"))
    j.write(62, b"a")
    j.write(63, b"b")
    assert j.load(63) == b"b"
    j.poison("cached 3 elements differ")
    assert j.poisoned() and j.load(62) is None and j.load(63) is None
    j.write(64, b"c")  # a later record written after the poison is refused too
    assert j.load(64) is None
