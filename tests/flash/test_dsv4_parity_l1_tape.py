"""wired into StepTape (GHOSTSERVE_DSV4_PARITY_GATHER=kernel): on segment fast steps the tape must
produce byte-identical segment deltas to the per-record loops, and restore() must put back byte-identical records.
The kernel runs under the Triton CPU interpreter. Run this file in its own pytest process."""
import copy
import importlib.util
import os

os.environ["TRITON_INTERPRET"] = "1"

import torch  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MC = os.path.join(os.environ["E39_RT"], "sglang", "srt", "mem_cache")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dsv4_parity_l1tape_under_test", os.path.join(_MC, "dsv4_parity.py"))
fast = _load("test_dsv4_parity_fast_helpers_l1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_dsv4_parity_fast.py"))

SPEC = [("swa_page", 1), ("full_page", 1), ("full_page", 1), ("full_page", 1), ("ring_swa", None),
        ("ring_swa", None), ("ring_req", None)]


def _groups():
    groups = {}
    for j, key in enumerate(SPEC):
        groups.setdefault((fast.SHAPES[j][1],) + key, []).append(j)
    return list(groups.values())


def _tape(recs, kernel, monkeypatch):
    if kernel:
        monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_GATHER", "kernel")
    else:
        monkeypatch.delenv("GHOSTSERVE_DSV4_PARITY_GATHER", raising=False)
    t = dp.StepTape(recs, fast.FAMS, c128_ring=fast.RING128)
    t.set_segments(_groups())
    assert (t._l1 is not None) == kernel
    return t


def _shared(rows):
    memo, out = {}, []
    for j, key in enumerate(SPEC):
        out.append(memo.setdefault(key, rows[j]))
    return out


def test_kernel_tape_equals_loop_tape_and_parity_stays_exact(monkeypatch):
    swa_state, req_state = fast._pool_translate()
    ranks = [fast._Rank(300 + r, 2 + r % 3) for r in range(fast.G)]
    twins = [copy.deepcopy(rk) for rk in ranks]
    store = dp.ParityStore(fast.SHAPES, device="cpu")
    store.images = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
    for epoch in range(1, 2 * fast.P + 3):
        blobs, heads = [], []
        for rk, tw in zip(ranks, twins):
            a = _tape(rk.recs, True, monkeypatch)
            b = _tape(tw.recs, False, monkeypatch)
            a.begin_fast(epoch, _shared(fast._fast_rows(rk)))
            b.begin_fast(epoch, _shared(fast._fast_rows(tw)))
            w = rk.writes(swa_state, req_state)
            rk.apply(w)
            tw.apply(w)
            a.finish_fast()
            b.finish_fast()
            assert len(a.segment_deltas) == len(b.segment_deltas)
            for (_ra, ia, da), (_rb, ib, db) in zip(a.segment_deltas, b.segment_deltas):
                assert torch.equal(ia, ib) and torch.equal(da, db)
            assert a.deltas == [] and a.undo == []  # lazy: no per-record lists without a shadow
            blobs.append(dp.pack_deltas(a.segment_deltas, merge=False))
            heads.append(dp.blob_head(a.segment_deltas))
            rk.advance()
            tw.advance()
        store.stage(epoch, blobs, heads=heads)
        store.commit(epoch)
        truth = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
        assert fast._protected_equal(store.images, truth), epoch


def test_kernel_tape_restore_and_settle(monkeypatch):
    swa_state, req_state = fast._pool_translate()
    rk = fast._Rank(401, 3)
    before = [r.clone() for r in rk.recs]
    t = _tape(rk.recs, True, monkeypatch)
    t.begin_fast(5, _shared(fast._fast_rows(rk)))
    rk.apply(rk.writes(swa_state, req_state))
    t.finish_fast()
    assert any(not torch.equal(x, y) for x, y in zip(before, rk.recs))
    assert t.settle(4) == "restored"  # the uncommitted step 5 is undone from the segment blocks
    # every protected row is back (the dummy rows take padding writes by design and are excluded, as in the loop tape)
    assert fast._protected_equal(before, rk.recs)
    t.begin_fast(6, _shared(fast._fast_rows(rk)))
    assert t.settle(6) == "kept_committed"


def test_kernel_tape_with_shadow_builds_per_record_deltas(monkeypatch):
    swa_state, req_state = fast._pool_translate()
    rk = fast._Rank(402, 2)
    tw = copy.deepcopy(rk)
    a = _tape(rk.recs, True, monkeypatch)
    a.shadow = dp.StepTape(rk.recs, fast.FAMS, c128_ring=fast.RING128)
    b = _tape(tw.recs, False, monkeypatch)
    a.begin_fast(1, _shared(fast._fast_rows(rk)))
    b.begin_fast(1, _shared(fast._fast_rows(tw)))
    w = rk.writes(swa_state, req_state)
    rk.apply(w)
    tw.apply(w)
    a.finish_fast()
    b.finish_fast()
    key = lambda d: (d[0], d[1].tolist())  # noqa: E731
    da = sorted(a.deltas, key=key)
    db = sorted(b.deltas, key=key)
    assert len(da) == len(db) and all(x[0] == y[0] and torch.equal(x[2], y[2]) for x, y in zip(da, db))


def test_second_begin_on_an_uncleared_l1_tape_raises(monkeypatch):
    """the lazy undo lives in _seg_open, and the one-step guard must see it."""
    import pytest

    swa_state, req_state = fast._pool_translate()
    rk = fast._Rank(403, 2)
    t = _tape(rk.recs, True, monkeypatch)
    t.begin_fast(1, _shared(fast._fast_rows(rk)))
    rk.apply(rk.writes(swa_state, req_state))
    t.finish_fast()
    with pytest.raises(RuntimeError):
        t.begin_fast(2, _shared(fast._fast_rows(rk)))


def test_check_live_detects_a_reallocated_pool_tensor(monkeypatch):
    """compare with the LIVE tensors, not the tape's own views."""
    import pytest

    rk = fast._Rank(404, 2)
    t = _tape(rk.recs, True, monkeypatch)
    t.check_live(rk.recs)
    moved = list(rk.recs)
    moved[3] = moved[3].clone()
    with pytest.raises(RuntimeError):
        t.check_live(moved)
