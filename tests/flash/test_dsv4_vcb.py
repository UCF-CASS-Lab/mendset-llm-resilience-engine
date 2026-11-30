"""managers/dsv4_vcb.py: the two-tape hand-over and newest-first settle, the rollback of up to
two launched steps to the marker, the held-token epoch rule, and the defer rule. CPU only, fakes for the scheduler. The
runtime tree under test is E39_RT."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)
from sglang.srt.managers import dsv4_vcb as V  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402

assert V.__file__.startswith(RT), V.__file__


def _tape_pair(nrec=2, rows=16, width=8):
    recs = [torch.zeros(rows, width, dtype=torch.uint8) for _ in range(nrec)]
    prim = dp.StepTape(recs, ["c4"] * nrec)
    prim._skip = [0] * nrec
    sched = SimpleNamespace(_e39_tape=prim, ps=SimpleNamespace(tp_rank=1))
    V.arm(sched)
    return sched, recs


def _write(recs, rows, val):
    for r in recs:
        r[rows] = val


def test_hand_over_then_settle_newest_first_restores_exactly():
    sched, recs = _tape_pair()
    base = [r.clone() for r in recs]
    rows5 = torch.tensor([1, 2, 3])
    rows6 = torch.tensor([2, 3, 4])  # overlaps step 5's rows (ring rows written by consecutive steps)
    prim = sched._e39_tape
    prim.begin_fast(5, [rows5] * 2)
    _write(recs, rows5, 50)
    prim.finish_fast()
    V.hand_over(sched, 5)
    assert sched._e39_tape2.epoch == 5 and prim.epoch is None
    prim.begin_fast(6, [rows6] * 2)
    _write(recs, rows6, 60)
    prim.finish_fast()
    assert V.tape_of(sched, 5) is sched._e39_tape2 and V.tape_of(sched, 6) is prim
    after5 = [b.clone() for b in base]
    for a in after5:
        a[rows5] = 50
    out = V.settle_tapes(sched, 5)
    assert out == "restored:6,kept_committed:5"
    assert all(torch.equal(r, a) for r, a in zip(recs, after5))


def test_settle_to_the_older_marker_restores_both():
    sched, recs = _tape_pair()
    base = [r.clone() for r in recs]
    prim = sched._e39_tape
    prim.begin_fast(5, [torch.tensor([0, 1])] * 2)
    _write(recs, torch.tensor([0, 1]), 7)
    prim.finish_fast()
    V.hand_over(sched, 5)
    prim.begin_fast(6, [torch.tensor([1, 9])] * 2)
    _write(recs, torch.tensor([1, 9]), 9)
    prim.finish_fast()
    assert V.settle_tapes(sched, 4) == "restored:6,restored:5"
    assert all(torch.equal(r, b) for r, b in zip(recs, base))


def test_settle_refuses_a_tape_below_the_target():
    sched, recs = _tape_pair()
    sched._e39_tape.begin_fast(3, [torch.tensor([0])] * 2)
    with pytest.raises(RuntimeError):
        V.settle_tapes(sched, 5)


def test_hand_over_refuses_a_busy_secondary():
    sched, _ = _tape_pair()
    prim = sched._e39_tape
    prim.begin_fast(5, [torch.tensor([0])] * 2)
    V.hand_over(sched, 5)
    prim.begin_fast(6, [torch.tensor([1])] * 2)
    with pytest.raises(RuntimeError):
        V.hand_over(sched, 6)


# ------------------------------------------------------------------------------------------ rollback


class _Kv:
    def __init__(self, n):
        self.kv_allocated_len = n
        self.swa_evicted_seqlen = 0


class _Req:
    def __init__(self, rid, prompt, out):
        self.rid = rid
        self.origin_input_ids = list(range(prompt))
        self.output_ids = list(out)
        self.decode_batch_idx = len(out)
        self.kv_committed_len = prompt + len(out) - 1
        self.kv = _Kv(self.kv_committed_len)
        self._fin = False

    def finished(self):
        return self._fin


class _Alloc:
    def __init__(self):
        self.state = [torch.tensor([1, 2, 3])]
        self.full_to_swa_index_mapping = torch.arange(16)

    def backup_state(self):
        return [t.clone() for t in self.state]

    def restore_state(self, s):
        self.state = [t.clone() for t in s]


class _Gate:
    def __init__(self):
        self.entries = []

    @property
    def held(self):
        return bool(self.entries)

    def drain(self):
        e, self.entries = self.entries, []
        return e


def _sched(reqs):
    batch = SimpleNamespace(reqs=reqs, seq_lens=torch.tensor([r.kv_committed_len + 1 for r in reqs]),
                            seq_lens_cpu=torch.tensor([r.kv_committed_len + 1 for r in reqs]), orig_seq_lens=None,
                            seq_lens_sum=5, forward_mode=SimpleNamespace(is_decode=lambda: True, is_idle=lambda: False))
    released = []
    s = SimpleNamespace(running_batch=batch, token_to_kv_pool_allocator=_Alloc(), _e37_token_gate=_Gate(),
                        output_streamer=SimpleNamespace(stream_output=lambda *a: released.append(a)),
                        _e37_epoch=0, _e37_pr=0, _e37_alloc_snapshot=None, _e37_last_step=None, _e37_last_scrub=None,
                        ps=SimpleNamespace(tp_rank=1))
    s._e39_tape = dp.StepTape([torch.zeros(4, 8, dtype=torch.uint8)], ["c4"])
    V.arm(s)
    s._released = released
    return s


def _prepare(s):
    b = s.running_batch
    for r in b.reqs:
        r.decode_batch_idx += 1
        r.kv_committed_len += 1
        r.kv.kv_allocated_len += 1
    b.seq_lens = b.seq_lens + 1
    b.seq_lens_cpu = b.seq_lens_cpu + 1
    s.token_to_kv_pool_allocator.state = [s.token_to_kv_pool_allocator.state[0] + 1]
    s.token_to_kv_pool_allocator.full_to_swa_index_mapping[0] += 1


def _process(s, epoch, tok):
    for r in s.running_batch.reqs:
        r.output_ids.append(tok)
    s._e37_token_gate.entries.append((list(s.running_batch.reqs), False, None))
    s._e39_held_epoch = epoch
    s._e39_stash[epoch]["processed"] = True


def _launch(s, epoch):
    V._stash(s, epoch, s.running_batch)


def _commit(s, epoch):
    s._e37_token_gate.drain()
    s._e37_epoch = epoch
    V.after_commit(s, epoch)


def _state(s):
    b = s.running_batch
    return ([list(r.output_ids) for r in b.reqs], [r.decode_batch_idx for r in b.reqs],
            [r.kv_committed_len for r in b.reqs], [r.kv.kv_allocated_len for r in b.reqs], b.seq_lens.tolist(),
            [t.tolist() for t in s.token_to_kv_pool_allocator.state],
            s.token_to_kv_pool_allocator.full_to_swa_index_mapping.tolist())


def _run_to(s, upto):
    """V-CB order from a committed epoch 0: prepare(1), launch(1), process(1), snapshot(1), then for each e:
    prepare(e+1), launch(e+1), commit(e), process(e+1), snapshot(e+1). Returns the state right after each snapshot."""
    snaps = {}
    V.capture_provisional(s, 0, s.running_batch)
    V.promote(s, 0)
    snaps[0] = _state(s)
    _prepare(s)
    _launch(s, 1)
    _process(s, 1, 101)
    V.capture_provisional(s, 1, s.running_batch)
    snaps[1] = _state(s)
    for e in range(1, upto):
        _prepare(s)
        _launch(s, e + 1)
        _commit(s, e)
        _process(s, e + 1, 100 + e + 1)
        V.capture_provisional(s, e + 1, s.running_batch)
        snaps[e + 1] = _state(s)
    return snaps


def test_rollback_from_pending_plus_launched_to_the_committed_epoch():
    s = _sched([_Req("a", 5, [11]), _Req("b", 3, [12, 13])])
    snaps = _run_to(s, 4)  # committed 3, processed 4 (held), not yet launched 5
    _prepare(s)
    _launch(s, 5)  # launched 5, commit(4) not entered: the marker can only be 3
    ok, why = V.rollback_to(s, 3)
    assert ok, why
    assert _state(s) == snaps[3]
    assert s._released == [] and not s._e37_token_gate.held  # held tokens of 4 dropped
    assert s._e37_epoch == 3 and s._e39_pending is None and not s._e39_stash


def test_rollback_to_a_marker_written_during_the_pending_commit_releases_its_tokens():
    s = _sched([_Req("a", 5, [11])])
    snaps = _run_to(s, 4)
    _prepare(s)
    _launch(s, 5)
    # rank 0 wrote the marker 4 while this rank sat in commit(4) before barrier 2
    ok, why = V.rollback_to(s, 4)
    assert ok, why
    assert _state(s) == snaps[4]
    assert len(s._released) == 1  # the held tokens of 4 are committed evidence


def test_rollback_after_the_commit_with_the_next_step_processed():
    s = _sched([_Req("a", 5, [11]), _Req("b", 2, [1])])
    snaps = _run_to(s, 5)  # committed 4, processed 5 held, P_r = 4
    ok, why = V.rollback_to(s, 4)
    assert ok, why
    assert _state(s) == snaps[4] and s._released == []


def test_rollback_parks_on_a_finish_in_an_uncommitted_step():
    s = _sched([_Req("a", 5, [11])])
    _run_to(s, 4)
    s.running_batch.reqs[0]._fin = True
    ok, why = V.rollback_to(s, 3)
    assert not ok and "FINISHED" in why


def test_rollback_parks_on_a_request_that_left_the_batch():
    s = _sched([_Req("a", 5, [11]), _Req("b", 5, [11])])
    _run_to(s, 4)
    _prepare(s)
    s.running_batch.reqs = s.running_batch.reqs[:1]  # retracted by the prepare
    ok, why = V.rollback_to(s, 4)
    assert not ok and "left the batch" in why


def test_rollback_without_a_snapshot_parks():
    s = _sched([_Req("a", 5, [11])])
    _run_to(s, 4)
    ok, why = V.rollback_to(s, 1)
    assert not ok and "no host snapshot" in why


def test_defer_rule_is_built_from_agreed_values():
    s = SimpleNamespace(_e39_chunk=16, _e39_last_verify=0)
    b = SimpleNamespace(is_extend_in_batch=False)
    assert V._defer_ok(s, 5, b)
    assert not V._defer_ok(s, 5, SimpleNamespace(is_extend_in_batch=True))
    assert not V._defer_ok(s, 5, SimpleNamespace())  # unknown counts as an extend (drain)
    os.environ["GHOSTSERVE_DSV4_PARITY_VERIFY_EVERY"] = "64"
    try:
        assert not V._defer_ok(s, 64, b)  # a verify epoch drains
        assert V._defer_ok(s, 48, b)
    finally:
        del os.environ["GHOSTSERVE_DSV4_PARITY_VERIFY_EVERY"]


def test_pack_async_equals_pack_deltas_byte_for_byte():
    g = torch.Generator().manual_seed(3)
    items = [(-1, torch.tensor([3, 1, 7]), torch.randint(0, 255, (3, 13), dtype=torch.uint8, generator=g)),
             (-1, torch.tensor([0]), torch.randint(0, 255, (1, 8), dtype=torch.uint8, generator=g)),
             (2, torch.tensor([], dtype=torch.int64), torch.empty((0, 5), dtype=torch.uint8))]
    dev = torch.device("cpu")
    for it in (items, items[:1], []):
        assert torch.equal(V.pack_async(it, dev), dp.pack_deltas(it, device=dev, merge=False))


def test_orphaned_admission_after_a_failed_drain_parks():
    s = _sched([_Req("a", 5, [11])])
    _run_to(s, 3)
    s._e39_orphan = SimpleNamespace(reqs=[_Req("new", 9, [])])
    ok, why = V.rollback_to(s, 2)
    assert not ok and "never launched" in why


def test_provisional_snapshot_covers_the_running_batch_too():
    # an extend step's batch holds only the new prompt
    s = _sched([_Req("a", 5, [11]), _Req("b", 3, [4])])
    V.capture_provisional(s, 0, s.running_batch)
    V.promote(s, 0)
    ext = SimpleNamespace(reqs=[_Req("c", 7, [])])
    V.capture_provisional(s, 1, ext)
    assert set(s._e39_snaps[1]["req"]) == {"a", "b", "c"}


def test_reference_image_keeps_three_slots_under_the_flag(tmp_path, monkeypatch):
    # the reference of t+1 is written before commit(t)
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_BEHIND", "1")
    ref = dp.ReferenceImage(str(tmp_path / "ref"), [(2, 4)])
    for e in (5, 6, 7):
        ref.write(e, [torch.full((2, 4), e, dtype=torch.uint8)])
    assert ref.load(5) is not None and int(ref.load(5)[0][0, 0]) == 5
    monkeypatch.delenv("GHOSTSERVE_DSV4_COMMIT_BEHIND")
    assert dp._ref_slots() == 2


def test_arm_time_snapshot_is_epoch_zero():
    s = _sched([])
    s._e37_alloc_snapshot = {"alloc": s.token_to_kv_pool_allocator.backup_state(),
                             "mapping": s.token_to_kv_pool_allocator.full_to_swa_index_mapping.clone(),
                             "swa_evicted": {}}
    ok, why = V.rollback_to(s, 0)
    assert ok, why


def test_unusable_snapshot_parks():
    s = _sched([_Req("a", 5, [11])])
    _run_to(s, 3)
    s._e39_snaps[3]["unusable"] = "rid=a finished at epoch 3"
    s._e37_alloc_snapshot = {"epoch": 99}
    ok, why = V.rollback_to(s, 3)
    assert not ok and "unusable" in why




def _ovl_sched(reqs):
    s = _sched(reqs)
    from collections import deque

    s._e39_q_epochs = deque()
    s._e39_q_defer = deque()
    s.result_queue = deque()
    s.last_batch = None
    s.req_to_token_pool = SimpleNamespace(free_slots=[5, 6, 7])
    return s


def test_l5_snapshot_is_pre_prepare_counters_plus_post_process_lengths():
    s = _ovl_sched([_Req("a", 5, [11]), _Req("b", 3, [4])])
    V.capture_provisional(s, 0, s.running_batch)
    V.promote(s, 0)
    # iteration that launched step 1: prepare(1), launch(1)
    _prepare(s)
    _launch(s, 1)
    s._e39_q_epochs.append(1)
    # next iteration: snapshot before prepare(2), prepare(2) and launch(2), then process(1)
    V.ovl_pre_snapshot(s)
    target = _state(s)  # "1 launched, 2 not prepared" counters; process(1) adds one token per request
    _prepare(s)
    _launch(s, 2)
    _process(s, 1, 101)
    snap = V.ovl_finalize(s, 1, s.running_batch)
    assert not snap.get("unusable")
    assert snap["free_slots"] == [5, 6, 7]
    assert {r: v["out_len"] for r, v in snap["req"].items()} == {"a": 2, "b": 2}
    ok, why = V.rollback_to(s, 1)
    assert ok, why
    got = _state(s)
    want_out = [o + [101] for o in target[0]]
    assert got[0] == want_out and got[1:] == target[1:]  # counters, lengths, allocator and mapping before prepare(2)


def test_l5_snapshot_unusable_on_a_finish_or_a_retraction():
    s = _ovl_sched([_Req("a", 5, [11]), _Req("b", 3, [4])])
    s._e39_q_epochs.append(1)
    V.ovl_pre_snapshot(s)
    s.running_batch.reqs[0]._fin = True
    assert "finished" in V.ovl_finalize(s, 1, s.running_batch)["unusable"]
    s2 = _ovl_sched([_Req("a", 5, [11]), _Req("b", 3, [4])])
    s2._e39_q_epochs.append(1)
    V.ovl_pre_snapshot(s2)
    s2.running_batch.reqs = s2.running_batch.reqs[:1]  # prepare retracted b
    assert "left the running batch" in V.ovl_finalize(s2, 1, s2.running_batch)["unusable"]


def test_l5_snapshot_includes_the_last_launched_prefill():
    s = _ovl_sched([_Req("a", 5, [11])])
    s.last_batch = SimpleNamespace(reqs=[_Req("p", 9, [])])
    s._e39_q_epochs.append(3)
    V.ovl_pre_snapshot(s)
    assert set(s._e39_pre["req"]) == {"a", "p"}
