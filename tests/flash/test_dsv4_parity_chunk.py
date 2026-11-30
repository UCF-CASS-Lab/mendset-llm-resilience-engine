"""CPU tests for of the overhead work (the paper's chunk
protocol, equations parity-chunk and parity-between): every rank writes each step's changes to its own write log in
shared memory before the step commits, parity is encoded once every k steps from each rank's merged chunk, and a
recovery at committed epoch C folds the logged blobs of every rank (the stopped rank's read back from its files)
from the keeper's last encode P to C, then rebuilds the stopped rank. Properties tested:
- the log ring never overwrites an unreleased blob, wraps, and reads back after its writer is gone; a torn slot is
  never read; a missing epoch raises;
- parity encoded every k steps equals the per-step parity at every encode, for k in {1, 3, 16};
- recovery at a random C rebuilds the stopped rank's protected rows byte for byte, also when the last encode never
  reached the keeper (the logs keep every epoch after the previous encode).
The protocol steps mirror managers/dsv4_failover.py (_e39_log_step, _e39_encode) and managers/dsv4_reform.py
(_e39_log_catchup) using the same dsv4_parity primitives.
"""
import importlib.util
import os

import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MC = os.path.join(os.environ["E39_RT"], "sglang", "srt", "mem_cache")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dsv4_parity_chunk_under_test", os.path.join(_MC, "dsv4_parity.py"))
fast = _load("test_dsv4_parity_fast_helpers_chunk", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_dsv4_parity_fast.py"))

SPEC = [("swa_page", 1), ("full_page", 1), ("full_page", 1), ("full_page", 1), ("ring_swa", fast.RING4),
        ("ring_swa", fast.RING4), ("ring_req", fast.RING128)]


def test_log_ring_wraps_releases_and_reads_after_the_writer_is_gone(tmp_path):
    prefix = str(tmp_path / "log_rank3")
    log = dp.ShmLog(prefix, capacity=100, slots=8)
    blobs = {}
    for e in range(1, 5):  # 4 blobs of 20 bytes
        off = log.reserve(20)
        assert off is not None
        log.begin(e, off, 20).copy_(torch.full((20,), e, dtype=torch.uint8))
        log.commit(e, off, 20)
        blobs[e] = off
    assert log.reserve(30) is None  # 80 live bytes: 30 fit nowhere
    log.release_through(2)          # epochs 1 and 2 freed: [0, 40) is free again
    off = log.reserve(30)
    assert off == 0                 # wraps to the start, below the oldest live blob at 40
    log.begin(5, off, 30).copy_(torch.full((30,), 5, dtype=torch.uint8))
    log.commit(5, off, 30)
    assert log.reserve(20) is None  # wrapped: only [30, 40) is free
    torn = log.reserve(10)
    log.begin(6, torn, 10)          # invalidated, copy never committed (the writer stopped)
    del log
    reader = dp.ShmLog(prefix, create=False)  # another process on the node, after the writer is gone
    assert reader.read(3).tolist() == [3] * 20 and reader.read(5).tolist() == [5] * 30
    assert reader.read(6) is None                 # a torn slot is never read
    assert [int(b[0]) for b in reader.collect(3, 5)] == [3, 4, 5]
    with pytest.raises(RuntimeError):
        reader.collect(5, 6)


def _run(tmp_path, k, stop_at, lost_encode=False, seed=0):
    """Simulate G ranks decoding with lever B segments, logs and a chunk encode every k steps; stop rank `victim`
    after committing epoch `stop_at`; recover. Returns (rebuilt protected rows equal, parity equals per-step)."""
    swa_state, req_state = fast._pool_translate()
    g = fast.G
    ranks = [fast._Rank(300 + seed * 10 + r, 2 + (r + seed) % 3) for r in range(g)]
    shapes = fast.SHAPES
    groups = {}
    for j, key in enumerate(SPEC):
        groups.setdefault((shapes[j][1],) + key, []).append(j)
    start = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
    keeper = dp.ParityStore(shapes, device="cpu")
    keeper.images = start
    per_step = dp.ParityStore(shapes)
    per_step.images = start
    accs = [dp.ParityStore(shapes, device="cpu") for _ in range(g)]
    dirty = [{w: torch.zeros(a.buffer(w).shape[0], dtype=torch.uint8) for w in a.widths} for a in accs]
    logs = [dp.ShmLog(str(tmp_path / f"s{seed}_log_rank{r}"), capacity=1 << 22, slots=4 * k + 16) for r in range(g)]
    enc = [[0, 0] for _ in range(g)]
    for epoch in range(1, stop_at + 1):
        step_blobs = []
        for r, rk in enumerate(ranks):
            tape = dp.StepTape(rk.recs, fast.FAMS, c128_ring=fast.RING128)
            tape.set_segments(list(groups.values()))
            rows = fast._fast_rows(rk)
            memo = {}
            tape.begin_fast(epoch, [memo.setdefault(key, rows[j]) for j, key in enumerate(SPEC)])
            rk.apply(rk.writes(swa_state, req_state))
            tape.finish_fast()
            items = list(tape.segment_deltas)
            blob = dp.pack_deltas(items, merge=False)           # _e39_log_step: the step's blob into the log
            off = logs[r].reserve(blob.numel())
            assert off is not None
            logs[r].begin(epoch, off, blob.numel()).copy_(blob)
            logs[r].commit(epoch, off, blob.numel())
            accs[r].fold_items(items)                            # and into the chunk accumulator
            for _rec, idx, data in items:
                dirty[r][int(data.shape[1])].index_fill_(0, idx, 1)
            step_blobs.append(blob)
            rk.advance()
        per_step.stage(epoch, step_blobs)
        per_step.commit(epoch)
        if epoch % k == 0 and not (lost_encode and epoch == (stop_at // k) * k):  # _e39_encode
            chunk = []
            for r in range(g):
                its = []
                for w in accs[r].widths:
                    idx = dirty[r][w].nonzero().flatten()
                    if idx.numel():
                        its.append((-1, idx, accs[r].buffer(w).index_select(0, idx)))
                        accs[r].buffer(w).index_fill_(0, idx, 0)
                    dirty[r][w].zero_()
                chunk.append((dp.pack_deltas(its, merge=False), dp.blob_head(its)))
            keeper.absorb(epoch, [b for b, _h in chunk], heads=[h for _b, h in chunk])
            for r in range(g):  # every rank confirmed the keeper absorbed this encode: release through it
                logs[r].release_through(epoch)
                enc[r] = [epoch, epoch]
            truth = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
            assert fast._protected_equal(keeper.images, truth), epoch
    victim = g - 1
    truth_victim = [t.clone() for t in ranks[victim].recs]
    del logs[victim]  # the stopped rank's process is gone; its files stay (kernel-owned shared memory)
    p = keeper.epoch  # _e39_log_catchup: the keeper's last encode
    got = []
    for r in range(g - 1):
        got += logs[r].collect(p + 1, stop_at)
    got += dp.ShmLog(str(tmp_path / f"s{seed}_log_rank{victim}"), create=False).collect(p + 1, stop_at)
    assert len(got) == (stop_at - p) * g
    keeper.absorb(stop_at, got)
    rebuilt = [img.clone() for img in keeper.images]
    for r in range(g - 1):
        for j in range(len(rebuilt)):
            rebuilt[j] ^= ranks[r].recs[j]
    return fast._protected_equal(rebuilt, truth_victim), fast._protected_equal(keeper.images, per_step.images)


@pytest.mark.parametrize("k,stop_at", [(1, 7), (3, 11), (3, 12), (16, 21), (16, 16), (16, 5)])
def test_chunked_parity_recovers_the_stopped_rank_at_any_committed_epoch(tmp_path, k, stop_at):
    ok_rebuild, ok_parity = _run(tmp_path, k, stop_at, seed=k + stop_at)
    assert ok_rebuild and ok_parity


@pytest.mark.parametrize("k,stop_at", [(3, 13), (16, 35)])
def test_recovery_works_when_the_last_encode_never_reached_the_keeper(tmp_path, k, stop_at):
    ok_rebuild, ok_parity = _run(tmp_path, k, stop_at, lost_encode=True, seed=7 + k)
    assert ok_rebuild and ok_parity


def test_log_ring_exact_fit_wrap_is_full_not_free(tmp_path):
    """capacity 100, four 20-byte blobs, release epochs 1 and 2, a 40-byte blob wraps to offset
    0 and ends exactly at the oldest live blob; the ring is then full and must refuse, never overwrite epoch 3."""
    log = dp.ShmLog(str(tmp_path / "exact"), capacity=100, slots=16)
    for e in range(1, 5):
        off = log.reserve(20)
        log.begin(e, off, 20).fill_(e)
        log.commit(e, off, 20)
    log.release_through(2)
    off = log.reserve(40)
    assert off == 0
    log.begin(5, off, 40).fill_(5)
    log.commit(5, off, 40)
    assert log.reserve(8) is None and log.reserve(1) is None
    assert log.read(3).tolist() == [3] * 20 and log.read(4).tolist() == [4] * 20


def test_concat_and_split_blobs_round_trip():
    blobs = [torch.arange(5, dtype=torch.uint8), torch.zeros(0, dtype=torch.uint8), torch.ones(3, dtype=torch.uint8)]
    flat, lens = dp.concat_blobs(blobs)
    back = dp.split_blobs(flat, lens)
    assert lens == [5, 0, 3] and [b.tolist() for b in back] == [b.tolist() for b in blobs]
    with pytest.raises(RuntimeError):
        dp.split_blobs(flat, [5, 2])


def test_absorb_refuses_to_move_backwards_or_over_a_staged_step():
    st = dp.ParityStore([(4, 8)], device="cpu")
    st.absorb(5, [])
    with pytest.raises(RuntimeError):
        st.absorb(4, [])
    st.stage(6, [dp.pack_deltas([], merge=False)])
    with pytest.raises(RuntimeError):
        st.absorb(7, [])
