"""CPU tests for the position-indexed parity core (sglang/srt/mem_cache/dsv4_parity.py).
"""
import importlib.util
import os

import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(os.environ["E39_RT"], "sglang", "srt", "mem_cache", "dsv4_parity.py")
_spec = importlib.util.spec_from_file_location("dsv4_parity_under_test", _PATH)
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)

FAMILIES = ["swa", "c4", "c4_state", "c128_state"]
SHAPES = [(12, 40), (9, 24), (16, 10), (4 * 6, 8)]  # the c128 ring is 4 rows here (c128_ring=4)
RING = 4
G = 4


def make_rank(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in SHAPES]


def make_world():
    ranks = [make_rank(100 + r) for r in range(G)]
    tapes = [dp.StepTape(ranks[r], FAMILIES, c128_ring=RING) for r in range(G)]
    store = dp.ParityStore(SHAPES)
    store.images = dp.parity_of(ranks, FAMILIES, c128_ring=RING)  # parity armed over the initial contents
    return ranks, tapes, store


def write(tape, recs, rec, rows, gen):
    rows_t = torch.tensor(rows)
    tape.before(rec, rows_t)
    for r in set(rows):
        recs[rec][r] = torch.randint(0, 256, (SHAPES[rec][1],), dtype=torch.uint8, generator=gen)
    tape.after()


def step(ranks, tapes, store, epoch, plan, gen):
    for r, writes in plan.items():
        for rec, rows in writes:
            write(tapes[r], ranks[r], rec, rows, gen)
    blobs = [dp.pack_deltas(t.deltas) for t in tapes]
    store.stage(epoch, blobs)
    return blobs


def test_pack_roundtrip_and_alignment():
    rows = torch.tensor([5, 2, 9])
    data = torch.arange(3 * 7, dtype=torch.uint8).view(3, 7)  # 7 is not a multiple of 8
    blob = dp.pack_deltas([(1, rows, data), (3, torch.tensor([1]), torch.ones(1, 5, dtype=torch.uint8))])
    items = dp.unpack_deltas(torch.cat([blob, torch.zeros(13, dtype=torch.uint8)]))
    assert [i[0] for i in items] == [1, 3]
    assert items[0][1].tolist() == [2, 5, 9]
    assert torch.equal(items[0][2], data[[1, 0, 2]])
    assert dp.unpack_deltas(dp.pack_deltas([])) == []


def test_parity_tracks_mixed_writes_and_rebuilds_any_rank():
    gen = torch.Generator().manual_seed(7)
    ranks, tapes, store = make_world()
    plans = [
        {0: [(0, [3, 4]), (2, [5])], 1: [(0, [3]), (1, [2, 2, 7])], 3: [(3, [RING + 1])]},
        {2: [(0, [11]), (0, [11])], 0: [(0, [3])]},  # the same row twice in one step, and a rewrite of an old row
        {1: [(2, [5, 6, 7])], 2: [], 3: [(1, [8])]},
    ]
    for e, plan in enumerate(plans, start=1):
        step(ranks, tapes, store, e, plan, gen)
        store.commit(e)
        for t in tapes:
            t.clear()
        assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None
    for missing in range(G):
        for j, fam in enumerate(FAMILIES):
            acc = store.images[j].clone()
            for r in range(G):
                if r != missing:
                    dp.xor_accumulate(acc, ranks[r][j])
            skip = dp.dummy_row_count(fam, RING)
            assert torch.equal(acc[skip:], ranks[missing][j][skip:])


def test_dummy_rows_never_enter_parity():
    gen = torch.Generator().manual_seed(9)
    ranks, tapes, store = make_world()
    before = [img.clone() for img in store.images]
    step(ranks, tapes, store, 1, {0: [(0, [0]), (3, [0, 1, 2, 3])], 1: [(1, [0])]}, gen)
    store.commit(1)
    assert dp.first_difference(store.images, before) is None


def test_undo_restores_exact_bytes_in_reverse_order():
    gen = torch.Generator().manual_seed(11)
    ranks, tapes, _ = make_world()
    snap = [t.clone() for t in ranks[2]]
    write(tapes[2], ranks[2], 0, [6], gen)
    write(tapes[2], ranks[2], 0, [6, 7], gen)  # second write to row 6: its journaled "old" is the first write
    write(tapes[2], ranks[2], 2, [9], gen)
    assert tapes[2].restore() == 3
    for a, b in zip(ranks[2], snap):
        assert torch.equal(a, b)
    assert tapes[2].deltas == [] and tapes[2].undo == []


def test_settle_epoch_rule():
    gen = torch.Generator().manual_seed(13)
    ranks, tapes, store = make_world()
    step(ranks, tapes, store, 1, {0: [(0, [2])]}, gen)
    assert store.settle(1) == "folded_pending"  # marker says 1, the keeper never reached the second barrier
    assert store.epoch == 1
    assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None
    for t in tapes:
        t.clear()
    step(ranks, tapes, store, 2, {1: [(0, [5])]}, gen)
    tapes[1].restore()  # the uncommitted step is undone on the rank that ran it
    assert store.settle(1) == "dropped_next"
    assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None
    assert store.settle(1) == "current"
    with pytest.raises(RuntimeError):
        store.settle(3)


def test_tape_settle_never_over_rolls():
    """The stop lands after the marker for epoch 1 and before the second barrier: every tape still holds step 1.
    The keeper folds step 1, so the pools must STAY at 1."""
    gen = torch.Generator().manual_seed(17)
    ranks, tapes, store = make_world()
    for t in tapes:
        t.begin(1)
    step(ranks, tapes, store, 1, {0: [(0, [4])], 2: [(1, [3])]}, gen)
    assert store.settle(1) == "folded_pending"
    assert [t.settle(1) for t in tapes] == ["kept_committed", "empty", "kept_committed", "empty"]
    assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None
    # and the other case: step 2 ran on rank 3 but the marker still says 1
    for t in tapes:
        t.begin(2)
    step(ranks, tapes, store, 2, {3: [(0, [8])]}, gen)
    assert store.settle(1) == "dropped_next"
    assert tapes[3].settle(1) == "restored"
    assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None
    tapes[0].begin(5)
    write(tapes[0], ranks[0], 0, [2], gen)
    with pytest.raises(RuntimeError):
        tapes[0].settle(1)


def test_reference_image_two_slots_and_torn_slot(tmp_path):
    gen = torch.Generator().manual_seed(29)
    recs = make_rank(5)
    ref = dp.ReferenceImage(str(tmp_path / "ref"), SHAPES)
    ref.write(6, recs)
    at6 = [t.clone() for t in recs]
    recs[0][3] = torch.randint(0, 256, (SHAPES[0][1],), dtype=torch.uint8, generator=gen)
    ref.write(7, recs)
    for got, want in zip(ref.load(6), at6):
        assert torch.equal(got, want)
    for got, want in zip(ref.load(7), recs):
        assert torch.equal(got, want)
    assert ref.load(8) is None  # slot 0 holds epoch 6, not 8
    # a copy that never finished: the header of its slot is gone, the other slot stays valid
    import os
    os.unlink(str(tmp_path / "ref_slot0.hdr"))
    assert ref.load(6) is None
    assert ref.load(7) is not None
    # a second process (the reader on the same node) sees the same bytes, and the digests agree
    other = dp.ReferenceImage(str(tmp_path / "ref"), SHAPES)
    assert dp.record_digests(other.load(7), FAMILIES, RING) == dp.record_digests(recs, FAMILIES, RING)
    recs[3][1] ^= 1  # a dummy row of the c128 ring: outside the digest
    assert dp.record_digests(other.load(7), FAMILIES, RING) == dp.record_digests(recs, FAMILIES, RING)
    recs[3][RING] ^= 1
    assert dp.record_digests(other.load(7), FAMILIES, RING) != dp.record_digests(recs, FAMILIES, RING)


def test_journal_slots_two_epochs_and_torn_slot(tmp_path):
    j = dp.JournalSlots(str(tmp_path / "journal"))
    j.write(10, b"epoch ten")
    j.write(11, b"epoch eleven, longer")
    assert j.load(10) == b"epoch ten" and j.load(11) == b"epoch eleven, longer"
    assert j.load(12) is None  # slot 0 holds epoch 10
    j.write(12, b"twelve")
    assert j.load(10) is None and j.load(12) == b"twelve"
    import os
    os.unlink(str(tmp_path / "journal_slot1.hdr"))  # a write that never finished
    assert j.load(11) is None and dp.JournalSlots(str(tmp_path / "journal")).load(12) == b"twelve"


class _QueueComm:
    """Point-to-point transfers between threads: one FIFO per (src, dst) pair, like an NCCL communicator."""

    def __init__(self, queues, rank):
        self.q, self.rank = queues, rank

    def send(self, tensor, dst):
        self.q[(self.rank, dst)].put(tensor.clone())

    def recv(self, tensor, src):
        tensor.copy_(self.q[(src, self.rank)].get(timeout=30))


def test_rebuild_exchange_restores_the_target_and_touches_no_other_rank():
    import queue
    import threading

    gen = torch.Generator().manual_seed(23)
    ranks, tapes, store = make_world()
    for e, plan in enumerate([{0: [(0, [3])], 3: [(2, [7]), (3, [RING + 2])]}, {3: [(0, [5, 6])], 1: [(1, [4])]}], 1):
        step(ranks, tapes, store, e, plan, gen)
        store.commit(e)
        for t in tapes:
            t.clear()
    target, keeper = G - 1, 0
    truth = [t.clone() for t in ranks[target]]
    others = [[t.clone() for t in ranks[r]] for r in range(G)]
    for t in ranks[target]:
        t.fill_(0xAB)  # the promoted spare starts from unrelated bytes
    queues = {(s, d): queue.Queue() for s in range(G) for d in range(G)}
    errors = []

    def run(r):
        try:
            dp.rebuild_exchange(ranks[r], _QueueComm(queues, r), r, target, keeper, G,
                                parity_images=store.images if r == keeper else None)
        except Exception as e:  # noqa: BLE001
            errors.append((r, repr(e)))

    threads = [threading.Thread(target=run, args=(r,)) for r in range(G)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert errors == []
    for j, fam in enumerate(FAMILIES):
        skip = dp.dummy_row_count(fam, RING)
        assert torch.equal(ranks[target][j][skip:], truth[j][skip:])
        for r in range(G - 1):
            assert torch.equal(ranks[r][j], others[r][j])


class _Rec:
    def __init__(self, family, cid, tensor):
        self.family, self.compress_layer_id, self.tensor = family, cid, tensor
        self.device_ptr = tensor.data_ptr()


class _Sub:
    def __init__(self, page_size):
        self.page_size = page_size


class _FakePool:
    """The attribute surface install_pool_taps uses: one swa layer, one c4 layer with its indexer."""

    def __init__(self, recs):
        self.recs = recs  # swa, c4, c4_indexer
        self.swa_kv_pool = _Sub(4)
        self.c4_indexer_kv_pool = _Sub(2)
        self.layer_mapping = {0: (4, 0, _Sub(2))}

    def _swa_local_layer_id(self, layer_id):
        return 0

    def _store(self, rec, loc, page):
        for s in loc.tolist():
            self.recs[rec][s // page, s % page] += 1

    def set_swa_key_buffer_radix_fused_norm_rope(self, layer_id, swa_loc, *rest):
        self._store(0, swa_loc, 4)

    def set_extra_key_buffer_fused(self, layer_id, loc, cache_k):
        self._store(1, loc, 2)

    def set_index_k_fused(self, layer_id, loc, cache_k):
        self._store(2, loc, 2)

    def set_swa_key_buffer_radix(self, layer_id, swa_loc, pack):
        self._store(0, swa_loc, 4)


def test_installed_taps_tape_every_store_and_refuse_dead_entry_points():
    recs = [torch.zeros(6, 4, dtype=torch.uint8), torch.zeros(6, 2, dtype=torch.uint8),
            torch.zeros(6, 2, dtype=torch.uint8)]
    manifest = [_Rec("swa", 0, recs[0]), _Rec("c4", 0, recs[1]), _Rec("c4_indexer", 0, recs[2])]
    fams = ["swa", "c4", "c4_indexer"]
    tape = dp.StepTape(recs, fams)
    pool = _FakePool(recs)
    names = dp.install_pool_taps(pool, tape, manifest)
    assert set(names) == {"set_swa_key_buffer_radix_fused_norm_rope", "set_extra_key_buffer_fused", "set_index_k_fused"}
    before = [r.clone() for r in recs]
    tape.begin(1)
    pool.set_swa_key_buffer_radix_fused_norm_rope(0, torch.tensor([5, 6, 9, 0]), None)  # rows 1, 2 and dummy row 0
    pool.set_extra_key_buffer_fused(layer_id=0, loc=torch.tensor([4, 5]), cache_k=None)  # row 2
    pool.set_index_k_fused(0, torch.tensor([7]), None)                                  # row 3
    got = sorted((rec, rows.tolist()) for rec, rows, _ in tape.deltas)
    assert got == [(0, [1, 2]), (1, [2]), (2, [3])]
    store = dp.ParityStore([tuple(r.shape) for r in recs])
    store.stage(1, [dp.pack_deltas(tape.deltas)])
    store.commit(1)
    for j, fam in enumerate(fams):
        assert torch.equal(store.images[j][1:], recs[j][1:])
    with pytest.raises(RuntimeError):
        pool.set_swa_key_buffer_radix(0, torch.tensor([5]), None)
    assert tape.restore() == 3
    for a, b in zip(recs, before):
        assert torch.equal(a[1:], b[1:])


def test_compressor_tap_finds_records_by_pointer():
    ring = torch.zeros(8, 3, dtype=torch.uint8)
    paged = torch.zeros(5, 2, dtype=torch.uint8)
    manifest = [_Rec("c4", 0, paged), _Rec("c4_state", 0, ring)]
    tape = dp.StepTape([paged, ring], ["c4", "c4_state"])

    class Comp:
        def _forward_compress_all_in_one(self, *, kv_score_buffer, kv_cache, out_loc, page_size, **_):
            kv_score_buffer[5] += 7
            kv_cache[int(out_loc[0]) // page_size] += 1

    Comp._forward_compress_all_in_one = dp.make_compressor_tap(tape, manifest)(Comp._forward_compress_all_in_one)
    tape.begin(1)
    Comp()._forward_compress_all_in_one(kv_score_buffer=ring, kv_cache=paged, out_loc=torch.tensor([6]), page_size=2)
    assert sorted((rec, rows.tolist()) for rec, rows, _ in tape.deltas) == [(0, [3]), (1, [5])]
    with pytest.raises(RuntimeError):
        Comp()._forward_compress_all_in_one(kv_score_buffer=torch.zeros(2, 2, dtype=torch.uint8), kv_cache=paged,
                                            out_loc=torch.tensor([2]), page_size=2)


def test_disabled_tape_is_a_pass_through():
    gen = torch.Generator().manual_seed(31)
    ranks, tapes, _ = make_world()
    tapes[0].enabled = False
    write(tapes[0], ranks[0], 0, [3, 4], gen)
    tapes[0].before_full(2)
    tapes[0].after()
    assert tapes[0].deltas == [] and tapes[0].undo == []


def test_whole_record_tap_and_two_open_taps():
    """The fused compressor entry writes a ring record in place and a paged record in the same call."""
    gen = torch.Generator().manual_seed(19)
    ranks, tapes, store = make_world()
    tapes[1].begin(1)
    tapes[1].before_full(2)                      # ring record: rows found by difference
    tapes[1].before(1, torch.tensor([5, 5, 0]))  # paged record: rows given, row 0 is a dummy row
    ranks[1][2][7] = torch.randint(0, 256, (SHAPES[2][1],), dtype=torch.uint8, generator=gen)
    ranks[1][2][0] = 1                           # dummy row of the ring: must not enter parity
    ranks[1][1][5] = torch.randint(0, 256, (SHAPES[1][1],), dtype=torch.uint8, generator=gen)
    ranks[1][1][0] = 3
    tapes[1].after()
    assert sorted((rec, rows.tolist()) for rec, rows, _ in tapes[1].deltas) == [(1, [5]), (2, [7])]
    store.stage(1, [dp.pack_deltas(t.deltas) for t in tapes])
    store.commit(1)
    assert dp.first_difference(store.images, dp.parity_of(ranks, FAMILIES, c128_ring=RING)) is None


def test_protocol_violations_raise():
    ranks, tapes, store = make_world()
    with pytest.raises(RuntimeError):
        store.stage(2, [])
    with pytest.raises(RuntimeError):
        store.commit(1)
    with pytest.raises(RuntimeError):
        tapes[0].after()
    with pytest.raises(IndexError):
        dp.StepTape(ranks[0], FAMILIES, c128_ring=RING).before(0, torch.tensor([99]))
    with pytest.raises(ValueError):
        dp.xor_accumulate(torch.zeros(2, 3, dtype=torch.uint8), torch.zeros(2, 4, dtype=torch.uint8))


def _fold_per_record(images, blobs):
    for blob in blobs:
        for rec, rows, data in dp.unpack_deltas(blob):
            images[rec][rows] = torch.bitwise_xor(images[rec][rows], data)


def test_fold_by_width_equals_the_per_record_fold():
    # records that SHARE row widths (the fold groups by width), ranks writing the same row indices, empty items
    # widths cover every word size of the fold: 64-bit (16, 24, 8), 32-bit (12), 16-bit (10) and bytes (7)
    shapes = [(30, 16), (20, 24), (25, 16), (12, 8), (40, 24), (7, 16), (9, 12), (11, 10), (13, 7), (6, 12)]
    g = torch.Generator().manual_seed(7)
    store = dp.ParityStore(shapes)
    ref = [torch.zeros(s, dtype=torch.uint8) for s in shapes]
    for epoch in range(1, 21):
        blobs = []
        for _rank in range(4):
            deltas = []
            for rec, (n, w) in enumerate(shapes):
                k = int(torch.randint(0, 6, (1,), generator=g))
                rows = torch.randint(0, n, (k,), generator=g)          # repeats inside a step are merged by pack
                deltas.append((rec, rows, torch.randint(0, 256, (k, w), dtype=torch.uint8, generator=g)))
            blobs.append(dp.pack_deltas(deltas))
        store.stage(epoch, blobs)
        store.commit(epoch)
        _fold_per_record(ref, blobs)
        assert dp.first_difference(store.images, ref) is None, epoch
    assert store.nbytes == sum(n * w for n, w in shapes)
    # images stay views of what the fold writes, also after an assignment (which copies)
    store.images = [torch.full(s, 5, dtype=torch.uint8) for s in shapes]
    store.stage(21, [dp.pack_deltas([(2, torch.tensor([3]), torch.full((1, 16), 1, dtype=torch.uint8))])])
    store.commit(21)
    assert int(store.images[2][3, 0]) == 4 and int(store.images[0][3, 0]) == 5 and int(store.images[5][3, 0]) == 5
    with pytest.raises(ValueError):
        store.images = [torch.zeros(2, 2, dtype=torch.uint8)] * len(shapes)
    # a row outside its record must raise, not spill into the next record of the same width
    store.stage(22, [dp.pack_deltas([(0, torch.tensor([30]), torch.ones((1, 16), dtype=torch.uint8))])])
    with pytest.raises(IndexError):
        store.commit(22)
