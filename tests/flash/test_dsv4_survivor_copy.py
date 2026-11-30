"""CPU unit tests for the survivor-copy module
(sglang/srt/mem_cache/dsv4_survivor_copy.py):
typed manifest completeness, capture/validate strict-gate semantics with the
page/slot-0 exclusion, ship_all counters over a duck-typed comm, RingJournal
depth-one snapshot/restore, host_adoption_snapshot shape. Pure torch CPU --
no GPU, no server, no real pool (duck-typed fakes at exact V4-Flash-like
geometry: 584-byte rows in pages of 256 (swa page = ceil(256*584/576)*576 =
149760 B), c4 page = 64 rows, c128 page = 2 rows, 132-byte indexer rows,
compress-state ring shapes).
"""
import importlib.util
import os
import pickle
import sys
from types import SimpleNamespace

import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "dsv4_survivor_copy",
    os.path.join(
        os.environ["E39_RT"],
        "sglang/srt/mem_cache/dsv4_survivor_copy.py",
    ),
)
sc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sc
_spec.loader.exec_module(sc)


# ------------------------------------------------------------ fake pool

# V4-Flash-like geometry. ratios [0, 4, 128, 4, 0]: c4 layers {1, 3},
# c128 layer {2}, ratio-0 layers have no compressed families.
RATIOS = [0, 4, 128, 4, 0]
C4_LAYERS = [1, 3]
C128_LAYERS = [2]
SWA_ROW = 149760          # one 256-token page: ceil(256*584/576)*576
C4_ROW = 64 * 584         # one c4 page (page_size//4 = 64 rows)
C4I_ROW = 64 * 132        # one indexer page, 132 B/token fp8+scale
C128_ROW = 2 * 584        # one c128 page (page_size//128 = 2 rows)
C4_STATE_DIM = 512        # 2*(1+overlap)*head_dim = 2*2*128 (bf16)
C128_STATE_DIM = 256      # 2*(1+0)*head_dim = 2*128 (bf16)
# 15 records: 5 swa + 2 c4 + 2 c4_indexer + 1 c128 + 2 c4_state +
# 2 c4_indexer_state + 1 c128_state
EXPECTED_RECORDS = 15


def _u8(shape, gen):
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)


def _bf16(shape, gen):
    return torch.randn(shape, generator=gen).to(torch.bfloat16)


class FakeStatePool:
    def __init__(self, ratio, ring_size, rows, last_dim, gen):
        self.ratio = ratio
        self.ring_size = ring_size
        self.kv_score_buffer = SimpleNamespace(kv_score=_bf16((rows, last_dim), gen))


class FakePool:
    """Duck-typed DeepSeekV4TokenToKVPool: the exact attribute surface
    DSV4Manifest.from_pool walks, with the three PD-manifest functions
    derived from the same buffers (mirroring the real pool's order)."""

    _unified_kv = False

    def __init__(self, seed=0, drop_indexer=False, drop_state_layer=None):
        gen = torch.Generator().manual_seed(seed)
        self._stage_start = 0
        self._stage_end = len(RATIOS)
        self.compression_ratios = list(RATIOS)
        self.swa_kv_pool = SimpleNamespace(
            kv_buffer=[_u8((4, SWA_ROW), gen) for _ in RATIOS]
        )
        self.c4_kv_pool = SimpleNamespace(
            kv_buffer=[_u8((6, C4_ROW), gen) for _ in C4_LAYERS]
        )
        self.c4_indexer_kv_pool = SimpleNamespace(
            index_k_with_scale_buffer=(
                [] if drop_indexer else [_u8((6, C4I_ROW), gen) for _ in C4_LAYERS]
            )
        )
        self.c128_kv_pool = SimpleNamespace(
            kv_buffer=[_u8((8, C128_ROW), gen) for _ in C128_LAYERS]
        )
        self.compress_state_pools = [None] * len(RATIOS)
        self.indexer_compress_state_pools = [None] * len(RATIOS)
        for lay in C4_LAYERS:
            self.compress_state_pools[lay] = FakeStatePool(4, 8, 40, C4_STATE_DIM, gen)
            self.indexer_compress_state_pools[lay] = FakeStatePool(
                4, 8, 40, C4_STATE_DIM, gen
            )
        for lay in C128_LAYERS:
            self.compress_state_pools[lay] = FakeStatePool(
                128, 128, 384, C128_STATE_DIM, gen
            )
        if drop_state_layer is not None:
            self.compress_state_pools[drop_state_layer] = None

    # PD-manifest functions mirror deepseek_v4_memory_pool.py ordering.
    @staticmethod
    def _infos(bufs, item_fn):
        return (
            [b.data_ptr() for b in bufs],
            [b.nbytes for b in bufs],
            [item_fn(b) for b in bufs],
        )

    def get_contiguous_buf_infos(self):
        bufs = (
            list(self.c4_kv_pool.kv_buffer)
            + list(self.c4_indexer_kv_pool.index_k_with_scale_buffer)
            + list(self.c128_kv_pool.kv_buffer)
        )
        return self._infos(bufs, lambda b: b[0].nbytes)

    def get_state_buf_infos(self):
        swa = list(self.swa_kv_pool.kv_buffer)
        ptrs, lens, items = self._infos(swa, lambda b: b[0].nbytes)
        for pools in (self.compress_state_pools, self.indexer_compress_state_pools):
            for p in pools:
                if p is None or p.ratio == 128:
                    continue
                t = p.kv_score_buffer.kv_score
                ptrs.append(t.data_ptr())
                lens.append(t.nbytes)
                items.append(t[0].nbytes * p.ring_size)
        return ptrs, lens, items

    def get_c128_state_buf_infos(self):
        ptrs, lens, items = [], [], []
        for p in self.compress_state_pools:
            if p is None or p.ratio != 128:
                continue
            t = p.kv_score_buffer.kv_score
            ptrs.append(t.data_ptr())
            lens.append(t.nbytes)
            items.append(t[0].nbytes * 128)
        return ptrs, lens, items


# One probe point per family: (family, absolute layer).
FAMILY_POINTS = [
    ("swa", 0),
    ("c4", 1),
    ("c4_indexer", 3),
    ("c128", 2),
    ("c4_state", 1),
    ("c4_indexer_state", 3),
    ("c128_state", 2),
]


def _target(pool, family, layer):
    if family == "swa":
        return pool.swa_kv_pool.kv_buffer[layer]
    if family == "c4":
        return pool.c4_kv_pool.kv_buffer[C4_LAYERS.index(layer)]
    if family == "c4_indexer":
        return pool.c4_indexer_kv_pool.index_k_with_scale_buffer[
            C4_LAYERS.index(layer)
        ]
    if family == "c128":
        return pool.c128_kv_pool.kv_buffer[C128_LAYERS.index(layer)]
    if family == "c4_state":
        return pool.compress_state_pools[layer].kv_score_buffer.kv_score
    if family == "c4_indexer_state":
        return pool.indexer_compress_state_pools[layer].kv_score_buffer.kv_score
    if family == "c128_state":
        return pool.compress_state_pools[layer].kv_score_buffer.kv_score
    raise ValueError(family)


def _flip_byte(t, row):
    """Flip one byte inside row `row` of a 2D buffer, in place."""
    t[row].view(torch.uint8).reshape(-1)[5] ^= 0xFF


# ---------------------------------------------------------- manifest

def test_manifest_builds_complete_and_ordered():
    m = sc.DSV4Manifest.from_pool(FakePool(seed=7))
    assert len(m) == EXPECTED_RECORDS
    keys = m.keys()
    # Stable canonical ordering: family-major (FAMILY_ORDER), layer-minor.
    order = [(sc.FAMILY_ORDER.index(f), l) for f, l in keys]
    assert order == sorted(order)
    # Identical build order across instances (all ranks iterate identically).
    assert sc.DSV4Manifest.from_pool(FakePool(seed=8)).keys() == keys
    rec = m.get(("c4", 3))
    assert rec.compress_layer_id == 1  # second c4 layer
    assert rec.rows == 6 and rec.row_nbytes == C4_ROW == rec.item_nbytes
    assert rec.nbytes == 6 * C4_ROW
    st = m.get(("c4_state", 1))
    assert st.item_nbytes == st.row_nbytes * 8  # ring_size items


def test_manifest_missing_family_raises():
    with pytest.raises(sc.DSV4ManifestError) as ei:
        sc.DSV4Manifest.from_pool(FakePool(drop_indexer=True))
    assert "manifest_complete" in str(ei.value)
    assert "c4_indexer" in str(ei.value)


def test_manifest_missing_state_pool_raises():
    with pytest.raises(sc.DSV4ManifestError) as ei:
        sc.DSV4Manifest.from_pool(FakePool(drop_state_layer=1))
    assert "manifest_complete" in str(ei.value)


def test_manifest_unified_kv_refused():
    p = FakePool()
    p._unified_kv = True
    with pytest.raises(sc.DSV4ManifestError):
        sc.DSV4Manifest.from_pool(p)


def test_manifest_pool_manifest_drift_raises():
    # PD-manifest cross-check: a pool whose get_*_buf_infos disagrees with
    # its buffers must refuse (probe pattern: ptr+nbytes zip).
    p = FakePool()
    good = p.get_contiguous_buf_infos()
    p.get_contiguous_buf_infos = lambda: (
        [good[0][0] + 1] + good[0][1:], good[1], good[2])
    with pytest.raises(sc.DSV4ManifestError) as ei:
        sc.DSV4Manifest.from_pool(p)
    assert "manifest_complete" in str(ei.value)


# ------------------------------------------------- capture + validate

def test_capture_validate_roundtrip_ok():
    h = [
        sc.capture_hashes(sc.DSV4Manifest.from_pool(FakePool(seed=3)))
        for _ in range(3)
    ]
    v = sc.validate_all(h[0], h[1:])
    assert v.ok is True
    assert v.mismatches == []
    assert v.coverage_counts["records"] == EXPECTED_RECORDS
    assert v.coverage_counts["agreed"] == EXPECTED_RECORDS
    assert v.coverage_counts["mismatched"] == 0
    assert v.coverage_counts["peers"] == 2
    total_hashed = sum(rec["hashed_nbytes"] for rec in h[0].values())
    assert v.coverage_counts["bytes_validated"] == total_hashed
    # per-record accounting: exclusion + hashed partition the buffer exactly
    for rec in h[0].values():
        assert rec["excluded_rows"] == 1
        assert rec["excluded_nbytes"] + rec["hashed_nbytes"] == rec["nbytes"]
        assert 0.0 < rec["coverage"] < 1.0


@pytest.mark.parametrize("family,layer", FAMILY_POINTS)
def test_single_byte_corruption_identified(family, layer):
    a, b = FakePool(seed=3), FakePool(seed=3)
    _flip_byte(_target(b, family, layer), row=1)  # first VALIDATED row
    ha = sc.capture_hashes(sc.DSV4Manifest.from_pool(a))
    hb = sc.capture_hashes(sc.DSV4Manifest.from_pool(b))
    v = sc.validate_all(ha, [hb], peer_names=["rank2"])
    assert v.ok is False
    assert v.mismatches == [(family, layer, "rank2")]  # exact point, exact who
    assert v.coverage_counts["mismatched"] == 1
    assert v.coverage_counts["agreed"] == EXPECTED_RECORDS - 1


@pytest.mark.parametrize("family,layer", FAMILY_POINTS)
def test_page0_corruption_excluded(family, layer):
    a, b = FakePool(seed=3), FakePool(seed=3)
    _flip_byte(_target(b, family, layer), row=0)  # page/slot 0: excluded
    ha = sc.capture_hashes(sc.DSV4Manifest.from_pool(a))
    hb = sc.capture_hashes(sc.DSV4Manifest.from_pool(b))
    v = sc.validate_all(ha, [hb])
    assert v.ok is True and v.mismatches == []


def test_exclude_page0_false_sees_page0():
    a, b = FakePool(seed=3), FakePool(seed=3)
    _flip_byte(_target(b, "swa", 0), row=0)
    ha = sc.capture_hashes(sc.DSV4Manifest.from_pool(a), exclude_page0=False)
    hb = sc.capture_hashes(sc.DSV4Manifest.from_pool(b), exclude_page0=False)
    v = sc.validate_all(ha, [hb])
    assert v.ok is False and v.mismatches == [("swa", 0, "peer0")]
    assert all(rec["excluded_rows"] == 0 for rec in ha.values())


def test_validate_all_three_peers_one_divergent():
    pools = [FakePool(seed=5) for _ in range(4)]
    _flip_byte(_target(pools[2], "c128", 2), row=3)
    hashes = [sc.capture_hashes(sc.DSV4Manifest.from_pool(p)) for p in pools]
    v = sc.validate_all(
        hashes[0], hashes[1:], peer_names=["rank1", "rank2", "spare"]
    )
    assert v.ok is False
    assert v.mismatches == [("c128", 2, "rank2")]  # the ONE divergent party
    assert v.coverage_counts["peers"] == 3


def test_validate_missing_record_on_peer_is_mismatch():
    h = [
        sc.capture_hashes(sc.DSV4Manifest.from_pool(FakePool(seed=1)))
        for _ in range(2)
    ]
    del h[1][("c4_state", 1)]
    v = sc.validate_all(h[0], [h[1]], peer_names=["spare"])
    assert v.ok is False
    assert ("c4_state", 1, "spare") in v.mismatches


def test_validate_zero_peers_fails_closed():
    h = sc.capture_hashes(sc.DSV4Manifest.from_pool(FakePool(seed=1)))
    v = sc.validate_all(h, [])
    assert v.ok is False  # nothing validated is a park, not a pass
    assert v.coverage_counts["peers"] == 0


# ------------------------------------------------------------ ship_all

class FakeComm:
    """Minimal duck-typed comm: records every broadcast call."""

    def __init__(self):
        self.calls = []

    def broadcast(self, tensor, src):
        self.calls.append((tensor.data_ptr(), tensor.nbytes, src))


def test_ship_all_counters_order_and_src():
    m = sc.DSV4Manifest.from_pool(FakePool(seed=2))
    comm = FakeComm()
    stats = sc.ship_all(m, comm, src_rank=2)
    assert len(comm.calls) == len(m) == stats["records"] == EXPECTED_RECORDS
    assert all(src == 2 for _p, _n, src in comm.calls)
    # every record shipped once, in manifest order, whole buffers
    assert [p for p, _n, _s in comm.calls] == [r.device_ptr for r in m]
    assert stats["bytes_shipped"] == sum(r.nbytes for r in m)
    assert stats["bytes_shipped"] == sum(n for _p, n, _s in comm.calls)
    pf = stats["per_family"]
    assert pf["swa"]["records"] == 5 and pf["c128"]["records"] == 1
    assert sum(f["records"] for f in pf.values()) == EXPECTED_RECORDS
    assert sum(f["nbytes"] for f in pf.values()) == stats["bytes_shipped"]


# --------------------------------------------------------- RingJournal

def _ring_bufs(seed=11):
    gen = torch.Generator().manual_seed(seed)
    return {
        "c4_state": _bf16((40, C4_STATE_DIM), gen),
        "c4_indexer_state": _bf16((40, C4_STATE_DIM), gen),
    }


def test_ring_journal_snapshot_restore_roundtrip():
    bufs = _ring_bufs()
    orig = {k: v.clone() for k, v in bufs.items()}
    j = sc.RingJournal(bufs, max_rows=8)
    assert j.pending_epoch is None
    rows = torch.tensor([3, 5, 7])
    j.snapshot({"c4_state": rows, "c4_indexer_state": [1, 2]}, epoch=11)
    assert j.pending_epoch == 11
    bufs["c4_state"][rows] = 0  # the step's overwrite
    bufs["c4_indexer_state"][1:3] = 0
    assert not torch.equal(bufs["c4_state"], orig["c4_state"])
    assert j.restore() == 11
    for k in bufs:
        assert torch.equal(bufs[k], orig[k])
    assert j.pending_epoch is None


def test_ring_journal_depth_one_replaces():
    bufs = _ring_bufs()
    orig = {k: v.clone() for k, v in bufs.items()}
    j = sc.RingJournal(bufs, max_rows=8)
    j.snapshot({"c4_state": [1, 2]}, epoch=1)
    j.snapshot({"c4_state": [4, 5]}, epoch=2)  # depth ONE: replaces epoch 1
    assert j.pending_epoch == 2
    bufs["c4_state"][1] = 0  # epoch-1 row: NOT journaled any more
    bufs["c4_state"][4] = 0  # epoch-2 row: journaled
    assert j.restore() == 2
    assert torch.equal(bufs["c4_state"][4], orig["c4_state"][4])  # restored
    assert not torch.equal(bufs["c4_state"][1], orig["c4_state"][1])  # gone


def test_ring_journal_restore_without_snapshot_raises():
    j = sc.RingJournal(_ring_bufs(), max_rows=4)
    with pytest.raises(RuntimeError):
        j.restore()
    j.snapshot({"c4_state": [1]}, epoch=3)
    assert j.restore() == 3
    with pytest.raises(RuntimeError):  # one-shot per snapshot
        j.restore()


def test_ring_journal_overflow_raises():
    j = sc.RingJournal(_ring_bufs(), max_rows=2)
    with pytest.raises(ValueError):
        j.snapshot({"c4_state": [1, 2, 3]}, epoch=1)


def test_ring_journal_unknown_key_raises():
    j = sc.RingJournal(_ring_bufs(), max_rows=2)
    with pytest.raises(KeyError):
        j.snapshot({"nope": [1]}, epoch=1)


def test_ring_journal_duplicate_rows_raise():
    j = sc.RingJournal(_ring_bufs(), max_rows=4)
    with pytest.raises(ValueError):
        j.snapshot({"c4_state": [2, 2]}, epoch=1)


# ------------------------------------------------- host adoption snapshot

class FakeReq:
    def __init__(self, rid, idx, origin, out):
        self.rid = rid
        self.req_pool_idx = idx
        self.origin_input_ids = origin
        self.output_ids = out


class FakeAlloc:
    def __init__(self, mapping):
        self._pool = SimpleNamespace(
            full_to_swa_index_mapping=mapping, num_req_slots=9
        )

    def backup_state(self):
        return [torch.tensor([1, 2, 3]), {"free": torch.tensor([4, 5])}]

    def get_kvcache(self):
        return self._pool


def _fake_sched():
    rt = torch.arange(4 * 16, dtype=torch.int64).reshape(4, 16)
    mapping = torch.arange(32, dtype=torch.int64)
    return SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            req_to_token=rt,
            free_slots=[5, 3, 7, 4, 6, 8],
        ),
        running_batch=SimpleNamespace(
            reqs=[
                FakeReq("req-b", 2, [10, 11, 12], [7]),
                FakeReq("req-a", 1, [1, 2], [5, 6, 8]),
            ]
        ),
        token_to_kv_pool_allocator=FakeAlloc(mapping),
    ), rt, mapping


def test_host_adoption_snapshot_shape():
    sched, rt, mapping = _fake_sched()
    snap = sc.host_adoption_snapshot(sched, commit_epoch=42)
    assert snap["commit_epoch"] == 42
    assert [r["rid"] for r in snap["reqs"]] == \
        ["req-b", "req-a"]  # live batch order, NEVER sorted
    ra = snap["reqs"][1]
    assert ra["req_pool_idx"] == 1 and ra["seq_len"] == 5
    assert ra["kv_len"] == 4
    assert ra["committed"] == (42, 5)
    assert torch.equal(ra["req_to_token_rows"], rt[1, :4])
    rb = snap["reqs"][0]
    assert rb["seq_len"] == 4 and rb["kv_len"] == 3
    assert snap["req_free_slots"] == [5, 3, 7, 4, 6, 8]
    assert snap["num_req_slots"] == 9
    assert torch.equal(snap["full_to_swa_index_mapping"], mapping)
    # picklable for the control-plane transfer. Pickle is safe here: the
    # snapshot moves ONLY between this launch's own rank processes over the
    # coordinator TCPStore (trusted intra-cluster peers);
    # nothing user-supplied is ever unpickled.
    blob = pickle.dumps(snap)
    back = pickle.loads(blob)
    assert back["reqs"][0]["committed"] == (42, 4)
    # snapshots are COPIES: mutating live state must not alias
    mapping[0] = 999
    rt[1, 0] = 999
    assert snap["full_to_swa_index_mapping"][0] == 0
    assert snap["reqs"][1]["req_to_token_rows"][0] == 16
    st = snap["allocator_state"]
    assert torch.equal(st[0], torch.tensor([1, 2, 3]))
    assert torch.equal(st[1]["free"], torch.tensor([4, 5]))


def test_host_adoption_snapshot_batch_param_and_none_idx():
    sched, _rt, _m = _fake_sched()
    batch = SimpleNamespace(
        reqs=[FakeReq("req-c", 3, [9], []), FakeReq("req-d", None, [9], [])]
    )
    snap = sc.host_adoption_snapshot(sched, commit_epoch=7, batch=batch)
    rids = [r["rid"] for r in snap["reqs"]]
    # batch rows first, then running_batch, live order;
    # req-d: no pool idx -> skipped
    assert rids == ["req-c", "req-b", "req-a"]


def test_host_adoption_snapshot_preserves_live_batch_order():
    """regression gate: rec order IS the leader's live batch order
    (insertion order), NEVER sorted — the spare adopts it verbatim, the
    follower lockstep asserts rid order per step, and slot draws are
    positional. rids chosen so sorted() would visibly reorder them."""
    sched, _rt, _m = _fake_sched()
    sched.running_batch = SimpleNamespace(reqs=[
        FakeReq("zz-first", 1, [1, 2], [5]),
        FakeReq("aa-second", 2, [1, 2], [5]),
        FakeReq("mm-third", 3, [1, 2], [5]),
    ])
    snap = sc.host_adoption_snapshot(sched, commit_epoch=1)
    assert [r["rid"] for r in snap["reqs"]] == \
        ["zz-first", "aa-second", "mm-third"]


def test_host_adoption_snapshot_requires_backup_state():
    sched, _rt, _m = _fake_sched()
    sched.token_to_kv_pool_allocator = SimpleNamespace()  # no backup_state
    with pytest.raises(AttributeError):  # fail-closed: incomplete adoption set
        sc.host_adoption_snapshot(sched, commit_epoch=1)


def test_host_adoption_snapshot_kv_bookkeeping_mismatch_raises():
    sched, _rt, _m = _fake_sched()
    bad = FakeReq("req-x", 3, [1, 2, 3], [9, 9])
    bad.kv_committed_len = 5  # correct committed value is 3 + 2 - 1 = 4
    sched.running_batch = SimpleNamespace(reqs=[bad])
    with pytest.raises(ValueError, match="kv_committed_len"):
        sc.host_adoption_snapshot(sched, commit_epoch=3)


def test_host_adoption_snapshot_honors_req_bookkeeping():
    sched, rt, _m = _fake_sched()
    r = FakeReq("req-y", 2, [1, 2, 3, 4], [8])
    r.kv_committed_len = 4  # prompt 4 + outputs 1 - 1
    sched.running_batch = SimpleNamespace(reqs=[r])
    snap = sc.host_adoption_snapshot(sched, commit_epoch=9)
    rec = snap["reqs"][0]
    assert rec["kv_len"] == 4 and rec["seq_len"] == 5
    assert torch.equal(rec["req_to_token_rows"], rt[2, :4])


def test_validate_all_metadata_mismatch_fails():
    man = sc.DSV4Manifest.from_pool(FakePool(seed=11))
    ha = sc.capture_hashes(man)
    hb = sc.capture_hashes(man)
    key = next(iter(hb))
    hb[key] = dict(hb[key], dtype="torch.float32")
    v = sc.validate_all(ha, [hb], peer_names=["spare"])
    assert not v.ok
    assert (key[0], key[1], "spare") in v.mismatches
    hc = sc.capture_hashes(man)
    hc[key] = dict(hc[key], nbytes=hc[key]["nbytes"] + 1)
    v2 = sc.validate_all(ha, [hc], peer_names=["spare"])
    assert not v2.ok
