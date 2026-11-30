"""CPU tests for lever B of the overhead work: the rows a decode step can
write are derived from the batch before the forward, the old bytes are gathered once per record, and the store taps
pass through. Properties tested:
- the row derivation matches the pool's OWN location arithmetic (CompressStatePool translation functions);
- on a simulated multi-rank decode run whose writes follow the store semantics (paged writes at the token's page,
  non-boundary compressed writes at the dummy location 0, ring writes at the planner's location), the parity kept
  from the fast deltas equals the parity recomputed from the pools, and equals the parity kept by the taps;
- a superset row set is exact (unwritten rows give zero delta), the undo restores a torn step exactly;
- duplicate dummy rows fold exactly once; the shadow check accepts the fast items and catches a missed write.
"""
import importlib.util
import os
import types

import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(os.environ["E39_RT"], "sglang", "srt", "mem_cache", "dsv4_parity.py")
_spec = importlib.util.spec_from_file_location("dsv4_parity_fast_under_test", _PATH)
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)

P = 8        # full page (tokens per page); the compressed families keep one compressed page per full page
S = 4        # sliding-window page
RING4 = 2    # ring of the c4 state families (8 in the model)
RING128 = 4  # ring of the c128 state family (128 in the model)
SLOTS = 6    # request slots (slot 0 reserved)
FULL_PAGES = 12
SWA_PAGES = 10
FAMS = ["swa", "c4", "c4_indexer", "c128", "c4_state", "c4_indexer_state", "c128_state"]
SHAPES = [(SWA_PAGES, 24), (FULL_PAGES, 16), (FULL_PAGES, 8), (FULL_PAGES, 16),
          (SWA_PAGES * RING4, 8), (SWA_PAGES * RING4, 8), (SLOTS * RING128, 16)]
G = 4


def _pool_translate():
    from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool as C

    swa = types.SimpleNamespace(swa_page_size=S, ring_size=RING4)
    req = types.SimpleNamespace(ring_size=RING128)
    return (lambda swa_loc: C.translate_from_swa_loc_to_state_loc(swa, swa_loc),
            lambda r, pos: C.translate_from_req_position_to_state_loc(req, r, pos))


class _Rank:
    """One data-parallel rank: its pools, its requests (private pages), its full-to-swa mapping."""

    def __init__(self, seed, n_req):
        self.g = torch.Generator().manual_seed(seed)
        self.recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=self.g) for s in SHAPES]
        self.full_to_swa = torch.full((FULL_PAGES * P,), -1, dtype=torch.int64)
        full_pages = torch.randperm(FULL_PAGES - 1, generator=self.g)[: 2 * n_req] + 1  # page 0 is reserved
        swa_pages = torch.randperm(SWA_PAGES - 1, generator=self.g)[: 2 * n_req] + 1
        self.reqs = []
        for i in range(n_req):
            fp = [int(full_pages[2 * i]), int(full_pages[2 * i + 1])]
            sp = [int(swa_pages[2 * i]), int(swa_pages[2 * i + 1])]
            for k in range(2 * P):  # the request's first two full pages, mapped onto its two swa pages
                self.full_to_swa[fp[k // P] * P + k % P] = sp[(k // S) % 2] * S + k % S
            self.reqs.append({"slot": i + 1, "full": fp, "pos": int(torch.randint(0, P, (1,), generator=self.g))})

    def batch(self):
        loc = torch.tensor([r["full"][r["pos"] // P] * P + r["pos"] % P for r in self.reqs], dtype=torch.int64)
        req = torch.tensor([r["slot"] for r in self.reqs], dtype=torch.int64)
        pos = torch.tensor([r["pos"] for r in self.reqs], dtype=torch.int64)
        return loc, req, pos

    def writes(self, swa_state, req_state):
        """The rows ONE decode step writes, per record, following the store semantics."""
        loc, req, pos = self.batch()
        swa_loc = self.full_to_swa[loc]
        boundary = (pos % 4) == 3
        comp_row = torch.where(boundary, loc // P, torch.zeros_like(loc))  # non-boundary: location 0, dummy row
        return [swa_loc // S, comp_row, comp_row, torch.where(pos % 8 == 7, loc // P, torch.zeros_like(loc)),
                swa_state(swa_loc), swa_state(swa_loc), req_state(req, pos)]

    def apply(self, rows_per_rec, tapes=()):
        for rec, rows in enumerate(rows_per_rec):
            for t in tapes:
                t.before(rec, rows)
            for r in sorted(set(rows.tolist())):
                self.recs[rec][r] = torch.randint(0, 256, (SHAPES[rec][1],), dtype=torch.uint8, generator=self.g)
            for t in tapes:
                t.after()

    def advance(self):
        for r in self.reqs:
            r["pos"] = min(r["pos"] + 1, 2 * P - 1)


def _fast_rows(rank):
    loc, req, pos = rank.batch()
    spec = {"swa": ("swa_page", 1), "c4": ("full_page", 1), "c4_indexer": ("full_page", 1),
            "c128": ("full_page", 1), "c4_state": ("ring_swa", RING4), "c4_indexer_state": ("ring_swa", RING4),
            "c128_state": ("ring_req", RING128)}
    out = []
    for fam in FAMS:
        group, ring = spec[fam]
        assert dp.FAMILY_ROW_GROUP[fam] == group
        out.append(dp.decode_rows(group=group, out_cache_loc=loc, req_pool_indices=req, positions=pos,
                                  full_to_swa=rank.full_to_swa, page_size=P, swa_page_size=S, ring=ring))
    return out


def _protected_equal(a, b):
    for j, fam in enumerate(FAMS):
        k = dp.dummy_row_count(fam, RING128)
        if not torch.equal(a[j][k:], b[j][k:]):
            return False
    return True


def test_decode_rows_match_the_pool_translation():
    swa_state, req_state = _pool_translate()
    rank = _Rank(3, 4)
    loc, req, pos = rank.batch()
    swa_loc = rank.full_to_swa[loc]
    got = _fast_rows(rank)
    assert torch.equal(got[0], swa_loc // S)
    assert torch.equal(got[1], loc // P)
    assert torch.equal(got[4], swa_state(swa_loc)) and torch.equal(got[5], swa_state(swa_loc))
    assert torch.equal(got[6], req_state(req, pos))
    # a location without a sliding-window slot maps to the excluded dummy row, never to a negative index
    rank.full_to_swa[loc[0]] = -1
    got = _fast_rows(rank)
    assert int(got[0][0]) == 0 and int(got[4][0]) == 0


def test_fast_parity_equals_recomputed_and_tapped_parity_over_a_decode_run():
    swa_state, req_state = _pool_translate()
    ranks = [_Rank(100 + r, 3 + (r % 2)) for r in range(G)]
    fast_store = dp.ParityStore(SHAPES)
    tap_store = dp.ParityStore(SHAPES)
    fast_store.images = dp.parity_of([rk.recs for rk in ranks], FAMS, c128_ring=RING128)
    tap_store.images = [t.clone() for t in fast_store.images]
    for epoch in range(1, 3 * P):
        fast_blobs, tap_blobs = [], []
        for rk in ranks:
            fast = dp.StepTape(rk.recs, FAMS, c128_ring=RING128)
            fast.shadow = dp.StepTape(rk.recs, FAMS, c128_ring=RING128)
            fast.begin_fast(epoch, _fast_rows(rk))
            rk.apply(rk.writes(swa_state, req_state), tapes=[fast.shadow])  # the taps feed only the shadow
            fast.finish_fast()
            assert dp.shadow_check(fast.deltas, fast.shadow.deltas, FAMS, c128_ring=RING128) is None
            fast_blobs.append(dp.pack_deltas(fast.deltas, merge=False))
            tap_blobs.append(dp.pack_deltas(fast.shadow.deltas))
            rk.advance()
        for store, blobs in ((fast_store, fast_blobs), (tap_store, tap_blobs)):
            store.stage(epoch, blobs)
            store.commit(epoch)
        truth = dp.parity_of([rk.recs for rk in ranks], FAMS, c128_ring=RING128)
        assert _protected_equal(fast_store.images, truth), epoch
        assert _protected_equal(tap_store.images, truth), epoch


def test_superset_rows_are_exact_and_the_undo_restores_a_torn_step():
    swa_state, req_state = _pool_translate()
    rank = _Rank(7, 4)
    before = [t.clone() for t in rank.recs]
    tape = dp.StepTape(rank.recs, FAMS, c128_ring=RING128)
    rows = _fast_rows(rank)
    extra = [torch.cat([r, torch.tensor([1, 2], dtype=torch.int64)]) for r in rows]  # unwritten rows added
    tape.begin_fast(1, extra)
    written = rank.writes(swa_state, req_state)
    rank.apply([w[:1] for w in written])  # a torn forward: only the first request's rows were written
    assert tape.settle(0) == "restored"
    assert _protected_equal(rank.recs, before)  # the dummy rows (non-boundary writes at location 0) are excluded
    # the committed case: a full step, then settle to the same epoch keeps the bytes
    tape.begin_fast(1, extra)
    rank.apply(written)
    tape.finish_fast()
    after = [t.clone() for t in rank.recs]
    for rec, rows_r, delta in tape.deltas:
        untouched = ~torch.isin(rows_r, written[rec])
        assert not delta[untouched].any()  # an unwritten row of the superset has a zero delta
    assert tape.settle(1) == "kept_committed"
    assert all(torch.equal(a, b) for a, b in zip(rank.recs, after))


def test_duplicate_dummy_rows_fold_exactly_once_and_idle_steps_are_empty():
    recs = [torch.zeros(5, 8, dtype=torch.uint8)]
    tape = dp.StepTape(recs, ["c4"])
    tape.begin_fast(1, [torch.tensor([0, 3, 0], dtype=torch.int64)])  # two requests at the dummy row
    recs[0][0] = 9
    recs[0][3] = 5
    tape.finish_fast()
    store = dp.ParityStore([(5, 8)])
    store.stage(1, [dp.pack_deltas(tape.deltas, merge=False)])
    store.commit(1)
    assert int(store.images[0][3, 0]) == 5 and int(store.images[0][0, 0]) == 9  # applied once, not cancelled
    tape.clear()
    tape.begin_fast(2, [None])  # an idle step: no rows, no undo, an empty blob
    tape.finish_fast()
    assert tape.undo == [] and tape.deltas == []
    assert dp.unpack_deltas(dp.pack_deltas(tape.deltas, merge=False)) == []


def test_shadow_check_catches_a_missed_write_and_a_wrong_delta():
    recs = [torch.zeros(6, 4, dtype=torch.uint8)]
    tape = dp.StepTape(recs, ["swa"])
    tape.shadow = dp.StepTape(recs, ["swa"])
    tape.begin_fast(1, [torch.tensor([2], dtype=torch.int64)])
    tape.shadow.before(0, torch.tensor([2, 4]))
    recs[0][2] = 1
    recs[0][4] = 1  # row 4 is written but is not a fast row
    tape.shadow.after()
    tape.finish_fast()
    bad = dp.shadow_check(tape.deltas, tape.shadow.deltas, ["swa"])
    assert bad is not None and bad[1] == 4 and "outside" in bad[2]
    wrong = [(0, torch.tensor([2, 4]), torch.zeros(2, 4, dtype=torch.uint8))]
    bad = dp.shadow_check(wrong, tape.shadow.deltas, ["swa"])
    assert bad is not None and "differs" in bad[2]


def test_installed_taps_pass_through_on_fast_steps_and_feed_the_shadow():
    recs = [torch.zeros(6, 4, dtype=torch.uint8), torch.zeros(6, 2, dtype=torch.uint8),
            torch.zeros(6, 2, dtype=torch.uint8)]

    class _Rec:
        def __init__(self, family, cid, tensor):
            self.family, self.compress_layer_id, self.tensor = family, cid, tensor
            self.device_ptr = tensor.data_ptr()

    class _Sub:
        def __init__(self, page_size):
            self.page_size = page_size

    class _Pool:
        def __init__(self):
            self.swa_kv_pool, self.c4_indexer_kv_pool = _Sub(4), _Sub(2)
            self.layer_mapping = {0: (4, 0, _Sub(2))}

        def _swa_local_layer_id(self, layer_id):
            return 0

        def set_swa_key_buffer_radix_fused_norm_rope(self, layer_id, swa_loc, cache):
            for s in swa_loc.tolist():
                recs[0][s // 4, s % 4] += 1

    manifest = [_Rec("swa", 0, recs[0]), _Rec("c4", 0, recs[1]), _Rec("c4_indexer", 0, recs[2])]
    tape = dp.StepTape(recs, ["swa", "c4", "c4_indexer"])
    pool = _Pool()
    dp.install_pool_taps(pool, tape, manifest)
    tape.begin_fast(1, [torch.tensor([1], dtype=torch.int64), None, None])
    pool.set_swa_key_buffer_radix_fused_norm_rope(0, torch.tensor([5]), None)
    assert tape._open == [] and len(tape.undo) == 1  # the tap recorded nothing on the main tape
    tape.finish_fast()
    assert [(r, rows.tolist()) for r, rows, _ in tape.deltas] == [(0, [1])]
    tape.clear()
    tape.shadow = dp.StepTape(recs, ["swa", "c4", "c4_indexer"])
    tape.begin_fast(2, [torch.tensor([1], dtype=torch.int64), None, None])
    pool.set_swa_key_buffer_radix_fused_norm_rope(0, torch.tensor([6]), None)
    assert [(r, rows.tolist()) for r, rows, _ in tape.shadow.deltas] == [(0, [1])]
    tape.finish_fast()
    assert dp.shadow_check(tape.deltas, tape.shadow.deltas, ["swa", "c4", "c4_indexer"]) is None
    tape.clear()
    tape.begin(3)  # a slow step: the taps record on the main tape as before
    pool.set_swa_key_buffer_radix_fused_norm_rope(0, torch.tensor([9]), None)
    assert [(r, rows.tolist()) for r, rows, _ in tape.deltas] == [(0, [2])]


def test_begin_fast_rejects_a_wrong_record_count():
    tape = dp.StepTape([torch.zeros(3, 2, dtype=torch.uint8)], ["swa"])
    with pytest.raises(ValueError):
        tape.begin_fast(1, [None, None])
