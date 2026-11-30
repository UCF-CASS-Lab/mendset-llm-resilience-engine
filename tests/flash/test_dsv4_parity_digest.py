# CPU tests for the digest.
# The module is loaded from a FILE PATH (env E39_DIGEST_PATH, default the draft next to this file) so the same tests
# run against the draft and against the installed copy, and never import sglang. Deterministic: fixed keys and seeds.

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time

import pytest
import torch

_RT = os.environ["E39_RT"]
_DEFAULT = os.path.join(_RT, "sglang/srt/mem_cache/dsv4_digest.py")  # the installed module of the tree under test
DIGEST_PATH = os.environ.get("E39_DIGEST_PATH", _DEFAULT)


def _load(path=DIGEST_PATH, name="e39_dsv4_digest_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _load()
P = D.P61
KEYS = ((0x1234_5678_9ABC_DEF % P, 0x0FED_CBA9_8765_4321 % P), (987_654_321_987_654_321 % P, 3_141_592_653_589_793))
KEYS_HIGH = ((P - 1, P - 2), (P - 3, P - 5))  # keys near p - 1: the largest limbs every multiply sees
RING = 4  # a small c128 ring so c128_state records stay small (dummy rows 0..3)


def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _records(seed=0, shapes=((12, 16), (9, 8), (10, 36), (7, 16)), fams=("c4", "swa", "c128_state", "c4")):
    g = _gen(seed)
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in shapes]
    return recs, list(fams)


def _rows_bytes(rec):
    return [bytes(rec[i].numpy().tobytes()) for i in range(rec.shape[0])]


def _ref_all(recs, fams, keys):
    return torch.tensor(
        [list(D.ref_record_digest(_rows_bytes(r), D.dummy_row_count(f, RING), keys)) for r, f in zip(recs, fams)],
        dtype=torch.int64)


def _fresh(recs, fams, keys=KEYS, **kw):
    d = D.RecordDigests(recs, fams, keys, c128_ring=RING, **kw)
    d.from_scratch()
    return d


# ------------------------------------------------------------------------------------------------ keys, arithmetic


def test_keys_validated():
    for bad in (((0, 5), (5, 5)), ((5, 5), (5, P)), ((5,), (5, 5)), ((5, 5),)):
        with pytest.raises(ValueError):
            D.check_keys(bad)
    ks = D.draw_keys()
    assert all(2 <= k <= P - 2 for lane in ks for k in lane)
    D.check_keys(((1, P - 1), (1, P - 1)))  # the accepted range is [1, p - 1]


def test_modmul_and_powers_match_bigint():
    g = _gen(1)
    vals = [0, 1, 2, P - 1, P - 2, (1 << 32), (1 << 31) - 1, 1 << 60, (1 << 61) - 2]
    vals += [int(v) % P for v in torch.randint(0, 1 << 62, (40,), generator=g, dtype=torch.int64)]
    a = torch.tensor(vals, dtype=torch.int64).view(-1, 1)
    b = torch.tensor(vals, dtype=torch.int64).view(1, -1)
    got = D._modmul(a, b)
    for i, x in enumerate(vals):
        for j, y in enumerate(vals):
            assert int(got[i, j]) == (x * y) % P
    pw = D.powers(P - 2, 70, "cpu")
    assert [int(v) for v in pw] == [pow(P - 2, t + 1, P) for t in range(70)]


# ------------------------------------------------------------------------------------------------ torch vs reference


def test_torch_equals_pure_python_reference():
    recs, fams = _records(3)
    d = _fresh(recs, fams, use_triton=False)
    assert torch.equal(d.digest(), _ref_all(recs, fams, KEYS))
    # the standalone spare-side function and a tiny chunk size (row-chunk boundaries) give the same values
    assert torch.equal(D.record_digests(recs, fams, KEYS, c128_ring=RING, chunk_elems=7), d.digest())


def test_row_hash_matches_reference():
    g = _gen(4)
    rows = torch.randint(0, 256, (5, 40), dtype=torch.uint8, generator=g)
    pw = torch.stack([D.powers(KEYS[0][0], 10, "cpu"), D.powers(KEYS[1][0], 10, "cpu")])
    h = D.row_hashes(rows, pw, use_triton=False)
    for i in range(5):
        rb = bytes(rows[i].numpy().tobytes())
        assert int(h[i, 0]) == D.ref_row_hash(rb, KEYS[0][0])
        assert int(h[i, 1]) == D.ref_row_hash(rb, KEYS[1][0])


def test_overflow_safety_all_ones_high_keys():
    # every element 0xFFFFFFFF (e + 1 = 2^32, the largest element term input) with keys near p - 1, and a row wide
    # enough (2048 words) that the split sums are exercised well past a single term
    recs = [torch.full((5, 8192), 0xFF, dtype=torch.uint8), torch.full((6, 4), 0xFF, dtype=torch.uint8)]
    fams = ["c4", "swa"]
    d = _fresh(recs, fams, keys=KEYS_HIGH, use_triton=False)
    assert torch.equal(d.digest(), _ref_all(recs, fams, KEYS_HIGH))
    assert int(d.digest().min()) >= 0 and int(d.digest().max()) < P
    # incremental updates with all-ones rows at high keys stay exact
    recs[0][2] = 0
    d.update_rows(0, torch.tensor([2]), recs[0][2:3].clone())
    recs[0][2] = 0xFF
    d.update_rows(0, torch.tensor([2]), recs[0][2:3].clone())
    assert torch.equal(d.digest(), _ref_all(recs, fams, KEYS_HIGH))


def test_accumulator_fold_keeps_value():
    recs, fams = _records(5)
    d = _fresh(recs, fams)
    d.ACC_FOLD_AT = 3  # fold after every few addends
    g = _gen(6)
    for _ in range(30):
        j = int(torch.randint(0, len(recs), (1,), generator=g))
        n = recs[j].shape[0]
        rows = torch.randperm(n, generator=g)[: 1 + int(torch.randint(0, n, (1,), generator=g))]
        new = torch.randint(0, 256, (rows.numel(), recs[j].shape[1]), dtype=torch.uint8, generator=g)
        recs[j][rows] = new
        d.update_rows(j, rows, new)
        assert max(d._adds) < 3  # the counter is reset by the fold
    assert torch.equal(d.digest(), _ref_all(recs, fams, KEYS))


# ------------------------------------------------------------------------------------------------ incremental


def _random_steps(recs, fams, d, seed, steps, segment_pairs=()):
    g = _gen(seed)
    for _ in range(steps):
        j = int(torch.randint(0, len(recs), (1,), generator=g))
        n, w = recs[j].shape
        k = 1 + int(torch.randint(0, n, (1,), generator=g))
        rows = torch.randperm(n, generator=g)[:k]  # unique; includes dummy rows sometimes
        new = recs[j].index_select(0, rows).clone()
        # a superset: some rows unchanged, some changed in one element, some rewritten fully
        for i in range(k):
            mode = int(torch.randint(0, 3, (1,), generator=g))
            if mode == 1:
                c = int(torch.randint(0, w, (1,), generator=g))
                new[i, c] ^= 1 + int(torch.randint(0, 255, (1,), generator=g))
            elif mode == 2:
                new[i] = torch.randint(0, 256, (w,), dtype=torch.uint8, generator=g)
        recs[j].index_copy_(0, rows, new)
        d.update_rows(j, rows, new)
        for recs_in_seg in segment_pairs:
            n = min(recs[r].shape[0] for r in recs_in_seg)
            rows = torch.randperm(n, generator=g)[: 1 + int(torch.randint(0, n, (1,), generator=g))]
            w = recs[recs_in_seg[0]].shape[1]
            blk = torch.randint(0, 256, (len(recs_in_seg), rows.numel(), w), dtype=torch.uint8, generator=g)
            for i, r in enumerate(recs_in_seg):
                recs[r].index_copy_(0, rows, blk[i])
            d.update_segment(list(recs_in_seg), rows, blk)


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_incremental_equals_from_scratch(seed):
    recs, fams = _records(seed)
    d = _fresh(recs, fams)
    for step in range(8):
        _random_steps(recs, fams, d, seed * 100 + step, 5, segment_pairs=[(0, 3)])  # records 0 and 3: width 16
        fresh = _fresh(recs, fams)
        assert torch.equal(d.digest(), fresh.digest()), f"step {step}"
        for j in range(len(recs)):
            assert torch.equal(d.table[j], fresh.table[j])
        assert d.full_check() == []
    assert torch.equal(d.digest(), _ref_all(recs, fams, KEYS))


# ------------------------------------------------------------------------------------------------ detection


def test_every_single_aligned_element_change_detected():
    recs, fams = _records(20, shapes=((5, 12), (6, 8)), fams=("c4", "c128_state"))
    base = _fresh(recs, fams).digest()
    for j, rec in enumerate(recs):
        skip = D.dummy_row_count(fams[j], RING)
        words = rec.view(torch.int32)
        for i in range(rec.shape[0]):
            for t in range(words.shape[1]):
                old = int(words[i, t])
                for new in {old ^ 1, old ^ -0x80000000, ~old, (old + 12345) & 0x7FFFFFFF}:
                    if new == old:
                        continue
                    words[i, t] = new
                    changed = not torch.equal(_fresh(recs, fams).digest(), base)
                    words[i, t] = old
                    if i >= skip:
                        assert changed, (j, i, t)
                    else:
                        assert not changed, ("dummy row counted", j, i, t)


def test_row_swap_shift_and_misplaced_row_detected():
    recs, fams = _records(21)
    base = _fresh(recs, fams).digest()
    r = recs[0]
    # swap of two distinct protected rows
    a, b = 3, 7
    assert not torch.equal(r[a], r[b])
    sw = [x.clone() for x in recs]
    sw[0][[a, b]] = r[[b, a]]
    assert not torch.equal(_fresh(sw, fams).digest()[0], base[0])
    # shift of the protected rows down by one
    sh = [x.clone() for x in recs]
    sh[0][2:] = r[1:-1]
    assert not torch.equal(_fresh(sh, fams).digest()[0], base[0])
    # the right bytes delivered under the wrong row index, through update_rows
    d = _fresh(recs, fams)
    d.update_rows(0, torch.tensor([a]), r[b:b + 1].clone())  # live row a unchanged: the table now lies
    assert not torch.equal(d.digest()[0], base[0])
    assert [int(x) for x in dict(d.audit(0, 1))[0]] == [a]


def test_stale_row_and_stale_granule_detected():
    recs, fams = _records(22, shapes=((10, 128), (6, 16)), fams=("c4", "swa"))
    d = _fresh(recs, fams)
    old = recs[0][4:5].clone()
    recs[0][4] = torch.arange(128, dtype=torch.uint8)  # the live write
    d.update_rows(0, torch.tensor([4]), old)  # a stale copy delivered instead of the new bytes
    assert not torch.equal(d.digest(), _fresh(recs, fams).digest())
    assert [int(x) for x in dict(d.audit(4 % 3, 3))[0]] == [4]
    d = _fresh(recs, fams)
    before = recs[0][6].clone()
    recs[0][6] = 255 - before
    stale = recs[0][6:7].clone()
    stale[0, 64:] = before[64:]
    d.update_rows(0, torch.tensor([6]), stale)
    assert not torch.equal(d.digest(), _fresh(recs, fams).digest())
    assert d.full_check() == [0]


def test_duplicate_rows_refused():
    recs, fams = _records(23)
    d = _fresh(recs, fams)
    before = d.digest().clone()
    with pytest.raises(ValueError, match="duplicate"):
        d.update_rows(0, torch.tensor([3, 5, 3]), recs[0][[3, 5, 3]].clone())
    with pytest.raises(ValueError, match="duplicate"):
        d.update_segment([0, 3], torch.tensor([2, 2]), torch.zeros((2, 2, 16), dtype=torch.uint8))
    with pytest.raises(IndexError):
        d.update_rows(0, torch.tensor([99]), torch.zeros((1, 16), dtype=torch.uint8))
    assert torch.equal(d.digest(), before)  # a refused call changes nothing
    # with the check off a duplicate DOES double-count: the reason the assertion exists (and the audit catches it)
    recs[0][[3]] = 0
    d.update_rows(0, torch.tensor([3, 3]), torch.zeros((2, 16), dtype=torch.uint8), check=False)
    assert not torch.equal(d.digest(), _fresh(recs, fams).digest())


def test_audit_finds_unrecorded_write_and_bin_epochs():
    recs, fams = _records(24)
    d = _fresh(recs, fams)
    Pbins = 4
    for b in range(Pbins):
        assert d.audit(b, Pbins, epoch=10 + b) == []
    assert d.oldest_observation() == 10
    recs[0][5, 3] ^= 0x40  # written without update_rows
    recs[2][6, 0] ^= 0x01  # c128_state record (skip 4 here)
    recs[2][1, 0] ^= 0x01  # a dummy row: never reported
    found = {}
    for b in range(Pbins):
        for j, rows in d.audit(b, Pbins, epoch=20 + b):
            found.setdefault(j, []).extend(int(x) for x in rows)
            assert all(int(x) % Pbins == b for x in rows)
    assert found == {0: [5], 2: [6]}
    assert d.oldest_observation() == 20
    d.audit(0, 8, epoch=30)  # P changed: bins restart, the oldest is unknown until every bin is observed
    assert d.oldest_observation() is None
    with pytest.raises(ValueError):
        d.audit(4, 4)


def test_dummy_rows_excluded():
    recs, fams = _records(25)
    d = _fresh(recs, fams)
    base = d.digest().clone()
    recs[0][0] = 0xAB  # family c4: row 0 is dummy
    recs[2][:RING] = 0xCD  # c128_state: the whole first ring block is dummy
    assert torch.equal(_fresh(recs, fams).digest(), base)
    d.update_rows(2, torch.arange(RING), recs[2][:RING].clone())
    d.update_rows(0, torch.tensor([0, 1]), torch.cat([recs[0][0:1], recs[0][1:2]]).clone())
    assert torch.equal(d.digest(), base)
    assert int(d.table[2][:RING].abs().sum()) == 0 and int(d.table[0][0].abs().sum()) == 0


def test_geometry_and_width_checks():
    recs, fams = _records(26)
    d = _fresh(recs, fams)
    assert d.geometry() == [(12, 16, 1), (9, 8, 1), (10, 36, RING), (7, 16, 1)]
    with pytest.raises(ValueError):
        D.RecordDigests([torch.zeros((4, 6), dtype=torch.uint8)], ["c4"], KEYS)
    with pytest.raises(ValueError):
        d.update_rows(0, torch.tensor([1]), torch.zeros((1, 8), dtype=torch.uint8))
    # a non-uint8 record is viewed as bytes (bf16 [rows, 8] = 16 bytes per row)
    bf = torch.randn((5, 8), generator=_gen(27)).to(torch.bfloat16)
    got = D.record_digests([bf], ["c4"], KEYS)
    want = D.ref_record_digest(_rows_bytes(bf.view(torch.uint8)), 1, KEYS)
    assert [int(x) for x in got[0]] == list(want)


# ------------------------------------------------------------------------------------------------ Triton (interpreter)


_TRITON_SNIPPET = r"""
import os, sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("dg", sys.argv[1]); D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
assert D.triton_usable("cpu"), "triton not usable under the interpreter"
g = torch.Generator(); g.manual_seed(7)
keys = ((D.P61 - 1, D.P61 - 2), (123456789, 987654321))
recs = [torch.randint(0, 256, (9, 1040), dtype=torch.uint8, generator=g), torch.full((5, 8), 255, dtype=torch.uint8)]
fams = ["c4", "swa"]
a = D.record_digests(recs, fams, keys, use_triton=True)
b = D.record_digests(recs, fams, keys, use_triton=False)
assert torch.equal(a, b), (a, b)
ref = [D.ref_record_digest([bytes(r[i].numpy().tobytes()) for i in range(r.shape[0])], 1, keys) for r in recs]
assert [tuple(int(x) for x in row) for row in a] == ref
print("TRITON_OK")
"""


def test_triton_kernel_equals_torch_under_interpreter():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        pytest.skip("triton not installed; the torch path is the reference")
    env = dict(os.environ, TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, "-c", _TRITON_SNIPPET, DIGEST_PATH], env=env, capture_output=True, text=True,
                       timeout=400)
    assert r.returncode == 0 and "TRITON_OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_fallback_when_triton_unusable():
    # on the CPU without the interpreter the fast path must fall back to the torch reference, not raise
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("interpreter set in this process")
    recs, fams = _records(28)
    assert not D.triton_usable("cpu")
    assert torch.equal(D.record_digests(recs, fams, KEYS, c128_ring=RING, use_triton=True),
                       _ref_all(recs, fams, KEYS))


# ------------------------------------------------------------------------------------------------ cost (reported)


def test_from_scratch_cpu_time_4096x1024(capsys):
    rec = torch.randint(0, 256, (4096, 1024), dtype=torch.uint8, generator=_gen(29))
    d = D.RecordDigests([rec], ["c4"], KEYS, use_triton=False)
    t0 = time.perf_counter()
    d.from_scratch()
    ms = (time.perf_counter() - t0) * 1e3
    with capsys.disabled():
        print(f"\n[E39_DIGEST_TEST] from_scratch 4096x1024 bytes cpu_ms={ms:.1f} threads={torch.get_num_threads()}")
    assert d.full_check() == []


# ------------------------------------------------------------------------------------------------ fused whole-pool digest


_FULL_SNIPPET = r"""
import os, sys, importlib.util, torch
spec = importlib.util.spec_from_file_location("dg", sys.argv[1]); D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
P = D.P61
RING = 4
g = torch.Generator(); g.manual_seed(31)

def ref_all(recs, skips, keys):
    return torch.tensor([list(D.ref_record_digest([bytes(r[i].numpy().tobytes()) for i in range(r.shape[0])], s, keys))
                         for r, s in zip(recs, skips)], dtype=torch.int64)

def oracle(recs, fams, keys):
    d = D.RecordDigests(recs, fams, keys, c128_ring=RING, use_triton=False)
    d.from_scratch()
    return d.digest(), d._skip

CONFIGS = [{}, dict(rows=2, block=4, niter=3), dict(rows=4, block=8, niter=2, fold_block=2)]
KEYSETS = [((P - 1, P - 2), (P - 3, P - 5)), ((0x123456789ABCDEF % P, 3), (987654321987654321 % P, P - 1)),
           ((1, 1), (2, P - 1))]

# widths in bytes: 1040 (260 words, not a multiple of the 128-word block nor of 8), 12, 8, 4, 36, 16, 520
shapes = [(9, 1040), (5, 8), (20, 12), (7, 4), (6, 36), (2, 16), (3, 520), (1, 8)]
fams = ["c4", "swa", "c128_state", "c4", "c128_state", "c128_state", "c4", "c4"]
for ks, keys in enumerate(KEYSETS):
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in shapes]
    recs[1].fill_(255)  # all-0xFF elements: e + 1 = 2^32, the largest input
    recs[6].fill_(255)
    want, skips = oracle(recs, fams, keys)
    assert torch.equal(want, ref_all(recs, skips, keys)), "oracle vs big-int reference"
    for cfg in CONFIGS:
        cache = {}
        got = D.full_digest(recs, skips, keys, cache, **cfg)
        assert got.dtype == torch.int64 and tuple(got.shape) == (len(recs), 2)
        assert torch.equal(got, want), (ks, cfg, got, want)
        plan = cache["plan"]
        # cache reuse: same plan, live bytes re-read (a protected row changes, a dummy row changes)
        recs[0][3, 5] ^= 0x5A
        recs[2][1] ^= 0xFF  # c128_state dummy row (skip = RING)
        recs[4][:RING] = 0x77  # every dummy row of a c128_state record
        want2, _ = oracle(recs, fams, keys)
        got2 = D.full_digest(recs, skips, keys, cache, **cfg)
        assert cache["plan"] is plan, "plan rebuilt without a geometry or key change"
        assert torch.equal(got2, want2) and not torch.equal(got2[0], got[0])
        assert torch.equal(got2[2], got[2]) and torch.equal(got2[4], got[4]), "a dummy row changed the digest"
        want = want2

# the high-key all-0xFF worst case on a wide row (2048 words, many column blocks, many items per record)
keys = KEYSETS[0]
recs = [torch.full((13, 8192), 255, dtype=torch.uint8), torch.full((3, 1044), 255, dtype=torch.uint8)]
want, skips = oracle(recs, ["c4", "c4"], keys)
for cfg in CONFIGS:
    assert torch.equal(D.full_digest(recs, skips, keys, None, **cfg), want), cfg

# a plan is rebuilt when the keys change, and the skips are honoured as given (skip beyond the rows: digest 0)
recs = [torch.randint(0, 256, (6, 40), dtype=torch.uint8, generator=g), torch.randint(0, 256, (2, 8), dtype=torch.uint8, generator=g)]
cache = {}
a = D.full_digest(recs, [1, 5], KEYSETS[1], cache)
p1 = cache["plan"]
b = D.full_digest(recs, [1, 5], KEYSETS[2], cache)
assert cache["plan"] is not p1
assert torch.equal(a, ref_all(recs, [1, 2], KEYSETS[1])) and torch.equal(b, ref_all(recs, [1, 2], KEYSETS[2]))
assert [int(x) for x in a[1]] == [0, 0]
c = D.full_digest(recs, [0, 0], KEYSETS[1], cache)  # skip 0: row 0 counted
assert torch.equal(c, ref_all(recs, [0, 0], KEYSETS[1]))
print("FULL_OK")
"""


def test_full_digest_equals_reference_under_interpreter():
    try:
        import triton  # noqa: F401
    except Exception:  # noqa: BLE001
        pytest.skip("triton not installed; the torch path is the reference")
    env = dict(os.environ, TRITON_INTERPRET="1")
    r = subprocess.run([sys.executable, "-c", _FULL_SNIPPET, DIGEST_PATH], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0 and "FULL_OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]


def test_full_digest_torch_fallback_and_constants():
    # outside the interpreter on the CPU full_digest takes the torch reference path
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("interpreter set in this process")
    recs, fams = _records(32)
    d = _fresh(recs, fams, use_triton=False)
    assert torch.equal(D.full_digest(recs, d._skip, KEYS, {}), d.digest())
    assert torch.equal(D.full_digest(recs, d._skip, KEYS_HIGH), _ref_all(recs, fams, KEYS_HIGH))
    # the geometric-series constants G_j * S_j of the plan
    for x in (1, 2, P - 1, KEYS[0][0]):
        for a, b in ((1, 1), (1, 7), (3, 9), (5, 4)):
            assert D._geo(x, a, b) == sum(pow(x, e, P) for e in range(a, b + 1)) % P


def test_digest_slots_three_epochs_and_torn_header(tmp_path):
    # the committed digests: slot = epoch modulo 3, a torn or mismatched header is never read
    dg = _load()
    s = dg.DigestSlots(str(tmp_path / "r3"))
    for e in (40, 41, 42):
        s.write(e, torch.tensor([[e, e + 1], [7, 8]], dtype=torch.int64))
    for e in (40, 41, 42):
        got = s.load(e)
        assert got is not None and got.tolist() == [[e, e + 1], [7, 8]]
    s.write(43, torch.tensor([[1, 2]], dtype=torch.int64))  # overwrites slot of 40
    assert s.load(40) is None and s.load(43).tolist() == [[1, 2]]
    data, hdr = s._paths(41 % 3)
    with open(hdr, "w") as f:
        f.write("41 9999\n")  # a length that does not match the data
    assert s.load(41) is None
    import os as _os

    _os.unlink(hdr)
    assert s.load(41) is None


def test_keys_wire_round_trip():
    dg = _load()
    k = dg.draw_keys()
    assert dg.keys_from_wire(dg.keys_to_wire(k)) == dg.check_keys(k)
