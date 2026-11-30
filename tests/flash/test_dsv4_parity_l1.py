"""the segment gather kernel (mem_cache/dsv4_parity_l1.py) against the per-record index_select
loop it replaces. Run under TRITON_INTERPRET=1 (set below before triton is imported) on the CPU."""
import importlib.util
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.environ["E39_RT"], "sglang/srt/mem_cache/dsv4_parity_l1.py")


def _mod():
    spec = importlib.util.spec_from_file_location("dsv4_parity_l1_t", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L1 = _mod()


def _records(width, rows=(37, 50, 41), seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (r, width), generator=g, dtype=torch.uint8) for r in rows]


@pytest.mark.parametrize("width", [64, 36, 13, 1024])
@pytest.mark.parametrize("triton", [True, False])
def test_gather_equals_the_index_select_loop(width, triton, monkeypatch):
    if not triton:
        monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_TORCH_GATHER", "1")
    recs = _records(width)
    seg = L1.SegmentGather(recs)
    assert seg.triton == triton
    rows = torch.tensor([0, 36, 5, 5, 20, 1], dtype=torch.int64)  # repeats allowed, row 0 (dummy) allowed
    out = torch.empty((3, rows.numel(), width), dtype=torch.uint8)
    seg.gather(rows, out)
    for i, r in enumerate(recs):
        assert torch.equal(out[i], r.index_select(0, rows))
    old = torch.randint(0, 256, out.shape, dtype=torch.uint8)
    x = torch.empty_like(out)
    seg.gather_xor(rows, old, x)
    for i, r in enumerate(recs):
        assert torch.equal(x[i], torch.bitwise_xor(r.index_select(0, rows), old[i]))


def test_xor_in_place_on_old():
    """finish_fast writes old XOR new into a fresh buffer; gather_xor with out distinct from old."""
    recs = _records(64)
    seg = L1.SegmentGather(recs)
    rows = torch.tensor([3, 9], dtype=torch.int64)
    old = torch.empty((3, 2, 64), dtype=torch.uint8)
    seg.gather(rows, old)
    new = torch.empty_like(old)
    for r in recs:
        r[3] ^= 0xFF  # the forward writes row 3 of every record
    seg.gather_xor(rows, old, new)
    for i in range(3):
        assert torch.equal(new[i, 0], torch.full((64,), 0xFF, dtype=torch.uint8))
        assert torch.equal(new[i, 1], torch.zeros(64, dtype=torch.uint8))


def test_row_outside_a_record_is_counted_and_not_read():
    recs = _records(64, rows=(10, 30))
    seg = L1.SegmentGather(recs)
    err = L1.error_counter(torch.device("cpu"))
    before = int(err.item())
    rows = torch.tensor([2, 15], dtype=torch.int64)  # row 15 is outside record 0 (10 rows), inside record 1
    out = torch.full((2, 2, 64), 7, dtype=torch.uint8)
    seg.gather(rows, out)
    assert int(err.item()) - before == 1
    assert torch.equal(out[0, 1], torch.zeros(64, dtype=torch.uint8))
    assert torch.equal(out[1, 1], recs[1][15])


def test_check_detects_a_moved_record():
    recs = _records(64)
    seg = L1.SegmentGather(recs)
    seg.check()
    seg._recs[1] = recs[1].clone()
    with pytest.raises(RuntimeError):
        seg.check()


def test_refuses_mixed_widths_and_strided_views():
    with pytest.raises(ValueError):
        L1.SegmentGather([torch.zeros(4, 64, dtype=torch.uint8), torch.zeros(4, 32, dtype=torch.uint8)])
    with pytest.raises(ValueError):
        L1.SegmentGather([torch.zeros(4, 128, dtype=torch.uint8)[:, :64]])


def test_empty_rows_and_shape_checks():
    seg = L1.SegmentGather(_records(64))
    seg.gather(torch.empty(0, dtype=torch.int64), torch.empty((3, 0, 64), dtype=torch.uint8))
    with pytest.raises(ValueError):
        seg.gather(torch.tensor([1]), torch.empty((2, 1, 64), dtype=torch.uint8))
