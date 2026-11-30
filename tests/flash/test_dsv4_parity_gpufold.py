"""CPU tests for lever C of the overhead work: the fold on the keeper's
device with an atomic XOR scatter, fed segment blocks (buffer-level rows) whose headers are built on the sender's
host. The Triton kernel runs under the Triton CPU interpreter (TRITON_INTERPRET=1, set before the kernel is built);
the torch fallback is checked against the same reference. Run this file in its own pytest process.
"""
import importlib.util
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MC = os.path.join(os.environ["E39_RT"], "sglang", "srt", "mem_cache")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dsv4_parity_gpufold_under_test", os.path.join(_MC, "dsv4_parity.py"))
gpu = _load("dsv4_parity_gpu_under_test", os.path.join(_MC, "dsv4_parity_gpu.py"))
fast = _load("test_dsv4_parity_fast_helpers", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_dsv4_parity_fast.py"))


def _reference(buf, idx, data):
    out = buf.clone()
    for r in range(idx.numel()):
        out[int(idx[r])] ^= data[r]
    return out


@pytest.mark.parametrize("width", [16, 12, 584 + 8, 7])
def test_xor_scatter_composes_repeated_rows(width, monkeypatch):
    g = torch.Generator().manual_seed(width)
    buf = torch.randint(0, 256, (9, width), dtype=torch.uint8, generator=g)
    idx = torch.tensor([3, 5, 3, 0, 8, 3], dtype=torch.int64)  # row 3 three times
    data = torch.randint(0, 256, (6, width), dtype=torch.uint8, generator=g)
    want = _reference(buf, idx, data)
    got = buf.clone()
    gpu.xor_scatter_(got, idx, data)  # the Triton kernel under the interpreter (or the fallback for width 7)
    assert torch.equal(got, want)
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_TORCH_FOLD", "1")
    got2 = buf.clone()
    gpu.xor_scatter_(got2, idx, data)
    assert torch.equal(got2, want)
    gpu.xor_scatter_(got2, idx[:0], data[:0])  # empty is a no-op
    assert torch.equal(got2, want)
    with pytest.raises(ValueError):
        gpu.xor_scatter_(got2, idx, data[:, :-1] if width > 1 else data)


def test_kernel_skips_and_counts_a_row_outside_the_buffer(monkeypatch):
    monkeypatch.delenv("GHOSTSERVE_DSV4_PARITY_TORCH_FOLD", raising=False)
    buf = torch.zeros(4, 16, dtype=torch.uint8)
    before = gpu.error_counter("cpu").clone()
    gpu.xor_scatter_(buf, torch.tensor([1, 9], dtype=torch.int64), torch.ones(2, 16, dtype=torch.uint8))
    assert int(buf[1, 0]) == 1 and int(buf.sum()) == 16  # row 1 folded, nothing else touched
    assert int(gpu.error_counter("cpu")[0] - before[0]) == 1
    with pytest.raises(IndexError):  # the torch fallback raises instead of counting
        monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_TORCH_FOLD", "1")
        gpu.xor_scatter_(buf, torch.tensor([9], dtype=torch.int64), torch.ones(1, 16, dtype=torch.uint8))


def test_blob_items_with_a_host_header_equal_unpack():
    items = [(-1, torch.tensor([4, 1, 4]), torch.arange(3 * 7, dtype=torch.uint8).view(3, 7)),
             (2, torch.tensor([0]), torch.ones(1, 16, dtype=torch.uint8))]
    blob = dp.pack_deltas(items, merge=False)
    a = dp.blob_items(blob, dp.blob_head(items))
    b = dp.unpack_deltas(blob)
    assert [(r, x.tolist(), d.tolist()) for r, x, d in a] == [(r, x.tolist(), d.tolist()) for r, x, d in b]
    assert dp.blob_head(items) == [(-1, 3, 7), (2, 1, 16)]


def test_device_store_on_segments_equals_host_store_and_recomputed_parity():
    swa_state, req_state = fast._pool_translate()
    ranks = [fast._Rank(200 + r, 2 + r % 3) for r in range(fast.G)]
    shapes = fast.SHAPES
    host = dp.ParityStore(shapes)
    dev = dp.ParityStore(shapes, device="cpu")  # device mode on the CPU: the fold goes through xor_scatter_
    start = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
    host.images = start
    dev.images = start
    groups = {}
    spec = [("swa_page", 1), ("full_page", 1), ("full_page", 1), ("full_page", 1), ("ring_swa", fast.RING4),
            ("ring_swa", fast.RING4), ("ring_req", fast.RING128)]
    for j, key in enumerate(spec):
        groups.setdefault((shapes[j][1],) + key, []).append(j)
    for epoch in range(1, 2 * fast.P + 3):
        host_blobs, dev_blobs, heads = [], [], []
        for rk in ranks:
            tape = dp.StepTape(rk.recs, fast.FAMS, c128_ring=fast.RING128)
            tape.set_segments(list(groups.values()))
            rows = fast._fast_rows(rk)
            memo = {}
            shared = []
            for j, key in enumerate(spec):  # one row tensor object per row group, as the scheduler memoizes
                shared.append(memo.setdefault(key, rows[j]))
            tape.begin_fast(epoch, shared)
            rk.apply(rk.writes(swa_state, req_state))
            tape.finish_fast()
            host_blobs.append(dp.pack_deltas(tape.deltas, merge=False))
            dev_blobs.append(dp.pack_deltas(tape.segment_deltas, merge=False))
            heads.append(dp.blob_head(tape.segment_deltas))
            assert all(r == -1 for r, _x, _d in tape.segment_deltas)
            rk.advance()
        host.stage(epoch, host_blobs)
        host.commit(epoch)
        dev.stage(epoch, dev_blobs, heads=heads)
        dev.commit(epoch)
        truth = dp.parity_of([rk.recs for rk in ranks], fast.FAMS, c128_ring=fast.RING128)
        assert fast._protected_equal(dev.images, truth), epoch
        assert fast._protected_equal(host.images, truth), epoch
    assert dev.epoch == host.epoch and dev.folded_rows == host.folded_rows


def test_device_store_folds_a_slow_merged_blob_and_settles():
    shapes = [(10, 16), (6, 8)]
    dev = dp.ParityStore(shapes, device="cpu")
    host = dp.ParityStore(shapes)
    items = dp.merge_deltas([(0, torch.tensor([2, 7, 2]), torch.randint(0, 256, (3, 16), dtype=torch.uint8)),
                             (1, torch.tensor([5]), torch.full((1, 8), 3, dtype=torch.uint8))])
    blob = dp.pack_deltas(items, merge=False)
    dev.stage(1, [blob], heads=[dp.blob_head(items)])
    host.stage(1, [blob])
    assert dev.settle(1) == "folded_pending" and host.settle(1) == "folded_pending"
    assert dp.first_difference(dev.images, host.images) is None
    dev.stage(2, [blob], heads=[dp.blob_head(items)])
    assert dev.settle(1) == "dropped_next" and dev.epoch == 1


def test_set_segments_rejects_mixed_widths_and_a_non_partition():
    tape = dp.StepTape([torch.zeros(3, 4, dtype=torch.uint8), torch.zeros(3, 8, dtype=torch.uint8)], ["swa", "c4"])
    with pytest.raises(ValueError):
        tape.set_segments([[0, 1]])
    with pytest.raises(ValueError):
        tape.set_segments([[0]])
    tape.set_segments([[0], [1]])
    same = dp.StepTape([torch.zeros(3, 4, dtype=torch.uint8), torch.zeros(3, 4, dtype=torch.uint8)], ["swa", "swa"])
    same.set_segments([[0, 1]])
    rows = torch.tensor([1], dtype=torch.int64)
    with pytest.raises(ValueError):  # two records of one segment given different row tensors
        same.begin_fast(1, [rows, rows.clone()])
    same.clear()
    same.begin_fast(1, [rows, rows])
    assert len(same.undo) == 2
