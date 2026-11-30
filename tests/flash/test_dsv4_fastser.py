"""the fast journal serializer (mem_cache/dsv4_fastser.py). Round trips equal torch.save and
torch.load(weights_only=True) on the same data, the old format still loads, and no global can be unpickled."""
import importlib.util
import io
import os
import pickle

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.environ["E39_RT"], "sglang/srt/mem_cache/dsv4_fastser.py")
spec = importlib.util.spec_from_file_location("dsv4_fastser_t", PATH)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


SNAP = {"full_to_swa_index_mapping": torch.arange(131329, dtype=torch.int64), "commit_epoch": 7,
        "reqs": [{"rid": "a", "ids": [1, 2, 3], "t": (1, 2)}], "allocator_state": [[1, 2], (3, 4)],
        "time": 1.2345678901234, "empty": torch.empty((0, 4), dtype=torch.int32), "none": None, "b": b"\x00\x01",
        "bf": torch.tensor([1.5, -2.25], dtype=torch.bfloat16), "flag": True, "neg": -5}


def test_round_trip_equals_torch_save():
    ref = torch.load(io.BytesIO((lambda b: (torch.save(SNAP, b), b.getvalue())[1])(io.BytesIO())), weights_only=True)
    got = F.loads(F.dumps(SNAP))
    assert _same(ref, got) and _same(SNAP, got)


def test_outer_record_with_inner_blob():
    inner = F.dumps(SNAP)
    rec = {"adopt_blob": inner, "stream": {"r1": {"surr_and_decode_ids": list(range(515)), "decoded_text": "x"}},
           "epoch": 9}
    back = F.loads(F.dumps(rec))
    assert back["epoch"] == 9 and back["stream"] == rec["stream"] and _same(F.loads(back["adopt_blob"]), SNAP)


def test_old_format_still_loads():
    b = io.BytesIO()
    torch.save(SNAP, b)
    assert _same(F.loads(b.getvalue()), SNAP)


def test_no_global_is_unpickled():
    class Evil:
        def __reduce__(self):
            return (os.system, ("true",))

    blob = F.MAGIC + pickle.dumps({"x": Evil()}, protocol=5)
    with pytest.raises(pickle.UnpicklingError):
        F.loads(blob)
    with pytest.raises(TypeError):
        F.dumps({"x": object()})
