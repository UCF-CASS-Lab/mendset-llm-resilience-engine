"""The digest slot header with and without the flip_live row, the live row picked from the fast tape, the digest tile
knob and the grouping choice from a decode-size history. CPU only, fakes for the scheduler."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RT = os.environ["E39_RT"]
sys.path.insert(0, RT)
from sglang.srt.mem_cache import dsv4_digest as dg  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402

assert dg.__file__.startswith(RT), dg.__file__
KEYS = ((0x1234_5678_9ABC_DEF % dg.P61, 0x0FED_CBA9_8765_4321 % dg.P61),
        (987_654_321_987_654_321 % dg.P61, 3_141_592_653_589_793))


def _need(mod, name):
    if not hasattr(mod, name):
        pytest.skip(f"{name} is not in this tree")
    return getattr(mod, name)


# ------------------------------------------------------------------ the digest slot header


def test_slot_header_without_live_is_the_two_field_header(tmp_path):
    s = dg.DigestSlots(str(tmp_path / "x"))
    d = torch.arange(10, dtype=torch.int64).view(5, 2)
    s.write(7, d)
    hdr = (tmp_path / "x_dg1.hdr").read_text()
    assert hdr == f"7 {5 * 16}\n", "the header must stay the two-field form"
    assert torch.equal(s.load(7), d)
    if hasattr(s, "load_live"):
        assert s.load_live(7) is None


def test_slot_header_with_live_round_trips(tmp_path):
    s = dg.DigestSlots(str(tmp_path / "y"))
    _need(s, "load_live")
    d = torch.arange(6, dtype=torch.int64).view(3, 2)
    s.write(11, d, live=(4, 93))
    assert (tmp_path / "y_dg2.hdr").read_text() == f"11 {3 * 16} 4 93\n"
    assert torch.equal(s.load(11, extended=True), d)
    assert s.load(11) is None, "the default reader refuses a four-field header"
    assert s.load_live(11) == (4, 93)
    assert s.load(12, extended=True) is None and s.load_live(12) is None  # another epoch in the same slot family


@pytest.mark.parametrize("hdr", ["", "7", "7 48 1", "7 48 a b", "7 48 1 2 3", "7 48 1 2"])
def test_slot_legacy_reader_refuses_malformed(tmp_path, hdr):
    # The default reader is the earlier build's code, byte for byte: every one of these headers is
    # refused (a four-field header too), on the earlier build and on this one alike
    s = dg.DigestSlots(str(tmp_path / "z"))
    s.write(7, torch.zeros(3, 2, dtype=torch.int64))
    (tmp_path / "z_dg1.hdr").write_text(hdr + "\n")
    assert s.load(7) is None


def test_slot_legacy_reader_raises_on_a_non_integer_epoch(tmp_path):
    # the earlier load raises ValueError on "x 48" (its int conversion sits outside its try). The default path keeps it.
    s = dg.DigestSlots(str(tmp_path / "w"))
    s.write(7, torch.zeros(3, 2, dtype=torch.int64))
    (tmp_path / "w_dg1.hdr").write_text("x 48\n")
    with pytest.raises(ValueError):
        s.load(7)


@pytest.mark.parametrize("hdr", ["", "7", "7 48 1", "7 48 a b", "x 48", "7 48 1 2 3"])
def test_slot_extended_reader_refuses_malformed(tmp_path, hdr):
    s = dg.DigestSlots(str(tmp_path / "v"))
    _need(s, "load_live")
    s.write(7, torch.zeros(3, 2, dtype=torch.int64))
    (tmp_path / "v_dg1.hdr").write_text(hdr + "\n")
    assert s.load(7, extended=True) is None and s.load_live(7) is None


# ------------------------------------------------------------------ the live row of the fast tape


def _sched_with_tape(segments):
    recs = [torch.zeros(20, 8, dtype=torch.uint8) for _ in range(4)]
    fams = ["c4", "c4", "swa", "c128_state"]
    tape = dp.StepTape(recs, fams, c128_ring=4)
    if segments:
        tape.set_segments([[0, 1], [2], [3]])
    manifest = [SimpleNamespace(tensor=r, family=f, layer_id=i) for i, (r, f) in enumerate(zip(recs, fams))]
    return SimpleNamespace(_e39_tape=tape, _e37_manifest=manifest, ps=SimpleNamespace(tp_rank=1)), tape, recs


@pytest.mark.parametrize("segments", [True, False])
def test_live_row_is_a_row_the_fast_step_covers(segments):
    from sglang.srt.managers import dsv4_failover as fo

    live_row = _need(fo, "_e39_live_row")
    sched, tape, recs = _sched_with_tape(segments)
    assert live_row(sched) is None, "no fast step open: no live row"
    shared = torch.tensor([0, 7, 9])  # records 0 and 1 share a segment, so they share one row tensor
    rows = [shared, shared, None, torch.tensor([2, 11])]
    tape.begin_fast(5, rows)
    got = live_row(sched)
    assert got is not None
    j, r = got
    skip = dp.dummy_row_count(sched._e37_manifest[j].family, 128)
    assert r >= skip, "never a dummy row"
    assert r in [int(x) for x in rows[j].tolist()], "a row of the step's superset for that record"


def test_live_row_skips_dummy_rows_and_empty_records():
    from sglang.srt.managers import dsv4_failover as fo

    live_row = _need(fo, "_e39_live_row")
    sched, tape, recs = _sched_with_tape(True)
    # record 0 and 1 only write the dummy row 0, record 3 (c128_state) only rows below its dummy count
    skip3 = dp.dummy_row_count("c128_state", 128)
    shared = torch.tensor([0])
    rows = [shared, shared, torch.tensor([3]), torch.tensor([0])]
    tape.begin_fast(5, rows)
    got = live_row(sched)
    skip2 = dp.dummy_row_count("swa", 128)
    if 3 >= skip2:
        assert got == (2, 3)
    else:
        assert got is None or got[1] >= skip3


# ------------------------------------------------------------------ the tile knob


def test_tile_knob_gives_the_same_digest(monkeypatch):
    os.environ.setdefault("TRITON_INTERPRET", "1")
    from sglang.srt.managers import dsv4_failover as fo

    if "GHOSTSERVE_DSV4_DIGEST_TILE" not in open(fo.__file__).read():
        pytest.skip("the tile knob is not in this tree")
    g = torch.Generator()
    g.manual_seed(3)
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in ((12, 16), (9, 8), (10, 36))]
    fams = ["c4", "swa", "c128_state"]
    monkeypatch.delenv("GHOSTSERVE_DSV4_DIGEST_TILE", raising=False)
    base = fo._e39_digest_plan(recs, fams, KEYS)
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_TILE", "4x8x2x4")
    alt = fo._e39_digest_plan(recs, fams, KEYS, step_path=True)
    assert (alt.rows, alt.block, alt.niter) == (4, 8, 2)
    spare = fo._e39_digest_plan(recs, fams, KEYS)  # the spare's plan ignores the knob (the reference kernel)
    assert (spare.rows, spare.block, spare.niter, spare.num_warps) == (8, 256, 8, 4)
    assert (base.rows, base.block, base.niter, base.num_warps) == (8, 256, 8, 4)
    ref = dg._full_digest_torch([dp.as_bytes(r) for r in recs], base.skips, KEYS)
    assert torch.equal(ref, dg._full_digest_torch([dp.as_bytes(r) for r in recs], alt.skips, KEYS))
    assert base.skips == alt.skips


# ------------------------------------------------------------------ the graph size choice


def test_r7_choice_from_a_history():
    from sglang.srt.managers import dsv4_graphs_recover as gr

    launch = [1, 2, 4, 8, 12, 16, 24, 32]
    assert gr.choose_sizes([], launch) == [1]
    assert gr.choose_sizes([4] * 200 + [5] * 56, launch) == [1, 4, 8]
    hist = [8] * 100 + [3] * 90 + [1] * 60 + [30] * 6
    assert gr.choose_sizes(hist, launch) == [1, 4, 8, 32]


# ------------------------------------------------------------------ the controls fail closed, the arm terms


def test_flip_live_helper_applies_and_refuses():
    from sglang.srt.managers import dsv4_reform as rf

    helper = _need(rf, "_e39_apply_flip_live")
    recs = [torch.zeros(20, 8, dtype=torch.uint8) for _ in range(2)]
    fams = ["c4", "swa"]
    ok, msg = helper({"epoch": 9, "live": [1, 5]}, recs, fams, 9)
    assert ok and int(recs[1][5, 0]) == 1 and int(recs[1].sum()) == 1 and int(recs[0].sum()) == 0
    for dw, why in [(None, "no record"), ({"epoch": 8, "live": [1, 5]}, "wrong epoch"), ({"epoch": 9}, "no live row"),
                    ({"epoch": 9, "live": [7, 5]}, "record out of range"), ({"epoch": 9, "live": [0, 99]}, "row out"),
                    ({"epoch": 9, "live": [0, 0]}, "a dummy row"), ({"epoch": 9, "live": ["a", 1]}, "not integers")]:
        before = [r.clone() for r in recs]
        ok, msg = helper(dw, recs, fams, 9)
        assert not ok, why
        assert all(torch.equal(a, b) for a, b in zip(recs, before)), f"{why}: nothing may be flipped"


def test_omit_live_waits_then_applies(monkeypatch):
    from sglang.srt.managers import dsv4_failover as fo

    _need(fo, "_e39_live_row")
    sched, tape, recs = _sched_with_tape(True)
    sched._e39_target = 1
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:5")
    fo._e39_digest_control_omit(sched, 4)  # before the requested epoch: nothing
    assert all(int(r.sum()) == 0 for r in recs)
    tape.begin_fast(5, [None, None, None, None])  # an epoch with no protected row written: it waits
    fo._e39_digest_control_omit(sched, 5)
    assert not getattr(sched, "_e39_ctrl_done", False) and all(int(r.sum()) == 0 for r in recs)
    tape.clear()
    shared = torch.tensor([3, 4])
    tape.begin_fast(6, [shared, shared, None, None])
    fo._e39_digest_control_omit(sched, 6)  # the first eligible epoch: applied once
    assert sched._e39_ctrl_done and sum(int(r.sum()) for r in recs) == 1
    fo._e39_digest_control_omit(sched, 7)
    assert sum(int(r.sum()) for r in recs) == 1, "applied exactly once"


def test_h4_terms(monkeypatch):
    from sglang.srt.managers import dsv4_failover as fo

    terms_fn = _need(fo, "_e39_h4_terms")
    for v in ("GHOSTSERVE_DSV4_DIGEST_KERNEL", "GHOSTSERVE_DSV4_DIGEST_TILE", "GHOSTSERVE_DSV4_DIGEST_CTRL",
              "GHOSTSERVE_DSV4_R7_LOG", "GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_COMMIT_OVERLAP",
              "GHOSTSERVE_DSV4_PARITY_TARGET"):
        monkeypatch.delenv(v, raising=False)
    assert terms_fn() == [], "every digest-option variable unset: no new term, the default contract"
    bad = lambda: [t for t, ok in terms_fn() if not ok]  # noqa: E731
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    assert bad() == []
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "turbo")
    assert any("e39_h4_kernel:" in t for t in bad())
    monkeypatch.delenv("GHOSTSERVE_DSV4_DIGEST_KERNEL")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_TILE", "4x512x8")
    assert any("e39_h4_tile:" in t for t in bad())
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_TILE", "4x512x8x4")
    assert bad() == []
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "flip_live")
    assert any("e39_h4_live_ctrl_l5" in t for t in bad()) and any("e39_h4_live_ctrl_target" in t for t in bad())
    monkeypatch.setenv("GHOSTSERVE_DSV4_COMMIT_OVERLAP", "1")
    monkeypatch.setenv("GHOSTSERVE_DSV4_PARITY_TARGET", "2")
    assert bad() == []
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:x")
    assert any("e39_h4_ctrl:" in t for t in bad())
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_CTRL", "omit_live:12")
    assert bad() == []
    monkeypatch.delenv("GHOSTSERVE_DSV4_DIGEST")
    assert any("e39_h4_ctrl_digest" in t for t in bad())


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="the kernel runs under the Triton interpreter")
def test_tiled_scan_equals_default_scan_under_interpreter():
    g = torch.Generator()
    g.manual_seed(11)
    recs = [torch.randint(0, 256, s, dtype=torch.uint8, generator=g) for s in ((12, 16), (9, 8), (10, 36))]
    skips = [1, 0, 3]
    base = dg.FullDigestPlan(recs, skips, KEYS, rows=8, block=256, niter=8, num_warps=4, hints=False).run()
    for r, b, n in ((4, 8, 2), (2, 16, 1), (1, 4, 3)):
        alt = dg.FullDigestPlan(recs, skips, KEYS, rows=r, block=b, niter=n, num_warps=4, hints=False).run()
        assert torch.equal(alt, base), (r, b, n)


@pytest.mark.parametrize("lens,cap", [([], 10), ([3, 3, 3, 3], 6), ([7], 5), ([2, 9, 1, 1, 0, 5], 4),
                                      ([0, 0, 0], 1), ([5, 5, 5], 100)])
def test_catchup_groups_cover_every_blob_once_in_order(lens, cap):
    from sglang.srt.managers import dsv4_reform as rf

    groups_fn = _need(rf, "_catchup_groups")
    groups = groups_fn(lens, cap)
    flat = [i for g in groups for i in g]
    assert flat == list(range(len(lens))), "every blob exactly once, in order"
    for g in groups:
        size = sum(lens[i] for i in g)
        assert size <= cap or len(g) == 1, "a group exceeds the cap only when one blob alone does"
    assert groups == groups_fn(list(lens), cap), "both ends derive the same groups from the lengths"
