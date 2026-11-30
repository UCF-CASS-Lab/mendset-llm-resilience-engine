"""The single-lane strict digest (GHOSTSERVE_DSV4_DIGEST_LANES): kernel equality with lane 0 of the reference plan for
every Flash record width, Triton cache keys and an offline SM90 compile, the arm terms, the gate and both live
controls."""
import json
import logging
import os
import subprocess
import sys

import pytest
import torch

sys.dont_write_bytecode = True  # the tree under test must never gain a __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RT = os.environ["E39_RT"]
os.environ.setdefault("E39_RT", RT)
sys.path.insert(0, HERE)
import test_dsv4_commit_gate as harness  # noqa: E402  (the gate harness: fakes, gate setup, commit writers)

from sglang.srt.mem_cache import dsv4_digest as dg  # noqa: E402
from sglang.srt.mem_cache import dsv4_parity as dp  # noqa: E402

assert dg.__file__.startswith(RT), dg.__file__
if not hasattr(dg, "digest_lanes"):
    pytest.skip("the tree under test has no single-lane digest", allow_module_level=True)

KEYS = harness.KEYS
GEN, EPOCH, MISSING = harness.GEN, harness.EPOCH, harness.MISSING
FLASH_WIDTHS = [149760, 37440, 8448, 1728, 4096, 1024, 2048]  # the Flash record widths in bytes
LANE_VAR = "GHOSTSERVE_DSV4_DIGEST_LANES"


@pytest.fixture
def clean_env(monkeypatch):
    for v in harness.GATE_VARS + harness.H4_VARS + (LANE_VAR, "GHOSTSERVE_DSV4_DIGEST", "GHOSTSERVE_DSV4_COMMIT_OVERLAP",
                                              "GHOSTSERVE_DSV4_PARITY_TARGET", "GHOSTSERVE_DSV4_PARITY_CHUNK",
                                              "GHOSTSERVE_DSV4_PARITY_KEEPERS", "GHOSTSERVE_DSV4_GRAPHS_RECOVER",
                                              "GHOSTSERVE_DSV4_PARITY_REF"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def _bad(terms):
    return [t for t, ok in terms if not ok]


def _child(script, interpret, tmp_path_factory, timeout=1500):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    env["E39_RT_CHECK"] = RT
    env["TRITON_CACHE_DIR"] = str(tmp_path_factory.mktemp("tcache"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=timeout)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("CHILD_REPORT ")]
    assert lines, f"the child did not report (rc {p.returncode}): {p.stderr[-3000:]}"
    return json.loads(lines[-1][len("CHILD_REPORT "):])


# ================================================================== lane-0 equality under the interpreter


_INTERP = r'''
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["E39_RT_CHECK"])
out = {"cases": {}, "errors": []}
try:
    import torch
    from sglang.srt.mem_cache import dsv4_digest as dg, dsv4_digest_fast as f
    KEYS = ((0x1234_5678_9ABC_DEF % dg.P61, 0x0FED_CBA9_8765_4321 % dg.P61),
            (987_654_321_987_654_321 % dg.P61, 3_141_592_653_589_793))
    widths = [149760, 37440, 8448, 1728, 4096, 1024, 2048]
    for seed in (11, 12):
        g = torch.Generator().manual_seed(seed)
        nrows = [int(x) for x in torch.randint(2, 14, (len(widths),), generator=g)]
        recs = [torch.randint(0, 256, (n, w), dtype=torch.uint8, generator=g) for n, w in zip(nrows, widths)]
        # a strided record (every other row of a larger buffer), and an all-dummy record (skip == rows)
        big = torch.randint(0, 256, (10, 2048), dtype=torch.uint8, generator=g)
        recs += [big[::2], torch.randint(0, 256, (3, 1024), dtype=torch.uint8, generator=g)]
        skips = [int(x) for x in torch.randint(0, 3, (len(widths),), generator=g)] + [1, 3]
        plan = dg.FullDigestPlan(recs, skips, KEYS, rows=8, block=256, niter=8, num_warps=4)
        ref = plan.run()
        torch_ref = dg._full_digest_torch(recs, skips, KEYS)
        for v in ("grouped3", "adaptive", "gh200", "reuse", "persistent4_fused"):
            one = f.FastDigestPlan(plan, variant=v, lanes=1)
            a1 = one.run()
            a2 = f.FastDigestPlan(plan, variant=v).run()
            flipped = [r.clone() for r in recs]
            j = 2
            flipped[j][max(skips[j], 0) + 1 if nrows[j] > skips[j] + 1 else skips[j], 5] ^= 1
            p2 = dg.FullDigestPlan(flipped, skips, KEYS, rows=8, block=256, niter=8, num_warps=4)
            b1 = f.FastDigestPlan(p2, variant=v, lanes=1).run()
            out["cases"]["%s/%d" % (v, seed)] = {
                "shape1": list(a1.shape), "shape2": list(a2.shape),
                "ref_eq_torch": bool(torch.equal(ref, torch_ref)),
                "lane0_eq": bool(torch.equal(a1, ref[:, :1])),
                "part_cols": int(one.part.shape[1]),
                "flip_changes_only_its_record": [i for i in range(a1.shape[0]) if int(a1[i, 0]) != int(b1[i, 0])],
                "flip_lane0_eq_ref": bool(torch.equal(b1, p2.run()[:, :1])),
            }
except Exception as ex:
    import traceback
    out["errors"].append(traceback.format_exc()[-1500:])
print("CHILD_REPORT " + json.dumps(out))
'''


@pytest.fixture(scope="module")
def interp(tmp_path_factory):
    pytest.importorskip("triton")
    return _child(_INTERP, True, tmp_path_factory)


def test_single_lane_kernel_equals_lane0_of_the_reference_on_every_flash_width(interp):
    assert not interp["errors"], interp["errors"]
    assert len(interp["cases"]) == 10, sorted(interp["cases"])
    for name, c in interp["cases"].items():
        assert c["ref_eq_torch"], name
        assert c["shape1"][1] == 1 and c["shape2"][1] == 2 and c["part_cols"] == 1, (name, c)
        assert c["lane0_eq"], f"{name}: the single-lane kernel differs from lane 0 of the reference plan"
        assert c["flip_lane0_eq_ref"], name
        assert c["flip_changes_only_its_record"] == [2], (name, c["flip_changes_only_its_record"])


def test_plan_refuses_an_unknown_lane_count():
    from sglang.srt.mem_cache import dsv4_digest_fast as f

    for bad in (0, 3, "1", 1.0, None, True):
        with pytest.raises(ValueError, match="lanes must be one of"):
            f.FastDigestPlan(object(), lanes=bad)


# ================================================================== Triton 3.6 cache keys and the SM90 compile


_JIT = r'''
import json, os, re, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["E39_RT_CHECK"])
out = {"cache_key": {}, "compile": {}, "counts": {}, "triton": None, "errors": []}
try:
    import triton
    from triton.runtime.jit import JITFunction
    out["triton"] = triton.__version__
    from sglang.srt.mem_cache import dsv4_digest as dg, dsv4_digest_fast as f, dsv4_parity as dp
    from sglang.srt.mem_cache import dsv4_parity_gpu as pg, dsv4_parity_l1 as pl
    found = {}
    for mod in (f, dg, dp, pg, pl):
        for k, v in vars(mod).items():
            if isinstance(v, JITFunction):
                found[mod.__name__ + "." + k] = v
    for name, got in (("dsv4_digest._triton_kernel", dg._triton_kernel()),
                      ("dsv4_digest._full_kernels", dg._full_kernels()),
                      ("dsv4_parity_gpu._kernel", pg._kernel()), ("dsv4_parity_l1._kernels", pl._kernels())):
        for i, v in enumerate(got if isinstance(got, tuple) else (got,)):
            if isinstance(v, JITFunction):
                found[name + "[%d]" % i] = v
    for name, fn in sorted(found.items()):
        try:
            out["cache_key"][name] = bool(fn.cache_key)
        except Exception as ex:
            out["cache_key"][name] = repr(ex)[:200]
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    widths = [149760, 37440, 8448, 1728, 4096, 1024, 2048]
    ptr = lambda names: {n: "*i64" for n in names}
    specs = []
    tiles = tuple(sorted(((w // 4, *f.tile_for(w // 4, "grouped3"), True) for w in widths), reverse=True))
    sig = ptr(("items", "rmeta", "pw", "rp", "part", "ranges"))
    sig.update(counts="*i32", counters="*i32", out="*i64", item_offset="i32", nitems="i32")
    for cached in (False, True):
        table = tuple(t if t[4] == cached else (0, 1, 1, 1, False, False) for t in tiles)
        cons = dict(MAX_M=37440, MAX_R=8576, SPECS=table, PERSISTENT=False, FUSED=False, FB=256)
        specs.append(("l1-grouped3-cache%d" % int(cached), f._work_scan_l1, sig, cons))
        specs.append(("l2-grouped3-cache%d" % int(cached), f._work_scan, sig, cons))
    fused = tuple(tiles) + ((0, 1, 1, 1, False, False),)
    specs.append(("l1-persistent4_fused", f._work_scan_l1, sig,
                  dict(MAX_M=37440, MAX_R=8576, SPECS=fused, PERSISTENT=True, FUSED=True, FB=256)))
    sig_w = ptr(("items", "rmeta", "pw", "rp", "part"))
    sig_w.update(item_offset="i32", partial_offset="i32")
    for w in widths:
        rows, block, _b, _c = f.tile_for(w // 4, "adaptive")
        specs.append(("l1-adaptive-m%d" % (w // 4), f._whole_rows_l1, sig_w,
                      dict(MAX_M=37440, MAX_R=8576, M=w // 4, ROWS=rows, BLOCK=block, HINTS=True)))
    specs.append(("l1-finish", f._finish_l1, ptr(("ranges", "rmeta", "part", "out")), dict(FB=256)))
    specs.append(("l2-finish", f._finish, ptr(("ranges", "rmeta", "part", "out")), dict(FB=256)))
    for name, fn, s, cons in specs:
        attrs = {(i,): [["tt.divisibility", 16]] for i, n in enumerate(s) if s[n].startswith("*")}
        try:
            c = triton.compile(ASTSource(fn, signature=s, constexprs=cons, attrs=attrs),
                               target=GPUTarget("cuda", 90, 32), options=dict(num_warps=4, num_stages=1))
            out["compile"][name] = len(c.asm["cubin"]) > 0
            ptx = c.asm["ptx"]
            body = [ln.strip() for ln in ptx.splitlines()]
            ins = [ln for ln in body if ln and not ln.startswith((".", "//", "{", "}", "$")) and ln.endswith(";")]
            ins = [re.sub(r"^@!?%p\d+\s+", "", ln) for ln in ins]  # a masked load is predicated
            out["counts"][name] = {"instructions": len(ins),
                                   "mul": sum(1 for ln in ins if ln.startswith(("mul.", "mad."))),
                                   "ld_global": sum(1 for ln in ins if ln.startswith("ld.global"))}
        except Exception as ex:
            out["compile"][name] = repr(ex)[:300]
except Exception as ex:
    import traceback
    out["errors"].append(traceback.format_exc()[-1500:])
print("CHILD_REPORT " + json.dumps(out))
'''


@pytest.fixture(scope="module")
def jit(tmp_path_factory):
    pytest.importorskip("triton")
    return _child(_JIT, False, tmp_path_factory)


def test_every_jit_function_has_a_cache_key_under_this_triton(jit):
    ck = jit["cache_key"]
    assert not jit["errors"], jit["errors"]
    names = ("_work_scan_l1", "_work_item_l1", "_cached_rows_l1", "_work_rows_l1", "_finish_record_l1",
             "_finish_l1", "_whole_rows_l1")
    for n in names:
        assert any(k.endswith("." + n) for k in ck), n
    bad = {k: v for k, v in ck.items() if v is not True}
    assert not bad, f"triton {jit['triton']}: {bad}"


def test_offline_sm90_compile_of_the_single_lane_kernels(jit):
    comp = jit["compile"]
    assert len(comp) == 14, sorted(comp)
    bad = {k: v for k, v in comp.items() if v is not True}
    assert not bad, f"triton {jit['triton']}: {bad}"


def test_single_lane_kernels_compile_to_fewer_instructions(jit):
    # the point of the flag is fewer instructions: lane 1's key loads, products and sums are not emitted at all
    c = jit["counts"]
    for k in ("grouped3-cache0", "grouped3-cache1", "finish"):
        one, two = c["l1-" + k], c["l2-" + k]
        assert one["instructions"] < two["instructions"], (k, one, two)
    for k in ("grouped3-cache0", "grouped3-cache1"):
        one, two = c["l1-" + k], c["l2-" + k]
        assert one["mul"] < two["mul"] and one["ld_global"] < two["ld_global"], (k, one, two)


# ================================================================== arm terms


def test_no_lane_term_with_the_flag_unset(clean_env):
    fo = harness._fo()
    assert not [t for t, _ok in fo._e39_h4_terms(None) if "e39_h4f" in t]
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    assert not [t for t, _ok in fo._e39_h4_terms(None) if "e39_h4f" in t]


@pytest.mark.parametrize("val", ["0", "3", "x", "01", " 1", "1 ", "2.0", "-1"])
def test_lane_values_other_than_1_or_2_are_refused(clean_env, val):
    fo = harness._fo()
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    clean_env.setenv(LANE_VAR, val)
    assert any(t.startswith("e39_h4f_lanes:") for t in _bad(fo._e39_h4_terms(None)))
    assert dg.digest_lanes() == 2, "an invalid value never selects the single lane"


@pytest.mark.parametrize("digest,kernel,want", [
    ("", "", {"e39_h4f_lanes_digest", "e39_h4f_lanes_kernel"}),
    ("strict", "", {"e39_h4f_lanes_kernel"}),
    ("", "fast", {"e39_h4f_lanes_digest"}),
    ("strict", "fast", set()),
])
def test_single_lane_needs_the_strict_digest_and_the_fast_kernel(clean_env, digest, kernel, want):
    fo = harness._fo()
    if digest:
        clean_env.setenv("GHOSTSERVE_DSV4_DIGEST", digest)
    if kernel:
        clean_env.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", kernel)
    clean_env.setenv(LANE_VAR, "1")
    got = {t.split(":", 1)[0] for t in _bad(fo._e39_h4_terms(None)) if t.startswith("e39_h4f")}
    assert got == want


def test_two_lanes_set_explicitly_is_accepted_alone(clean_env):
    fo = harness._fo()
    clean_env.setenv(LANE_VAR, "2")
    assert not _bad(fo._e39_h4_terms(None))
    assert dg.digest_lanes() == 2


# ================================================================== the arm itself


class _LanePlan:
    """A step plan stub: `lanes` 1 returns lane 0 of the torch reference (optionally corrupted)."""

    def __init__(self, recs, fams, lanes, corrupt=False):
        self.recs, self.fams, self.lanes, self.corrupt, self.variant = recs, fams, lanes, corrupt, "grouped3"

    def run(self):
        d = harness._digests(self.recs, self.fams)
        if self.corrupt:
            d[0, 0] ^= 1
        return d if self.lanes == 2 else d[:, :1].contiguous()


def _arm_setup(monkeypatch, tmp_path, step_lanes, corrupt=False):
    fo = harness._fo()
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST", "strict")
    monkeypatch.setenv("GHOSTSERVE_DSV4_DIGEST_KERNEL", "fast")
    monkeypatch.setenv("GHOSTSERVE_LAUNCH_ID", "tlanes")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(fo, "_e39_digest_prefix", lambda rank: str(tmp_path / f"dg_rank{int(rank)}"))

    def plan(recs, fams, keys, step_path=False):
        return _LanePlan(recs, fams, step_lanes, corrupt) if step_path else harness._TorchPlan(recs, fams)

    monkeypatch.setattr(fo, "_e39_digest_plan", plan)
    fams = ["c4", "swa", "c4"]
    recs = [torch.randint(0, 256, (12, 8), dtype=torch.uint8) for _ in fams]
    s = harness.SimpleNamespace(_e37_cp_heartbeat=harness._Hb(), ps=harness.SimpleNamespace(tp_rank=0))
    return fo, s, recs, fams


def test_arm_single_lane_names_the_lanes_on_the_arm_line(clean_env, tmp_path, caplog):
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 1)
    clean_env.setenv(LANE_VAR, "1")
    caplog.set_level(logging.INFO)
    st = fo._e39_arm_digest(s, recs, fams)
    assert st["slots"].lanes == 1 and st["plan"].lanes == 1 and "ref_plan" in st
    armed = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST] armed mode=strict" in ln]
    assert len(armed) == 1 and armed[0].endswith(" lanes=1 lane0_only=1"), armed
    assert "equals the reference plan at arm" in caplog.text and "lanes=1" in caplog.text


def test_arm_line_unchanged_with_the_flag_unset(clean_env, tmp_path, caplog):
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 2)
    caplog.set_level(logging.INFO)
    st = fo._e39_arm_digest(s, recs, fams)
    assert st["slots"].lanes == 2
    armed = [ln for ln in caplog.text.splitlines() if "[E39_DIGEST] armed mode=strict" in ln]
    assert "lanes=" not in caplog.text and armed[0].split("prefix=")[1] == str(tmp_path / "dg_rank0"), armed


def test_arm_refuses_a_plan_of_another_lane_count(clean_env, tmp_path):
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 2)
    clean_env.setenv(LANE_VAR, "1")
    with pytest.raises(RuntimeError, match="computes 2 lanes, GHOSTSERVE_DSV4_DIGEST_LANES asks for 1"):
        fo._e39_arm_digest(s, recs, fams)


def test_arm_refuses_a_single_lane_plan_that_differs_from_lane0(clean_env, tmp_path):
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 1, corrupt=True)
    clean_env.setenv(LANE_VAR, "1")
    with pytest.raises(RuntimeError, match="differs from the reference plan at arm"):
        fo._e39_arm_digest(s, recs, fams)


def test_scratch_check_compares_lane0(clean_env, tmp_path):
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 1)
    clean_env.setenv(LANE_VAR, "1")
    assert fo._e39_digest_scratch_check(recs, fams, KEYS) == ""
    fo2, _s, _r, _f = _arm_setup(clean_env, tmp_path, 1, corrupt=True)
    assert "scratch records differ" in fo2._e39_digest_scratch_check(recs, fams, KEYS)


# ================================================================== the slot format


def _d(n=3, lanes=2, base=7):
    d = torch.arange(base, base + 2 * n, dtype=torch.int64).view(n, 2)
    return d if lanes == 2 else d[:, :1].contiguous()


def test_single_lane_slot_round_trip_and_header(tmp_path):
    s1 = dg.DigestSlots(str(tmp_path / "r3"), lanes=1)
    s1.write(EPOCH, _d(lanes=1))
    hdr = open(str(tmp_path / f"r3_dg{EPOCH % 3}.hdr")).read()
    assert hdr == f"{EPOCH} 24 lanes=1\n"
    got = s1.load(EPOCH)
    assert got.shape == (3, 1) and torch.equal(got, _d(lanes=1))
    s1.write(EPOCH + 1, _d(lanes=1, base=50), live=(2, 9))
    assert open(str(tmp_path / f"r3_dg{(EPOCH + 1) % 3}.hdr")).read() == f"{EPOCH + 1} 24 2 9 lanes=1\n"
    assert torch.equal(s1.load(EPOCH + 1, extended=True), _d(lanes=1, base=50))
    assert s1.load_live(EPOCH + 1) == (2, 9)
    assert s1.load(EPOCH + 2) is None, "an absent slot is still None"


@pytest.mark.parametrize("writer,reader", [(1, 2), (2, 1)])
def test_a_reader_refuses_a_slot_of_another_lane_count(tmp_path, writer, reader):
    w = dg.DigestSlots(str(tmp_path / "r3"), lanes=writer)
    w.write(EPOCH, _d(lanes=writer), live=(1, 4))
    r = dg.DigestSlots(str(tmp_path / "r3"), lanes=reader)
    for call in (lambda: r.load(EPOCH), lambda: r.load(EPOCH, extended=True), lambda: r.load_live(EPOCH)):
        with pytest.raises(dg.DigestLaneMismatch, match=f"holds a {writer}-lane digest, this reader expects {reader}"):
            call()
    assert not isinstance(dg.DigestLaneMismatch("x"), ValueError), "never swallowed as a parse failure"


def test_a_malformed_lane_field_is_refused(tmp_path):
    s2 = dg.DigestSlots(str(tmp_path / "r3"))
    s2.write(EPOCH, _d())
    open(str(tmp_path / f"r3_dg{EPOCH % 3}.hdr"), "w").write(f"{EPOCH} 48 lanes=x\n")
    with pytest.raises(dg.DigestLaneMismatch):
        s2.load(EPOCH)


def test_single_lane_slot_refuses_a_two_lane_digest(tmp_path):
    s1 = dg.DigestSlots(str(tmp_path / "r3"), lanes=1)
    for bad in (_d(), _d().view(-1), _d(lanes=1).view(-1)):
        with pytest.raises(ValueError, match="1-lane digest slot got a digest of shape"):
            s1.write(EPOCH, bad)
    with pytest.raises(ValueError, match="1 or 2 lanes"):
        dg.DigestSlots(str(tmp_path / "r3"), lanes=3)


def test_lanes_of():
    d = _d()
    assert dg.lanes_of(d, 2) is d
    assert torch.equal(dg.lanes_of(d, 1), d[:, :1])


# ================================================================== the runtime cross-check against lane 0


def _single_lane_commit_sched(epoch, lane0_same):
    s, a = harness._commit_sched(epoch, True)
    ref = a.clone()
    ref[:, 1] += 1  # lane 1 of the reference never matters under a single lane
    if not lane0_same:
        ref[1, 0] += 1
    plan = harness._Plan(a[:, :1].contiguous())
    plan.lanes = 1
    s._e39_dg = {"plan": plan, "slots": harness._Slots(), "ref_plan": harness._Plan(ref)}
    return s, a


@pytest.mark.parametrize("same", [True, False])
def test_close_and_log_finish_compare_lane0(clean_env, caplog, same):
    from sglang.srt.managers import dsv4_vcb as vcb

    harness._cpu_cuda(clean_env, vcb)
    caplog.set_level(logging.INFO)
    epoch = 32
    s, a = _single_lane_commit_sched(epoch, same)
    vcb.close_enqueue(s, epoch)
    assert "xchk" in s._e39_closed[epoch]
    if same:
        vcb.log_finish(s, epoch)
        assert s._e39_log.commits == [epoch]
        assert torch.equal(s._e39_dg["slots"].writes[0][1], a[:, :1])
    else:
        with pytest.raises(RuntimeError, match="XCHECK MISMATCH"):
            vcb.log_finish(s, epoch)
        assert s._e39_log.commits == [] and s._e39_dg["slots"].writes == []


@pytest.mark.parametrize("same", [True, False])
def test_synchronous_writer_compares_lane0(clean_env, caplog, same):
    fo = harness._fo()
    harness._cpu_cuda(clean_env)
    clean_env.setattr(dp, "fold_errors", lambda dev: 0)
    clean_env.setattr(dp, "pack_deltas", lambda items, device=None, merge=True: torch.zeros(8, dtype=torch.uint8))
    epoch = 32
    s, a = _single_lane_commit_sched(epoch, same)
    s._e39_tape = harness._Tape(epoch, [])
    s._e39_log_pinned = True
    if same:
        fo._e39_log_step(s, epoch, journal=False)
        assert s._e39_log.commits == [epoch] and torch.equal(s._e39_dg["slots"].writes[0][1], a[:, :1])
    else:
        with pytest.raises(RuntimeError, match="XCHECK MISMATCH"):
            fo._e39_log_step(s, epoch, journal=False)
        assert s._e39_log.commits == []


# ================================================================== the spare's gate and the survivor's read


def _commit_payload(fo, recs, fams, lanes=None, **extra):
    d = harness._digests(recs, fams)
    digests = d.tolist() if lanes is None else d[:, :lanes].tolist()
    p = {"gen": GEN, "epoch": EPOCH, "by": 1, "digests": digests, "fp": fo._e39_digest_fp(KEYS)}
    if lanes is not None:
        p["lanes"] = lanes
    p.update(extra)
    return p


def _gate_line(caplog):
    return [ln for ln in caplog.text.splitlines() if "[E39_DIGEST_GATE]" in ln][0]


def _lane1_launch(clean_env, hb):
    """This member at one lane in a single-lane launch: rank 0's keys record carries the lane count
    when it is not 2 and the spare refuses a record of another count. An older tree ignores the extra field."""
    clean_env.setenv(LANE_VAR, "1")
    hb.publish("e39_dg_keys:tgate", {"keys": dg.keys_to_wire(KEYS), "lanes": 1})


def test_spare_gate_passes_a_single_lane_digest(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path)
    _lane1_launch(clean_env, hb)
    hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, recs, fams, lanes=1))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(MISSING, harness._Net()), GEN, MISSING, "spare") is True
    dn = hb.get_json(f"{rf._K_E39_DNEW}:{GEN}")
    assert dn["lanes"] == 1 and dn["digests"] == harness._digests(recs, fams)[:, :1].tolist()
    assert "PASS" in _gate_line(caplog) and "lanes_committed=1 lanes_rebuilt=1 lanes_member=1" in _gate_line(caplog)
    assert "lanes=1 (lane 0 of the reference plan)" in caplog.text
    assert parks == []


def test_spare_gate_parks_on_a_single_lane_data_mismatch(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path)
    _lane1_launch(clean_env, hb)
    hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, harness._stopped_pool_with_flip(recs), fams, lanes=1))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(MISSING, harness._Net()), GEN, MISSING, "spare") is False
    assert "MISMATCH" in _gate_line(caplog) and "agreed=2" in _gate_line(caplog)
    assert parks and "differs from the reference" in parks[0]


@pytest.mark.parametrize("member,committed", [(1, None), (2, 1), (1, 2)])
def test_spare_gate_refuses_a_lane_mismatch(clean_env, tmp_path, caplog, member, committed):
    # the committed digest's lane count (None: the reference payload, two lanes) differs from this member's: the gate never
    # compares them, it parks, even where the lane-0 values would agree
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, attrib=True)
    if member == 1:
        _lane1_launch(clean_env, hb)
    if committed is None:
        hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, recs, fams))
    else:
        hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, recs, fams, lanes=committed))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(MISSING, harness._Net()), GEN, MISSING, "spare") is False
    line = _gate_line(caplog)
    lw = 2 if committed is None else committed
    assert "MISMATCH" in line and f"lanes_committed={lw} lanes_rebuilt={member} lanes_member={member}" in line
    assert "provenance_ok=False" in line
    assert parks and "differs from the reference" in parks[0]


def test_provenance_names_the_lane_counts(clean_env):
    rf = harness._rf()
    d1 = [[1], [3], [5]]
    good = {"digests": d1, "epoch": EPOCH, "fp": "k", "lanes": 1}
    assert rf._e39_gate_provenance(good, dict(good), 3, EPOCH)[0] is False, "a two-lane member refuses lanes=1"
    clean_env.setenv(LANE_VAR, "1")
    assert rf._e39_gate_provenance(good, dict(good), 3, EPOCH) == (True, "")
    ok, why = rf._e39_gate_provenance(good, {k: v for k, v in good.items() if k != "lanes"}, 3, EPOCH)
    assert not ok and "lane counts differ (committed 1, rebuilt 2, this member 1)" in why
    ok, why = rf._e39_gate_provenance(good, dict(good, digests=[[1], [3, 4], [5]]), 3, EPOCH)
    assert not ok and "does not hold 1 lane" in why


def test_survivor_publishes_a_single_lane_committed_digest(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, role="survivor")
    clean_env.setenv(LANE_VAR, "1")
    dg.DigestSlots(fo._e39_digest_prefix(MISSING), lanes=1).write(EPOCH, harness._digests(recs, fams)[:, :1])
    hb.publish(f"{rf._K_E39_DNEW}:{GEN}", dict(_commit_payload(fo, recs, fams, lanes=1)))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), GEN, MISSING, "survivor") is True
    dw = hb.get_json(f"{rf._K_E39_DREF}:{GEN}")
    assert dw["lanes"] == 1 and set(dw) == {"gen", "epoch", "by", "digests", "fp", "lanes"}
    assert all(len(x) == 1 for x in dw["digests"])


@pytest.mark.parametrize("slot_lanes,member", [(2, 1), (1, 2)])
def test_survivor_refuses_a_slot_of_another_lane_count_and_parks(clean_env, tmp_path, caplog, slot_lanes, member):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, role="survivor")
    if member == 1:
        clean_env.setenv(LANE_VAR, "1")
    d = harness._digests(recs, fams)
    dg.DigestSlots(fo._e39_digest_prefix(MISSING), lanes=slot_lanes).write(EPOCH, dg.lanes_of(d, slot_lanes))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), GEN, MISSING, "survivor") is False
    assert hb.get_json(f"{rf._K_E39_DREF}:{GEN}") is None, "nothing published from a refused slot"
    assert parks and "DigestLaneMismatch" in parks[0] and "rebuild failed" in parks[0]
    assert hb.get_json(f"{rf._K_E39_RFAIL}:{GEN}") is not None, "the peers are woken"


# ================================================================== both live controls under a single lane


def test_flip_live_single_lane_applied_parks_by_the_digest(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, ctrl="flip_live")
    _lane1_launch(clean_env, hb)
    hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, recs, fams, lanes=1, live=[1, 5]))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(MISSING, harness._Net()), GEN, MISSING, "spare") is False
    assert "[E39_DIGEST_CTRL] flip_live APPLIED" in caplog.text
    line = _gate_line(caplog)
    assert "ctrl=flip_live applied=True rec=1 row=5" in line and "mismatched=[1]" in line
    assert "ctrl_outcome=parked_by_digest mismatch_exact=True provenance_ok=True" in line
    assert "lanes_committed=1 lanes_rebuilt=1 lanes_member=1" in line
    assert parks and "differs from the reference" in parks[0]


def test_omit_live_single_lane_applied_parks_by_the_digest(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, ctrl="omit_live:5", role="survivor")
    clean_env.setenv(LANE_VAR, "1")
    stopped = harness._stopped_pool_with_flip(recs)
    dg.DigestSlots(fo._e39_digest_prefix(MISSING), lanes=1).write(EPOCH, harness._digests(stopped, fams)[:, :1])
    assert fo._e39_ctrl_evidence_write(MISSING, harness._omit_evidence())
    hb.publish(f"{rf._K_E39_DNEW}:{GEN}", _commit_payload(fo, recs, fams, lanes=1))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), GEN, MISSING, "survivor") is False
    dw = hb.get_json(f"{rf._K_E39_DREF}:{GEN}")
    assert dw["lanes"] == 1 and dw["omit"]["applied_epoch"] == 6
    line = _gate_line(caplog)
    assert "ctrl=omit_live applied=True rec=1 row=4 applied_epoch=6 mismatched=[1]" in line
    assert "ctrl_outcome=parked_by_digest mismatch_exact=True provenance_ok=True" in line
    assert parks and "differs from the reference" in parks[0]


# ================================================================== flag unset: the reference gate, payloads and lines


def test_flag_unset_spare_gate_is_the_two_lane_gate(clean_env, tmp_path, caplog):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path)
    hb.publish(f"{rf._K_E39_DREF}:{GEN}", _commit_payload(fo, recs, fams))
    caplog.set_level(logging.INFO)
    assert rf._e39_kv_rebuild(s, harness._Nccl(MISSING, harness._Net()), GEN, MISSING, "spare") is True
    assert _gate_line(caplog).endswith("committed_present=True rebuilt_present=True")
    assert set(hb.get_json(f"{rf._K_E39_DNEW}:{GEN}")) == {"gen", "digests", "epoch", "fp"}
    assert "lanes" not in caplog.text
    assert rf._e39_gate_provenance({"digests": [[1, 2]], "epoch": EPOCH, "fp": "k"},
                                   {"digests": [[1, 2]], "epoch": EPOCH, "fp": "k"}, 1, EPOCH) == (True, "")


def test_flag_unset_survivor_payload_is_the_two_lane_payload(clean_env, tmp_path):
    rf, fo, s, hb, recs, fams, parks = harness._gate_setup(clean_env, tmp_path, role="survivor")
    dg.DigestSlots(fo._e39_digest_prefix(MISSING)).write(EPOCH, harness._digests(recs, fams))
    hb.publish(f"{rf._K_E39_DNEW}:{GEN}", _commit_payload(fo, recs, fams))
    assert rf._e39_kv_rebuild(s, harness._Nccl(1, harness._Net()), GEN, MISSING, "survivor") is True
    assert set(hb.get_json(f"{rf._K_E39_DREF}:{GEN}")) == {"gen", "epoch", "by", "digests", "fp"}


@pytest.mark.parametrize("val", [None, "2"])
def test_flag_unset_or_two_selects_two_lanes_everywhere(clean_env, tmp_path, val):
    if val is not None:
        clean_env.setenv(LANE_VAR, val)
    assert dg.digest_lanes() == 2
    fo, s, recs, fams = _arm_setup(clean_env, tmp_path, 2)
    st = fo._e39_arm_digest(s, recs, fams)
    assert st["slots"].lanes == 2 and st["plan"].lanes == 2
