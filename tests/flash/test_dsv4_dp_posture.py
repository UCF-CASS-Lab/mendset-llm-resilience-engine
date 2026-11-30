"""CPU tests for the arm-contract posture terms (GHOSTSERVE_DSV4_DP_PARITY=1).
"""
import importlib.util
import os
import sys
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_MGR = os.path.join(os.environ["E39_RT"], "sglang/srt/managers")


def _load(dotted, path):
    if dotted in sys.modules:
        return sys.modules[dotted]
    spec = importlib.util.spec_from_file_location(dotted, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = mod
    spec.loader.exec_module(mod)
    return mod


fo = _load("sglang.srt.managers.dsv4_failover", os.path.join(_MGR, "dsv4_failover.py"))


def _sa(**over):
    base = dict(tp_size=8, dp_size=8, ep_size=8, enable_dp_attention=True, moe_a2a_backend="none", moe_dp_size=1,
                enable_dp_attention_local_control_broadcast=True)
    base.update(over)
    return SimpleNamespace(**base)


def test_posture_of_record_is_accepted(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_MARLIN_EP_ZERO", "1")
    monkeypatch.delenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", raising=False)
    assert fo._e39_posture_terms(_sa()) == []
    assert fo._e39_posture_terms(_sa(ep_size=1)) == []  # the hedge: tensor-sharded experts


def test_each_violation_is_named(monkeypatch):
    monkeypatch.setenv("GHOSTSERVE_MARLIN_EP_ZERO", "1")
    monkeypatch.delenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", raising=False)
    cases = {
        "e39_dp_attention": _sa(dp_size=4),                      # pairs of ranks would hold identical KV
        "e39_ep_size": _sa(ep_size=4),
        "e39_a2a_none": _sa(moe_a2a_backend="deepep"),
        "e39_moe_dp_size_one": _sa(moe_dp_size=2),
        "e39_local_control_broadcast": _sa(enable_dp_attention_local_control_broadcast=False),
    }
    for name, sa in cases.items():
        unmet = fo._e39_posture_terms(sa)
        assert len(unmet) == 1 and unmet[0].startswith(name), (name, unmet)
    assert fo._e39_posture_terms(_sa(enable_dp_attention=False))[0].startswith("e39_dp_attention")


def test_eligibility_is_per_rank_under_the_posture():
    rf = _load("sglang.srt.managers.dsv4_reform", os.path.join(_MGR, "dsv4_reform.py"))
    prs = {0: 7, 1: 8, 2: 7}
    seqs = {0: 120, 1: 4031, 2: 0}  # three ranks serving different requests, one idle
    ok, why = rf.eligibility_shape_ok(7, prs, seqs, marker_seq=120)
    assert not ok and "divergence" in why           # the tensor-parallel rule refuses this
    assert rf.eligibility_shape_ok(7, prs, seqs, marker_seq=120, per_rank=True) == (True, "")
    ok, why = rf.eligibility_shape_ok(7, {0: 7, 1: 9}, seqs, per_rank=True)
    assert not ok and "P_r out of" in why           # the epoch rule still binds


def test_no_local_import_shadows_a_module_name():
    """a local import inside a function makes that name local to the WHOLE function, so an
    earlier use in the same function raises UnboundLocalError on every path, flag on or off. Guard every runtime
    file changed."""
    import ast

    files = ["managers/scheduler_components/dp_attn.py", "managers/detokenizer_manager.py",
             "managers/dsv4_failover.py", "managers/dsv4_reform.py", "mem_cache/dsv4_parity.py"]
    root = os.path.join(os.environ["E39_RT"], "sglang/srt")
    bad = []
    for rel in files:
        tree = ast.parse(open(os.path.join(root, rel)).read())
        top = {a.asname or a.name.split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
               for a in n.names}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            local = {a.asname or a.name.split(".")[0] for n in ast.walk(fn)
                     if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            loads = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
            for name in (local & top) & loads:
                # Line order proves nothing: the failing use can sit AFTER the import on a branch where the import
                # never ran (the original bug). A local re-import of a module-level name is always flagged.
                bad.append(f"{rel}:{fn.name}:{name}")
    assert bad == [], bad


def test_detokenizer_dedup_trims_each_list_in_its_own_coordinates():
    from sglang.srt.managers.detokenizer_manager import DetokenizerManager

    class Fake:
        pass

    me = Fake()
    first = SimpleNamespace(completion_tokens=[1], output_ids=[[1]], decode_ids=[[90, 91, 1]])
    DetokenizerManager._e39_dedup_chunk(me, first, 0, "r")          # first payload: nothing seen, untouched
    assert first.output_ids == [[1]] and first.decode_ids == [[90, 91, 1]]
    # the example: a replay of outputs [1, 2] carrying prompt context, after output 1 was delivered
    replay = SimpleNamespace(completion_tokens=[2], output_ids=[[1, 2]], decode_ids=[[90, 91, 1, 2]])
    DetokenizerManager._e39_dedup_chunk(me, replay, 0, "r")
    assert replay.output_ids == [[2]] and replay.decode_ids == [[2]]
    same = SimpleNamespace(completion_tokens=[2], output_ids=[[1, 2]], decode_ids=[[1, 2]])
    DetokenizerManager._e39_dedup_chunk(me, same, 0, "r")           # a full duplicate: everything dropped
    assert same.output_ids == [[]] and same.decode_ids == [[]]
    nxt = SimpleNamespace(completion_tokens=[3], output_ids=[[3]], decode_ids=[[3]])
    DetokenizerManager._e39_dedup_chunk(me, nxt, 0, "r")            # contiguous: untouched
    assert nxt.output_ids == [[3]] and nxt.decode_ids == [[3]]
    assert me._e39_out_seen["r"] == 3


def test_environment_terms(monkeypatch):
    monkeypatch.delenv("GHOSTSERVE_MARLIN_EP_ZERO", raising=False)
    monkeypatch.delenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", raising=False)
    assert [t.split(":")[0] for t in fo._e39_posture_terms(_sa())] == ["e39_marlin_ep_clear"]
    assert fo._e39_posture_terms(_sa(ep_size=1)) == []
    monkeypatch.setenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "1")
    assert [t.split(":")[0] for t in fo._e39_posture_terms(_sa(ep_size=1))] == ["e39_lockstep_kept"]
