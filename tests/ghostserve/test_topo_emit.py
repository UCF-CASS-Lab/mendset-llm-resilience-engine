"""Unit tests: topology emit_shell eval-safety and the optional keys
(ghostserve/topo.py).
"""
import base64
import subprocess

import pytest

from ghostserve import topo


# per-entry fields (env_prefix / readiness_timeout_s / launch_cmd)
E37_ENV_PREFIX = "/opt/envs/mendset"
E37_LAUNCH_TMPL = (
    "env SGLANG_DSV4_COMPRESS_STATE_DTYPE=bf16 sglang serve "
    "--trust-remote-code --model-path {model} --tp {tp} "
    "--mem-fraction-static {mem_fraction} "
    "--max-total-tokens {max_total_tokens} --host 0.0.0.0 --port {port}")


def e37_style_topo():
    """two_instance_topo with the optional per-entry fields on X + its spare SX
    only (Y/SY stay bare = the absence control)."""
    t = two_instance_topo()
    for e in (t["instances"][0], t["spares"][0]):
        e["env_prefix"] = E37_ENV_PREFIX
        e["readiness_timeout_s"] = 1800
        e["launch_cmd"] = E37_LAUNCH_TMPL
    return t


def two_instance_topo():
    """A 3-node 2-model config exercising dots/dashes in model paths plus
    every optional key (per-entry + top-level name)."""
    return {
        "name": "T1+1-test",
        "tp": 4,
        "gpus_per_node": 4,
        "ingest_rank": 0,
        "cp_port": 29800,
        "relay_port": 8000,
        "instances": [
            {"name": "X", "model": "meta-llama/Llama-3.1-8B-Instruct",
             "node_index": 0, "port": 30000, "cp_base": 0,
             "mem_fraction": 0.85, "max_total_tokens": 130000,
             "parity_shm_mb": 1024},
            {"name": "Y", "model": "Qwen/Qwen2.5-7B-Instruct",
             "node_index": 1, "port": 30010, "cp_base": 4},
        ],
        "spares": [
            {"name": "SX", "serves": "X", "node_index": 2, "port": 31000,
             "cp_base": 8, "mem_fraction": 0.65,
             "max_total_tokens": 130000},
            {"name": "SY", "serves": "Y", "node_index": 2, "port": 31010,
             "cp_base": 12},
        ],
    }


def parse_emitted(shell_text):
    """{VAR: expected_value} from the emitted KEY='VALUE' lines (values are
    single-quoted by construction. Embedded quotes use the '\\'' idiom)."""
    out = {}
    for line in shell_text.splitlines():
        key, _, val = line.partition("=")
        assert val.startswith("'") and val.endswith("'"), line
        out[key] = val[1:-1].replace("'\\''", "'")
    return out


def eval_roundtrip(shell_text, varnames):
    """eval the emitted text in a REAL bash and read every variable back.
    Returns (values-by-name, stderr)."""
    proc = subprocess.run(
        ["bash", "-c",
         'eval "$1"; shift; for v in "$@"; do printf "%s\\0" "${!v}"; done',
         "_", shell_text] + list(varnames),
        capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    vals = proc.stdout.split("\0")[:-1]
    return dict(zip(varnames, vals)), proc.stderr


# ---------------------------------------------------------------- round-trip

def test_eval_roundtrip_two_instance_config():
    t = two_instance_topo()
    topo.validate(t)
    shell = topo.emit_shell(t)
    expected = parse_emitted(shell)
    got, stderr = eval_roundtrip(shell, list(expected))
    assert stderr == ""
    assert "command not found" not in stderr
    assert got == expected
    # multi-word values survive eval
    assert got["TOPO_INSTANCES"] == "X Y"
    assert got["TOPO_SPARES"] == "SX SY"
    assert got["TOPO_ALL_PORTS"] == "30000 30010 31000 31010 29800 8000"
    ports_line = next(l for l in shell.splitlines()
                      if l.startswith("TOPO_ALL_PORTS="))
    assert "\\" not in ports_line  # the fragile backslash-escaping is gone
    # model path with dots + dashes round-trips exactly
    assert got["INST_X_MODEL"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert got["INST_Y_MODEL"] == "Qwen/Qwen2.5-7B-Instruct"
    # optional keys emitted ONLY when present, plus TOPO_NAME
    assert got["TOPO_NAME"] == "T1+1-test"
    assert got["INST_X_MEM_FRACTION"] == "0.85"
    assert got["INST_X_MAX_TOTAL_TOKENS"] == "130000"
    assert got["INST_X_PARITY_SHM_MB"] == "1024"
    assert got["SPARE_SX_MEM_FRACTION"] == "0.65"
    assert "INST_Y_MEM_FRACTION" not in expected
    assert "SPARE_SY_MAX_TOTAL_TOKENS" not in expected


def test_eval_roundtrip_value_with_single_quote():
    t = two_instance_topo()
    t["name"] = "it's-a-label"
    topo.validate(t)
    shell = topo.emit_shell(t)
    got, stderr = eval_roundtrip(shell, ["TOPO_NAME"])
    assert stderr == ""
    assert got["TOPO_NAME"] == "it's-a-label"


# ---------------------------------------------------------- per-entry fields

def test_e37_fields_emitted_and_roundtrip():
    t = e37_style_topo()
    topo.validate(t)
    shell = topo.emit_shell(t)
    expected = parse_emitted(shell)
    got, stderr = eval_roundtrip(shell, list(expected))
    assert stderr == ""
    assert got == expected
    assert got["INST_X_ENV_PREFIX"] == E37_ENV_PREFIX
    assert got["SPARE_SX_ENV_PREFIX"] == E37_ENV_PREFIX
    assert got["INST_X_READINESS_TIMEOUT_S"] == "1800"
    assert got["SPARE_SX_READINESS_TIMEOUT_S"] == "1800"
    # launch_cmd is base64 (quote-safe in every launch layer) and decodes to
    # the template verbatim, placeholders intact
    for var in ("INST_X_LAUNCH_CMD_B64", "SPARE_SX_LAUNCH_CMD_B64"):
        b64 = got[var]
        assert set(b64) <= set(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")
        assert base64.b64decode(b64).decode() == E37_LAUNCH_TMPL
    # entries WITHOUT the fields emit nothing (absence control)
    for var in ("INST_Y_ENV_PREFIX", "INST_Y_READINESS_TIMEOUT_S",
                "INST_Y_LAUNCH_CMD_B64", "SPARE_SY_ENV_PREFIX",
                "SPARE_SY_LAUNCH_CMD_B64"):
        assert var not in expected


def test_e37_fields_absent_means_no_new_variables():
    # a config without the fields emits none of their variable names, so
    # the launch scripts' `${!v:-}` defaults apply
    shell = topo.emit_shell(two_instance_topo())
    emitted = parse_emitted(shell)
    for suffix in ("_ENV_PREFIX", "_READINESS_TIMEOUT_S", "_LAUNCH_CMD_B64"):
        assert not any(k.endswith(suffix) for k in emitted)


def test_env_prefix_validation_refusals():
    for bad in ("relative/path", "", 7, ["/x"]):
        t = two_instance_topo()
        t["instances"][1]["env_prefix"] = bad
        with pytest.raises(ValueError, match="env_prefix"):
            topo.validate(t)


def test_launch_cmd_validation_refusals():
    for bad in ("", "   ", 7, ["sglang", "serve"]):
        t = two_instance_topo()
        t["instances"][1]["launch_cmd"] = bad
        with pytest.raises(ValueError, match="launch_cmd"):
            topo.validate(t)


def test_spare_env_prefix_twin_mismatch_refusal():
    # instance carries env_prefix, its spare does not -> refuse
    t = two_instance_topo()
    t["instances"][0]["env_prefix"] = E37_ENV_PREFIX
    with pytest.raises(ValueError, match="twin invariant"):
        topo.validate(t)
    # differing prefixes -> refuse
    t["spares"][0]["env_prefix"] = "/opt/envs/other"
    with pytest.raises(ValueError, match="twin invariant"):
        topo.validate(t)
    # matching prefixes -> pass (launch_cmd may legitimately differ)
    t["spares"][0]["env_prefix"] = E37_ENV_PREFIX
    topo.validate(t)


# ---------------------------------------------------------------- refusals

def test_duplicate_model_refusal():
    t = two_instance_topo()
    t["instances"][1]["model"] = t["instances"][0]["model"]
    with pytest.raises(ValueError, match="share a model tag"):
        topo.validate(t)


def test_duplicate_name_check_still_fires():
    t = two_instance_topo()
    t["instances"][1]["name"] = "X"
    with pytest.raises(ValueError, match="duplicate instance names"):
        topo.validate(t)


def test_max_total_tokens_mismatch_refusal():
    t = two_instance_topo()
    t["spares"][0]["max_total_tokens"] = 65000
    with pytest.raises(ValueError, match="slot-alignment"):
        topo.validate(t)


def test_max_total_tokens_inherits_top_level_default():
    # spare SY has no explicit max_total_tokens: inherits 130000 == X's.
    # give its served instance Y an explicit DIFFERENT value -> refusal
    t = two_instance_topo()
    t["instances"][1]["max_total_tokens"] = 65000
    with pytest.raises(ValueError, match="slot-alignment"):
        topo.validate(t)
    # matching explicit values pass
    t["spares"][1]["max_total_tokens"] = 65000
    topo.validate(t)


def test_tp_exceeds_gpus_per_node_refusal():
    t = two_instance_topo()
    t["gpus_per_node"] = 2
    with pytest.raises(ValueError, match="gpus_per_node"):
        topo.validate(t)


def test_optional_key_type_refusals():
    for key, bad in (("mem_fraction", "0.8"), ("mem_fraction", 1.5),
                     ("mem_fraction", 0), ("max_total_tokens", 1.5),
                     ("max_total_tokens", -1), ("parity_shm_mb", "1024"),
                     ("parity_shm_mb", True), ("readiness_timeout_s", 1.5),
                     ("readiness_timeout_s", -1),
                     ("readiness_timeout_s", "700")):
        t = two_instance_topo()
        t["instances"][1][key] = bad
        with pytest.raises(ValueError, match=key):
            topo.validate(t)
    t = two_instance_topo()
    t["name"] = 7
    with pytest.raises(ValueError, match="name"):
        topo.validate(t)


# ---------------------------------------------------------------- back-compat

# --------------------------------------------------------------------------
# span schema: an entry's TP ranks may span nodes via an explicit ordered
# {node_index, gpus} piece list. Span-free topologies emit no span variables.

def span_topo():
    """tp=8 on 4-GPU nodes: active 2 ranks/node x 4 nodes, spare 4/node x 2
    (small launch_cmd)."""
    tmpl = (E37_LAUNCH_TMPL +
            " --nnodes {nnodes} --node-rank {node_rank}"
            " --dist-init-addr {dist_init_addr}")
    return {
        "name": "span-test", "tp": 8, "gpus_per_node": 4,
        "cp_port": 29800, "relay_port": 8000,
        "instances": [
            {"name": "X", "model": "m/pro", "node_index": 0,
             "span": [{"node_index": 0, "gpus": [0, 1]},
                      {"node_index": 1, "gpus": [0, 1]},
                      {"node_index": 2, "gpus": [0, 1]},
                      {"node_index": 3, "gpus": [0, 1]}],
             "port": 30000, "cp_base": 0, "max_total_tokens": 131072,
             "launch_cmd": tmpl},
        ],
        "spares": [
            {"name": "SX", "serves": "X", "node_index": 4,
             "span": [{"node_index": 4, "gpus": [0, 1, 2, 3]},
                      {"node_index": 5, "gpus": [0, 1, 2, 3]}],
             "port": 31000, "cp_base": 8, "max_total_tokens": 131072,
             "launch_cmd": tmpl},
        ],
    }


def test_span_topo_validates_and_emits():
    t = span_topo()
    topo.validate(t)
    assert topo.node_count(t) == 6
    assert topo.world_size(t) == 16
    shell = topo.emit_shell(t)
    emitted = parse_emitted(shell)
    assert emitted["TOPO_NODE_COUNT"] == "6"
    assert emitted["INST_X_SPAN_NNODES"] == "4"
    assert emitted["INST_X_SPAN_NODE_INDEXES"] == "0 1 2 3"
    assert emitted["INST_X_SPAN_GPUS_0"] == "0 1"
    assert emitted["INST_X_SPAN_GPUS_3"] == "0 1"
    assert emitted["SPARE_SX_SPAN_NNODES"] == "2"
    assert emitted["SPARE_SX_SPAN_NODE_INDEXES"] == "4 5"
    assert emitted["SPARE_SX_SPAN_GPUS_1"] == "0 1 2 3"
    got, stderr = eval_roundtrip(shell, list(emitted))
    assert stderr == ""
    assert got == emitted


def test_span_free_topology_emits_no_span_vars():
    shell = topo.emit_shell(two_instance_topo())
    assert "SPAN" not in shell


def test_tp_exceeds_without_span_refusal_names_capability():
    t = two_instance_topo()
    t["tp"] = 8
    with pytest.raises(ValueError, match="declare no span"):
        topo.validate(t)


def test_span_gpu_count_must_equal_tp():
    t = span_topo()
    t["instances"][0]["span"][0]["gpus"] = [0]  # 7 != tp 8
    with pytest.raises(ValueError, match="covers 7 gpus but tp=8"):
        topo.validate(t)


def test_span_head_anchor_mismatch_refusal():
    t = span_topo()
    t["instances"][0]["node_index"] = 1
    with pytest.raises(ValueError, match="head piece"):
        topo.validate(t)


def test_span_duplicate_node_refusal():
    t = span_topo()
    t["instances"][0]["span"][1]["node_index"] = 0
    with pytest.raises(ValueError, match="twice"):
        topo.validate(t)


def test_span_gpu_out_of_range_refusal():
    t = span_topo()
    t["instances"][0]["span"][0]["gpus"] = [0, 4]  # gpus_per_node=4
    with pytest.raises(ValueError, match="outside"):
        topo.validate(t)


def test_span_node_gpu_collision_refusal():
    t = span_topo()
    # spare piece 0 collides with the active's node-0 piece
    t["spares"][0]["span"] = [{"node_index": 0, "gpus": [0, 1, 2, 3]},
                              {"node_index": 5, "gpus": [0, 1, 2, 3]}]
    t["spares"][0]["node_index"] = 0
    with pytest.raises(ValueError, match="claimed by both"):
        topo.validate(t)


def test_span_unequal_piece_widths_refused():
    """sglang multi-node TP assigns exactly tp/nnodes
    ranks per node, unequal span pieces would validate but could never
    implement the advertised r-th-pair mapping."""
    t = span_topo()
    t["instances"][0]["span"] = [
        {"node_index": 0, "gpus": [0, 1, 2]},
        {"node_index": 1, "gpus": [0, 1, 2]},
        {"node_index": 2, "gpus": [0, 1]},
    ]
    with pytest.raises(ValueError, match="EQUAL width"):
        topo.validate(t)


def test_span_instance_spare_name_collision_refused():
    """With spans present, an instance and spare
    sharing a name would collide on the kind-agnostic emit namespaces."""
    t = span_topo()
    t["spares"][0]["name"] = "X"
    with pytest.raises(ValueError, match="share name"):
        topo.validate(t)
