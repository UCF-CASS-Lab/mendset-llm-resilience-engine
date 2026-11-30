"""config-driven topology.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "ghostserve_topology.json",
)

# global default for the slot-alignment invariant (a spare's KV pool
# must be slot-identical to its served instance's - recovery writes at the
# survivor's slot indices).
DEFAULT_MAX_TOTAL_TOKENS = 130000


def _sq(v: Any) -> str:
    """Shell-single-quote a value so `eval` treats it as ONE literal word
    """
    return "'" + str(v).replace("'", "'\\''") + "'"


def _check_optional_keys(e: Dict[str, Any], label: str) -> None:
    """validate the OPTIONAL per-entry keys when present."""
    if "mem_fraction" in e:
        f = e["mem_fraction"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) \
                or not (0.0 < float(f) <= 1.0):
            raise ValueError(
                f"topology: {label} mem_fraction must be a number in (0, 1], "
                f"got {f!r}")
    for k in ("max_total_tokens", "parity_shm_mb", "readiness_timeout_s"):
        if k in e:
            v = e[k]
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError(
                    f"topology: {label} {k} must be a positive int, got {v!r}")
    if "env_prefix" in e:
        # OPTIONAL absolute conda env prefix the
        # instance's processes activate.
        # Absent = the launcher's default
        # env.
        v = e["env_prefix"]
        if not isinstance(v, str) or not os.path.isabs(v):
            raise ValueError(
                f"topology: {label} env_prefix must be an absolute path "
                f"string, got {v!r}")
    if "launch_cmd" in e:
        # OPTIONAL per-instance launch-command template overriding the
        # dispatcher's hardcoded `python -m sglang.launch_server` line (the
        # upstream V4 stack launches via `sglang serve` with its own posture
        # flags). Placeholders the dispatcher substitutes: {python} {model}
        # {tp} {port} {mem_fraction} {max_total_tokens}. Shell env must use
        # `env K=V ...` form (the dispatcher wraps the command in
        # `bash -c "exec ..."` to keep pid-file semantics). Absent = the
        # dispatcher's built-in launch line, byte-identical.
        v = e["launch_cmd"]
        if not isinstance(v, str) or not v.strip():
            raise ValueError(
                f"topology: {label} launch_cmd must be a non-empty string, "
                f"got {v!r}")
    if "json_model_override_args" in e:
        # SGLang --json-model-override-args (e.g. Qwen2.5 YaRN 128k).
        # A dict; serialized + base64-encoded on emit so it survives BOTH
        # launch paths' nested quoting (the head-local subshell and the remote
        # srun bash -c) with zero quote escaping.
        ov = e["json_model_override_args"]
        if not isinstance(ov, dict):
            raise ValueError(
                f"topology: {label} json_model_override_args must be a JSON "
                f"object, got {type(ov).__name__}")
        try:
            json.dumps(ov)
        except (TypeError, ValueError) as ex:
            raise ValueError(
                f"topology: {label} json_model_override_args is not "
                f"JSON-serializable: {ex}")


def _effective_max_total_tokens(e: Dict[str, Any],
                                topo: Dict[str, Any]) -> int:
    if "max_total_tokens" in e:
        return int(e["max_total_tokens"])
    return int(topo.get("max_total_tokens", DEFAULT_MAX_TOTAL_TOKENS))


def _entry_node_indexes(e: Dict[str, Any]) -> List[int]:
    """the node indexes an entry occupies — the span
    pieces' nodes for a spanning entry, else the scalar node_index."""
    if "span" in e:
        return [int(p["node_index"]) for p in e["span"]]
    return [int(e["node_index"])]


def _check_span(e: Dict[str, Any], tp: int, gpus_per_node: int,
                label: str) -> None:
    """validate a per-entry `span` — an ORDERED list of
    {node_index, gpus:[...]} pieces; rank r of the instance is the r-th
    (node, gpu) pair in piece order. The entry's scalar node_index must equal
    the head piece's node (the head piece owns the HTTP port, the canonical
    log, and readiness)."""
    span = e["span"]
    if not isinstance(span, list) or not span:
        raise ValueError(f"topology: {label} span must be a non-empty list")
    total = 0
    seen_nodes: List[int] = []
    for k, piece in enumerate(span):
        if not isinstance(piece, dict):
            raise ValueError(
                f"topology: {label} span[{k}] must be an object, "
                f"got {piece!r}")
        ni = piece.get("node_index")
        gpus = piece.get("gpus")
        if isinstance(ni, bool) or not isinstance(ni, int) or ni < 0:
            raise ValueError(
                f"topology: {label} span[{k}].node_index must be a "
                f"non-negative int, got {ni!r}")
        if not isinstance(gpus, list) or not gpus:
            raise ValueError(
                f"topology: {label} span[{k}].gpus must be a non-empty "
                f"list, got {gpus!r}")
        for g in gpus:
            if isinstance(g, bool) or not isinstance(g, int) \
                    or not (0 <= g < gpus_per_node):
                raise ValueError(
                    f"topology: {label} span[{k}].gpus entry {g!r} outside "
                    f"[0, gpus_per_node={gpus_per_node})")
        if len(set(gpus)) != len(gpus):
            raise ValueError(
                f"topology: {label} span[{k}].gpus has duplicates: {gpus}")
        if ni in seen_nodes:
            raise ValueError(
                f"topology: {label} span lists node_index {ni} twice")
        seen_nodes.append(ni)
        total += len(gpus)
    if total != tp:
        raise ValueError(
            f"topology: {label} span covers {total} gpus but tp={tp} "
            f"(rank r = r-th (node,gpu) pair; counts must match exactly)")
    # sglang's multi-node TP assigns EXACTLY
    # tp_size // nnodes ranks per node (engine.py) - an unequal span would
    # validate here but could never implement the advertised r-th-pair
    # mapping. Refuse until sglang supports unequal widths.
    widths = {len(p["gpus"]) for p in span}
    if len(widths) != 1 or tp % len(span) != 0:
        raise ValueError(
            f"topology: {label} span pieces must all have EQUAL width "
            f"(tp/nnodes ranks per node, sglang's multi-node TP layout); "
            f"got widths {sorted(len(p['gpus']) for p in span)} for tp={tp}")
    if int(e["node_index"]) != int(span[0]["node_index"]):
        raise ValueError(
            f"topology: {label} node_index={e['node_index']} must equal the "
            f"head piece's span[0].node_index={span[0]['node_index']}")


def load(path: str = None) -> Dict[str, Any]:
    p = path or os.environ.get("GHOSTSERVE_TOPOLOGY") or DEFAULT_PATH
    with open(p) as f:
        topo = json.load(f)
    validate(topo)
    return topo


def validate(topo: Dict[str, Any]) -> None:
    insts: List[dict] = topo.get("instances") or []
    spares: List[dict] = topo.get("spares") or []
    if not insts:
        raise ValueError("topology: at least one active instance required")
    tp = int(topo.get("tp", 0))
    if tp < 2:
        raise ValueError("topology: tp must be >= 2")
    gpus_per_node = int(topo.get("gpus_per_node", tp))
    # the historical refusal below is REPLACED by a
    # proven capability, not deleted - an entry may declare an explicit
    # `span` (ordered {node_index, gpus} pieces; rank r = r-th (node,gpu)
    # pair) and then its TP ranks may span nodes. Entries WITHOUT a span
    # still hit the exact refusal when tp exceeds one node.
    for e in insts + spares:
        if "span" in e:
            _check_span(e, tp, gpus_per_node, f"entry {e.get('name')}")
    if tp > gpus_per_node:
        spanless = [e.get("name") for e in insts + spares if "span" not in e]
        if spanless:
            raise ValueError(
                f"topology: tp={tp} exceeds gpus_per_node={gpus_per_node} "
                f"(one instance's TP ranks must fit on one node), entries "
                f"{spanless} declare no span; a multi-node instance needs an "
                f"explicit rank->(node,gpu) span")
    if any("span" in e for e in insts + spares):
        # with spans present, an instance and a
        # spare sharing a name would collide on the kind-agnostic emit
        # namespace surfaces - refuse. (Span-free topologies keep the exact
        # pre-span validation surface.)
        shared = {str(i.get("name")) for i in insts} \
            & {str(s.get("name")) for s in spares}
        if shared:
            raise ValueError(
                f"topology: instance and spare share name(s) {sorted(shared)}"
                f", refused when any entry spans (emit-namespace collision)")
        # Spanning makes (node, gpu) claims explicit - refuse collisions
        # across the whole topology. Span-free topologies keep the exact
        # pre-span validation surface (no new refusal class).
        occupied: Dict[Any, str] = {}
        for e in insts + spares:
            name = str(e.get("name"))
            if "span" in e:
                pairs = [(int(p["node_index"]), int(g))
                         for p in e["span"] for g in p["gpus"]]
            else:
                pairs = [(int(e["node_index"]), g) for g in range(tp)]
            for pair in pairs:
                if pair in occupied:
                    raise ValueError(
                        f"topology: node/gpu {pair} claimed by both "
                        f"{occupied[pair]} and {name}")
                occupied[pair] = name
    if "name" in topo and not isinstance(topo["name"], str):
        raise ValueError(
            f"topology: top-level name must be a string, got "
            f"{topo['name']!r}")
    if "max_total_tokens" in topo:
        v = topo["max_total_tokens"]
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(
                f"topology: top-level max_total_tokens must be a positive "
                f"int, got {v!r}")
    names = [i["name"] for i in insts]
    if len(set(names)) != len(names):
        raise ValueError("topology: duplicate instance names")
    # the control-plane keys are scoped by
    # serves_model (== the active instance's name by convention), NOT by a
    # general instance namespace - two actives with the same model tag would
    # collide on every reform-flow key. Refuse until instance-scoped keys
    # exist (documented future work). census fix: compare the real HF
    # model tags (the old check re-compared instance NAMES - vacuous).
    models = [i["model"] for i in insts]
    if len(set(models)) != len(models):
        raise ValueError(
            "topology: two active instances share a model tag, the "
            "control-plane keys are model-scoped; "
            "instance-scoped keys are future work")
    for e in insts + spares:
        _check_optional_keys(e, f"entry {e.get('name')}")
    inst_by_name = {i["name"]: i for i in insts}
    for s in spares:
        if s.get("serves") not in names:
            raise ValueError(
                f"topology: spare {s.get('name')} serves unknown instance "
                f"{s.get('serves')}")
        # Slot-alignment invariant: a spare's KV pool must be
        # slot-identical to its served instance's (recovery writes the
        # reconstructed rows at the survivor's slot indices).
        s_tok = _effective_max_total_tokens(s, topo)
        i_tok = _effective_max_total_tokens(inst_by_name[s["serves"]], topo)
        if s_tok != i_tok:
            raise ValueError(
                f"topology: spare {s.get('name')} max_total_tokens={s_tok} "
                f"!= served instance {s['serves']}'s {i_tok} "
                f"(slot-alignment invariant)")
        # same slot-alignment reasoning for the context override - a
        # spare serving a YaRN-128k instance must carry the same override so
        # its shadow KV pool geometry matches.
        s_ovr = s.get("json_model_override_args")
        i_ovr = inst_by_name[s["serves"]].get("json_model_override_args")
        if s_ovr != i_ovr:
            raise ValueError(
                f"topology: spare {s.get('name')} json_model_override_args "
                f"!= served instance {s['serves']}'s (slot-alignment "
                f"invariant; both must set the same override)")
        # same twin reasoning for env_prefix - a spare parked in a
        # DIFFERENT stack than its served instance would ship shadow state
        # from a divergent build (fork v0.5.9 vs upstream pools).
        if s.get("env_prefix") != inst_by_name[s["serves"]].get("env_prefix"):
            raise ValueError(
                f"topology: spare {s.get('name')} env_prefix "
                f"!= served instance {s['serves']}'s (twin invariant; the "
                f"spare must run the same stack it will serve)")
    # cp_base blocks must be disjoint and sized tp
    blocks = sorted(
        (int(e["cp_base"]), str(e["name"])) for e in insts + spares)
    for (a, an), (b, bn) in zip(blocks, blocks[1:]):
        if b < a + tp:
            raise ValueError(
                f"topology: cp_base blocks overlap: {an}@{a} and {bn}@{b} "
                f"(tp={tp})")
    ports = [int(e["port"]) for e in insts + spares]
    if len(set(ports)) != len(ports):
        raise ValueError("topology: duplicate ports")
    node_count = max(max(_entry_node_indexes(e))
                     for e in insts + spares) + 1
    if node_count < 1:
        raise ValueError("topology: bad node indices")


def world_size(topo: Dict[str, Any]) -> int:
    return int(topo["tp"]) * (len(topo["instances"]) + len(topo["spares"]))


def node_count(topo: Dict[str, Any]) -> int:
    return max(max(_entry_node_indexes(e))
               for e in topo["instances"] + topo["spares"]) + 1


def all_ports(topo: Dict[str, Any]) -> List[int]:
    ports = [int(e["port"]) for e in topo["instances"] + topo["spares"]]
    ports.append(int(topo.get("cp_port", 29800)))
    ports.append(int(topo.get("relay_port", 8000)))
    return ports


def _optional_entry_lines(prefix: str, e: Dict[str, Any]) -> List[str]:
    """emit the optional per-entry keys ONLY when present."""
    lines = []
    if "mem_fraction" in e:
        lines.append(f"{prefix}_MEM_FRACTION={_sq(e['mem_fraction'])}")
    if "max_total_tokens" in e:
        lines.append(f"{prefix}_MAX_TOTAL_TOKENS={_sq(int(e['max_total_tokens']))}")
    if "parity_shm_mb" in e:
        lines.append(f"{prefix}_PARITY_SHM_MB={_sq(int(e['parity_shm_mb']))}")
    if "json_model_override_args" in e:
        import base64
        b64 = base64.b64encode(
            json.dumps(e["json_model_override_args"]).encode()).decode()
        # base64 is [A-Za-z0-9+/=] only -> quote-safe in every launch layer
        lines.append(f"{prefix}_JSON_OVERRIDE_B64={_sq(b64)}")
    if "env_prefix" in e:
        lines.append(f"{prefix}_ENV_PREFIX={_sq(e['env_prefix'])}")
    if "readiness_timeout_s" in e:
        lines.append(
            f"{prefix}_READINESS_TIMEOUT_S={_sq(int(e['readiness_timeout_s']))}")
    if "launch_cmd" in e:
        # base64 like json_model_override_args - the template carries
        # spaces/quotes/braces and must survive both launch paths' nested
        # quoting with zero escaping.
        import base64
        b64 = base64.b64encode(e["launch_cmd"].encode()).decode()
        lines.append(f"{prefix}_LAUNCH_CMD_B64={_sq(b64)}")
    if "span" in e:
        # per-piece dispatch variables. Emitted ONLY for
        # spanning entries so span-free topologies keep a byte-identical
        # emit surface.
        span = e["span"]
        lines.append(f"{prefix}_SPAN_NNODES={_sq(len(span))}")
        lines.append(
            f"{prefix}_SPAN_NODE_INDEXES="
            + _sq(" ".join(str(int(p["node_index"])) for p in span)))
        for k, p in enumerate(span):
            lines.append(
                f"{prefix}_SPAN_GPUS_{k}="
                + _sq(" ".join(str(int(g)) for g in p["gpus"])))
    return lines


def emit_shell(topo: Dict[str, Any]) -> str:
    """KEY=VALUE lines the launch scripts eval. Instance-indexed variables
    use the instance NAME as the suffix (INST_X_MODEL, SPARE_SX_PORT, ...).
    census: every VALUE is shell-single-quoted so multi-word
    values (TOPO_INSTANCES='X Y') are eval-safe, replacing the fragile
    backslash-escaping that TOPO_ALL_PORTS used."""
    lines = [
        f"TOPO_TP={_sq(int(topo['tp']))}",
        f"TOPO_GPUS_PER_NODE={_sq(int(topo.get('gpus_per_node', topo['tp'])))}",
        f"TOPO_INGEST_RANK={_sq(int(topo.get('ingest_rank', 0)))}",
        f"TOPO_CP_PORT={_sq(int(topo.get('cp_port', 29800)))}",
        f"TOPO_RELAY_PORT={_sq(int(topo.get('relay_port', 8000)))}",
        f"TOPO_CP_WORLD={_sq(world_size(topo))}",
        f"TOPO_NODE_COUNT={_sq(node_count(topo))}",
        "TOPO_INSTANCES="
        + _sq(" ".join(i["name"] for i in topo["instances"])),
        "TOPO_SPARES=" + _sq(" ".join(s["name"] for s in topo["spares"])),
        "TOPO_ALL_PORTS="
        + _sq(" ".join(str(p) for p in all_ports(topo))),
    ]
    if "name" in topo:
        lines.append(f"TOPO_NAME={_sq(topo['name'])}")
    for i in topo["instances"]:
        n = i["name"]
        lines += [
            f"INST_{n}_MODEL={_sq(i['model'])}",
            f"INST_{n}_NODE_INDEX={_sq(int(i['node_index']))}",
            f"INST_{n}_PORT={_sq(int(i['port']))}",
            f"INST_{n}_CP_BASE={_sq(int(i['cp_base']))}",
        ]
        lines += _optional_entry_lines(f"INST_{n}", i)
    for s in topo["spares"]:
        n = s["name"]
        lines += [
            f"SPARE_{n}_SERVES={_sq(s['serves'])}",
            f"SPARE_{n}_NODE_INDEX={_sq(int(s['node_index']))}",
            f"SPARE_{n}_PORT={_sq(int(s['port']))}",
            f"SPARE_{n}_CP_BASE={_sq(int(s['cp_base']))}",
        ]
        lines += _optional_entry_lines(f"SPARE_{n}", s)
    return "\n".join(lines)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--emit-shell", action="store_true")
    ap.add_argument("--emit-ports", action="store_true")
    args = ap.parse_args()
    topo = load(args.path)
    if args.emit_shell:
        print(emit_shell(topo))
    elif args.emit_ports:
        print(" ".join(str(p) for p in all_ports(topo)))
    else:
        print(f"topology OK: {len(topo['instances'])} instances + "
              f"{len(topo['spares'])} spare instances, tp={topo['tp']}, "
              f"world={world_size(topo)}, nodes={node_count(topo)}")


if __name__ == "__main__":
    main()
