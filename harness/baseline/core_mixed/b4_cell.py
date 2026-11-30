#!/usr/bin/env python3
"""Resolve one B4 cell from its registration and one-node C0 topology.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex

SCHEMA = "e39.b4_cell.v1"
MX_SCHEMA = "e39.b4mx_cell.v1"  # B4MX: a mixed-stop cell, refused by the unchanged b4fix loader (a misrouted queue never runs)
FRACTIONS = {"low": .25, "medium": .5, "high": .75}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def absolute(path, root):
    return str((Path(root) / path).resolve())


def finite(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= minimum:
        raise ValueError(f"{name} must be finite and greater than {minimum}")
    return value


def topology(path):
    obj = json.loads(Path(path).read_text())
    if len(obj.get("instances", [])) != 1 or obj.get("spares"):
        raise ValueError("B4 C0 needs one instance and no protected spare")
    inst = obj["instances"][0]
    cmd = shlex.split(inst["launch_cmd"])
    if obj.get("tp") != 4 or len(inst.get("span", [])) != 1 or inst["span"][0]["gpus"] != [0, 1, 2, 3]:
        raise ValueError("B4 needs one four-GPU TP4 or DP4 node per copy")
    if inst.get("node_index") != 0 or inst["span"][0].get("node_index") != 0:
        raise ValueError("the one-node C0 topology must use node_index 0")
    armed = ("GHOSTSERVE_E37=1", "GHOSTSERVE_ARM_CONTRACT=1", "GHOSTSERVE_DSV4_DP_PARITY=1",
             "GHOSTSERVE_DSV4_DP_RESUME=1", "GHOSTSERVE_DENSE_TP=1")
    forbidden = ('GHOSTSERVE_DENSE_TP_RECOVER_KV', 'GHOSTSERVE_DENSE_TP_ALLOW_INCR_NOAUDIT')
    if any(word.startswith(key+'=') for key in forbidden for word in cmd):
        raise ValueError('B4 topology cannot carry a B3 recovery or audit bypass key')
    if any(x in cmd for x in armed) or "--disable-cuda-graph" in cmd:
        raise ValueError("B4 requires unprotected C0 with decode graphs enabled")
    model = inst["model"]
    tok = inst.get("tokenizer") or inst.get("tokenizer_path") or model
    if "--tokenizer-path" in cmd:
        tok = cmd[cmd.index("--tokenizer-path") + 1].format(model=model)
    model_path = model
    if inst.get("model_key") == "g45a":
        model = inst["load_client"]["model"]
    dp = 4 if "--enable-dp-attention" in cmd else 1
    if dp == 4 and ("--dp-size" not in cmd or cmd[cmd.index("--dp-size") + 1] != "4"):
        raise ValueError("only DP4 attention is registered for B4")
    port = inst["port"]
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid topology endpoint port")
    ep = int(cmd[cmd.index("--ep-size") + 1]) if "--ep-size" in cmd else 1
    result = {"path": str(Path(path).resolve()), "sha256": digest(path), "model": model, "tokenizer": tok,
            "port": port, "dp": dp, "layout": ("DP4" if dp == 4 else "TP4") + (f"_EP{ep}" if ep > 1 else ""),
            "readiness_timeout_s": inst.get("readiness_timeout_s", 1800), "instance": inst["name"]}
    if inst.get("model_key") == "g45a":
        result["model_path"] = model_path
    return result


def mixed_ok(c):
    """B4MX: the mixed stop block. A B4, B4K or RS (RB) AgentX cell only,
    with its long request rule."""
    m = c["mixed"]
    num = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
    if c["method"] not in ("B4", "B4K", "RS") or c["workload"] != "agentx" or not c.get("long_min_tokens"):
        raise ValueError("a mixed stop is a B4, B4K or RS AgentX cell with long_min_tokens")
    if not isinstance(m, dict) or m.get("schema") != "e39.b4mx.mixed.v1":
        raise ValueError("mixed: expected the e39.b4mx.mixed.v1 block")
    if not all(num(m.get(k)) for k in ("fraction_max", "prefill_tok_s", "traffic_after_s")):
        raise ValueError("mixed: fraction_max, prefill_tok_s and traffic_after_s are finite numbers")
    if type(m.get("committed_tokens")) is not int or not 0 < m["committed_tokens"] < m["fraction_max"] * c["long_min_tokens"]:
        raise ValueError("mixed: committed_tokens is an integer below fraction_max x long_min_tokens")
    if not 0 < m["fraction_max"] < 1 or m["prefill_tok_s"] <= 0 or not 5 <= m["traffic_after_s"] <= 120:
        raise ValueError("mixed: 0 < fraction_max < 1, prefill_tok_s > 0, traffic_after_s in [5, 120]")
    if m.get("selector") != "mixed:%d" % m["committed_tokens"] or not m.get("prefill_source"):
        raise ValueError("mixed: the selector names the committed tokens and the prefill rate names its source")
    if c["warmup_s"] < m["traffic_after_s"]:
        raise ValueError("mixed: the hard end (warmup_s + duration_s + timeout_s) must cover the traffic delay")


def load(path, root=None, registration_only=False):
    root = root or os.environ.get("E39_REPO") or str(Path(__file__).resolve().parents[3])
    c = json.loads(Path(path).read_text())
    if c.get("schema") not in (SCHEMA, MX_SCHEMA) or (c.get("schema") == MX_SCHEMA) != ("mixed" in c):
        raise ValueError("expected e39.b4_cell.v1 registration, or e39.b4mx_cell.v1 with its mixed block")
    c.setdefault("method", "B4")
    if c["method"] not in ("B4", "B4K", "RS"):
        raise ValueError("the reroute runner supports B4, B4K and RS")
    c["topology"] = absolute(c["topology"], root)
    t = topology(c["topology"])
    if c.get("topology_sha256") != t["sha256"]:
        raise ValueError("topology bytes differ from the registered sha256")
    if c.get("workload") not in ("fixed", "sharegpt", "agentx"):
        raise ValueError("workload must be fixed, sharegpt or agentx")
    c["resolved"] = t
    c["cell_sha256"] = digest(path)
    c["cell_path"] = str(Path(path).resolve())
    c.setdefault("seed", 1)
    c.setdefault("traffic_seed", 1)
    c.setdefault("slot", 1)
    c.setdefault("max_new", 1024)
    c.setdefault("at_token", 300)
    c.setdefault("headroom", 256)
    c.setdefault("prompt_repeat", 0)
    c.setdefault("warmup_s", 300 if c["workload"] != "fixed" else 0)
    c.setdefault("duration_s", 1440)
    c.setdefault("timeout_s", 900)
    c.setdefault("ranks", [0, 1, 2, 3, 3] if t["dp"] == 4 and c["workload"] != "fixed"
                 else [0, 1, 2, 3] if t["dp"] == 4 else [0, 0, 0, 0])
    if c.get("reroute", "full") != "full":
        raise ValueError("reroute is full (every request of the stopped instance to the receiver) or absent")
    if "long_min_tokens" in c and (type(c["long_min_tokens"]) is not int or c["long_min_tokens"] < 1):
        raise ValueError("long_min_tokens must be a positive integer")
    if c.get("stop_plan"):
        c["stop_plan"] = absolute(c["stop_plan"], root)
        if c.get("stop_plan_sha256") != digest(c["stop_plan"]):
            raise ValueError("Mendset twin stop plan bytes changed")
        plan = json.loads(Path(c["stop_plan"]).read_text())
        choices = [s for s in plan["slots"] if s["slot"] == c["slot"]]
        schemas = ("e39.random_stop_plan.v2", "e39.random_stop_plan.h8_context.v1")
        if c.get("model_key") == "g45a":
            schemas += ("e39.random_stop_plan.h9_context.v1",)
        if plan.get("schema") not in schemas or len(choices) != 1:
            raise ValueError("expected one slot of the Mendset twin v2 plan")
        choice = choices[0]
        if (c.get("stop_rank"), c["at_token"], str(c["seed"])) != (choice["rank"], choice["stop_token"], str(plan["seed"])):
            raise ValueError("B4 rank, token and seed must match the Mendset twin slot")
    if c.get("anchor_prompts"):
        c["anchor_prompts"] = absolute(c["anchor_prompts"], root)
        if c.get("anchor_prompts_sha256") != digest(c["anchor_prompts"]):
            raise ValueError("anchor token file differs from registration")
        prompts = json.loads(Path(c["anchor_prompts"]).read_text())
        if prompts.get("schema") != "e39.draw_prompts.v1" or len(prompts.get("ids", [])) != len(c["ranks"]):
            raise ValueError("anchor token file must use the Mendset prompt schema and stream count")
        if any(not ids or any(type(x) is not int or x < 0 for x in ids) for ids in prompts["ids"]):
            raise ValueError("invalid anchor input IDs")
        c["anchor_input_lengths"] = [len(ids) for ids in prompts["ids"]]
        if c.get("input_tokens") is not None and any(len(ids) != c["input_tokens"] for ids in prompts["ids"]):
            raise ValueError("anchor token count differs from the exact context registration")
    elif c.get("input_tokens") is not None:
        raise ValueError("exact contexts need the Mendset twin anchor token file")
    for name in ("seed", "traffic_seed", "slot", "max_new", "at_token", "headroom", "prompt_repeat"):
        if type(c[name]) is not int or c[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not c["ranks"] or any(type(r) is not int or r < 0 or r >= t["dp"] for r in c["ranks"]):
        raise ValueError("stream ranks must match topology DP size, TP streams use rank 0")
    if c["at_token"] <= 0 or c["max_new"] - c["headroom"] <= c["at_token"]:
        raise ValueError("stop token must leave the registered headroom")
    if "stop_window" in c:
        from b4_ready import window
        window(c)
    finite(c["timeout_s"], "timeout_s")
    finite(c["duration_s"], "duration_s")
    if isinstance(c["warmup_s"], bool) or not isinstance(c["warmup_s"], (int, float)) or not math.isfinite(c["warmup_s"]) or c["warmup_s"] < 0:
        raise ValueError("warmup_s must be finite and nonnegative")
    if c["traffic_seed"] != 1:
        raise ValueError("ShareGPT traffic seed is fixed at 1 across stop slots")
    if c.get("stop_rank") is not None and c["stop_rank"] not in (1, 2, 3):
        raise ValueError("stop rank must be 1, 2 or 3")
    if c["workload"] != "fixed" and c["duration_s"] <= c["warmup_s"]:
        raise ValueError("arrivals must extend beyond the warmup")
    pending = c.get("capacity_pending") is True
    if pending:
        if c.get("model_key") != "g45a" or (c["workload"] == "sharegpt" and c.get("load") not in FRACTIONS):
            raise ValueError("invalid pending capacity registration")
        if any(c.get(k) is not None for k in ("rate", "c0_capacity_rps", "capacity_sha256")):
            raise ValueError("pending capacity cannot contain invented measurements")
    if not registration_only and any(c.get(k) for k in ("capacity_pending", "decode_pending", "runtime_pending")):
        raise ValueError("GLM measurement or runtime prerequisite pending")
    if c.get("model_key") == "g45a":
        c["registration_root"] = str(Path(root).resolve())
        if not pending:
            from g45a_evidence import validate
            validate(c, root)
    if c["workload"] == "sharegpt" and not pending:
        if c.get("load") not in FRACTIONS:
            raise ValueError("ShareGPT load must be low, medium or high")
        capacity = finite(c.get("c0_capacity_rps"), "measured c0_capacity_rps")
        if not c.get("capacity_source"):
            raise ValueError("the measured C0 capacity needs a source")
        c["capacity_source"] = absolute(c["capacity_source"], root)
        if c.get("capacity_sha256") != digest(c["capacity_source"]):
            raise ValueError("capacity evidence bytes differ from registration")
        evidence = json.loads(Path(c["capacity_source"]).read_text())
        if (evidence.get("schema") != "e39.h8.capacity_rates.v1" or evidence.get("measured") is not True
                or evidence.get("arm") != "C0" or evidence.get("model") != t["model"]
                or evidence.get("capacity_req_s") != capacity):
            raise ValueError("capacity artifact differs from this model's measured C0 capacity")
        for run in evidence.get("source", []):
            for source, expected in run.get("sha256", {}).items():
                if digest(source) != expected:
                    raise ValueError("underlying capacity measurement changed: " + source)
        c["rate"] = finite(c.get("rate", capacity * FRACTIONS[c["load"]]), "rate")
        if abs(c["rate"] - float(evidence["rates"][c["load"]])) > 1e-9:
            raise ValueError("offered rate differs from the measured C0 rate artifact")
        if abs(c["rate"] / capacity - FRACTIONS[c["load"]]) > .03:
            raise ValueError("rate is outside the registered capacity fraction tolerance")
        c["dataset"] = absolute(c["dataset"], root)
        if c.get("dataset_sha256") != digest(c["dataset"]):
            raise ValueError("ShareGPT dataset bytes differ from registration")
    if c["workload"] == "agentx":
        for name in ("agentx_client", "subset", "registered"):
            c[name] = absolute(c[name], root)
        if c.get("agentx_client_sha256") != digest(c["agentx_client"]):
            raise ValueError("AgentX client bytes differ from registration")
        if c["slot"] not in (1, 2, 3):
            raise ValueError("AgentX slot must be 1, 2 or 3")
        sub = json.loads(Path(c["subset"]).read_text())
        if str(sub.get("schema", "")).startswith("e39.h12."):  # the long-load subsets
            if t["dp"] == 4 and c.get("stop_rank") not in sub.get("dp_ranks", []):
                raise ValueError("a Flash load cell stops a busy rank of its subset (dp_ranks %s)" % sub.get("dp_ranks"))
            # LongBench never repeats an item: its anchor in flight is the stop proof, a long background request is not
            c["long_inflight_required"] = sub["schema"] != "e39.h12.longbench_subset.v1"
    if re.search(r"[^A-Za-z0-9_./-]", c["topology"]):
        raise ValueError("topology path must be a literal wrapper argument")
    env = c.get("launch_env", {})
    if any(key in env for key in ('GHOSTSERVE_DENSE_TP_RECOVER_KV', 'GHOSTSERVE_DENSE_TP_ALLOW_INCR_NOAUDIT')):
        raise ValueError('B4 launch_env forbids B3 recovery and audit bypass keys, even empty values')
    if not env.get("PYTHONPATH") or not c.get("build"):
        raise ValueError("register the C0 build and its PYTHONPATH")
    for key, value in env.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or not isinstance(value, str) or re.search(r"[\s'\"`$\\;&|<>()]", value):
            raise ValueError("launch_env values must be literal shell words")
        if key in {x.split("=")[0] for x in ("GHOSTSERVE_E37=1", "GHOSTSERVE_ARM_CONTRACT=1",
                                            "GHOSTSERVE_DSV4_DP_PARITY=1", "GHOSTSERVE_DSV4_DP_RESUME=1",
                                            "GHOSTSERVE_DENSE_TP=1")} and value not in ("", "0"):
            raise ValueError("launch_env cannot arm C0")
        if key in ("GHOSTSERVE_TOPOLOGY", "GHOSTSERVE_STEP_HOSTS", "GHOSTSERVE_STEP_NAME", "GHOSTSERVE_WORK_JOBID",
                   "GHOSTSERVE_TMUX_SOCK", "LD_PRELOAD"):
            raise ValueError("launch_env cannot override lane identity or preload code")
    if "mixed" in c:
        mixed_ok(c)
    if c["method"] == "B4K":
        from b4k_tier import validate_cell
        validate_cell(c)
    elif "--enable-hierarchical-cache" in shlex.split(json.loads(Path(c["topology"]).read_text())["instances"][0]["launch_cmd"]):
        raise ValueError("a tier-enabled reroute must be labelled B4K")
    if c["method"] == "RS":
        from rs_runtime import validate_cell
        validate_cell(c)
        if 'client_capacity_file' in c['rs']:
            c['rs']['client_capacity_file'] = absolute(c['rs']['client_capacity_file'], root)
    return c


def shell(c):
    t = c["resolved"]
    if any(c.get(k) for k in ("capacity_pending", "decode_pending", "runtime_pending")):
        raise ValueError("pending cell has no execution environment")
    if c.get("model_key") == "g45a":
        from g45a_evidence import validate
        validate(c, c["registration_root"])
    values = {"CFG": c["topology"], "PR": c["prompt_repeat"], "BLPR": "", "K": c["at_token"],
              "READY": math.ceil(c["warmup_s"] + c["timeout_s"]),
              "CW": math.ceil(c["duration_s"] + c["timeout_s"]), "H8_MAX_NEW": c["max_new"],
              "H8_HEADROOM": c["headroom"], "H8_RANKS": ",".join(map(str, c["ranks"])),
              "H8_PORT": t["port"], "START_WAIT": t["readiness_timeout_s"],
              "H8_CELL": c["cell_path"], "C0ENV": " ".join(k + "=" + v for k, v in c["launch_env"].items())}
    values["H8_STOP_RANK"] = c.get("stop_rank", "")
    values["H8_METHOD"] = c.get("method", "B4")
    values["H8_ARM"] = c.get("method", "B4").lower()
    if c.get("method") == "B4K":
        from b4k_tier import page_size
        values["H8_KV_BLOCK"] = page_size(t["model"])
    else:
        values["H8_KV_BLOCK"] = 1
    values["H8_MATCHED_LANE"] = c.get("matched_lane", "")
    if c.get("method") == "RS":
        if 'client_capacity_file' in c['rs']:
            values['H8_RS3'] = 1
        values["RS_WARM_TIMEOUT"] = c["rs"]["warm_timeout_s"]
        values["RS_SAME_NODE"] = int(c["rs"].get("restart") == "same_node")
        values["RS_REBOOT_WAIT_S"] = c["rs"].get("reboot_wait_s", 0)
    if c.get("model_key") == "g45a":
        values["H8_G45A"] = 1
        for key in ("HF_HUB_CACHE", "HF_HUB_OFFLINE"):
            values[key] = c["launch_env"][key]
    return "\n".join(("export " if k in ("HF_HUB_CACHE", "HF_HUB_OFFLINE") else "") + k + "=" + shlex.quote(str(v)) for k, v in values.items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cell")
    p.add_argument("--root")
    p.add_argument("--shell", action="store_true")
    p.add_argument("--registration-only", action="store_true")
    a = p.parse_args()
    c = load(a.cell, a.root, registration_only=a.registration_only)
    print(shell(c) if a.shell else json.dumps(c, indent=2))


if __name__ == "__main__":
    main()
