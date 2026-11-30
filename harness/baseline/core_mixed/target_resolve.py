#!/usr/bin/env python3
"""Topology-aware stop target for the baseline driver.

Usage: target_resolve.py --topology configs/X.json --hosts h1,h2 --rank R [--out target.json]
       target_resolve.py --topology configs/X.json --hosts h1,h2 --all --out dryrun.json   (every stoppable rank)
Exit 0 resolved, 2 refused (the reason on stderr and in --out as {"refused": reason}).
"""
import argparse
import hashlib
import json
import re
import sys


class Refused(Exception):
    pass


def flag(cmd, name, default=None):
    m = re.search(r"(?:^|\s)%s[ =](\d+)" % re.escape(name), cmd)
    return int(m.group(1)) if m else default


def layout(cfg):
    if not cfg.get("instances"):
        raise Refused("the topology has no instance")
    inst = cfg["instances"][0]
    tp, cmd = int(cfg["tp"]), inst["launch_cmd"]
    if re.search(r"--(dp|ep|pp|attn-cp|moe-dp)-size[ =]\{", cmd):
        raise Refused("a parallel size is a template placeholder: the layout cannot be read from the config")
    for bad in ("--pp-size", "--pipeline-parallel-size", "--attn-cp-size", "--moe-dp-size"):
        if (flag(cmd, bad, 1) or 1) > 1:
            raise Refused("unsupported layout: %s > 1" % bad)
    dp = flag(cmd, "--dp-size", 1)
    dp_attn = "--enable-dp-attention" in cmd.split() and dp > 1
    if dp > 1 and not dp_attn:
        raise Refused("unsupported layout: --dp-size %d without --enable-dp-attention" % dp)
    ep = flag(cmd, "--ep-size", 1)
    if tp % dp or tp % ep:
        raise Refused("tp %d is not a multiple of dp %d and ep %d" % (tp, dp, ep))
    span = inst.get("span") or [{"node_index": inst.get("node_index", 0), "gpus": list(range(tp))}]
    per = [len(e["gpus"]) for e in span]
    if sum(per) != tp or len(set(per)) != 1:
        raise Refused("the span %s does not tile tp %d evenly" % (per, tp))
    return inst, tp, (dp if dp_attn else None), ep, span


def resolve(cfg, hosts, rank, topo_name=""):
    inst, tp, dp, ep, span = layout(cfg)
    ingest = int(cfg.get("ingest_rank", 0))
    if rank == 0 or rank == ingest:
        raise Refused("rank %d writes the commit marker and takes the requests: never a target" % rank)
    if not 0 < rank < tp:
        raise Refused("rank %d is out of range 1 to %d" % (rank, tp - 1))
    per = tp // len(span)
    if not 0 <= ingest < tp:
        raise Refused("ingest rank %d is out of range 0 to %d" % (ingest, tp - 1))
    entry = span[rank // per]
    if entry["node_index"] >= len(hosts):
        raise Refused("node index %d has no step host in %s" % (entry["node_index"], hosts))
    tag = "sglang::scheduler"
    if dp is not None:
        tag += "_DP%d" % (rank // (tp // dp))
    if tp > 1:
        tag += "_TP%d" % rank
    if ep > 1:
        tag += "_EP%d" % (rank // (tp // ep))
    return {"rank": rank, "instance": inst["name"], "host": hosts[entry["node_index"]], "node_index":
            entry["node_index"], "local_gpu": entry["gpus"][rank % per], "cmdline_tag": tag, "tp": tp,
            "dp_attention_size": dp, "ep": ep, "nnodes": len(span), "ingest_rank": ingest,
            "ingest_host": hosts[span[ingest // per]["node_index"]], "topology": topo_name}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True)
    ap.add_argument("--hosts", required=True, help="the lane's GHOSTSERVE_STEP_HOSTS, comma separated")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rank", type=int)
    g.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = open(a.topology, "rb").read()
    cfg, hosts = json.loads(raw), [h for h in a.hosts.split(",") if h]
    try:
        if a.all:
            tp = int(cfg["tp"])
            out = {"schema": "e39_b4_target_dryrun_v1", "topology": a.topology,
                   "topology_sha256": hashlib.sha256(raw).hexdigest(), "hosts": hosts,
                   "targets": [resolve(cfg, hosts, r, a.topology) for r in range(1, tp)
                               if r != int(cfg.get("ingest_rank", 0))]}
        else:
            out = dict(resolve(cfg, hosts, a.rank, a.topology), schema="e39_b4_target_v1",
                       topology_sha256=hashlib.sha256(raw).hexdigest())
        rc = 0
    except (Refused, KeyError, ValueError, TypeError) as e:
        out, rc = {"refused": "%s: %s" % (type(e).__name__, e)}, 2
        print("target_resolve.py: refused: %s" % out["refused"], file=sys.stderr)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out))
    return rc


if __name__ == "__main__":
    sys.exit(main())
