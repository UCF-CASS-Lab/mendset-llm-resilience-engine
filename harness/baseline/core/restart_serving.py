#!/usr/bin/env python3
"""Prove a first served token on restarted A while B4 arrivals continue.
"""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import threading
import time

import migrate_client as mc
from restart_clock import marker, tag_time, replay_component, host_port


def measure(draw, url, stop_tag, start_tag, lanes):
    d = Path(draw)
    stop = json.loads((d / "target_stop.json").read_text())
    ident = json.loads((d / "identity.json").read_text())
    before = json.loads((d / "model_identity.json").read_text())
    if stop.get("delivered") is not True or stop.get("state_observed") is not True:
        raise ValueError("no delivered and observed stop")
    client_host = socket.gethostname().split(".")[0]
    if stop.get("login_host") != client_host:
        raise ValueError("restart must be measured on the stop's client clock")
    original_url = json.loads((d / "draw.json").read_text())["argv"][4]
    if url != original_url or url not in before:
        raise ValueError("restart URL differs from original A")
    lane = ident["tag"].split("_")[1]
    if not stop_tag.startswith(f"stop_{lane}_") or not start_tag.startswith(f"start_{lane}_"):
        raise ValueError("restart tags differ from the draw's lane")
    S = stop["login_t_send_ns"] / 1e9
    if tag_time(stop_tag) + 1 < S:
        raise ValueError("restart teardown predates this stop")
    sk, sd, _ = marker(lanes, stop_tag)
    ak, ad, _ = marker(lanes, start_tag)
    if sk != "DONE" or ak != "DONE" or tag_time(start_tag) + 1 < sd:
        raise ValueError("restart needs ordered stop and start DONE records")
    txt = (Path(lanes) / ("." + start_tag + ".sh")).read_text()
    topo = re.search(r"GHOSTSERVE_TOPOLOGY='([^']*)'", txt)
    if not topo or topo.group(1) != ident["topology"]:
        raise ValueError("restart topology differs from this draw")
    now, bad = mc.model_identity([url])
    if bad or now[url] != before[url]:
        raise ValueError("restarted model or tokenizer differs")
    cell = json.loads((d / "cell.json").read_text()) if (d / "cell.json").exists() else None
    prompt = (cell or {}).get("restart_probe_ids") or mc.post_json(
        url, "/tokenize", {"prompt": f"Restart token probe {stop['login_t_send_ns']}."}, 60)["tokens"]
    rec = {"stream": -1, "prompt_ids": prompt, "ids": [], "rank_asked": 0}
    if cell is not None:
        rec["unrouted_tp"] = cell["resolved"]["dp"] == 1
    result = []
    replay_component(url, rec, 0, result, threading.Lock())
    probe = result[0]
    if not probe.get("ok"):
        raise ValueError("restart did not serve a validated first token: " + str(probe))
    proof = {"schema": "e39.b4_restart_serving.v1", "url": url, "model_info": now[url], "client_host": client_host,
             "stop_send_ns": stop["login_t_send_ns"], "stop_tag": stop_tag, "start_tag": start_tag,
             "t_first": probe["t_regain"], "served": True, "probe": probe,
             "live_stop_to_first_s": probe["t_regain"] - S,
             "stop_lane_s": sd - tag_time(stop_tag), "launch_to_ready_s": ad - tag_time(start_tag),
             "first_token_probe_s": probe["t_regain"] - probe["t_send"], "end_to_end_arm": False,
             "note": "Live instance restart under B4 routing. Probe is excluded from workload throughput and recompute."}
    mc.write_json(str(d / "restart_serving.json"), proof)
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("draw", "url", "stop-tag", "start-tag", "lanes"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    print(json.dumps(measure(a.draw, a.url, a.stop_tag, a.start_tag, a.lanes)))
