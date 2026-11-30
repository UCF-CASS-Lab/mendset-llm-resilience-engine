#!/usr/bin/env python3
"""Fail closed when a resumed B4 queue encounters another registration's draw."""
import json
from pathlib import Path
import sys

import b4_cell


def check(draw, cell, lane, host, active, receiver, rank):
    d = Path(draw)
    if (d / "no_stop.json").exists() or not (d / "draw.DONE").exists():
        raise ValueError("NO STOP or incomplete draw is never counted")
    c = b4_cell.load(cell)
    summary = json.loads((d / "summary.json").read_text())
    led = json.loads((d / "streams.json").read_text())
    dj = json.loads((d / "draw.json").read_text())
    ident = json.loads((d / "identity.json").read_text())
    method = c.get("method", "B4")
    if (summary.get("arm") != method.lower() or type(summary.get("valid")) is not bool
            or summary.get("cell", {}).get("cell_sha256") != c["cell_sha256"]
            or led.get("cell", {}).get("cell_sha256") != c["cell_sha256"]):
        raise ValueError("saved summary or client registration differs")
    if ident.get("topology_path") != c["topology"] or led.get("url") != active or led.get("migrate_url") != receiver:
        raise ValueError("saved topology or node pair differs")
    argv = dj.get("argv", [])
    if argv[:1] != ["migrate"] or argv[2:] != [lane, host, active, receiver, str(rank), str(c["at_token"])]:
        raise ValueError("saved driver arguments differ")
    env = dj.get("env", {})
    want = {"ARM": method.lower(), "RANKS": ",".join(map(str, c["ranks"])), "MAX_NEW": str(c["max_new"]),
            "HEADROOM": str(c["headroom"]), "B_LOAD_RANKS": "", "B_PREWARM_ON": "", "B_FLUSH": "1"}
    if any((env.get(k) or "") != v for k, v in want.items()):
        raise ValueError("saved draw environment differs")
    if method == "B4F":
        tier = json.loads((d / "tier_receipt.json").read_text())
        stop = json.loads((d / "tier_stop.json").read_text())
        if (tier.get("cell_sha256") != c["cell_sha256"] or stop.get("nonce") != tier.get("server", {}).get("nonce")
                or stop.get("stopped") is not True):
            raise ValueError("saved B4F tier ownership or stop differs")
    if method == "B4K":
        tier = json.loads((d / "tier_receipt.json").read_text())
        cleanup = json.loads((d / "tier_cleanup.json").read_text())
        if (tier.get("cell_sha256") != c["cell_sha256"] or cleanup.get("nonce") != tier.get("nonce")
                or cleanup.get("wiped") is not True or cleanup.get("both_copies_down") is not True):
            raise ValueError("saved B4K tier ownership or cleanup differs")
    if method == "RS":
        from rs_runtime import check
        if summary["valid"]:
            check(d)
    elif summary["valid"]:
        restart = json.loads((d / "restart_serving.json").read_text())
        stop = json.loads((d / "target_stop.json").read_text())
        if restart.get("served") is not True or restart.get("stop_send_ns") != stop["login_t_send_ns"]:
            raise ValueError("saved valid draw lacks its live restart proof")
    ni = any(x.startswith("stream ") and "was not interrupted" in x for x in summary.get("invalid_reasons", []))
    return int(summary["valid"]), int(ni)


if __name__ == "__main__":
    try:
        print(*check(*sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print("bad", str(e).replace(" ", "_"))
