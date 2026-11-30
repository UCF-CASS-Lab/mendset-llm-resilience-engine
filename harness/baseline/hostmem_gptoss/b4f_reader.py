#!/usr/bin/env python3
"""B4F readings: a copy of b4k_reader.py for the fast tier, plus the tier's own evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

import b4k_reader as K
import b4f_tier as T

COMPONENTS = sorted(T.FLASH_ALL + T.FLASH_TRAIL, key=len, reverse=True)  # longest first: c4 is a prefix of c4_indexer
MASK = (1 << 256) - 1


def key_digest(keys):
    """e39_tier_server.key_digest: the order-free sum of sha256(key) mod 2**256."""
    total = 0
    for k in keys:
        total = (total + int.from_bytes(hashlib.sha256(k.encode()).digest(), "big")) & MASK
    return "%064x" % total


def request_row(stream, segment, index, page_size):
    """b4k_reader.request_row with the E39TierFile backend name and the B4F label, no file observation."""
    seg = dict(segment, hicache_files=None)
    details = seg.get("cached_tokens_details")
    if isinstance(details, dict) and details.get("storage_backend") == T.BACKEND_CLASS:
        seg["cached_tokens_details"] = dict(details, storage_backend="HiCacheFile")  # the shared check, our class
    elif isinstance(details, dict):
        seg["cached_tokens_details"] = dict(details, storage_backend="not E39TierFile: %s" % details.get("storage_backend"))
    row = K.request_row(stream, seg, index, page_size)
    row["method"] = "B4F"
    row.pop("file_observation_error", None)
    row["incomplete_write_cause"] = "see tier_completeness.json (needed keys at the stop)"
    if row.get("reason") == "receiver metadata does not identify the file tier":
        row["reason"] = "receiver metadata does not identify the E39TierFile tier"
    return row


PREFETCH_RE = re.compile(r"HiCache prefetch success req=(\S+) completed_local=\d+ completed_synced=\d+ "
                         r"matched=\d+ loaded=(\d+)")


def prefetch_loaded(draw):
    """Per receiver request ID, the set of native "HiCache prefetch success ... loaded=N" values (tokens the pin's
    UnifiedRadixCache inserted from the storage backend, the same prefetch_loaded_tokens_by_reqid count that feeds
    cached_tokens_details.storage) in the draw's copied server logs."""
    out = {}
    for p in sorted((Path(draw) / "server_logs").glob("*.log")):
        with open(p, errors="replace") as f:
            for line in f:
                m = PREFETCH_RE.search(line) if "prefetch success" in line else None
                if m:
                    out.setdefault(m.group(1), set()).add(int(m.group(2)))
    return out


def restore_from_prefetch(row, loaded, page_size):
    """The pin's breakdown (schedule_batch prepare_for_extend) clamps storage to the host hit of the admitting match.
    When the load-back ran on an admission try that returned OTHER (a chunked prefill holds the chunk budget) the
    retry matches the loaded pages on device, so storage reads 0 and device holds them. Move the natively loaded
    tokens back from device to restored, at most the device count, and keep the meta value."""
    vals = loaded.get(row["receiver_request_id"])
    if row["status"] != "measured" or not vals:
        return row
    if len(vals) != 1:
        row["prefetch_correction"] = "not applied: differing prefetch success lines %s" % sorted(vals)
        return row
    n = next(iter(vals))
    moved = min(max(0, n - row["tokens_restored"]), row["tokens_cached_device"])
    if moved and moved % page_size == 0:
        row["tokens_restored_meta"], row["tokens_cached_device_meta"] = row["tokens_restored"], row["tokens_cached_device"]
        row["tokens_restored"] += moved
        row["tokens_cached_device"] -= moved
        row["prefetch_correction"] = ("%d tokens from device to restored: receiver log prefetch success loaded=%d "
                                      "(storage clamped to the host hit of a deferred admission)" % (moved, n))
    return row


def parse_key(key):
    m = re.fullmatch(r"([0-9a-f]{64})(.*)", key)
    if not m:
        return None
    h, rest = m.groups()
    for comp in COMPONENTS:
        if rest.startswith("." + comp + "_"):
            return h, comp, rest[len(comp) + 1:]
    return (h, None, rest) if rest.startswith("_") else None


def stop_set(tier_dir, snap):
    """Keys held at the stop snapshot, rebuilt from put.log and proven by the snapshot's digest."""
    lines = []
    with open(Path(tier_dir) / "put.log") as f:
        for x in f:
            lines.append(json.loads(x))
    held = {}
    for x in sorted(lines, key=lambda x: x["seq"]):
        if x["seq"] > snap["seq"]:
            break
        if "evict" in x:
            held.pop(x["evict"], None)
        else:
            held[x["k"]] = x
    return held, key_digest(held) == snap["key_set_digest"] and len(held) == snap["keys"], lines


def completeness(draw, ledger, page_size, model):
    """copy_complete_at_stop from positive evidence only:
    - the stop set is the put.log rebuild at the stop snapshot's seq, proven by its digest, then only the keys the
      failing instance put (put lines whose peer is not the receiver, the tier's own bind address): pages the
      receiver itself published after the reroute never count as copied;
    - the needed pages of an interrupted request are the complete pages of its prompt that its replay could match:
      prompt_ids[:min(len(prompt), replay - 1)], replay = its first rerouted segment's input_len (SGLang keeps the last
      input token for the forward), under every suffix the pin gives the model (b4f_tier.suffixes), with the Flash
      components on every page and the trailing ones on its last needed page;
    - the tier read is the receiver's own gets (peer = the bind address) of needed keys at or after the stop."""
    d = Path(draw)
    out = {"schema": "e39.b4f.completeness.v1", "copy_complete_at_stop": None, "status": None}
    try:
        receipt = json.loads((d / "tier_receipt.json").read_text())
    except (OSError, ValueError):
        out["status"] = "receipt missing (no tier_receipt.json)"
        return out
    snap = receipt.get("snapshot_at_stop")
    if receipt.get("snapshot_status") != "present" or not isinstance(snap, dict):
        out["status"] = "receipt missing"
        return out
    try:
        held, ok, lines = stop_set(d / "tier", snap)
    except (OSError, ValueError, KeyError) as e:
        out["status"] = "receipt missing (put.log unreadable: %s)" % e
        return out
    if not ok:
        out["status"] = "receipt missing (put.log key set differs from the stop snapshot digest)"
        return out
    recv_ip = str((receipt.get("server") or {}).get("bind", "")).rsplit(":", 1)[0]
    if not recv_ip:
        out["status"] = "receipt missing (no tier bind address)"
        return out
    copied = {k: x for k, x in held.items() if x.get("peer") and x.get("peer") != recv_ip}
    st = receipt.get("stop") or {}
    try:  # the death on the login clock (score_h12 rule): victim death minus the probed clock offset
        stop_ns = st["death_interval_ns"][0] - st["clock_probe"]["offset_est_ns"]
    except (KeyError, TypeError, IndexError):
        stop_ns = None
    out["stop_login_ns"] = stop_ns
    out["snapshot_after_stop_s"] = round((snap["wall_ns"] - stop_ns) / 1e9, 3) if stop_ns and snap.get("wall_ns") else None
    suffixes = T.suffixes(model)
    needed, per_req = set(), []
    for s in ledger.get("streams", []):
        segs = [g for g in s.get("segments", []) if g.get("role") == "B" and g.get("t_request_sent")]
        if s.get("instance", "A") != "A" or not segs:
            continue
        ids = s.get("prompt_ids") or []
        replay = segs[0].get("input_len")
        upto = min(len(ids), replay - 1) if isinstance(replay, int) and replay > 0 else 0
        hashes = K.page_hashes(ids[:upto], page_size) if upto >= page_size else []
        keys = set()
        for sfx in suffixes:
            for i, h in enumerate(hashes):
                keys.add(h + sfx)
                if model == T.FLASH:
                    keys.update(f"{h}.{c}{sfx}" for c in T.FLASH_ALL)
                    if i >= len(hashes) - T.FLASH_SW_PAGES:
                        keys.update(f"{h}.{c}{sfx}" for c in T.FLASH_TRAIL)
        arrivals = sorted(a[1] for a in s.get("arrivals") or [] if isinstance(a, (list, tuple)) and len(a) > 1)
        first = arrivals[0] if arrivals else None
        miss = sorted(k for k in keys if k not in copied)
        # positive evidence only: True or False needs the stop clock and an observed first token
        ended = (first * 1e9 < stop_ns) if (first is not None and stop_ns is not None) else None
        per_req.append({"stream": s.get("stream"), "request_id": s.get("request_id"), "prompt_tokens": len(ids),
                        "replay_tokens": replay, "needed_pages": len(hashes), "needed_keys": len(keys),
                        "missing_keys": len(miss),
                        "missing_components": sorted({(parse_key(k) or (None, "?", None))[1] or "kv" for k in miss}),
                        "first_token_login_s": first, "prefill_ended_at_stop": ended})
        needed |= keys
    have = needed & copied.keys()
    last_put = max((copied[k]["wall_ns"] for k in have), default=None)
    out.update(status="computed", suffixes=suffixes, receiver_ip=recv_ip, interrupted_requests=len(per_req),
               needed_keys=len(needed), present_keys=len(have), needed_bytes_present=sum(copied[k]["b"] for k in have),
               receiver_put_keys_at_stop=len(held) - len(copied), last_needed_put_wall_ns=last_put,
               refused_puts_at_stop=snap.get("refused_puts"), evicted_keys_at_stop=snap.get("evicted_keys"),
               stop_snapshot_seq=snap["seq"], requests=per_req,
               copy_complete_at_stop=bool(needed) and have == needed)
    gets = []
    try:
        with open(d / "tier" / "get.log") as f:
            gets = [g for g in map(json.loads, f) if g["k"] in needed and g.get("peer") == recv_ip
                    and (stop_ns is None or g["wall_ns"] >= stop_ns)]
    except (OSError, ValueError):
        out["tier_read"] = "metrics missing (no get.log)"
        return out
    hits = [g for g in gets if g["hit"]]
    if hits and stop_ns is not None:
        t0, t1 = min(g["wall_ns"] for g in hits), max(g["wall_ns"] for g in hits)
        b = sum(g["b"] for g in hits)
        out["tier_read"] = {"first_get_wall_ns": t0, "last_get_wall_ns": t1, "read_s": (t1 - t0) / 1e9,
                            "bytes": b, "gets": len(gets), "hits": len(hits),
                            "gbps": round(b / ((t1 - t0) / 1e9) / 1e9, 3) if t1 > t0 else None,
                            "clock": "receiver node wall clock (get.log), gets by the receiver at or after the stop "
                                     "(login clock, cross-clock)"}
    else:
        out["tier_read"] = {"gets": len(gets), "hits": 0, "read_s": None, "bytes": 0, "gbps": None,
                            "why": "no stop clock" if stop_ns is None else "no receiver get of a needed key after the stop"}
    return out


def read(ledger, draw=None):
    cell = ledger.get("cell", {})
    if cell.get("method") != "B4F":
        return K.read(ledger)
    model = cell.get("resolved", {}).get("model", K.MODEL)
    page_size = T.page_size(model)
    rows = []
    for stream in ledger.get("streams", []):
        if stream.get("instance", "A") != "A":
            continue
        for index, segment in enumerate(stream.get("segments", [])):
            if segment.get("role") == "B" and segment.get("t_request_sent"):
                rows.append(request_row(stream, segment, index, page_size))
    if draw is not None:
        loaded = prefetch_loaded(draw)
        rows = [restore_from_prefetch(r, loaded, page_size) for r in rows]
    ids = [r["receiver_request_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate receiver request IDs")
    known = [r for r in rows if r["status"] == "measured"]
    complete = bool(rows) and len(known) == len(rows)
    summary = {"schema": "e39.b4f.readings.v1", "method": "B4F", "requests": rows, "complete": complete,
               "rerouted_requests": len(rows), "missing_requests": len(rows) - len(known),
               "tokens_recomputed_known": sum(r["tokens_recomputed"] for r in known),
               "tokens_restored_known": sum(r["tokens_restored"] for r in known),
               "tier_outcome": "missing" if not complete else "zero tier hits" if not any(
                   r["tokens_restored"] for r in known) else "tier hits measured"}
    for name in ("tokens_recomputed", "tokens_restored", "tokens_cached_device", "tokens_cached_host",
                 "recomputed_page_tokens", "page_boundary_tokens", "prompt_tokens_recomputed",
                 "decoded_tail_tokens_recomputed"):
        summary[name] = sum(r[name] for r in known) if complete else None
    # b4_metrics copies these B4K file observations: the host-RAM tier has no file listing (tier_completeness.json)
    summary.update(missing_publication_pages=None, incomplete_write_pages=None, file_observation_s=None)
    summary["per_request"] = {}
    for name in ("tokens_restored", "tokens_recomputed"):
        values = [r[name] for r in known]
        summary["per_request"][name] = {"n": len(values), "missing": len(rows) - len(known),
                                        "median": statistics.median(values) if complete else None,
                                        "range": [min(values), max(values)] if complete else None,
                                        "sum": sum(values) if complete else None}
    if draw is not None:
        c = completeness(draw, ledger, page_size, model)
        summary["tier"] = {k: v for k, v in c.items() if k != "requests"}
        summary["copy_complete_at_stop"] = c.get("copy_complete_at_stop")
        if complete and summary["tokens_restored"] == 0:
            reqs = c.get("requests") or []
            registered = (c.get("status") == "computed" and reqs and all(r["prefill_ended_at_stop"] is False
                                                                         for r in reqs if r["missing_keys"])
                          and any(r["missing_keys"] for r in reqs)
                          and not c.get("refused_puts_at_stop") and not c.get("evicted_keys_at_stop"))
            summary["tier_miss"] = ("registered tier miss: the needed keys were absent because the prefill had not "
                                    "ended at the stop" if registered
                                    else "failure outside the method (zero restored, no positive evidence of an "
                                         "unfinished prefill): fix and retake once")
    return summary


def export(out, ledger):
    if ledger.get("cell", {}).get("method") != "B4F":
        return K.export(out, ledger)
    out = Path(out)
    report = read(ledger, out if (out / "tier_receipt.json").exists() else None)
    (out / "hicache_readings.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "recompute.jsonl").open("w") as f:
        for row in report["requests"]:
            if row["status"] == "measured":
                f.write(json.dumps(dict(row, tokens=row["tokens_recomputed"])) + "\n")
        if report["complete"]:
            f.write(json.dumps({"ev": "complete", "source": "streams.json:1", "method": "B4F"}) + "\n")
    return report


def finalize(draw):
    """After the driver wrote tier_receipt.json and copied the tier logs: tier_completeness.json, rewritten
    hicache_readings.json (the client's export ran before the receipt existed)."""
    d = Path(draw)
    ledger = json.loads((d / "streams.json").read_text())
    report = export(d, ledger)
    model = ledger.get("cell", {}).get("resolved", {}).get("model")
    c = completeness(d, ledger, T.page_size(model), model)
    (d / "tier_completeness.json").write_text(json.dumps(c, indent=1) + "\n")
    return {"copy_complete_at_stop": c.get("copy_complete_at_stop"), "status": c.get("status"),
            "tokens_restored": report.get("tokens_restored"), "tier_read": c.get("tier_read"),
            "tier_miss": report.get("tier_miss")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("draw")
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    if a.finalize:
        print(json.dumps(finalize(a.draw), indent=1))
    else:
        print(json.dumps(export(a.draw, json.loads((Path(a.draw) / "streams.json").read_text())), indent=2))
