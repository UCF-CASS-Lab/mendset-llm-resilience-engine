#!/usr/bin/env python3
"""Request-attributed HiCache readings from native /generate metadata and file names.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import statistics
import time

from b4k_tier import MODEL, PAGE_SIZE, PAGES, page_size as model_page_size


def page_hashes(tokens, page_size=PAGE_SIZE, prior=None):
    """Llama keys: chained SHA256 over little-endian uint32 IDs, complete pages only.

    Matches pinned cpp_utils/hash_binding.cpp hash_page/hash_pages_to_hex_blob.
    Native hashing accepts a partial page too. HiRadix page alignment excludes it
    before a storage lookup, so this reader only enumerates complete pages.
    """
    if type(page_size) is not int or page_size < 2:
        raise ValueError("page size must exceed one")
    if any(type(t) is not int or not 0 <= t <= 0xffffffff for t in tokens):
        raise ValueError("Llama storage keys need uint32 token IDs")
    digest = bytes.fromhex(prior) if prior else b""
    if digest and len(digest) != 32:
        raise ValueError("prior hash must be SHA256")
    result = []
    for start in range(0, len(tokens) - page_size + 1, page_size):
        data = struct.pack("<" + "I" * page_size, *tokens[start:start + page_size])
        digest = hashlib.sha256(digest + data).digest()
        result.append(digest.hex())
    return result


def file_key(digest, rank, model=MODEL, tp_size=4):
    if type(rank) is not int or not 0 <= rank < tp_size:
        raise ValueError("invalid TP rank")
    return digest + "_" + "-".join(model.split("/")) + f"_{rank}_{tp_size}.bin"


def input_hash(tokens):
    return hashlib.sha256(struct.pack("<" + "I" * len(tokens), *tokens)).hexdigest()


def observe_files(directory, tokens, request_id, page_size=PAGE_SIZE, model=MODEL):
    """One directory scan immediately before replay. No tensor reads or writes.

    The interval is recorded because a shared directory listing is not an atomic
    snapshot. A temporary file proves only an unfinished publication at this
    observation, not that it caused the receiver to recompute that page.
    """
    start = time.time_ns()
    result = {"schema": "e39.b4k.files.v1", "request_id": request_id,
              "input_sha256": input_hash(tokens), "input_tokens": len(tokens),
              "page_size": page_size, "served_model_name": model,
              "t_start_ns": start, "directory": str(directory),
              "scope": "before_receiver_send_non_atomic", "pages": None, "error": None}
    try:
        if model in PAGES:
            # V4 writes one rank-replicated key per page and pool component, not modeled here.
            raise ValueError("V4 tier file names are not modeled, native cache counters only")
        names = set()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ValueError("non-file object in tier namespace")
                names.add(entry.name)
        temporary = {name.split(".bin.tmp.", 1)[0] + ".bin" for name in names if ".bin.tmp." in name}
        # SGLang reserves the final input token for forward execution even on a
        # complete cache hit, then aligns the matchable prefix to page size.
        hashes = page_hashes(tokens[:-1], page_size)
        pages = []
        for index, digest in enumerate(hashes):
            published, pending, absent = [], [], []
            for rank in range(4):
                key = file_key(digest, rank, model)
                if key in names:
                    published.append(rank)
                elif key in temporary:
                    pending.append(rank)
                else:
                    absent.append(rank)
            pages.append({"index": index, "hash": digest, "published_ranks": published,
                          "incomplete_ranks": pending, "absent_ranks": absent})
        result["pages"] = pages
    except (OSError, ValueError) as exc:
        result["error"] = str(exc)
    result["t_end_ns"] = time.time_ns()
    result["observation_s"] = (result["t_end_ns"] - start) / 1e9
    return result


def capture_metadata(segment, meta):
    """Retain cumulative metadata once per segment, never add successive SSE frames."""
    if "cached_tokens_details" in meta:
        segment["cached_tokens_details"] = meta["cached_tokens_details"]
        segment["cache_details_observed"] = True
    if "id" in meta:
        segment["server_request_id"] = meta["id"]
    # The native streamer omits details when cached_tokens == 0.
    if meta.get("cached_tokens") == 0:
        segment["cache_zero_observed"] = True


def _count(x):
    return type(x) is int and x >= 0


def request_row(stream, segment, index, page_size=PAGE_SIZE):
    rid = segment.get("request_id")
    n = segment.get("input_len")
    prompt_n = len(stream.get("prompt_ids", []))
    row = {"event_id": f"{stream.get('request_id')}:{index}", "request_id": stream.get("request_id"),
           "receiver_request_id": rid, "stream": stream["stream"], "segment": index,
           "t_ns": round((segment.get("t_first") or segment["t_request_sent"]) * 1e9),
           "purpose": "recovery", "method": "B4K", "page_size": page_size,
           "replay_input_tokens": n, "original_prompt_tokens": prompt_n,
           "tokens_restored": None, "tokens_recomputed": None, "tokens_cached_device": None,
           "tokens_cached_host": None, "eligible_page_tokens": None, "page_boundary_tokens": None,
           "recomputed_page_tokens": None, "decoded_tail_tokens": None,
           "prompt_tokens_recomputed": None, "decoded_tail_tokens_recomputed": None,
           "missing_publication_pages": None, "incomplete_write_pages": None,
           "published_pages": None, "file_observation_s": None,
           "incomplete_write_cause": "not observable from native request metadata",
           "prefetch_policy": "wait_complete", "prefetch_termination_reason": None,
           "recomputed_spans": None,
           "status": "missing", "reason": None,
           "source": f"streams.json:1 stream={stream['stream']} segment={index} receiver meta_info"}
    try:
        if not rid or segment.get("server_request_id") != rid:
            raise ValueError("receiver metadata lacks the matching request ID")
        prompt, cached = segment.get("prompt_tokens_server"), segment.get("cached_tokens")
        if (not _count(n) or n < 1 or not _count(prompt) or prompt != n
                or not _count(cached) or cached > n or prompt_n > n):
            raise ValueError("missing or inconsistent receiver prompt/cache counts")
        details = segment.get("cached_tokens_details")
        if cached == 0 and details is None:
            device = host = storage = 0
        else:
            if not isinstance(details, dict) or not all(_count(details.get(k)) for k in ("device", "host", "storage")):
                raise ValueError("receiver did not report all three cache tiers")
            if details.get("storage_backend") != "HiCacheFile":
                raise ValueError("receiver metadata does not identify the file tier")
            device, host, storage = [details[k] for k in ("device", "host", "storage")]
        eligible = (n - 1) // page_size * page_size
        if device + host + storage != cached or cached > eligible or any(x % page_size for x in (device, host, storage)):
            raise ValueError("cache tiers do not partition the page-aligned cached prefix")
        row.update(status="measured", tokens_restored=storage, tokens_recomputed=n - cached,
                   tokens_cached_device=device, tokens_cached_host=host, eligible_page_tokens=eligible,
                   page_boundary_tokens=n - eligible, recomputed_page_tokens=eligible - cached,
                   decoded_tail_tokens=n - prompt_n, prompt_tokens_recomputed=max(0, prompt_n - cached),
                   decoded_tail_tokens_recomputed=n - max(prompt_n, cached))
        cuts=sorted({cached,n,*[p for p in (prompt_n,eligible) if cached<p<n]})
        row['recomputed_spans']=[{'begin':a,'end':b,'tokens':b-a,
            'content':'original_prompt' if a<prompt_n else 'received_decode_tail',
            'reason':'final_or_partial_page_requires_forward' if a>=eligible else 'cache_miss_or_unavailable_prefetch',
            'tier_miss_vs_incomplete_write':'not attributable from native counters'} for a,b in zip(cuts,cuts[1:])]
    except (ValueError, TypeError) as exc:
        row["reason"] = str(exc)
    snap = segment.get("hicache_files")
    try:
        if not isinstance(snap, dict) or snap.get("error") or not isinstance(snap.get("pages"), list):
            raise ValueError(snap.get('error') if isinstance(snap,dict) and snap.get('error') else 'missing file observation')
        if not _count(n) or n < prompt_n or snap.get('scope') != 'before_receiver_send_non_atomic':
            raise ValueError('invalid file observation scope or replay length')
        # Bind diagnostics to the exact replay, independently of native cache data.
        sent_ids = stream.get("prompt_ids", []) + stream.get("ids", [])[:n - prompt_n]
        hashes = page_hashes(sent_ids[:-1], page_size)
        pages = snap["pages"]
        if any(not isinstance(p,dict) or any(not isinstance(p.get(k),list) or
               any(type(rank) is not int for rank in p[k])
               for k in ('published_ranks','incomplete_ranks','absent_ranks')) for p in pages):
            raise ValueError('invalid TP rank observation')
        partitions = [p.get("published_ranks", []) + p.get("incomplete_ranks", []) + p.get("absent_ranks", []) for p in pages]
        if (snap.get("request_id") == rid and snap.get("input_tokens") == n and snap.get("page_size") == page_size
                and snap.get("input_sha256") == input_hash(sent_ids)
                and [p.get("hash") for p in pages] == hashes
                and [p.get("index") for p in pages] == list(range(len(pages)))
                and all(sorted(part) == [0, 1, 2, 3] for part in partitions)):
            row.update(missing_publication_pages=sum(bool(p["absent_ranks"]) for p in pages),
                       incomplete_write_pages=sum(bool(p["incomplete_ranks"]) for p in pages),
                       published_pages=sum(len(p["published_ranks"]) == 4 for p in pages),
                       file_observation_s=snap.get("observation_s"), file_observation_scope=snap["scope"])
        else:
            raise ValueError("file observation does not match replay IDs or TP rank partitions")
    except (ValueError,TypeError,KeyError) as exc:
        row['file_observation_error']=str(exc)
    return row


def read(ledger):
    page_size = model_page_size(ledger.get("cell", {}).get("resolved", {}).get("model", MODEL))
    rows = []
    for stream in ledger.get("streams", []):
        if stream.get("instance", "A") != "A":
            continue
        for index, segment in enumerate(stream.get("segments", [])):
            if segment.get("role") == "B" and segment.get("t_request_sent"):
                rows.append(request_row(stream, segment, index, page_size))
    ids = [r["receiver_request_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate receiver request IDs")
    known = [r for r in rows if r["status"] == "measured"]
    complete = bool(rows) and len(known) == len(rows)
    summary = {"schema": "e39.b4k.readings.v1", "requests": rows, "complete": complete,
               "rerouted_requests": len(rows), "missing_requests": len(rows) - len(known),
               "tokens_recomputed_known": sum(r["tokens_recomputed"] for r in known),
               "tokens_restored_known": sum(r["tokens_restored"] for r in known),
               "tier_outcome": "missing" if not complete else "B4 repeat: zero tier hits" if not any(
                   r["tokens_restored"] for r in known) else "tier hits measured"}
    for name in ("tokens_recomputed", "tokens_restored", "tokens_cached_device", "tokens_cached_host",
                 "recomputed_page_tokens", "page_boundary_tokens", "prompt_tokens_recomputed",
                 "decoded_tail_tokens_recomputed"):
        summary[name] = sum(r[name] for r in known) if complete else None
    for name in ("missing_publication_pages", "incomplete_write_pages", "file_observation_s"):
        summary[name] = sum(r[name] for r in rows) if rows and all(r[name] is not None for r in rows) else None
    summary['per_request']={}
    for name in ('tokens_restored','tokens_recomputed'):
        values=[r[name] for r in known]
        summary['per_request'][name]={'n':len(values),'missing':len(rows)-len(known),
            'median':statistics.median(values) if complete else None,
            'range':[min(values),max(values)] if complete else None,
            'sum':sum(values) if complete else None}
    return summary


def export(out, ledger):
    out = Path(out)
    report = read(ledger)
    (out / "hicache_readings.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "recompute.jsonl").open("w") as f:
        for row in report["requests"]:
            # Unknown records are explicit in the detailed report. The common
            # scorer sees only valid per-request counts and no complete marker.
            if row["status"] == "measured":
                f.write(json.dumps(dict(row, tokens=row["tokens_recomputed"])) + "\n")
        if report["complete"]:
            f.write(json.dumps({"ev": "complete", "source": "streams.json:1", "method": "B4K"}) + "\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draw")
    args = ap.parse_args()
    print(json.dumps(export(args.draw, json.loads((Path(args.draw) / "streams.json").read_text())), indent=2))
