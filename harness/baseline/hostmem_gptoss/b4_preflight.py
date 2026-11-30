#!/usr/bin/env python3
"""Read-only live check of C0 model identity and graph posture."""
import json
import sys
import b4_cell
import migrate_client as mc


def check(cell, hosts):
    c = b4_cell.load(cell)
    same = c.get("method") == "RS" and c["rs"].get("restart") == "same_node"
    if len(hosts) != 2 or len(set(hosts)) != (1 if same else 2):
        raise ValueError("B4 needs two distinct serving hosts, active and receiver (RB names the active host twice)")
    t = c["resolved"]
    urls = [f"http://{h}:{t['port']}" for h in hosts]
    if c.get("method") == "RS":
        urls = urls[:1]
    models, bad = mc.model_identity(urls)
    if bad:
        raise ValueError("; ".join(bad))
    if models[urls[0]] != {"model_path": t.get("model_path", t["model"]), "tokenizer_path": t["tokenizer"]}:
        raise ValueError("live model and tokenizer differ from cell topology")
    states = {}
    for url in urls:
        info = mc.post_json(url, "/get_server_info", None, 30)
        args = info.get("server_args", info)
        if args.get("disable_cuda_graph") is not False:
            raise ValueError("decode graphs must be confirmed enabled by the server")
        if c.get("method") == "B4K":
            from b4k_tier import validate_live
            validate_live(args, t["model"])
        elif c.get("method") == "B4F":
            from b4f_tier import validate_live
            validate_live(args, t["model"])
        states[url] = {k: args.get(k) for k in ("disable_cuda_graph", "disable_prefill_cuda_graph",
                      "disable_overlap_schedule", "disable_radix_cache", "disable_custom_all_reduce",
                      "chunked_prefill_size", "page_size", "max_running_requests", "kv_cache_dtype",
                      "enable_hierarchical_cache", "hicache_storage_backend", "hicache_write_policy",
                      "hicache_storage_prefetch_policy", "hicache_storage_backend_extra_config",
                      "hicache_ratio", "hicache_io_backend", "hicache_mem_layout", "served_model_name")}
    return {"cell_sha256": c["cell_sha256"], "model_info": models, "server_features": states,
            "receiver_own_requests": 0, "capacity_gate": "client checks the tokenized workload before dispatch"}


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1], sys.argv[2:]), indent=2))
