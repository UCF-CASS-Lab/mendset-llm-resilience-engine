"""Identify cache-only KV slots before a dense TP survivor discards its radix tree."""
import torch


def discarded_cache_slots(scheduler):
    from sglang.srt.managers.dense_tp_prefill import requests

    tree = scheduler.tree_cache
    root = getattr(tree, "root_node", None)
    if root is None or not root.children:
        return None
    alloc = scheduler.token_to_kv_pool_allocator
    if alloc.page_size != 1 or not alloc.is_not_in_free_group:
        raise ValueError("cache reclamation requires an ungrouped, single-token allocator")
    pool = scheduler.req_to_token_pool
    owners = list(requests(scheduler)) + list(scheduler.waiting_queue)
    owners.extend(slot for slot in getattr(tree, "slots", {}).values()
                  if getattr(slot, "is_holding_kv", False))
    occupied = set()
    protected = [alloc.free_pages, alloc.release_pages]
    for req in owners:
        idx = req.req_pool_idx
        if idx is None:
            continue
        occupied.add(int(idx))
        n = int(req.kv.kv_allocated_len)
        if not 0 <= n <= pool.req_to_token.shape[1]:
            raise ValueError("invalid live KV allocation length")
        protected.append(pool.req_to_token[idx, :n])
    if occupied != set(range(1, pool.size + 1)).difference(pool.free_slots):
        raise ValueError("cannot identify every allocated request slot after rollback")
    # Walk iteratively so long prefix trees never exhaust the Python call stack.
    nodes = list(root.children.values())
    blocks = []
    while nodes:
        node = nodes.pop()
        blocks.append(node.value)
        nodes.extend(node.children.values())
    cached = torch.unique(torch.cat(blocks).to(alloc.free_pages))
    if cached.numel() and (cached.min().item() < 1 or cached.max().item() > alloc.size):
        raise ValueError("radix slot outside the KV pool")
    return cached[~torch.isin(cached, torch.cat(protected).to(cached))]
