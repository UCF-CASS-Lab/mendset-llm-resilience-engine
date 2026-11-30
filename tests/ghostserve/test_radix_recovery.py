from types import SimpleNamespace as NS

import pytest
import torch

from ghostserve.radix_recovery import discarded_cache_slots


def test_only_discarded_slots_can_be_reused(monkeypatch):
    from sglang.srt.managers import dense_tp_prefill

    req = NS(req_pool_idx=1, kv=NS(kv_allocated_len=2))
    monkeypatch.setattr(dense_tp_prefill, "requests", lambda scheduler: [req])
    leaf = NS(value=torch.tensor([2, 3, 5, 6, 4, 3]), children={})
    pool = NS(size=2, free_slots=[2], req_to_token=torch.tensor([[0, 0], [1, 2], [5, 0]]))
    alloc = NS(size=6, page_size=1, is_not_in_free_group=True,
               free_pages=torch.tensor([4]), release_pages=torch.tensor([6]))
    sched = NS(tree_cache=NS(root_node=NS(children={"prefix": leaf})),
               token_to_kv_pool_allocator=alloc, req_to_token_pool=pool, waiting_queue=[])
    assert discarded_cache_slots(sched).tolist() == [3, 5]
    pool.free_slots = []
    with pytest.raises(ValueError, match="every allocated request slot"):
        discarded_cache_slots(sched)
