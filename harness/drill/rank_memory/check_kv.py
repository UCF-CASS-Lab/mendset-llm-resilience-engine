"""Four-rank drill on private copies of key/value rows from the running GPT-OSS engine."""
import hashlib
import json
import os
from pathlib import Path


def run(scheduler):
    import torch
    from torch import distributed as dist
    from sglang.srt.mem_cache import dsv4_parity as parity
    from ghostserve.device_health import canonical_uuid, sample_device

    rank = scheduler.ps.tp_rank
    assert scheduler.ps.tp_size == 4 and scheduler.ps.moe_ep_size == 4
    group = scheduler.tp_group.device_group
    assert dist.get_world_size(group) == 4
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    local = [t[:32].contiguous().view(torch.uint8).reshape(32, -1).clone()
             for t in pool.get_kv_buffer(pool.start_layer)]
    def digest(t):
        return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
    expected = [digest(t) for t in local]
    host_parity = []
    for shard in local:
        peers = [torch.empty_like(shard) for _ in range(4)]
        dist.all_gather(peers, shard, group=group)
        if rank == 0:
            image = peers[0].cpu()
            for entry in peers[1:]:
                image.bitwise_xor_(entry.cpu())
            host_parity.append(image)
        del peers
    class Transport:
        def send(self, value, target):
            dist.send(value, dst=dist.get_global_rank(group, target), group=group)
        def recv(self, value, source):
            dist.recv(value, src=dist.get_global_rank(group, source), group=group)
    for missing in (1, 2, 3):
        if rank == missing:
            for shard in local:
                shard.bitwise_not_()
        parity.rebuild_exchange(local, Transport(), rank, missing, 0, 4,
                                parity_images=host_parity if rank == 0 else None)
        assert [digest(t) for t in local] == expected
    uid = canonical_uuid(torch.cuda.get_device_properties(scheduler.ps.gpu_id).uuid)
    assert sample_device(uid) == "reachable"
    output = Path(os.environ["MENDSET_WEIGHT_OWNER_DIR"]) / f"xor-{rank}.json"
    output.write_text(json.dumps({"rank": rank, "digests": expected, "gpu": uid, "restored": [1,2,3]}))
