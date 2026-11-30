"""Optional same-device reuse of a GPT-OSS KV image validated against the committed digest."""
import logging
import os

from ghostserve.device_health import canonical_uuid
from ghostserve.rank_memory import ensure_owner, exchange, location, mapped, publish

logger = logging.getLogger(__name__)


def enabled(scheduler):
    args = scheduler.server_args
    return bool(os.environ.get("MENDSET_RANK_MEMORY_DIR")
                and scheduler.ps.tp_size == 4 and args.ep_size == 4
                and os.environ.get("GHOSTSERVE_DSV4_DIGEST") == "strict"
                and os.environ.get("GHOSTSERVE_DSV4_PARITY_DRAM") == "1")


def manifest_key(launch, rank, epoch):
    return f"rank_memory:{launch}:{rank}:{epoch % 2}"


def capture(scheduler, epoch):
    import torch
    if not enabled(scheduler):
        return
    rank = int(scheduler.ps.tp_rank)
    if rank == 0:
        return
    records = [entry.tensor for entry in scheduler._e37_manifest]
    size = sum(rec.numel() * rec.element_size() for rec in records)
    limit = int(os.environ.get("MENDSET_IMAGE_MAX_BYTES", str(64 << 20)))
    if size > limit:
        return
    launch = scheduler._e37_launch_id
    try:
        path = ensure_owner(os.environ["MENDSET_RANK_MEMORY_DIR"], rank, scheduler.ps.gpu_id, launch)
        ident = exchange(path, {"op": "info"})
        expected = canonical_uuid(torch.cuda.get_device_properties(scheduler.ps.gpu_id).uuid)
        if ident["gpu"] != expected or ident["rank"] != rank or ident["launch"] != launch:
            raise ValueError("wrong rank memory owner")
        publish(path, ident, epoch, records)
        scheduler._e37_cp_heartbeat.publish(manifest_key(launch, rank, epoch),
                                            dict(identity=ident, epoch=epoch, size=size))
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        logger.warning("KV snapshot unavailable rank=%s epoch=%s: %s", rank, epoch, exc)


def choose_exchange(scheduler, hb, fence, gen, missing, tag, epoch, role, records, wait):
    """All ranks receive one immutable choice before sending. XOR remains available."""
    if not os.environ.get("MENDSET_RANK_MEMORY_DIR") or fence is None:
        return False
    import torch
    key = f"rank_memory_choice:{scheduler._e37_launch_id}:{gen}"
    if role == "spare":
        reuse = False
        verdict = hb.get_json("death_verdict") or {}
        launch = scheduler._e37_launch_id
        item = hb.get_json(manifest_key(launch, missing, epoch)) or {}
        try:
            if (enabled(scheduler) and verdict.get("gen") == gen
                    and verdict.get("dead_tp_rank") == missing
                    and verdict.get("worker_status") == "exited"
                    and verdict.get("device_status") == "reachable"
                    and item.get("epoch") == epoch):
                identity = item["identity"]
                gpu = canonical_uuid(torch.cuda.get_device_properties(scheduler.ps.gpu_id).uuid)
                if (identity["gpu"] == gpu == verdict.get("gpu_uuid")
                        and identity["launch"] == launch and identity["rank"] == missing):
                    path = location(os.environ["MENDSET_RANK_MEMORY_DIR"], missing)
                    src = mapped(path, identity, epoch, "read")
                    dst = [t.view(torch.uint8) for t in records]
                    if len(src) != len(dst) or any(a.shape != b.shape for a,b in zip(src,dst)):
                        raise ValueError("snapshot geometry changed")
                    from sglang.srt.managers import dsv4_failover as fo, dsv4_reform as reform
                    from sglang.srt.mem_cache import dsv4_digest as dg
                    reference = hb.get_json(f"{reform._K_E39_DREF}:{gen}") or {}
                    keys = fo._e39_digest_keys(hb, create=False, timeout_s=1.0)
                    lanes = dg.digest_lanes()
                    if (keys is None or reference.get("epoch") != epoch
                            or reference.get("gen") != gen or reference.get("lanes", 2) != lanes
                            or reference.get("fp") != fo._e39_digest_fp(keys)):
                        raise ValueError("missing or stale independent committed digest")
                    families = [entry.family for entry in scheduler._e37_manifest]
                    typed = [data.view(record.dtype).view_as(record) for data, record in zip(src, records)]
                    actual = fo._e39_digest_plan(typed, families, keys).run().cpu()
                    if dg.lanes_of(actual, lanes).tolist() != reference.get("digests"):
                        raise ValueError("snapshot differs from committed state")
                    for target, source in zip(dst, src):
                        target.copy_(source)
                    torch.cuda.synchronize()
                    fence.check("local KV restore")
                    reuse = True
        except (OSError, EOFError, KeyError, RuntimeError, ValueError) as exc:
            logger.warning("Local KV restore declined: %s", exc)
        choice = {"gen": gen, "epoch": epoch, "reuse": reuse}
        hb.publish(key, choice)
    else:
        choice = wait(hb, fence, gen, key, fence.remaining(), "KV recovery choice")
    if choice.get("gen") != gen or choice.get("epoch") != epoch:
        raise RuntimeError("stale KV recovery choice")
    fence.check("KV recovery choice")
    return choice["reuse"]


def bind_norm(runner):
    """Give independent ownership of the GPT-OSS final RMSNorm shard to the local owner."""
    import torch
    import json
    from pathlib import Path
    root = os.environ["MENDSET_WEIGHT_OWNER_DIR"]
    if runner.ps.tp_size != 4 or runner.ps.moe_ep_size != 4:
        raise RuntimeError("weight-owner test requires TP=4 and EP=4")
    if type(runner.model).__name__ != "GptOssForCausalLM":
        raise ValueError("weight-owner integration is scoped to GPT-OSS")
    rank = int(runner.ps.tp_rank)
    weight = runner.model.model.norm.weight
    gpu = canonical_uuid(torch.cuda.get_device_properties(weight.device).uuid)
    path = location(root, rank)
    ident = exchange(path, {"op": "info"})
    if ident["gpu"] != gpu or ident["rank"] != rank or ident["launch"] != os.environ["MENDSET_RUN_ID"]:
        raise ValueError("weight owner does not belong to this launch and GPU")
    if os.environ.get("MENDSET_WEIGHT_PHASE") == "seed":
        publish(path, ident, 0, [weight])
    (shared,) = mapped(path, ident, 0, "read")
    shared = shared.view(weight.dtype)
    if shared.shape != weight.shape or not torch.equal(weight, shared):
        raise RuntimeError("weight owner returned an incompatible snapshot")
    with torch.no_grad():
        weight.set_(shared)
    assert weight.data_ptr() == shared.data_ptr()
    from ghostserve.fast_death import read_pid_stat
    item = dict(pid=os.getpid(), starttime=read_pid_stat(os.getpid())[1], tp_rank=rank, ep_rank=runner.ps.moe_ep_rank,
                tp=runner.ps.tp_size, ep=runner.ps.moe_ep_size, identity=ident)
    (Path(root) / f"{os.environ['MENDSET_WEIGHT_PHASE']}-{rank}.json").write_text(json.dumps(item))
