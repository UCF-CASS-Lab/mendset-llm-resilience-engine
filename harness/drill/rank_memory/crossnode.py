"""Bounded warm-standby recovery of an acknowledged GPT-OSS request across two nodes."""
from array import array
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TARGET = 2
EPOCH = 1


def verify_devices():
    import torch
    fields = ("SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES", "SLURM_LOCALID", "SLURM_NODEID")
    count = torch.cuda.device_count()
    print("GPU_VISIBILITY", os.uname().nodename, {k: os.getenv(k) for k in fields},
          "count", count, flush=True)
    if count != 4:
        raise RuntimeError(f"TP4/EP4 requires four visible GPUs per task, found {count}")
    uuids = []
    for ordinal in range(count):
        probe = torch.ones(1, device=f"cuda:{ordinal}")
        assert probe.item() == 1
        props = torch.cuda.get_device_properties(ordinal)
        if "B200" not in props.name:
            raise RuntimeError(f"unexpected GPU {props.name}")
        uuids.append(str(props.uuid))
    if len(set(uuids)) != 4:
        raise RuntimeError("GPU UUIDs are not distinct")
    print("GPU_PREFLIGHT_PASS", os.uname().nodename, uuids, flush=True)


def store(master=False):
    import torch.distributed as dist
    base = dist.TCPStore(os.environ["MENDSET_HOST"], int(os.environ["MENDSET_PORT"]),
                         world_size=None, is_master=master, timeout=timedelta(minutes=10),
                         wait_for_workers=False)
    return dist.PrefixStore(os.environ["MENDSET_RUN_ID"], base)


def record(db, key, value):
    db.set(key,json.dumps(value))


def fetch(db, key):
    return json.loads(db.get(key))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rank_operation(scheduler, action, tokens):
    import torch
    import torch.distributed as dist
    from ghostserve.rank_memory import exchange, location, publish
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    if os.environ.get("MENDSET_CROSSNODE") != "1":
        raise RuntimeError("cross-node drill disabled")
    rank = scheduler.ps.tp_rank
    assert scheduler.ps.tp_size == scheduler.ps.moe_ep_size == 4
    assert scheduler.server_args.page_size == 1
    key = RadixKey(array("q",tokens))
    allocator = scheduler.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    banks = [t for layer in range(pool.start_layer, pool.start_layer + pool.layer_num)
             for t in pool.get_kv_buffer(layer)]
    assert len(banks) == 72, len(banks)  # 36 layers, K and V each
    found = scheduler.tree_cache.match_prefix(MatchPrefixParams(key=key)).device_indices
    db = store()
    if action == "protect":
        assert len(found) == len(tokens), (len(found),len(tokens))
        data = torch.cat([t.index_select(0,found).contiguous().view(torch.uint8).flatten() for t in banks])
        path = location(os.environ["MENDSET_WEIGHT_OWNER_DIR"],rank)
        ident = exchange(path,dict(op="info"))
        publish(path,ident,EPOCH,[data])
        record(db,f"meta:{rank}",dict(digest=sha(data.cpu().numpy().tobytes()),
                                      owner=ident, token_ids=tokens, size=data.numel()))
        peers = [torch.empty_like(data) for _ in range(4)]
        dist.all_gather(peers,data,group=scheduler.tp_group.device_group)
        if rank == 0:
            parity = peers[0].cpu()
            for other in peers[1:]:
                parity.bitwise_xor_(other.cpu())
            db.set("parity",parity.numpy().tobytes())
        return
    if action != "restore" or len(found):
        raise RuntimeError(f"standby prefix must be empty, matched {len(found)} tokens")
    meta = fetch(db,f"meta:{rank}")
    assert meta["token_ids"] == tokens
    if rank == TARGET:
        data = torch.frombuffer(bytearray(db.get("parity")),dtype=torch.uint8)
        for donor in (0,1,3):
            data.bitwise_xor_(torch.frombuffer(bytearray(db.get(f"donor:{donor}")),dtype=torch.uint8))
    else:
        data = torch.frombuffer(bytearray(db.get(f"donor:{rank}")),dtype=torch.uint8)
    assert data.numel()==meta["size"] and sha(data.numpy().tobytes()) == meta["digest"]
    indices = allocator.alloc(len(tokens))
    if indices is None:
        raise RuntimeError("standby KV allocator exhausted")
    offset = 0
    for t in banks:
        shape = (len(tokens),*t.shape[1:])
        n = len(tokens)*t[0].numel()*t.element_size()
        t.index_copy_(0,indices,data[offset:offset+n].view(t.dtype).reshape(shape).to(t.device))
        offset += n
    assert offset == data.numel()
    torch.cuda.synchronize()
    installed = b"".join(t.index_select(0,indices).contiguous().view(torch.uint8).cpu().numpy().tobytes() for t in banks)
    assert sha(installed) == meta["digest"]
    ins = scheduler.tree_cache.insert(InsertParams(key=key,value=indices))
    assert ins.prefix_len == 0
    assert torch.equal(scheduler.tree_cache.match_prefix(MatchPrefixParams(key=key)).device_indices,indices)
    record(db,f"installed:{rank}",dict(bytes=offset,digest=meta["digest"],node=os.uname().nodename))


def engine(node):
    import sglang
    db = store()
    eng=sglang.Engine(model_path=os.environ["MODEL"],tp_size=4,ep_size=4,context_length=512,
                      max_total_tokens=1024,max_running_requests=2,page_size=1,
                      disable_hybrid_swa_memory=True,disable_overlap_schedule=True,disable_cuda_graph=True,
                      disable_flashinfer_autotune=True,mem_fraction_static=0.65,disable_custom_all_reduce=True,
                      attention_backend="triton",moe_a2a_backend="none",log_level="warning")
    params=dict(temperature=0.0,ignore_eos=True,max_new_tokens=16)
    try:
        if node == 0:
            ids=eng.tokenizer_manager.tokenizer.encode("The capital of France is")
            baseline=eng.generate(input_ids=ids,sampling_params=params)["output_ids"]
            eng.flush_cache()
            first=eng.generate(input_ids=ids,sampling_params=dict(params,max_new_tokens=4))["output_ids"]
            assert len(first)==4 and first==baseline[:4]
            checkpoint=ids+first[:-1]
            eng.collective_rpc("mendset_crossnode",action="protect",tokens=checkpoint)
            record(db,"request",dict(ids=ids,prefix=first,baseline=baseline,checkpoint=checkpoint))
            db.set("protected","1")
            # The source session remains alive until its supervisor injects the failure.
            time.sleep(900)
            raise TimeoutError("source fault was never injected")
        db.set("standby","ready")
        db.get("fenced")
        req=fetch(db,"request")
        eng.collective_rpc("mendset_crossnode",action="restore",tokens=req["checkpoint"])
        for rank in range(4):
            assert fetch(db,f"installed:{rank}")["node"]==os.uname().nodename
        out=eng.generate(input_ids=req["ids"]+req["prefix"],sampling_params=dict(params,max_new_tokens=12))
        complete=req["prefix"]+out["output_ids"]
        assert complete==req["baseline"], (complete,req["baseline"])
        cached=out["meta_info"]["cached_tokens"]
        assert cached >= len(req["checkpoint"]), (cached,len(req["checkpoint"]))
        record(db,"success",dict(tokens=complete,cached_tokens=cached,
                                 installed=[fetch(db,f"installed:{r}") for r in range(4)]))
    finally:
        eng.shutdown()


def stop_session(child):
    try:
        os.killpg(child.pid,signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


def supervise(node):
    from ghostserve import rank_memory
    from ghostserve.fast_death import classify
    from ghostserve.device_health import sample_device
    db = store(master=node==0)
    root=Path(os.environ["MENDSET_WEIGHT_OWNER_DIR"])
    owners=[subprocess.Popen([sys.executable,"-m","ghostserve.rank_memory",str(root),str(r),str(r),
                              os.environ["MENDSET_RUN_ID"]]) for r in range(4)]
    child=None
    try:
        until=time.monotonic()+100
        while not all((root/f"rank-{r}.sock").exists() for r in range(4)):
            if any(p.poll() is not None for p in owners) or time.monotonic()>until:
                raise RuntimeError("owner startup failed")
            time.sleep(0.2)
        child=subprocess.Popen([sys.executable,__file__,"engine",str(node)],start_new_session=True)
        if node == 1:
            if child.wait() != 0: raise RuntimeError("standby failed")
            db.set("standby_finished","1")
            return
        for key in ("standby","protected"):
            until=time.monotonic()+720
            while not db.check([key]):
                if child.poll() is not None or time.monotonic()>until:
                    raise RuntimeError(f"source failed or deadline awaiting {key}")
                time.sleep(0.2)
        meta=json.loads((root/f"seed-{TARGET}.json").read_text())
        assert os.getsid(meta["pid"]) == child.pid
        fd=os.pidfd_open(meta["pid"])
        try:
            assert classify(meta["pid"],meta["starttime"])[0]=="alive"
            t=time.monotonic()
            signal.pidfd_send_signal(fd,signal.SIGKILL)
            while not classify(meta["pid"],meta["starttime"])[0].startswith("dead_"):
                if time.monotonic()-t>10: raise TimeoutError("rank exit unconfirmed")
                time.sleep(.02)
        finally:
            os.close(fd)
        print("SOURCE_FAULT", dict(rank=TARGET,worker_death_s=time.monotonic()-t,
                                   device=sample_device(meta["identity"]["gpu"])),flush=True)
        stop_session(child)
        child=None
        owners[TARGET].kill()
        owners[TARGET].wait()
        db.set("fenced","1")
        for r in (0,1,3):
            m=fetch(db,f"meta:{r}")
            (shard,)=rank_memory.mapped(rank_memory.location(root,r),m["owner"],EPOCH,"read")
            raw=shard.cpu().numpy().tobytes()
            assert sha(raw)==m["digest"]
            db.set(f"donor:{r}",raw)
        success=fetch(db,"success")
        db.get("standby_finished")
        print("PASS CROSS-NODE KV RESTORE",json.dumps(success),flush=True)
    finally:
        if child is not None and child.poll() is None: stop_session(child)
        for p in owners:
            if p.poll() is None: p.terminate()
        for p in owners: p.wait()


if __name__=="__main__":
    if sys.argv[1]=="devices": verify_devices()
    elif sys.argv[1]=="engine": engine(int(sys.argv[2]))
    else: supervise(int(os.environ["SLURM_NODEID"]))
