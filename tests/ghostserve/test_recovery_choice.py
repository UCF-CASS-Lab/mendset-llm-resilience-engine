from types import SimpleNamespace as NS
import pytest
from ghostserve.committed_memory import choose_exchange, manifest_key
from ghostserve.decider import decide_spare


def test_pool_selects_same_device_only_after_verified_exit():
    def candidate(rank, host, gpu):
        return dict(role="spare", instance=f"instance-{rank}", shadow_rank=2, parked_ready=True,
                    serves_model="gptoss", hostname=host, gpu_uuid=gpu)
    meta = {9: candidate(9,"remote","gpu-b"), 14: candidate(14,"source","gpu-a")}
    evidence = dict(hostname="source", gpu_uuid="gpu-a", worker_status="exited", device_status="reachable")
    def choose():
        return decide_spare(meta, {2}, {9:True,14:True}, 2,2,"gptoss","X",
                            recovery_evidence=evidence)["chosen_cp_rank"]
    assert choose() == 14
    evidence["worker_status"] = "heartbeat_stall"
    assert choose() == 9
    evidence.update(worker_status="exited", device_status="lost")
    assert choose() == 9
    evidence["device_status"] = "unknown"
    assert choose() == 9


@pytest.mark.parametrize("reason", ["lost", "unknown", "live", "old_epoch", "other_gpu", "old_verdict"])
def test_all_ranks_obey_target_fallback(reason, monkeypatch, tmp_path):
    from ghostserve import committed_memory as memory
    import torch
    uid="GPU-00000000-0000-0000-0000-000000000001"
    monkeypatch.setenv("MENDSET_RANK_MEMORY_DIR", str(tmp_path))
    monkeypatch.setattr(memory, "enabled", lambda s: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: NS(uuid=uid))
    verdict=dict(gen=1,dead_tp_rank=2,gpu_uuid=uid,worker_status="exited",device_status="reachable")
    item=dict(epoch=17, identity=dict(gpu=uid,rank=2,launch="launch"))
    if reason in ("lost","unknown"): verdict["device_status"]=reason
    elif reason=="live": verdict["worker_status"]="heartbeat_stall"
    elif reason=="old_epoch": item["epoch"]=16
    elif reason=="old_verdict": verdict["gen"]=0
    else: item["identity"]["gpu"]="other"
    db={"death_verdict":verdict, manifest_key("launch",2,17):item}
    hb=NS(get_json=db.get, publish=lambda k,v:db.update({k:v}))
    fence=NS(check=lambda msg:None, remaining=lambda:10)
    scheduler=NS(_e37_launch_id="launch",ps=NS(gpu_id=0))
    wait=lambda hb,fence,gen,key,remaining,reason:db[key]
    for role, rank in [("spare",2),("survivor",0),("survivor",1),("survivor",3)]:
        assert choose_exchange(scheduler,hb,fence,1,2,rank,17,role,[],wait) is False


@pytest.mark.parametrize("digest_match", [False, True])
def test_local_choice_requires_independent_digest(digest_match, monkeypatch, tmp_path):
    import torch
    from ghostserve import committed_memory as m
    from sglang.srt import managers, mem_cache
    uid = "GPU-00000000-0000-0000-0000-000000000001"
    ident = dict(rank=2, launch="job", gpu=uid)
    record = torch.zeros((2,8),dtype=torch.uint8)
    expected = torch.arange(16,dtype=torch.uint8).reshape_as(record)
    scheduler = NS(_e37_launch_id="job",ps=NS(gpu_id=0),_e37_manifest=[NS(family="dense")])
    verdict = dict(gen=4,dead_tp_rank=2,gpu_uuid=uid,worker_status="exited",device_status="reachable")
    db={"death_verdict":verdict, manifest_key("job",2,12):dict(identity=ident,epoch=12),
        "dref:4":dict(epoch=12,gen=4,lanes=1,fp="fingerprint",digests=[120 if digest_match else 119])}
    hb=NS(get_json=db.get, publish=lambda k,v:db.update({k:v}))
    monkeypatch.setenv("MENDSET_RANK_MEMORY_DIR",str(tmp_path))
    monkeypatch.setattr(m,"enabled",lambda s:True)
    monkeypatch.setattr(m,"mapped",lambda *a:[expected])
    monkeypatch.setattr(torch.cuda,"get_device_properties",lambda d:NS(uuid=uid))
    monkeypatch.setattr(torch.cuda,"synchronize",lambda:None)
    fo=NS(_e39_digest_keys=lambda *a,**kw:"keys",_e39_digest_fp=lambda keys:"fingerprint",
          _e39_digest_plan=lambda ts,*args:NS(run=lambda:torch.stack([t.sum() for t in ts])))
    for module,name,stub in [(managers,"dsv4_failover",fo),(managers,"dsv4_reform",NS(_K_E39_DREF="dref")),
                             (mem_cache,"dsv4_digest",NS(digest_lanes=lambda:1,lanes_of=lambda t,n:t))]:
        monkeypatch.setattr(module,name,stub,raising=False)
    fenced=NS(check=lambda msg:None,remaining=lambda:4)
    result=m.choose_exchange(scheduler,hb,fenced,4,2,2,12,"spare",[record],None)
    assert result is digest_match
    assert torch.equal(record, expected if digest_match else torch.zeros_like(record))


@pytest.mark.parametrize("armed,dense,explicit,disable", [
    ("1", "1", False, True), ("1", "0", False, False),
    ("0", "1", False, False), ("0", "0", True, True),
])
def test_flashinfer_fusion_respects_recovery_mode(monkeypatch, armed, dense, explicit, disable):
    from sglang.srt.arg_groups.overrides import _enforce_disable_allreduce_fusion
    monkeypatch.setenv("GHOSTSERVE_E37", armed)
    monkeypatch.setenv("GHOSTSERVE_DENSE_TP", dense)
    view = NS(enforce_disable_flashinfer_allreduce_fusion=explicit)
    overrides = _enforce_disable_allreduce_fusion(view)
    assert overrides == ({"flashinfer_allreduce_fusion_backend": None} if disable else {})


def test_armed_logits_gather_uses_current_tp_group(monkeypatch):
    import torch
    from sglang.srt import distributed
    from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import MultimemAllGatherer

    monkeypatch.setenv("GHOSTSERVE_E37", "1")
    monkeypatch.setenv("GHOSTSERVE_DENSE_TP", "1")
    gathers = []
    value = torch.ones((1, 8), dtype=torch.bfloat16)
    gather = MultimemAllGatherer(4)
    for membership in ("original", "reformed"):
        def current_group(x, dim, membership=membership):
            gathers.append((membership, dim))
            return x
        monkeypatch.setattr(distributed, "tensor_model_parallel_all_gather", current_group)
        assert gather(value) is value
    assert gathers == [("original", -1), ("reformed", -1)]
