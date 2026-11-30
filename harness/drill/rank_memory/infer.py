"""Private four-rank smoke. The parent survives the deliberate death of this job's rank 2."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(os.environ["MENDSET_WEIGHT_OWNER_DIR"])
PROMPT = "The capital of France is"


def atomic_record(name, value):
    staging = ROOT / (name + ".tmp")
    staging.write_text(json.dumps(value))
    staging.replace(ROOT / name)


def engine_process():
    os.environ["MENDSET_KV_DRILL"] = "1"
    os.environ.update(MENDSET_CROSSNODE="1", MENDSET_HOST="127.0.0.1",
                      MENDSET_PORT=str(29000+int(os.environ["MENDSET_RUN_ID"])%5000))
    from harness.drill.rank_memory import crossnode
    db = crossnode.store(master=True)
    import sglang
    engine = sglang.Engine(model_path=os.environ["MODEL"], tp_size=4, ep_size=4,
                           moe_a2a_backend="none", attention_backend="triton",
                           disable_hybrid_swa_memory=True, page_size=1, context_length=512, max_total_tokens=1024, max_running_requests=2,
                           mem_fraction_static=0.65, disable_cuda_graph=True,
                           disable_flashinfer_autotune=True, disable_custom_all_reduce=True, disable_overlap_schedule=True,
                           log_level="warning")
    try:
        prompt_ids = engine.tokenizer_manager.tokenizer.encode(PROMPT)
        params = {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True}
        if os.environ["MENDSET_WEIGHT_PHASE"] == "seed":
            reference = engine.generate(input_ids=prompt_ids, sampling_params=params)["output_ids"]
            assert len(reference) == 16
            atomic_record("baseline.json", reference)
            # Obtain a real streamed client prefix. Other tokens generated after
            # this boundary are deliberately not acknowledged by this client.
            for chunk in engine.generate(input_ids=prompt_ids, sampling_params=dict(params,max_new_tokens=256), stream=True):
                ids = chunk["output_ids"]
                if not ids:
                    continue
                assert 0 < len(ids) < 16 and ids == reference[:len(ids)]
                atomic_record("client-prefix.json", ids)
                time.sleep(300)  # supervisor acts immediately on the durable prefix
                raise TimeoutError("fault supervisor failed to act")
            raise RuntimeError("stream ended before the injection point")
        reference = json.loads((ROOT / "baseline.json").read_text())
        prefix = json.loads((ROOT / "client-prefix.json").read_text())
        suffix = engine.generate(input_ids=prompt_ids + prefix,
                                 sampling_params=dict(params,max_new_tokens=16-len(prefix)))["output_ids"]
        assert prefix + suffix == reference, (prefix, suffix, reference)
        if os.environ.get("MENDSET_FAULT") == "engine":
            start = json.loads((ROOT / "engine-fault-clock.json").read_text())
            print("ENGINE REPLAY COMPLETE", json.dumps(dict(
                seconds_from_signal=time.monotonic()-start, acknowledged=len(prefix),
                replayed=len(suffix), reference_length=len(reference))), flush=True)
        engine.collective_rpc("mendset_verify_kv_sample")
        for rank in range(4):
            record = ROOT / f"xor-{rank}.json"
            assert json.loads(record.read_text())["restored"] == [1,2,3]
        # Verify the same capture and install RPCs used by the two-node drill.
        from ghostserve import rank_memory
        checkpoint = prompt_ids + reference[:3]
        engine.collective_rpc("mendset_crossnode", action="protect", tokens=checkpoint)
        for rank in (0, 1, 3):
            m = crossnode.fetch(db, f"meta:{rank}")
            (shard,) = rank_memory.mapped(rank_memory.location(ROOT, rank), m["owner"],
                                          crossnode.EPOCH, "read")
            db.set(f"donor:{rank}", shard.cpu().numpy().tobytes())
        engine.flush_cache()
        engine.collective_rpc("mendset_crossnode", action="restore", tokens=checkpoint)
        out = engine.generate(input_ids=prompt_ids + reference[:4],
                              sampling_params=dict(params,max_new_tokens=12))
        assert reference[:4] + out["output_ids"] == reference
        assert out["meta_info"]["cached_tokens"] >= len(checkpoint)
        print("PASS restored KV prefix", len(checkpoint), "tokens", flush=True)
        print("PASS replay after client prefix", prefix, "suffix", suffix, flush=True)
        print("PASS KV sample XOR rank erasures 1, 2, 3", flush=True)
    finally:
        engine.shutdown()


def inject():
    from ghostserve.fast_death import classify
    from ghostserve.device_health import sample_device
    child = subprocess.Popen([sys.executable, __file__, "--engine"], start_new_session=True)
    try:
        deadline = time.monotonic() + 950
        while not (ROOT / "client-prefix.json").is_file():
            if child.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"seed failed or timed out rc={child.poll()}")
            time.sleep(0.02)
        if os.environ.get("MENDSET_FAULT") == "engine":
            ranks = [json.loads((ROOT / f"seed-{r}.json").read_text()) for r in range(4)]
            assert child.poll() is None and os.getpgid(child.pid) == child.pid
            for rank in ranks:
                assert os.getpgid(rank["pid"]) == child.pid
                assert classify(rank["pid"], rank["starttime"])[0] == "alive"
            start = time.monotonic()
            os.killpg(child.pid, signal.SIGKILL)
            atomic_record("engine-fault-clock.json", start)
            assert child.wait(timeout=15) == -signal.SIGKILL
            while True:
                states = [classify(r["pid"], r["starttime"])[0] for r in ranks]
                if all(state.startswith("dead_") for state in states):
                    break
                if time.monotonic() - start > 30:
                    raise TimeoutError(f"engine workers still present: {states}")
                time.sleep(0.02)
            duration = time.monotonic() - start
            devices = [sample_device(r["identity"]["gpu"]) for r in ranks]
            assert devices == ["reachable"] * 4
            print("ENGINE EXIT", json.dumps(dict(states=states, devices=devices,
                                                 detection_seconds=duration)), flush=True)
            return
        meta = json.loads((ROOT / "seed-2.json").read_text())
        pid = meta["pid"]
        fd = os.pidfd_open(pid)
        try:
            assert os.getsid(pid) == child.pid
            assert classify(pid, meta["starttime"])[0] == "alive"
            t = time.monotonic()
            signal.pidfd_send_signal(fd, signal.SIGKILL)
            while True:
                state, evidence = classify(pid, meta["starttime"])
                if state.startswith("dead_"):
                    break
                if time.monotonic() - t > 10:
                    raise TimeoutError("worker death unconfirmed")
                time.sleep(0.02)
            delay = time.monotonic()-t
            device = sample_device(meta["identity"]["gpu"])
            assert device == "reachable"
            print("WORKER EXIT", json.dumps(dict(rank=2,device=device,evidence=evidence,
                                                 detection_seconds=delay)), flush=True)
        finally:
            os.close(fd)
    finally:
        # Only the private child engine session. The rank memory owners are
        # siblings launched by Slurm and remain available for the next engine.
        try:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


if __name__ == "__main__":
    if "--engine" in sys.argv or os.environ["MENDSET_WEIGHT_PHASE"] == "reuse":
        engine_process()
    else:
        inject()
