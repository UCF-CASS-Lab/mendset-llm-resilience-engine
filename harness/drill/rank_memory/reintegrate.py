"""Native Mendset scheduler recovery on a bounded, two-node HiPerGator allocation."""
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

import requests

from harness.drill.rank_memory.benchmark import measure, steady

from ghostserve.control_plane import connect_store
from ghostserve.fast_death import attest_member, classify

LOG = Path(os.environ["JOIN_LOG"])
NODE = int(os.environ.get("MENDSET_NODE_INDEX", os.environ.get("SLURM_NODEID", "0")))
PORT = int(os.environ.get("MENDSET_HTTP_PORT") or 31000 + int(os.environ["SLURM_JOB_ID"]) % 4000)
TOPO = Path("configs/h15_goss_tp4_armed_graphs_recover_v19d8cgo1_dram.json")
SERVER = f"http://127.0.0.1:{PORT}"
children = []


def launch(name, cmd, env=None):
    with (LOG / (name + ".log")).open("w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    children.append((name, p))
    return p


def wait_for(fn, label, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        for name, child in children:
            if child.poll() is not None:
                raise RuntimeError(f"{name} exited {child.returncode} waiting for {label}")
        time.sleep(.2)
    raise TimeoutError(label)


def serve(baseline=False, bind_host="127.0.0.1"):
    role = "spare" if NODE else "active"
    row = json.loads(TOPO.read_text())["spares" if NODE else "instances"][0]
    env = os.environ.copy()
    for word in shlex.split(row["launch_cmd"]):
        if word.startswith("GHOSTSERVE_") and "=" in word:
            k,v = word.split("=",1)
            env[k] = v
    # Use the native keeper's XOR accumulator on this small pool. The GH200
    # site's separate, NUMA-pinned host parity service has a different topology.
    for k in list(env):
        if k.startswith("GHOSTSERVE_DSV4_PARITY_DRAM") or k == "GHOSTSERVE_OFI_EXPLICIT":
            del env[k]
    env.update(GHOSTSERVE_E37_MAX_TOTAL_TOKENS="8192", GHOSTSERVE_DSV4_PARITY_TARGET="2",
               GHOSTSERVE_DSV4_PARITY_LOG_MB="512", GHOSTSERVE_DSV4_PARITY_GPU_FOLD="1",
               GHOSTSERVE_CP_RANK_BASE="4" if NODE else "0", GHOSTSERVE_CP_ROLE=role,
               GHOSTSERVE_INSTANCE="SX" if NODE else "X", GHOSTSERVE_SERVES_MODEL="X",
               GHOSTSERVE_SPARE_TIER="hot", GHOSTSERVE_SPARE_EVICT_WEIGHTS="0",
               GHOSTSERVE_SPARE_WARMUP="1", GHOSTSERVE_E37_LOCAL_GPUS="4",
               GHOSTSERVE_DSV4_RECAPTURE_BS="1,2,4", GHOSTSERVE_DSV4_GRAPHS_PEAK_BS="4",
               NCCL_GRAPH_REGISTER="0", NCCL_PROTO="^LL128", NCCL_CUMEM_ENABLE="1", NCCL_NVLS_ENABLE="0",
               MENDSET_VERIFY_IDLE_POOL="1", SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="0", OMP_NUM_THREADS="1")
    env["LD_LIBRARY_PATH"] = str(Path(sys.prefix)/"lib/python3.11/site-packages/nvidia/nccl/lib") + ":" + env.get("LD_LIBRARY_PATH","")
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", env["MODEL"],
           "--tp-size", "4", "--ep-size", "4", "--moe-a2a-backend", "none",
           "--attention-backend", "triton", "--disable-hybrid-swa-memory", "--disable-custom-all-reduce",
           "--enforce-disable-flashinfer-allreduce-fusion",
           "--disable-flashinfer-autotune", "--watchdog-timeout", "3600", "--mem-fraction-static", ".65",
           "--max-total-tokens", "8192", "--context-length", "2048", "--page-size", "1",
           "--chunked-prefill-size", "2048", "--max-prefill-tokens", "2048",
           "--schedule-policy", "fcfs", "--max-running-requests", "4", "--cuda-graph-max-bs-decode", "4",
           "--cuda-graph-backend-prefill", "disabled", "--skip-server-warmup",
           "--host", bind_host, "--port", str(PORT)]
    if baseline:
        env = {k:v for k,v in env.items() if not k.startswith(("GHOSTSERVE_", "MENDSET_DEVICE_"))}
    return launch("baseline" if baseline else role, cmd, env)


def run():
    def http_ready():
        try:
            return requests.get(SERVER+"/get_model_info",timeout=2).ok
        except requests.RequestException:
            return False
    if not NODE:
        launch("coordinator", [sys.executable, "harness/start/ghostserve_coordinator.py",
                               "--out", str(LOG / "world.json")])
    if not NODE and os.environ.get("MENDSET_BENCHMARK") == "1":
        baseline = serve(baseline=True)
        wait_for(http_ready, "baseline HTTP listener", 420)
        baseline_metrics = steady(SERVER)
        (LOG / "baseline.json").write_text(json.dumps(baseline_metrics, indent=2))
        os.killpg(baseline.pid, signal.SIGKILL)
        baseline.wait()
        children.remove(("baseline", baseline))
    launch(f"watcher-{NODE}", [sys.executable, "harness/start/ghostserve_node_watcher.py"])
    server = serve()
    store = connect_store(os.environ["MENDSET_HOST"], int(os.environ["MENDSET_PORT"]), False)
    def meta(i):
        key = f"meta:{i}"
        return json.loads(store.get(key)) if store.check([key]) else {}
    if NODE:
        wait_for(lambda: store.check(["join:complete"]), "active verification", 1050)
        promoted = meta(6)
        assert promoted["role"] == "active" and promoted["tp_rank"] == 2 and promoted["promoted"]
        assert attest_member(promoted)[0] and os.getsid(promoted["pid"]) == server.pid
        assert all(not meta(i).get("promoted") for i in (4,5,7))
        store.set("join:ack","1")
        return
    wait_for(lambda: all(meta(i).get("parked_ready") for i in range(4,8))
             and all(meta(i).get("starttime") for i in range(4)), "registration and standby park", 750)
    wait_for(http_ready, "active HTTP listener", 45)
    ranks = [meta(i) for i in range(8)]
    (LOG / "before.json").write_text(json.dumps(ranks,indent=2))
    for r in ranks[:4]:
        assert r["hostname"].split(".")[0] == socket.gethostname().split(".")[0]
        assert os.getsid(r["pid"]) == server.pid and attest_member(r)[0]
    prompt = [976, 9029, 328, 10128, 382]
    if os.environ.get("MENDSET_BENCHMARK") == "1":
        protected = steady(SERVER)
        (LOG / "protected.json").write_text(json.dumps(protected, indent=2))
    else:
        measure(SERVER, prompt, 128)
    target = ranks[2]
    injection = {}
    def inject(tokens):
        if injection or not 4 <= tokens < 100:
            return
        fd = os.pidfd_open(target["pid"])
        try:
            assert attest_member(target)[0] and os.getsid(target["pid"]) == server.pid
            injection.update(tokens=tokens, wall_s=time.time())
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)
        print("RANK_INJECTED", target["pid"], tokens, flush=True)
    stream = measure(SERVER, prompt, 128, inject)
    assert injection
    (LOG / "stream.json").write_text(json.dumps(dict(injection=injection, stream=stream), indent=2))
    verdict = json.loads(store.get("death_verdict"))
    assert verdict["dead_tp_rank"] == 2 and verdict["chosen_cp_rank"] == 6
    assert classify(target["pid"],target["starttime"])[0].startswith("dead_")
    for i in (0,1,3):
        assert attest_member(ranks[i])[0] and meta(i)["pid"] == ranks[i]["pid"]
    for name, role, tags in (("active","survivor",(0,1,3)),("spare","spare",(2,))):
        data=(LOG / (name+".log")).read_text(errors="replace")
        if role == "spare":
            assert "[E39_SPLIT] spare slot=2 rank-order gate [0, 1, 2, 3]" in data
        for tag in tags:
            assert f"[E39_KV_GATE] PASS role={role} tag={tag} " in data
    def idle_pools_verified():
        for name, tags in (("active", (0, 1, 3)), ("spare", (2,))):
            data = (LOG / (name + ".log")).read_text(errors="replace")
            if "pool memory leak detected!" in data:
                raise RuntimeError(f"{name} reported missing cache slots")
            if any(f"[MENDSET_IDLE_POOL] rank={tag} verified_slots=8192" not in data for tag in tags):
                return False
        return True

    wait_for(idle_pools_verified, "all four recovered idle KV pools", 30)
    promoted = meta(6)
    assert promoted["pid"] == ranks[6]["pid"] and promoted.get("promoted") and promoted["tp_rank"] == 2
    assert promoted["hostname"] != target["hostname"]
    store.set("join:complete","1")
    wait_for(lambda:store.check(["join:ack"]), "standby PID verification", 15)
    result=dict(survivor_pids=[ranks[i]["pid"] for i in (0,1,3)], replacement_pid=ranks[6]["pid"],
                verified_idle_slots_per_rank=8192, dead_pid=target["pid"], delivered_tokens=stream["tokens"], verdict=verdict)
    (LOG / "result.json").write_text(json.dumps(result,indent=2))
    print("PASS SINGLE-RANK REINTEGRATION",json.dumps(result),flush=True)


if __name__ == "__main__":
    try:
        run()
    finally:
        for _, child in reversed(children):
            try:
                os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
