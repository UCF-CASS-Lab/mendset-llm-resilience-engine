# GPT-OSS rank recovery on HiPerGator

Run from the Mendset repository root. The GPT-OSS release places tensor parallelism and expert parallelism on the same four active ranks. It already protects distributed KV state with single-erasure XOR parity. Rank 0 is both keeper and coordinator. The release supports repair of one missing rank among 1, 2 and 3. Loss of rank 0, loss of two shards, or node-wide loss exceeds this configuration.

## Build and rerun

The November 26 checkout has the environment under `work/hpg/env` and the extended runtime under `work/builds/gptoss-rank-memory`. On a fresh x86-64 HiPerGator clone, create the log directory first, then run the setup and smoke test. Download the model first as in section 2 of [the setup guide](../../../docs/gptoss-120b/setup.md), or export `GPTOSS_MODEL_DIR` to an existing checkpoint directory.

```bash
mkdir -p work/hpg
build=$(sbatch --parsable scripts/prepare_gptoss_hpg.sbatch)
job=$(sbatch --parsable --dependency=afterok:$build harness/drill/rank_memory/hpg.sbatch)
squeue -j "$job"
```

With the existing build, submit only the smoke job. It requests four B200s on one node, 180 GiB of host memory, 20 CPUs and up to 30 minutes. It uses the local original GPT-OSS-120B weights and a short context. The release's 1M-context overlays are unnecessary for this experiment.

```bash
cd /path/to/mendset
job=$(sbatch --parsable harness/drill/rank_memory/hpg.sbatch)
sacct -X -j "$job" -o JobID,State,ExitCode,Elapsed,AllocTRES%70
grep -E 'WORKER EXIT|^PASS|^RANK' "work/hpg/gpu-$job.log"
```

The smoke harness launches one private memory owner per GPU, uses the final normalization weight in actual inference, and records TP rank, EP rank, GPU UUID and worker PID. It saves a greedy reference, acknowledges a streamed prefix, kills this job's attested rank 2, observes its process exit and checks the GPU with NVML. Detection time is measured from the harness sending the signal to its observation of the exit. It excludes spare startup and request completion. It starts a fresh engine, reuses the owner allocations, replays the client prefix, and verifies the exact remaining token IDs. It also reconstructs private copies of real key/value rows for each eligible single erasure using Mendset's distributed XOR implementation and host parity. It then saves the actual KV prefix across all 36 layers, flushes the cache, restores three donor shards and reconstructs rank 2 from parity. The continued generation must match the greedy reference and report a cache hit covering the installed prefix. A successful smoke job prints four PASS lines.

## Recovery integration

The extension patch adds hooks at commit and at grown-communicator recovery. Enable these settings uniformly across an opted-in protected GPT-OSS launch:

* Set `GHOSTSERVE_FAST_DEATH=1` and `MENDSET_DEVICE_HEALTH=1` for the coordinator, node watchers and workers. A device sample includes launch, process start time, rank, hostname, timestamp and physical UUID. Query errors, mismatched identities and stale data produce an unknown verdict. A successful NVML memory query establishes driver reachability only. Explicit NVML GPU-lost events are distinguished from query failures.
* `MENDSET_FENCE_LOST_GPU=1` allows the node watcher to fence an attested active worker using Linux pidfds after NVML explicitly reports its device lost. This switch requires the preceding two settings. An ordinary timeout cannot authorize this action.
* Set `MENDSET_RANK_MEMORY_DIR` on all ranks to a **node-local, launch-specific** absolute path. Use the same path on processes sharing a node. The owner uses a private user-owned directory, persists independently of the worker in the job cgroup, and retains the two latest sealed snapshots. Use separate directories for the immutable-weight exercise and KV owners.
* The default per-image limit is 64 MiB. Above `MENDSET_IMAGE_MAX_BYTES` capture is skipped and the released XOR path remains available. Measure HBM before increasing it. Two retained images and one in-progress image can coexist with model, KV and spare allocations. The 1M-token GPT-OSS image alone is approximately 18 GiB per rank.
* Same-device recovery requires a compatible parked replacement on the source GPU and a confirmed worker exit. The published remote-spare topology takes the XOR path. The decider can prefer an eligible same-device spare when both local and remote candidates are supplied. Before taking the local path, the replacement checks owner generation, launch, rank, UUID, epoch, shape and the independent committed digest. A single generation-scoped choice controls the participating ranks. The final Mendset digest and request-resume gates still run.

Full-rank repair requires live serving instances, fencing and communicator reform. The four-GPU smoke exercises whole-engine restart, isolated KV erasures and same-node installation of a restored prefix. Its results alone cannot establish latency or uninterrupted service for full-rank repair, hardware Xid detection, or cross-node takeover.

## CPU checks

Use a CPU allocation and the extended build:

```bash
export PYTHONPATH="$PWD/work/builds/gptoss-rank-memory/python:$PWD"
OMP_NUM_THREADS=2 work/hpg/env/bin/python -m pytest -q tests/ghostserve tests/flash/test_dsv4_parity.py
```

The reference x86 setup built the release runtime at source hash `55a68aad33a9ed9c`, then applied the separate extension. Build logs, CPU-test logs, and Slurm GPU logs are under `work/hpg/`.

## Bounded two-node transfer experiment

`harness/drill/rank_memory/crossnode.sbatch` requests two nodes with four B200s per node for 20 minutes. One GPT-OSS TP4/EP4 group serves a short request and the second group loads the same model and waits. The active group records the client token boundary and protects the actual K and V rows across all 36 layers. It stores host XOR parity and a digest per shard. Independent GPU owners retain the source shards across worker termination.

The driver kills the selected source worker and its memory owner, fences that source engine, and transfers only the three surviving shard payloads. The standby reconstructs rank 2 from parity, installs all four verified shards in its KV pool and radix cache, and submits the continuation. Success requires an exact match to the reference token IDs and a nonzero runtime cache-hit count covering the restored prefix. Payloads use TCPStore for this small correctness experiment. The source device remains physically intact. This test exercises whole-replica takeover across nodes; the release's three-survivor NCCL communicator reformation is a separate path.

```bash
job=$(sbatch --parsable harness/drill/rank_memory/crossnode.sbatch)
sacct -X -j "$job" -o JobID,State,ExitCode,Elapsed
grep -E 'SOURCE_FAULT|PASS CROSS-NODE' "work/hpg/cross-$job.log"
```

## Measured results on November 26, 2026

The lab checkout was on `code-release` at `f8a394e`. The CPU build and import preflight completed. The CPU validation job passed 144 tests. The four-B200 job completed in 3m57s. Its first attempt reached FlashInfer autotuning and hit the startup timer before fault injection. The successful configuration staged the checkpoint on local storage and disabled FlashInfer autotuning.

| Four-B200 observation | Result |
| --- | --- |
| Worker failure | Rank 2 received SIGKILL. Linux reported the process as a zombie after 0.587 s. NVML reported the same GPU reachable. |
| Retained weight | Four new worker PIDs used the same four per-GPU owner identities. Each final normalization weight passed byte and device-pointer checks. Other model weights were loaded normally. |
| Client replay | One acknowledged token plus 15 regenerated tokens matched the uninterrupted greedy output exactly. |
| XOR exercise | Independent erasures of ranks 1, 2 and 3 each recovered the original sampled KV bytes. |
| Cache installation | After flushing the cache, three donor shards and XOR parity restored an eight-token prefix across all 36 layers. The runtime reported a cache hit covering that prefix, and the continued output matched the reference. |

The four-B200 tests invoke the PID and NVML probes from the supervisor. They validate the components and the inference path. The coordinator's full spare-selection and communicator-reformation sequence still needs an integrated measurement. A physical device outage and node loss were outside the injected fault model.

## Diagnosing GPU visibility on HiPerGator

A cross-node job exited after 73 seconds on November 26. Slurm recorded eight B200s for its two-task job step, but CUDA rejected device ordinals during owner startup. The failed run did not log per-task visibility. It reached neither fault injection nor recovery.

The diagnostic below requests four B200s on one node for up to four minutes. The first step checks the original binding and the second explicitly requests four B200s per task. Each prints the CUDA visibility mask, the local device count, and the UUIDs after a successful allocation on each ordinal. The cross-node launcher uses the explicit binding and runs this check on each node before staging model weights.

```bash
job=$(sbatch --parsable harness/drill/rank_memory/device-check.sbatch)
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
cat "work/hpg/device-check-$job.log"
```

## Distinguishing engine failure from device loss

The node watcher registers the worker while it is alive and records its host, rank, PID, Linux process start time and GPU UUID. It checks Linux process state every 50 ms by default. A missing PID, a recycled PID with a different start time, or an all-zombie process establishes exit. The coordinator matches the report to the current launch and registered identity and checks that the heartbeat count stays unchanged during its corroboration interval (default 0.85 s). A heartbeat timeout without a death report is recorded as a stall. The fallback also requires another member to be advancing, which limits false alarms during a global pause.

A second loop queries NVML by physical GPU UUID. A successful memory-info query reports reachable. An explicit GPU-is-lost error reports lost. A query timeout, permission error or other ambiguous probe reports unknown. The watcher bounds the probe subprocess to two seconds and sleeps half a second between rounds. The coordinator accepts observations up to five seconds old that match the worker and launch. With optional fencing enabled, explicit loss can terminate the still-attested active worker through a pidfd. An unknown result leaves a live worker running.

A reachable device is a candidate for local reuse. The spare also verifies the independent memory owner, GPU UUID, launch, logical rank, committed epoch, tensor geometry and digest. When the local allocation cannot be verified, a single missing eligible shard can be reconstructed using the three surviving shards and host XOR parity, subject to the existing recovery gates. Rank 0 holds the only parity copy in this release.

### Reproduce a whole-engine crash

Run the following in the prepared checkout. The supervisor sends SIGKILL to the private process group after a client prefix is recorded. It confirms that the engine parent and all four attested ranks exited, samples all four GPUs, and starts a new engine. Acceptance requires the same four normalization-weight owners, four new worker PIDs and exact greedy continuation from the acknowledged prefix. Other model weights load through the usual path. The KV XOR and cache-install checks run separately after restart.

```bash
job=$(sbatch --parsable --time=00:15:00 --export=ALL,MENDSET_FAULT=engine harness/drill/rank_memory/hpg.sbatch)
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
grep -E 'ENGINE EXIT|^PASS' "work/hpg/gpu-$job.log"
```

### Physical fault evidence

A later November 26 cross-node job completed in 3m25s. It deliberately removed a worker and its independent memory owner, then resumed inference on a second node. It verified all four 147456-byte shards, used eight cached tokens and matched all 16 reference tokens. NVML still reported the original GPU reachable. The NVML error-injection tests exercise the separate explicit-loss and unknown-result branches. A physical validation needs a real device event correlated with the same node, device UUID or PCI address, and application timestamps. The current watcher reads NVML and does not ingest kernel Xid logs. A physical test should record the first driver event, first device verdict, process exit, selected spare, final digest and first resumed token separately.

## Native single-rank reintegration on B200

From the prepared checkout, submit the bounded two-node job below. It requests four B200s per node for twenty minutes. Both GPT-OSS instances load with TP=4 and EP=4. The active serves an uninterrupted 128-token greedy reference and then accepts a second, streaming request. A job-local supervisor signals the registered active rank 2 after receiving a prefix. The control plane chooses the remote resident twin. The scheduler uses its native communicator and KV recovery routines. The small pool uses the release's rank-0 GPU XOR accumulator with a host mirror. The GH200 NUMA-pinned host parity service is a different configuration.

```bash
job=$(sbatch --parsable harness/drill/rank_memory/reintegrate.sbatch)
sacct -X -j "$job" -o JobID,State,ExitCode,Elapsed
cat "work/hpg/join-$job.log"
ls "work/hpg/join-$job"
```

Success requires Slurm exit code zero and `PASS SINGLE-RANK REINTEGRATION`. The check preserves the same streaming connection, verifies every token against the reference, checks the ordered four-rank communicator and four native KV digest gates, verifies the three source worker identities, and checks the selected spare's PID on its own node. Logs and identity records are retained under `work/hpg/join-<job>/`.

An earlier job reached rank-2 fault injection after four streamed tokens. The coordinator selected the correct spare. The survivors stalled while aborting the original collectives. All four workers had initialized a FlashInfer MNNVL all-reduce workspace, which has no rebinding step during native rank replacement. The extended runtime disables FlashInfer all-reduce fusion when dense TP recovery is armed. Its startup contract rejects a resolved configuration that still selects a fusion backend. GPT-OSS MoE computation keeps its configured kernel. A GPU regression job exercises the same injection point and acceptance checks.

In that regression job the NCCL revoke returned on each survivor, but CUDA graph replay remained in flight and the client timed out. Protected dense TP now also disables the Triton multicast all-gather used for logits. Its symmetric buffer has a fixed set of peers. Under protection, the logits path calls the ordinary TP all-gather, which resolves the current TP group. The regression check exercises both the original and replacement dispatch. A later run of the same rank-2 streaming drill produced the active and coordinator log excerpts in `docs/gptoss-120b/sample`.
