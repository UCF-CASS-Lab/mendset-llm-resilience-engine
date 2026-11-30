# Mendset

Mendset is a complete resiliency engine for language model inference. It provides fault-tolerant serving when a single GPU worker crashes, the entire inference engine stops, or a GPU hard failure makes one protected worker's data unavailable. Mendset detects the interruption, checks what survived, and chooses how to bring the service back.

## How Mendset detects a fault

Mendset checks three things separately: **Is the worker running? Can the driver reach its GPU? Can a replacement safely reuse the saved data?** A missing heartbeat flags a possible stall. A watcher checks the worker's process ID and start time to confirm an exit. A separate probe asks the driver about that specific GPU. If the driver response is inconclusive, Mendset keeps the device status unknown. If the GPU responds, the replacement checks the identity, version, layout, and contents of the saved memory before using it.

| Failure | How Mendset recovers |
| --- | --- |
| One GPU worker crashes | If the GPU is reachable, a replacement worker can reopen verified memory held by a separate owner process. If the worker's protected cache share is gone, a spare can rebuild it while the other workers stay in place. |
| The entire inference engine stops | Mendset restarts the engine, reuses verified allocations that survived, reloads the remaining weights, and replays the request so it can finish. |
| A GPU hard failure makes one protected share unavailable | A warm spare on another server can take the missing worker's place. It combines the surviving cache shares with saved XOR parity to rebuild the missing data, verifies the result, and resumes decoding. |

This evaluation uses GPT-OSS-120B on four NVIDIA B200 GPUs with tensor parallelism (TP=4) and expert parallelism (EP=4). Remote replacement adds four warm spares on a second server. The hard-failure tests used software to simulate a lost device and the loss of one cache share. Physical hardware failure remains unverified.

## What the evaluation shows

| Capability | Evidence |
| --- | --- |
| Detect a stopped worker | A watcher checks each registered Linux process and its start time. In one four-GPU test it observed rank 2's exit in 0.424 seconds. |
| Check whether the GPU is reachable | A separate driver query uses the GPU's unique ID. An explicit lost-device response, a reachable GPU, and an inconclusive query produce different decisions. Software injection tested all three. |
| Reuse surviving GPU memory | A separate owner process can keep selected allocations alive. Replacement workers reused the final normalization weights on all four GPUs. The rest of the model loaded normally. |
| Restart an entire inference engine | After all four workers were killed, the engine restarted and completed a short request. Signal to completed replay took 56.17 seconds in one run. |
| Rebuild missing KV data with XOR | Three surviving shares and one parity share reconstruct one missing share. In a two-node takeover, the standby verified all four shares and used eight recovered cache tokens to finish generation. |
| Replace a single rank during decoding | A spare took over rank 2 after token four. Both trials delivered all 128 tokens, verified 72 cache records on each rank, confirmed the spare was active and accounted for all 8,192 idle cache slots per rank. |

The single-rank trial covers loss of rank 2. Separate cache tests erased ranks 1, 2 and 3 one at a time. Rank 0 owns the only parity share. Losing rank 0, two simultaneous losses, or a whole source node is outside this configuration. The device-loss drill removes a worker and its cache allocation. A physical outage has not been demonstrated.

## Measured performance

One client made three timed, warm 128-token requests per mode. Each run used GPT-OSS-120B with TP=4 and EP=4. In a separate request, we stopped rank 2 after the fourth token and timed the pause until delivery resumed.

| Client measurement | Native Slurm run | Packaged image under Slurm |
| --- | ---: | ---: |
| Ordinary throughput (output tokens/s) | 262.72 | 290.98 |
| Protected throughput (output tokens/s) | 282.65 | 286.50 |
| Ordinary median time to first token | 45.90 ms | 40.96 ms |
| Protected median time to first token | 42.97 ms | 41.27 ms |
| Delivery pause across the fault | 9.895 s | 9.302 s |
| Tokens delivered on the interrupted request | 128 of 128 | 128 of 128 |

Both jobs passed. Three requests per mode and one fault per run give a reproducible smoke test. A sustained throughput or overhead claim would require more requests and repetitions. [Native measurements](docs/gptoss-120b/trial-native/metrics.json) and [packaged measurements](docs/gptoss-120b/trial-packaged/metrics.json).

Recalculate the values locally with Python 3.

```bash
python3 harness/drill/rank_memory/report.py docs/gptoss-120b/trial-native
python3 harness/drill/rank_memory/report.py docs/gptoss-120b/trial-packaged
```

## Docker and Kubernetes

Use the container image to run a protected inference endpoint or a separate two-node recovery drill. The Kubernetes deployment places the active and spare groups on different hosts. The drill records client throughput, time to first token, and recovery time. [Container setup and test instructions](docs/gptoss-120b/containers.md)

The Dockerfile built successfully on HiPerGator. We reloaded the exported image into a fresh container store, imported the patched serving runtime and reproduced the archived benchmark report. A Kubernetes v1.32.2 cluster accepted both workloads and created the expected pods. HiPerGator ran the image with Apptainer under Slurm on two B200 nodes. Both the fault drill and a separate serving endpoint passed. GPU recovery under Kubernetes remains unverified.

## Run a small evaluation

Follow the [setup guide](docs/gptoss-120b/setup.md) to prepare the model and build the runtime. On an already prepared checkout, the benchmark is one Slurm job:

```bash
mkdir -p work/hpg
job=$(sbatch --parsable --export=ALL,MENDSET_BENCHMARK=1 harness/drill/rank_memory/reintegrate.sbatch)
squeue -j "$job"
# After the job exits
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
python3 harness/drill/rank_memory/report.py "work/hpg/join-$job"
```

The benchmark warms each mode, measures three short requests with protection off and three with protection on, and interrupts one additional request. It checks the same client stream for preserved token positions and completion, then verifies the worker identities and cache digests. For acceptance, require Slurm exit code zero and the line `PASS SINGLE-RANK REINTEGRATION`. For measurement definitions and the other drills, see the [evaluation guide](docs/gptoss-120b/setup.md). The [research reproduction guide](REPRODUCE.md) describes the original paper experiments.

## License

Business Source License 1.1, Licensor UCF CASS Lab ([LICENSE](LICENSE)). You may copy, modify and run Mendset for any non-production use, such as evaluation, testing and research. Production use needs a separate license from UCF CASS Lab. On the Change Date, 2030-11-30, this version becomes available under the Apache License 2.0. The SGLang source lines in the patches stay under SGLang's Apache License 2.0 ([NOTICE](NOTICE)).
