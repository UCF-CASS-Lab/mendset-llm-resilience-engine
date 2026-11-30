# Set up and measure GPT-OSS-120B

## 1. Prepare the checkout

Use an x86-64 Linux cluster with Slurm, CUDA 12.9.1, supported NVIDIA drivers, Git, patch, curl and uv on PATH. The supplied scripts target HiPerGator. Use a shared project filesystem visible from both nodes. Allow roughly 61 GiB of local scratch per node for the model plus space on shared storage for the model, dependencies, build, and logs. The nodes must be able to connect to one another. The build job needs internet access. Serving runs offline.

From the repository root, run:

```bash
mkdir -p work/hpg
```

The batch headers set no account or QOS, so Slurm uses your defaults. Pass your own `--account` and `--qos` to sbatch if your site needs them, and replace the example partition in the batch headers or pass your own `--partition`. CPU build jobs and GPU jobs may use different partitions. Confirm your site's CUDA module and GPU resource names. The measured environment is the B200 configuration.

## 2. Build and obtain the model

For a fresh checkout:

```bash
build=$(sbatch --parsable scripts/prepare_gptoss_hpg.sbatch)
sacct -X -j "$build" -o JobID,State,Elapsed,ExitCode
```

Wait for COMPLETED and exit code zero. The build uses the pinned runtime, installs the x86 wheels and applies the product extension in a separate directory.

Run the following download inside a CPU allocation with network access. The verified download used four CPUs and 48 GiB of RAM. Start from the repository root.

```bash
export GPTOSS_MODEL_DIR="$PWD/work/models/gpt-oss-120b"
work/hpg/env/bin/hf download openai/gpt-oss-120b \
  --revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a \
  --local-dir "$GPTOSS_MODEL_DIR" \
  --include '*.json' --include '*.jinja' --include 'model*.safetensors' --exclude '*/*'
```

The pinned checkpoint has 15 indexed weight shards. Together they occupy 65,248,893,184 bytes. The directory also contains the configuration, tokenizer, and chat template.

If you already have the checkpoint, set `GPTOSS_MODEL_DIR` to its directory and skip the download. Run sbatch from the repository root so the job inherits that variable. Model weights are not part of this repository.

## 3. Choose the test

| Test | GPU reservation | What to look for |
| --- | --- | --- |
| `harness/drill/rank_memory/device-check.sbatch` | 4 B200s on one node, 4 min limit | `GPU_PREFLIGHT_PASS` after `EXPLICIT_STEP` |
| `harness/drill/rank_memory/hpg.sbatch` | 4 B200s, 30 min limit | `WORKER EXIT`, replay, XOR and persistent-weight PASS lines |
| Same job with `--export=ALL,MENDSET_FAULT=engine` | 4 B200s, can cap at 15 min | `ENGINE EXIT`, `ENGINE REPLAY COMPLETE` and all PASS lines |
| `harness/drill/rank_memory/crossnode.sbatch` | 2 nodes with 4 B200s each, 20 min limit | `PASS CROSS-NODE KV RESTORE` for whole-replica takeover |
| `harness/drill/rank_memory/reintegrate.sbatch` with `MENDSET_BENCHMARK=1` | 2 nodes with 4 B200s each, 20 min limit | `PASS SINGLE-RANK REINTEGRATION` for the native rank replacement, plus client timings |

The reservation is a time limit. The earlier worker crash, engine crash, and whole-replica takeover jobs took 3m57s, 3m59s, and 3m25s respectively. Queue wait is separate. The native small trial uses 8,192 KV slots and an ordinary short context. It uses the rank-0 GPU parity accumulator with a host mirror. Other released configurations use a separate host parity service.

## 4. Measure performance

Use the benchmark command in the [README](../../README.md). On the first node it runs an unprotected server, then a protected server on the same four GPUs. Both use the same checkpoint, prompt, generation length, and server arguments. The second node hosts the warm spare group. Each mode runs one warm-up and three measured requests sequentially. All requests use the same five-token prompt and 128 greedy output tokens. This measures a warm, repeated-prefix workload with one client. It does not predict high-concurrency capacity or long-context performance.

| Metric | Definition |
| --- | --- |
| Client output throughput (tokens/s) | Total completed output tokens divided by summed client request durations. Includes prompt processing and streaming. Excludes model loading and warm-up. |
| Time to first token (TTFT) | Client request start to first nonempty token delivery. Reported as the median of three measured requests per mode. |
| Throughput cost of protection | `100 * (1 - protected throughput / baseline throughput)`. |
| TTFT cost of protection | `100 * (protected median TTFT / baseline median TTFT - 1)`. |
| Client recovery pause | Time between successive token deliveries spanning the coordinator verdict. Requires timestamped deliveries on both sides of the verdict. |
| Stall after subtracting detection | Client recovery pause minus the coordinator-reported heartbeat stall, following Mendset's subtraction convention. The counter is heartbeat age, which can include time before injection. |
| Recovery milestones | Time from coordinator verdict to communicator growth, KV verification and scheduler resumption on active rank 0. |
| KV integrity | All 72 layer key/value records compared against digests at the committed epoch. |

Mendset also measures re-prefill work and time to the 256th new token in its longer experiments. The small trial ends at 128 tokens and does not instrument recomputed-token counts. No value is inferred for either. One fault trial provides one observation. Repeat the job and retain each job directory before reporting distributions.

The report reads `baseline.json`, `protected.json`, `stream.json`, `active.log`, `coordinator.log`, and the final acceptance record when available. Missing client measurements are omitted. The checked-in sample preserves the server log intervals and recovery milestones from an earlier development job. That historical job exited at the old cross-run token comparison after the scheduler resumed. Its partial trace supports the published server metrics only.

## 5. Verify the software without a GPU

Run these commands inside a CPU allocation after the build:

```bash
export PYTHONPATH="$PWD/work/builds/gptoss-rank-memory/python:$PWD"
OMP_NUM_THREADS=2 work/hpg/env/bin/python -m pytest -q tests/ghostserve tests/flash/test_dsv4_parity.py
python3 harness/drill/rank_memory/report.py docs/gptoss-120b/sample
```

The [engineering runbook](../../harness/drill/rank_memory/README.md) includes the fault selection rules and individual test commands.

## Clean installation results

On November 29, 2026, we tested revision `46303fd` on HiPerGator in a new checkout, with an empty Python environment and model directory.

| Step | Result |
| --- | --- |
| Build from source | Completed in 4m 02s. The patched serving runtime was built and installed. |
| Download the pinned GPT-OSS-120B checkpoint | Completed in 1m 01s. All 22 files arrived, including all 15 shards named in the model index. |
| Run the software tests and sample report | 155 tests passed in 48.14s. The sample report reproduced the two warm server rates of 324.32 and 325.03 tokens/s from the archived trace. |
| Four-B200 engine restart (TP=4, EP=4) | Completed in 4m 25s with exit code zero. All four workers exited and all four GPUs remained reachable. Detection took 1.547s. The request completed 66.596s after the signal, with one acknowledged token and 15 replayed tokens. |

The [engine log excerpt](sample/engine.log.txt) also records a restored eight-token KV prefix, XOR checks for erasures of ranks 1, 2, and 3 individually, and reuse of the final normalization weights across the four GPUs. This drill injected an engine crash on one node.

To run the same drill, export the downloaded checkpoint path as in section 2 and submit from the repository root.

```bash
job=$(sbatch --parsable --time=00:15:00 --export=ALL,MENDSET_FAULT=engine harness/drill/rank_memory/hpg.sbatch)
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
grep -E '^ENGINE EXIT|^ENGINE REPLAY COMPLETE|^PASS' "work/hpg/gpu-$job.log"
```

The logs for these steps are under `work/hpg/` in the checkout used for the run.

## Final GPU results

All four jobs finished with Slurm exit code zero. The 158-test software suite also passed. The two-node trials used one client, one warm-up and three timed 128-token requests per mode, plus one faulted request. These are individual observations.

| Test | Observed result |
| --- | --- |
| Single worker and entire engine, four B200s | Rank 2 exit detected in 0.424 s with its GPU reachable. All-worker exit detected in 1.412 s with four reachable GPUs. Engine replay finished 56.166 s after the signal. Both drills passed weight reuse, eight-token KV restore and the three individual XOR erasure checks. |
| Whole-replica takeover after one shard became unavailable | The standby installed four verified 147,456-byte shards, used eight cached tokens and completed the continuation. The interrupted worker and memory-owner processes were removed in software. |
| Native two-node rank replacement | Three original workers continued, the promoted spare registered as active, and the same request completed. |
| Packaged two-node rank replacement and serving smoke | The image passed the same rank checks. A separate serving group became ready and answered a new HTTP request with eight tokens. |

| Metric | Native | Packaged |
| --- | ---: | ---: |
| Ordinary / protected output tokens per second | 262.72 / 282.65 | 290.98 / 286.50 |
| Ordinary / protected median first-token time (ms) | 45.90 / 42.97 | 40.96 / 41.27 |
| Coordinator heartbeat stall (s) | 2.124 | 1.365 |
| Verdict to rebuilt communication group (s) | 3.406 | 3.922 |
| Verdict to verified KV (s) | 5.185 | 6.182 |
| Verdict to serving loop (s) | 8.075 | 7.754 |
| Client delivery pause (s) | 9.895 | 9.302 |
| Client pause minus heartbeat stall (s) | 7.771 | 7.937 |

Both interrupted streams delivered all 128 tokens and preserved the acknowledged prefix. Each participating rank verified 72 cache records and accounted for all 8,192 idle cache slots. An earlier native trial (`trial-native-early`) failed its final role check and exposed 128 unaccounted cache slots. The two passing runs exercised both fixes. Each run covered one failure per launch. Physical device removal, repeated failures in one launch and long-run load remain outside this evaluation.

```bash
python3 harness/drill/rank_memory/report.py docs/gptoss-120b/trial-native
python3 harness/drill/rank_memory/report.py docs/gptoss-120b/trial-packaged
```

Both reports should end with `native_acceptance_passed: true`. The [worker and engine log](sample/smokes.log.txt), [whole-replica takeover log](sample/cross.log.txt), and [serving smoke log](trial-packaged/serving.log.txt) preserve the other acceptance records.
