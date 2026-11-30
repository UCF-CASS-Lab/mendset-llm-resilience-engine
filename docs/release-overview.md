# Mendset

Mendset replaces a failed GPU inside a running LLM serving instance. A spare GPU on another node, with the model
weights already loaded, takes the failed GPU's rank in a new NCCL communicator. It rebuilds the failed GPU's unique KV
cache from an XOR parity kept in host memory and the surviving GPUs' KV, checks every rebuilt buffer against a digest,
and the interrupted requests resume at their exact token positions. Survivors roll back to the last committed step.

This repository holds the code, configurations, scripts and data needed to reproduce the paper's figures, its printed
values and its GPU runs. It is built on SGLang at a fixed upstream commit, with one patch per build.

## Repository layout

| Path | What it holds |
|---|---|
| `sglang/` | `BASE_COMMIT` (the upstream SGLang commit), `patches/<build>.patch`, `HASHES.tsv` (the source hash of each build after the patch), `pyproject_cu12.patch` |
| `ghostserve/` | the control-plane package the patched SGLang imports (heartbeats over a TCP store, weight eviction). It is named after the earlier single-process system this work extends |
| `env/` | the serving environment (`requirements-serving.txt`, `environment-serving.yml`, `build-constraints.txt`), the figure environment (`requirements-figures.txt`) and `fonts.sh` |
| `scripts/install.sh` | builds the serving environment, the base SGLang checkout and one patched tree per build, and checks every hash |
| `scripts/data/` | `fetch_data.sh`: datasets and models at pinned revisions, the YaRN 1M-context overlays, the LongBench v2 token ids, sha256 checks |
| `scripts/alloc.sh` | submits one Slurm allocation of 2 nodes x 4 GPUs |
| `scripts/run_*.sh` | one script per model, smoke or full mode |
| `harness/` | server start and stop, the Mendset failure runs, the baselines, the failure-free pairs, the microbenchmarks, the clients and the scorers |
| `configs/` | one launch configuration per model, build and method, with site values as `${VARIABLES}` |
| `data/paper/` | the measured data behind the paper's figures and values |
| `scripts/paper/` | `values.py` (every printed value), the figure scripts, `make_paper.sh`, `compare_runs.py` (fresh runs against the paper) |

`REPRODUCE.md` maps every figure, table and value of the paper to its command and output.

## Hardware and software

- 2 nodes, each with 4 NVIDIA GH200 superchips (aarch64) joined by NVLink, each GPU with 96 GB of HBM and 120 GB of
  host memory, as in the paper's testbed. The paper's runs used this machine.
- An RDMA network between the nodes that NCCL can use. The runs used HPE Slingshot 11 with libfabric (CXI provider) and
  the AWS OFI NCCL plugin 1.18.0. Set the interface, the plugin path and the provider in `harness/site.env`.
- Slurm, with `srun --overlap` steps into a running allocation, and `ssh` from the node that runs the scripts to both
  compute nodes.
- A shared file system that the login node and both compute nodes see at the same path (the repository, the
  environment, the models, the data and the run folders), and room for about 270 GB of models, about 21 GB for the
  environment and the builds, and the run logs.
- CUDA 12.9 drivers, `git`, `patch`, a C++ compiler, Rust from rustup (the base SGLang build compiles three Rust
  extensions), and `uv` (or conda), with network access during the install.
- The two nodes run nothing else of yours while the cells run. `alloc.sh` asks for them exclusively. The harness stops
  your own SGLang and Mendset processes on them, frees the server ports, and removes its shared-memory files there
  before and after each draw, as the paper's runs did.
- On each node: the 4 GPUs on 4 distinct NUMA nodes (one per superchip, as on GH200), `/dev/shm` as tmpfs of at least
  136 GiB and empty at the start (a V4 Flash Mendset server at 1M tokens keeps about 109 GiB there, and the start check
  keeps a fifth of the tmpfs free), cgroup v2 with the memory controller and the same headroom, a locked-memory limit
  (`ulimit -l`) of unlimited, and `numactl` and libnuma. The network settings of record (Slingshot, libfabric CXI,
  the OFI NCCL plugin) are in the configs, so another fabric needs its own NCCL settings there.
- Short host names of letters, digits, `-` and `_`, and the time zone America/Chicago for every process of a run
  (`harness/site.env` sets it), because the drill readers parse the server-log stamps in that zone.

## Install

```bash
git clone <this repository> mendset && cd mendset
bash scripts/install.sh /path/to/envs/mendset-serving          # about 12 minutes measured, builds into ./work
```

`install.sh` creates a Python 3.11.15 environment with the exact package pins of the paper's runs (torch 2.11.0 with
CUDA 12.9, NCCL 2.30.4), checks out SGLang at `sglang/BASE_COMMIT`, builds it once, then writes one tree per build
into `work/builds/<build>/python` and checks each tree's source hash against `sglang/HASHES.tsv`. A server runs one
build through `PYTHONPATH`.

Then set the site values:

```bash
cp harness/site.env.example harness/site.env
```

Edit `harness/site.env`: the serving environment (`MENDSET_ENV`, `MENDSET_PY`), the builds (`MENDSET_BUILDS`, the
`work/builds` folder of `install.sh`), the models and data (`HF_HUB_CACHE`, `MENDSET_DATA`, and `MENDSET_MODELS`, which
defaults to `HF_HUB_CACHE`), the run folders (`MENDSET_RUNS`, `MENDSET_TIER` for the file-tier baseline), the network
(`MENDSET_NET_IF`, `MENDSET_NCCL_NET_PLUGIN`, `MENDSET_FI_PROVIDER`, `MENDSET_LD_EXTRA`), the CUDA library folder of
the JIT kernels (`MENDSET_CUDA_LIB`, and `CUDA_HOME` where the `nvcc` on `PATH` is not inside a CUDA toolkit folder,
see the comment in the file), the modules to load (`MENDSET_MODULES`, a wrong name is skipped without an error)
and the `srun --mpi` plugin of the NCCL probes (`MENDSET_SRUN_MPI`). Every value has a comment and a default.

The CPU tests of the patched runtime need no GPU (about 3 minutes):

```bash
bash tests/run_cpu_tests.sh /path/to/envs/mendset-serving/bin/python work/builds
```

The builds:

| Build | Used for |
|---|---|
| `flash-mendset` | DeepSeek V4 Flash, Mendset, failure while decoding |
| `flash-mendset-prefill` | DeepSeek V4 Flash, Mendset, failure during prefill |
| `flash-mendset-keepprefix` | DeepSeek V4 Flash, Mendset with the prefix cache kept across the repair |
| `flash-mendset-survivorkeep` | DeepSeek V4 Flash, Mendset keeping the survivors' partly prefilled requests |
| `flash-baselines` | DeepSeek V4 Flash, the four baselines |
| `dense-mendset` | Qwen3-30B-A3B, Mendset |
| `dense-mendset-keepprefix` | Qwen3-30B-A3B, Mendset with the prefix cache kept |
| `dense-baselines-tier` | Qwen3-30B-A3B, the two KV-tier baselines (host memory, file) |
| `dense-baselines` | Qwen3-30B-A3B, reroute and recompute, reboot and restart |
| `gptoss-mendset` | gpt-oss-120b, Mendset (not in the paper) |
| `gptoss-mendset-poolcheck` | gpt-oss-120b, Mendset with a check of the KV pool size (not in the paper) |

## Models and data

```bash
source harness/site.env
PY=$MENDSET_PY HF=$MENDSET_ENV/bin/hf SGLANG_PYTHON=$MENDSET_BUILDS/flash-baselines/python \
  scripts/data/fetch_data.sh "$MENDSET_DATA" "$HF_HUB_CACHE"
```

The models need about 270 GB in `HF_HUB_CACHE`. The YaRN overlays go into the same folder, which is the default of
`MENDSET_MODELS`. With `MODELS_MODE=verify` the script only checks models already in the cache.

No access token is needed: every model and dataset below is public on Hugging Face. Hugging Face can limit the download
rate of clients without a token, so for a faster download of the 270 GB use a token of your own (read access is
enough, from https://huggingface.co/settings/tokens). Before `fetch_data.sh`, run `$MENDSET_ENV/bin/hf auth login`
once, which stores it in your home folder, or set the environment variable `HF_TOKEN` to it in the same shell. Do not
write the token into any file of this repository.

| Input | Source | License |
|---|---|---|
| DeepSeek V4 Flash | `deepseek-ai/DeepSeek-V4-Flash` at a pinned revision | MIT |
| Qwen3-30B-A3B-Instruct-2507 | `Qwen/Qwen3-30B-A3B-Instruct-2507` at a pinned revision, with a YaRN overlay for 1M tokens | Apache-2.0 |
| gpt-oss-120b | `openai/gpt-oss-120b` at a pinned revision, with a YaRN overlay | Apache-2.0 |
| AgentX coding-agent traces | `semianalysisai/cc-traces-weka-062126` at a pinned commit | Apache-2.0 |
| LongBench v2 | `zai-org/LongBench-v2` at a pinned commit, prompt from `THUDM/LongBench` | Apache-2.0, MIT |

The script checks every file against `scripts/data/data.sha256` and `models.sha256`. Re-running it keeps what already
matches.

## Run

The GPU cells run on one Slurm allocation of 2 nodes with 4 GPUs each. You start them from a login node (or any host
that can run `srun` into the allocation and `ssh` to both nodes). The run script refuses to start on one of the two
nodes, because each draw checks from outside that the stopped servers are down.

### 1. Get the allocation

```bash
scripts/alloc.sh [--account <account>] [--partition <partition>] [--qos <qos>] [--time 12:00:00]
export SLURM_JOB_ID=<the job id that alloc.sh prints>
```

The allocation runs `sleep` until its time limit. Wait until `squeue -j $SLURM_JOB_ID` shows it RUNNING. The run
script reads the two node names from the job: NODE_A serves and NODE_B holds the spare or the receiver.

### 2. Start the cells, detached

The cells run one at a time, so start the run detached:

```bash
nohup scripts/run_cells.sh --mode smoke > run_cells.log 2>&1 &
# or in tmux:
tmux new -d -s mendset -e SLURM_JOB_ID=$SLURM_JOB_ID 'scripts/run_cells.sh --mode smoke 2>&1 | tee -a run_cells.log'
```

- `--mode smoke` runs 16 cells, one of each kind (the default).
- `--mode full` runs every 1M-context cell behind a value of the paper, plus the gpt-oss-120b cells. The 8 main
  configurations come first: V4 Flash on AgentX and LongBench v2 at high, medium and low load, and Qwen3-30B on AgentX
  and LongBench v2, each with Mendset and the 4 baselines (B4F, B4, B4K, RB). The other kinds follow.
- One model only: `scripts/run_flash.sh`, `scripts/run_qwen30b.sh` or `scripts/run_gptoss.sh`, with the same options.
  They run `scripts/run_cells.sh --model flash|qwen30b|gptoss`. The two-node microbenchmarks run with the Flash cells.
- `--dry-run` lists the cells, their state (todo, DONE or FAIL) and the measured minutes. It needs no allocation.
- `--only <cell>` runs one cell. `--from <cell>` starts at a cell of the list.

The cell lists are `configs/cells/smoke.tsv` and `configs/cells/full.tsv`. Each row gives the cell, the model, the
kind, a description, the exact command (relative to the clone), the draw id, the measured minutes and their source,
the accepted exit statuses (`ok_rc`), the minutes the cell needs left in the job (`need_min`), the folders a retry moves
aside (`outputs`) and, for a Mendset cell that accepts a non-zero status, the verdict it must start with (`ok_verdict`).

### 3. Measured times

The totals are the sums of the measured minutes of the draws behind the paper, as `scripts/run_cells.sh --dry-run`
prints them. They do not include the scoring at the end.

| List | Cells | Measured minutes |
|---|---|---|
| smoke, all models | 16 | 498.9 (8.3 h) |
| smoke, V4 Flash | 12 | 371.3 (6.2 h) |
| smoke, Qwen3-30B | 3 | 100.7 (1.7 h) |
| smoke, gpt-oss-120b | 1 | 26.9 (0.4 h) |
| full, all models | 140 | 4449.0 (74.2 h), one cell has no measured time |
| full, V4 Flash | 88 | 2736.1 (45.6 h) |
| full, Qwen3-30B | 35 | 1188.8 (19.8 h) |
| full, gpt-oss-120b | 17 | 524.1 (8.7 h), one cell has no measured time |

A cell takes about half an hour: the server start and model load, the 1M-token prefill, the failure and the recovery,
the resumed decode, the background requests that finish after it, then the checks and the teardown. The smoke list
fits in one 12-hour allocation that it starts at the beginning of. The full list takes several allocations: run it
with the resume of step 4 or the shards of step 5.

### 4. Resume

Run the same command again, in the same or a new allocation. A cell whose `runs/cells/<cell>/DONE` exists is skipped.
A cell without DONE runs again. Its earlier draw folders move to `runs.retired/<cell>/<time>/` first, because a draw
script refuses a draw folder that exists.

Before each cell, the script reads the time left in the job. A cell starts only when the job has `need_min` minutes
left. A Mendset draw checks its own launch window: it starts only when its time slot ends 30 minutes before the end of
the job, so its `need_min` is that slot plus 30 minutes, much more than its run time. For the other cells, `need_min`
is the measured minutes plus 15. A cell that does not fit waits, and the script goes on with the next cell that fits.
At the end it lists the cells that wait and exits with status 4. Then start a new allocation and run the same command.

The earlier tries that a resume moves to `runs.retired/` are kept but not scored. Only the last try of a cell is
scored.

### 5. Shards over several allocations

`--shard I/N` takes the I-th of N parts of the list, cut by measured minutes. The parts stay the same on a resume, and
the N parts together hold each cell once. For example, with two allocations of 48 hours one after the other (each
part holds 37.5 and 36.6 measured hours, as `--dry-run` prints them):

```bash
scripts/run_cells.sh --mode full --shard 1/2     # first allocation
scripts/run_cells.sh --mode full --shard 2/2     # second allocation
```

Two allocations that run at the same time need two clones, each with its own `harness/site.env` and its own
`MENDSET_RUNS`. One runs folder holds the lane folders of one run only, and the script refuses a second run on the
same runs folder. Each run scores its own runs folder.

### 6. When a cell fails

A cell that fails is recorded as FAIL with the last lines of its console, the run goes on with the next cell, and it
exits with status 1 at the end. Run the same command again to retry every cell without DONE, or `--only <cell>` to
retry one. Two cases stop the run with exit status 3: a cell that ends with exit 9 (a safety violation, or a reader
error on a draw that otherwise ran), and 3 failed cells in a row (most likely a setup problem). Read the consoles and
draw folders, fix the cause, and run the same command again. A job that ends stops the run with exit status 2. To stop a run, send TERM or INT to the script: it stops after
the running cell ends. A second TERM or INT stops the running cell too.

A few cells end with a non-zero status by design, as their draws behind the paper did (for example a no-fault pair
whose start offset fails the pair check). The column `ok_rc` lists the exit statuses that count as DONE. For a Mendset
cell, a non-zero status counts only when the draw's `final_verdict.txt` starts with the column `ok_verdict` (the verdict
of the draw behind the paper, with its cleanup confirmed) and names no safety violation. The two microbenchmark scripts
exit 0 whatever their steps return: read each step's status in `runs/mbench/steps.tsv`.

### 7. Outputs

Everything goes under `MENDSET_RUNS` (default `runs/` in the clone, set in `harness/site.env`):

- `runs/cells/<cell>/`: `command`, `start`, `end`, `rc`, `console.log`, and `DONE` or `FAIL`.
- `runs.retired/<cell>/<time>/`: the draw folders of earlier tries of a cell (not scored).
- `runs/drills/drill_<draw id>/`: the Mendset draws and the no-fault arms.
- `runs/baseline/draw_<draw id>/`: the baseline draws (B4, B4F, B4K, RB).
- `runs/nf/`: the no-fault receipts. `runs/mbench/`: the microbenchmarks.
- `runs/lanes/<lane>/`: the server logs of each lane.
- `runs/scored/`: the score tables. At the end the script runs `harness/score/score_runs.py runs runs/scored`, then
  `scripts/paper/compare_runs.py`, which writes `runs/scored/compare_runs.csv` (each fresh cell beside the paper's
  value). The scoring log is `runs/scored.log`.

`REPRODUCE.md` says which cells feed which figure, table and value of the paper.

## Rebuild the paper's figures and values (CPU only)

```bash
python3.11 -m venv .venv-fig && .venv-fig/bin/pip install -r env/requirements-figures.txt
env/fonts.sh fonts/
PYTHON=.venv-fig/bin/python scripts/paper/make_paper.sh --out paper_out --fonts fonts/
```

It prints all 177 values the paper's text prints with a match column, renders the five data figures (Figures 1 and 4
to 7) into `paper_out/` and checks each against the hashes of the submitted figures (`data/paper/figures.sha256`, the PDF without its random
`/ID`). It takes under a minute once set up.

To draw the measured figures from your own runs instead, once `scripts/run_cells.sh` has scored them into `runs/scored/`:

```bash
PYTHON=.venv-fig/bin/python scripts/paper/make_paper.sh --runs runs --out paper_out/fresh --fonts fonts/
```

`scripts/paper/fresh_data.py` writes the fresh data into `paper_out/fresh/data` under the shipped file names, and the
script draws Figures 1, 5, 6 and 7 from it. Figure 4 has no cell in the run grid and is drawn from the shipped data. It
skips `values.py` and the hash check, since fresh numbers differ from the paper's. A figure whose cells have not all
ended DONE and been scored is not drawn, and `paper_out/fresh/data/<figure>.missing` names the missing cells (run each
with `scripts/run_cells.sh --mode full --only <cell>`). The exit status is 0 only when every figure is drawn.
`REPRODUCE.md` (section 2) gives the details.

## License

Business Source License 1.1 (`LICENSE`), Licensor UCF CASS Lab. Non-production use is allowed. Production use needs a
separate license from UCF CASS Lab. On the Change Date (2030-11-30) this version becomes available under the Apache
License 2.0. The SGLang source lines that the patches carry stay under SGLang's Apache License 2.0 (`NOTICE`,
`sglang/LICENSE-APACHE-2.0`).
