# Run Mendset with Docker or Kubernetes

Run GPT-OSS-120B on two Linux x86-64 hosts. The active host serves requests on four B200s with TP=4 and EP=4. Four B200s on the second host keep the spare workers ready. Both deployment options run the same coordinator, fault watcher, inference workers and XOR recovery code as the Slurm trial.

Choose **serve** for a persistent inference endpoint or **drill** for the bounded fault and throughput test. A drill deliberately stops one worker inside its own service group. Run it in a separate environment from serving traffic.

## Prepare the image and checkpoint

Use the product checkout and the [pinned GPT-OSS-120B download instructions](setup.md). The mounted model directory must contain the configuration, tokenizer, index and all 15 weight shards at its root. Building the image requires network access and substantial disk space for CUDA, Python wheels and compilation. The image leaves the model on the mounted volume.

```bash
docker buildx build --platform linux/amd64 --load -t mendset:gptoss120b .
docker run --rm mendset:gptoss120b report
```

The report command uses a historical trace included in the image. Its final acceptance flag is false for that trace. A live trial produces its own report. Make the same image available on both hosts. For Kubernetes, publish your tested image to a registry accessible to both nodes. On the build host, replace the example registry with yours:

```bash
export IMAGE_TAG=registry.example.internal/mendset:gptoss120b
docker tag mendset:gptoss120b "$IMAGE_TAG"
docker push "$IMAGE_TAG"
docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE_TAG"
```

Use the printed registry name and digest as `IMAGE` in the Kubernetes commands below.

## Docker on two hosts

Install Docker and the NVIDIA Container Toolkit on each host. Use a private network on which the hosts can reach each other by name and IP. The control plane and distributed GPU libraries open peer connections as well as the HTTP port. Restrict those connections to trusted peers. The host network option below is for Linux. [NVIDIA GPU configuration](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

Run the following in a shell on **each** host. Set the same active hostname and run ID on both. Set the node index to 0 on the active host and 1 on the spare. Mount a writable shared results directory at the same path on both hosts for the drill. The model can be shared or present locally on each host.

```bash
export MENDSET_HOST=active-host.example.internal
export MENDSET_RUN_ID=client-trial-001   # use a fresh ID each launch
export MENDSET_NODE_INDEX=0             # set to 1 on the spare
export MODEL_DIR=/data/gpt-oss-120b
export RESULTS=/shared/mendset-results
export MODE=serve                       # set to drill on both hosts for the benchmark
mkdir -p "$RESULTS"
docker run --rm --gpus '"device=0,1,2,3"' mendset:gptoss120b devices
docker run --rm --name mendset --network host --hostname "$(hostname -s)" \
  --gpus '"device=0,1,2,3"' --shm-size=16g \
  -e MENDSET_HOST -e MENDSET_RUN_ID -e MENDSET_NODE_INDEX \
  -v "$MODEL_DIR:/model:ro" -v "$RESULTS:/results" \
  mendset:gptoss120b "$MODE"
```

Start the active host and then the spare. For serving, wait for the group-ready message and send a request from the active host. Each host writes server and watcher logs under `$RESULTS/$MENDSET_RUN_ID/<node index>/`. Stop the two containers together when the evaluation ends.

```bash
curl --fail -sS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Name one planet.","sampling_params":{"max_new_tokens":8,"temperature":0}}'
```

## Kubernetes

Use a namespace dedicated to one launch group. Label two B200 worker nodes `mendset-b200=true` after confirming their GPU model. Each needs at least four allocatable `nvidia.com/gpu` devices, 20 CPUs and 220 GiB of schedulable memory. The manifest keeps the two pods on different physical nodes. The NVIDIA device plugin, GPU-capable runtime, working pod-to-pod networking and cluster DNS are prerequisites. If the cluster requires an NVIDIA RuntimeClass or network annotation, add it to the shared pod template in `deploy/kubernetes/common/pod.yaml`. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

In the namespace, provision a PVC named `mendset-model` with the checkpoint at its root and a writable `mendset-results` PVC with ReadWriteMany access. Both claims must support mounts from both nodes at the same time. The storage class, registry and node names are site-specific.

```bash
export NS=mendset-eval
export RUN_ID=client-trial-001
export IMAGE=registry.example.internal/mendset@sha256:REPLACE_WITH_PUSHED_DIGEST
kubectl create namespace "$NS"
# Provision both PVCs in this namespace before continuing.
kubectl -n "$NS" get pvc mendset-model mendset-results
kubectl -n "$NS" create configmap mendset-run --from-literal=id="$RUN_ID"
export MODE=serve
kubectl kustomize "deploy/kubernetes/$MODE" | sed "s|image: mendset:gptoss120b|image: $IMAGE|" > "/tmp/mendset-$MODE.yaml"
kubectl -n "$NS" apply --dry-run=server -f "/tmp/mendset-$MODE.yaml"
kubectl -n "$NS" apply -f "/tmp/mendset-$MODE.yaml"
kubectl -n "$NS" rollout status statefulset/mendset --timeout=20m
kubectl -n "$NS" port-forward service/mendset-api 30000:30000
```

Run the curl example above in another terminal. For startup problems, inspect both pod events and the active server log:

```bash
kubectl -n "$NS" describe pod mendset-0
kubectl -n "$NS" exec mendset-0 -- tail -n 40 "/results/$RUN_ID/0/active.log"
```

Pod 0 owns the HTTP endpoint. Pod 1 supplies the standby ranks. The readiness check waits for the active workers and parked spares before the Service admits traffic. A whole pod restart creates new processes and can discard pod-local GPU state. Start a fresh pair and run ID when rebuilding the serving group. The tested native recovery design handles one eligible worker loss per launch.

For the fault test, use a **fresh namespace, results run ID and ConfigMap**, set `MODE=drill`, and run the same render and apply commands. The drill uses a two-pod Indexed Job with a 20-minute deadline and zero automatic retries. The Kubernetes deadline includes startup and scheduling time. Inspect events for unschedulable pods or image pull failures.

```bash
kubectl -n "$NS" get pods -l app=mendset -o wide
kubectl -n "$NS" wait --for=condition=complete job/mendset --timeout=21m
kubectl -n "$NS" logs -l job-name=mendset --all-containers --prefix --tail=60
```

## Read the results

The drill includes one warm-up and three timed 128-token requests per mode. It interrupts a separate request and records delivery through the final token. For a passing run, both processes must exit zero, the active log must contain `PASS SINGLE-RANK REINTEGRATION`, and the run directory must contain `result.json`. The acceptance checks include the replacement worker's identity and restored role, the KV digests, the completed stream and all 8,192 idle slots on each rank.

On a host with the results mounted, reproduce client throughput, time to first token and the recovery pause:

```bash
docker run --rm -v "$RESULTS:/results:ro" mendset:gptoss120b report "/results/$RUN_ID"
```

For Docker launches use `MENDSET_RUN_ID` in place of `RUN_ID`. The [Slurm setup and measurements](setup.md) describe the original test environment.

## Verification

The Kubernetes v1.32.2 API accepted both manifests in a disposable cluster. The StatefulSet and Indexed Job each created two pods with the expected hostnames, headless Service and four-GPU limit. These were control-plane checks on a CPU cluster. Kubernetes-managed GPU inference and recovery remain unverified. The packaged runtime passed both tests under Slurm on HiPerGator.

The CPU software suite passed 158 tests, including both container role configurations without Slurm environment variables. On HiPerGator, an unprivileged Podman builder used the Dockerfile with `--build-arg APT_FETCH_USER=root` because the job's user namespace maps only one UID. Standard Docker builds use the default APT download user. A build job compiled the patched runtime, built image ID `d3ae06c97846`, and ran its bundled report without GPUs. The image contains code and runtime dependencies. Mount the checkpoint separately.

A separate job loaded the exported image into a fresh Podman store and exited zero. Python 3.11.15 imported the patched SGLang tree with PyTorch 2.11.0+cu129, and the report command reproduced the archived paired-trial results.

## Repeat the HiPerGator container trial

From the checkout root, set the paths to your checkpoint and exported OCI archive. Inside a CPU allocation, convert the image to SIF. Then submit the two-node GPU test from the same checkout.

```bash
mkdir -p work/hpg
export GPTOSS_MODEL_DIR=/path/to/gpt-oss-120b
export MENDSET_SIF="$PWD/work/hpg/mendset.sif"
apptainer build "$MENDSET_SIF" "oci-archive:///absolute/path/to/mendset.tar"
job=$(sbatch --parsable harness/drill/rank_memory/container_hpg.sbatch)
sacct -X -j "$job" -o JobID,State,Elapsed,ExitCode
# After the job completes
python3 harness/drill/rank_memory/report.py "work/hpg/container-runs/$job"
```

The packaged trial completed the fault drill and the independent serving smoke in 6m 32s. The final log contains `PASS SINGLE-RANK REINTEGRATION` and `SERVE_RESPONSE_PASS 8`. [Archived measurements](trial-packaged/metrics.json).
