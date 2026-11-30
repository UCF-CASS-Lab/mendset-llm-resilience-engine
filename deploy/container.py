"""Entrypoint for the two-host GPT-OSS Mendset deployment."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["serve", "drill", "devices", "report"])
    parser.add_argument("folder", nargs="?")
    args = parser.parse_args()
    if args.mode == "report":
        from harness.drill.rank_memory.report import summary
        print(json.dumps(summary(Path(args.folder or "docs/gptoss-120b/sample")), indent=2))
        return
    from harness.drill.rank_memory.crossnode import verify_devices
    verify_devices()
    if args.mode == "devices":
        return
    env = os.environ
    index = env.get("MENDSET_NODE_INDEX", socket.gethostname().rsplit("-", 1)[-1])
    if index not in ("0", "1"):
        parser.error("set MENDSET_NODE_INDEX=0 on the active host and 1 on the spare host")
    host = env["MENDSET_HOST"]
    run_id = env["MENDSET_RUN_ID"]
    if not run_id or "/" in run_id or run_id in (".", ".."):
        parser.error("MENDSET_RUN_ID must be a nonempty path component")
    port = env.get("MENDSET_PORT", "29800")
    logs = Path(env.get("MENDSET_OUTPUT", "/results")) / run_id
    if args.mode == "serve":
        logs = logs / index
    logs.mkdir(parents=True, exist_ok=True)
    ready = Path("/tmp/mendset-ready")
    ready.unlink(missing_ok=True)
    env.update(MENDSET_NODE_INDEX=index, MENDSET_HTTP_PORT=env.get("MENDSET_HTTP_PORT","30000"),
               MENDSET_PORT=port, JOIN_LOG=str(logs), MODEL=env.get("GPTOSS_MODEL_DIR","/model"),
               GHOSTSERVE_CP_HOST=host, GHOSTSERVE_CP_PORT=port, GHOSTSERVE_CP_WORLD="8",
               GHOSTSERVE_LAUNCH_ID=run_id, GHOSTSERVE_E37="1", GHOSTSERVE_HB_AUTOTRIGGER="1",
               GHOSTSERVE_FAST_DEATH="1", GHOSTSERVE_NO_REAP="1", GHOSTSERVE_MULTIMODEL="1",
               GHOSTSERVE_HB_DEBOUNCE_S="12", MENDSET_DEVICE_HEALTH="1")
    from harness.drill.rank_memory import reintegrate as trial

    def shutdown(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, shutdown)
    try:
        if args.mode == "drill":
            env["MENDSET_BENCHMARK"] = "1"
            trial.run()
            return
        if index == "0":
            trial.launch("coordinator", [sys.executable, "harness/start/ghostserve_coordinator.py",
                                         "--out", str(logs / "world.json")])
        trial.launch("watcher-" + index, [sys.executable, "harness/start/ghostserve_node_watcher.py"])
        trial.serve(bind_host="0.0.0.0" if index == "0" else "127.0.0.1")
        store = trial.connect_store(host, int(port), False)

        def registered():
            keys = [f"meta:{rank}" for rank in range(8)]
            if not store.check(keys):
                return False
            members = [json.loads(store.get(key)) for key in keys]
            return all(m.get("starttime") for m in members[:4]) and all(
                m.get("parked_ready") for m in members[4:])

        trial.wait_for(registered, "four active and four parked workers", 900)
        if index == "0":
            def http_ready():
                try:
                    return trial.requests.get(trial.SERVER + "/get_model_info", timeout=2).ok
                except trial.requests.RequestException:
                    return False
            trial.wait_for(http_ready, "inference HTTP listener", 120)
        ready.touch()
        print(f"Serving group ready, node {index}, logs in {logs}", flush=True)
        while True:
            for name, process in trial.children:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited with status {process.returncode}")
            time.sleep(1)
    finally:
        ready.unlink(missing_ok=True)
        for _, child in reversed(trial.children):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


if __name__ == "__main__":
    main()
