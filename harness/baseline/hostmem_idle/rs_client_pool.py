"""RS client task budget and separate queue and wire timing.
"""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import resource
import shlex
import time


def positive(value, source):
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{source} must be a positive task count")
    return value


def unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def process_task_room(proc):
    """Bound tasks by this client's real-UID limit and the node's kernel limits."""
    bounds, unavailable = [], []
    try:
        soft, _ = resource.getrlimit(resource.RLIMIT_NPROC)
        if soft != resource.RLIM_INFINITY:
            if type(soft) is not int or soft < 0:
                raise ValueError("invalid RLIMIT_NPROC")
            bounds.append({"path": "RLIMIT_NPROC", "limit": soft, "scope": "user"})
    except (OSError, ValueError) as error:
        unavailable.append("RLIMIT_NPROC: " + str(error))
    for name in ("threads-max", "pid_max"):
        path = proc / "sys/kernel" / name
        try:
            limit = positive(path.read_text().strip(), str(path))
            # PID zero is reserved and cannot host a client task.
            bounds.append({"path": str(path), "limit": limit - (name == "pid_max"), "scope": "node"})
        except (OSError, ValueError) as error:
            unavailable.append(str(path) + ": " + str(error))
    if not bounds:
        raise ValueError("no readable finite task bound without a pids controller")
    uid, user_tasks, node_tasks = os.getuid(), 0, 0
    for process in proc.iterdir():
        if not process.name.isdecimal():
            continue
        try:
            fields = dict(line.split(":", 1) for line in (process / "status").read_text().splitlines()
                          if ":" in line)
        except (FileNotFoundError, ProcessLookupError):
            continue  # A task that exited during this sample no longer consumes room.
        try:
            real_uid = int(fields["Uid"].split()[0])
            tasks = positive(fields["Threads"].strip(), str(process / "status"))
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError("cannot count live tasks at " + str(process)) from error
        node_tasks += tasks
        if real_uid == uid:
            user_tasks += tasks
    if not user_tasks:
        raise ValueError("cannot count this user's live tasks in " + str(proc))
    for bound in bounds:
        bound["used"] = user_tasks if bound["scope"] == "user" else node_tasks
        bound["room"] = bound["limit"] - bound["used"]
    limiting = min(bounds, key=lambda bound: bound["room"])
    return {"source": "process_kernel", "uid": uid, "user_tasks": user_tasks,
            "node_tasks": node_tasks, "bounds": bounds, "unavailable_bounds": unavailable,
            "limiting_path": limiting["path"], "room": limiting["room"]}


def task_room(proc_root=None):
    """Use pids ancestry when present, otherwise the client and kernel task limits."""
    proc = Path(proc_root or os.environ.get("E39_RS_PROC_ROOT", Path(os.sep) / "proc"))
    memberships = [line.split(":", 2)[2] for line in (proc / "self/cgroup").read_text().splitlines()
                   if line.startswith("0::")]
    if len(memberships) != 1:
        raise ValueError("cannot identify this process's cgroup v2 membership")
    member = PurePosixPath(memberships[0])
    if not member.is_absolute() or ".." in member.parts:
        raise ValueError("invalid cgroup v2 membership path")
    mounts = []
    for line in (proc / "self/mountinfo").read_text().splitlines():
        left, sep, right = line.partition(" - ")
        filesystem = right.split()
        if not sep or not filesystem or filesystem[0] != "cgroup2":
            continue
        fields = left.split()
        if len(fields) < 6:
            raise ValueError("invalid cgroup v2 mountinfo record")
        root, mount = PurePosixPath(unescape(fields[3])), Path(unescape(fields[4]))
        if member.is_relative_to(root):
            mounts.append((root, mount))
    if not mounts:
        raise ValueError("no cgroup v2 mount covers this process's membership")
    # Prefer the widest visible mount so a delegated leaf cannot hide a parent cap.
    root, mount = min(mounts, key=lambda pair: len(pair[0].parts))
    leaf = mount / member.relative_to(root)
    scopes = []
    missing_controllers = []
    current = leaf
    while True:
        maximum = current / "pids.max"
        usage = current / "pids.current"
        try:
            raw_max, raw_current = maximum.read_text().strip(), usage.read_text().strip()
        except FileNotFoundError:
            if maximum.exists() or usage.exists():
                raise ValueError(f"incomplete pids controller at {current}")
            # A delegated descendant may have no pids files while an ancestor does.
            # An advertised controller with missing counters is still an error.
            controllers = current / "cgroup.controllers"
            if not current.is_dir():
                raise ValueError(f"missing cgroup at {current}")
            try:
                names = controllers.read_text().split()
            except FileNotFoundError:
                missing_controllers.append(str(controllers))
            else:
                if current != mount and "pids" in names:
                    raise ValueError(f"incomplete pids controller at {current}")
        else:
            if (raw_max != "max" and not raw_max.isdecimal()) or not raw_current.isdecimal():
                raise ValueError(f"invalid pids controller counters at {current}")
            limit = None if raw_max == "max" else int(raw_max)
            used = int(raw_current)
            scopes.append({"path": str(current), "pids_max": limit, "pids_current": used,
                           "room": None if limit is None else limit - used})
        if current == mount:
            break
        current = current.parent
    finite = [scope for scope in scopes if scope["room"] is not None]
    limiting = min(finite, key=lambda scope: scope["room"]) if finite else None
    snapshot = {"sampled_ns": time.time_ns(), "proc_root": str(proc), "cgroup": str(member),
                "mount_root": str(root), "mount_point": str(mount), "scopes": scopes,
                "source": "cgroup_pids", "limiting_path": limiting["path"] if limiting else None,
                "room": limiting["room"] if limiting else None}
    if not scopes:
        if missing_controllers:
            raise ValueError("cannot establish absence of pids controller: " + ", ".join(missing_controllers))
        snapshot.update(process_task_room(proc))
    return snapshot


def registered_capacity(cell):
    config = cell['rs']
    path = Path(config['client_capacity_file'])
    if not path.is_absolute():
        path = Path(os.environ.get('E39_REPO', Path(__file__).resolve().parents[3])) / path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config.get('client_capacity_sha256'):
        raise ValueError('RS client capacity measurement hash differs')
    saved = json.loads(raw)
    previous = saved['cell']
    for key in ('model', 'dp', 'layout', 'sha256'):
        if previous['resolved'][key] != cell['resolved'][key]:
            raise ValueError('RS capacity measurement topology differs: ' + key)
    caps = saved['receiver_capacity']
    if len(caps) != 1 or caps[0].get('ok') is not True:
        raise ValueError('RS capacity measurement must contain a successful receiver probe')
    positive(caps[0].get('max_running_per_dp'), 'measured per-DP capacity')
    return caps[0]


def receiver_floor(cell, capacity):
    """Use declared limits and the identical active C0's measured effective limit.

    A null server argument is not a zero limit. The scheduler's effective per-DP
    value resolves defaults without embedding SGLang's version-specific defaults.
    """
    dp = positive(cell["resolved"]["dp"], "resolved.dp")
    topology = json.loads(Path(cell["topology"]).read_text())
    instances = topology.get("instances", [])
    if len(instances) != 1:
        raise ValueError("RS task sizing needs the registered one-instance topology")
    instance = instances[0]
    sources = []

    def add(value, source, per_dp=False):
        if value is not None:
            count = positive(value, source)
            sources.append({"source": source, "value": count, "per_dp": per_dp,
                            "total": count * dp if per_dp else count})

    metadata = [("cell", cell), ("cell.rs", cell.get("rs", {})),
                ("resolved", cell["resolved"]), ("topology", topology), ("topology.instance", instance)]
    metadata += [(label + ".server_args", obj["server_args"]) for label, obj in metadata
                 if obj.get("server_args") is not None]
    for label, obj in metadata:
        if not isinstance(obj, dict):
            raise ValueError(label + " must be a metadata object")
        for key in ("max_running_requests", "effective_max_running_requests"):
            add(obj.get(key), label + "." + key)
        for key in ("effective_max_running_requests_per_dp", "max_running_per_dp"):
            add(obj.get(key), label + "." + key, True)
    words = shlex.split(instance.get("launch_cmd", ""))
    for index, word in enumerate(words):
        if word == "--max-running-requests":
            if index + 1 == len(words):
                raise ValueError("topology --max-running-requests has no value")
            value = words[index + 1]
        elif word.startswith("--max-running-requests="):
            value = word.split("=", 1)[1]
        else:
            continue
        add(value.format(**(topology | instance)), "topology.launch_cmd.max_running_requests")
    # receiver_capacity already performs this probe before the workload clock.
    # RS relaunches the same C0 topology, with its receiver stopped at startup.
    add(capacity.get("max_running_per_dp"), "active_C0.max_running_per_dp", True)
    if not sources:
        raise ValueError("receiver effective max_running_requests is unknown")
    return max(source["total"] for source in sources), sources


def size_pool(cell, capacity, reserved_tasks=0):
    config = cell.get("rs", {})
    margin_source = "E39_RS_TASK_MARGIN" if "E39_RS_TASK_MARGIN" in os.environ else "cell.rs.client_task_margin"
    margin = positive(os.environ.get("E39_RS_TASK_MARGIN", config.get("client_task_margin")), margin_source)
    if type(reserved_tasks) is not int or reserved_tasks < 0:
        raise ValueError("reserved client tasks must be a nonnegative integer")
    floor, sources = receiver_floor(cell, capacity)
    snapshot = task_room()
    dp = positive(cell['resolved']['dp'], 'resolved.dp')
    per_dp = max(positive(capacity.get('max_running_per_dp'), 'measured per-DP capacity'),
                 math.ceil(floor / dp))
    floor = per_dp * dp
    cap = floor + len(cell.get('ranks', []))
    available = cap if snapshot['room'] is None else snapshot['room'] - margin - reserved_tasks
    workers = min(available, cap)
    snapshot.update(margin=margin, margin_source=margin_source, reserved_tasks=reserved_tasks,
                    receiver_floor=floor, receiver_floor_sources=sources, workers=workers,
                    per_dp_floor=per_dp, dp=dp, pool_cap=cap,
                    rank_reservations=[per_dp] * dp,
                    shared_workers=max(0, workers - floor))
    if workers < floor:
        raise ValueError(f"task room {snapshot['room']} minus margin {margin} and reserved tasks "
                         f"{reserved_tasks} leaves {workers} RS workers, below receiver effective "
                         f"max_running_requests {floor} at {snapshot['limiting_path']}")
    return snapshot


def timing_summary(ledger, stats):
    """Wire TTFT starts at confirmed HTTP send, separate from FIFO and readiness."""
    rows, waits, wire_ttfts = [], [], []
    for request in ledger["streams"]:
        arrival, dequeue = request.get("t_arrival"), request.get("t_dequeue")
        wait = dequeue - arrival if dequeue is not None and arrival is not None else None
        if wait is not None:
            waits.append(wait)
        segments = []
        for index, segment in enumerate(request.get("segments", [])):
            sent, first = segment.get("t_request_sent"), segment.get("t_first")
            ttft = first - sent if sent is not None and first is not None else None
            if ttft is not None:
                wire_ttfts.append(ttft)
            segments.append({"segment": index, "role": segment.get("role"),
                             "t_request_sent": sent, "server_ttft_s": ttft})
        rows.append({"stream": request["stream"], "t_arrival": arrival, "t_dequeue": dequeue,
                     "client_queue_wait_s": wait, "segments": segments})
    return {"rs_client_workers": ledger.get("rs_client_workers"),
            "rs_client_room": ledger.get("rs_client_room"),
            "rs_client_sizing": ledger.get("rs_client_sizing"),
            "rs_client_queue_wait_s": stats(waits), "rs_server_ttft_s": stats(wire_ttfts),
            "rs_client_not_dequeued": sum(row["t_dequeue"] is None for row in rows),
            "rs_request_timing": rows}
