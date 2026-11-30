"""Shared cross-node kill -9 helper.
"""
import json
import os
import signal
import time

DEFAULT_WORLD_MAP = "logs/E23_xnode/world_map.json"
# 6 h: the interactive allocation length; the map is rewritten every launch and
# kept fresh by the coordinator. Older than this means the coordinator is gone and
# the pids may be stale/recycled - refuse rather than SIGKILL a recycled pid.
DEFAULT_MAX_AGE_S = 21600


def load_world_map(world_map_path):
    with open(world_map_path) as f:
        return json.load(f)


def world_map_age_s(world_map):
    return time.time() - float(world_map.get("generated_at", 0))


def _members(world_map):
    """Accept either a world-map path (str/Path) or an already-loaded dict, so a
    caller that already read the map does not re-read it."""
    wm = world_map if isinstance(world_map, dict) else load_world_map(world_map)
    return wm.get("members", {})


def resolve_active_scheduler(world_map, tp_rank, instance=None):
    """Return (pid, host_short) of the ACTIVE scheduler with this tp_rank, or
    (None, None) if absent. ``world_map`` may be a path or an already-loaded dict.
    Filters role=='active' so a spare with the same tp_rank is never a kill
    target. With TWO active instances (X and Y) sharing a tp_rank space,
    ``instance`` disambiguates — first-match would silently target the wrong
    model. The SINGLE resolver used by both the harness and
    sigkill_active_scheduler."""
    for m in _members(world_map).values():
        if m.get("role") != "active" or int(m.get("tp_rank", -1)) != int(tp_rank):
            continue
        if instance is not None and m.get("instance") != instance:
            continue
        return int(m["pid"]), str(m.get("hostname", "")).split(".")[0]
    return None, None


def proc_cmdline(pid):
    """The /proc/<pid>/cmdline as a space-joined string, or None if unreadable."""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return f.read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001
        return None


def pid_alive(pid):
    """True if the pid exists (PermissionError counts as alive). Same semantics as
    the harness ``_pid_alive``."""
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def sigkill_pid(pid):
    """The real, uncatchable kill -9
    Must be a node-local pid."""
    os.kill(int(pid), signal.SIGKILL)


# Lightweight pid-identity markers: the scheduler is a python process and SGLang
# names it (setproctitle) so its /proc cmdline contains "sglang" or "python". A
# recycled pid that is neither is refused. The always-fresh map + host + role + age
# guards already make recycling near-impossible; this is defense-in-depth.
DEFAULT_EXPECT_CMDLINE = ("sglang", "python")


def sigkill_active_scheduler(world_map_path, tp_rank, require_local=True,
                             max_age_s=DEFAULT_MAX_AGE_S,
                             expect_cmdline_any=DEFAULT_EXPECT_CMDLINE,
                             instance=None):
    """Resolve the ACTIVE rank ``tp_rank``'s scheduler pid from the world map (via
    the SAME resolve_active_scheduler the harness uses) and SIGKILL it. Returns a
    dict: tp_rank, pid, host, local, cmdline, killed, error.

    Fail-closed: refuses if the map is missing/stale, the rank is absent, (when
    require_local) the pid is on another node, or (when expect_cmdline_any) the
    pid's /proc cmdline matches none of the expected markers. This is the single
    shared mechanism the relay uses; the harness uses the components above.
    """
    info = {"tp_rank": int(tp_rank), "pid": None, "host": None, "local": False,
            "cmdline": None, "killed": False, "error": None}
    try:
        wm = load_world_map(world_map_path)
    except Exception as e:  # noqa: BLE001
        info["error"] = f"world map unreadable: {type(e).__name__}: {e}"
        return info
    age = world_map_age_s(wm)
    if age > max_age_s:
        info["error"] = f"world map is {age:.0f}s old (> {max_age_s}s) — stale, refusing"
        return info
    pid, host = resolve_active_scheduler(wm, tp_rank, instance=instance)
    info["pid"], info["host"] = pid, host
    if pid is None:
        info["error"] = f"no active scheduler with tp_rank={tp_rank} in world map"
        return info
    local = os.uname().nodename.split(".")[0]
    info["local"] = (host == local)
    if require_local and not info["local"]:
        info["error"] = (f"refusing cross-node kill: pid {pid} is on '{host}', "
                         f"this node is '{local}' (os.kill cannot reach it)")
        return info
    # lightweight /proc identity guard (defends against pid recycling)
    cmdline = proc_cmdline(pid)
    info["cmdline"] = cmdline
    if expect_cmdline_any and cmdline is not None and \
            not any(s in cmdline for s in expect_cmdline_any):
        info["error"] = (f"refusing kill: pid {pid} cmdline {cmdline!r} matches none "
                         f"of {tuple(expect_cmdline_any)} — possible recycled pid")
        return info
    try:
        sigkill_pid(pid)
        info["killed"] = True
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {e}"
    return info
