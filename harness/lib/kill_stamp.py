#!/usr/bin/env python3
"""death-stamped fault injector.
What the stamps mean (read this before using them as a clock):
- `t_before_ns`, `t_after_ns`: victim-node CLOCK_REALTIME (`time.time_ns`, the clock `date +%s.%N` reads) around the
  signal call. The signal is SENT inside [t_before_ns, t_after_ns]. The kernel tears the process down AFTER the call
  returns, so the death instant is NOT t_after_ns.
- `death_interval_ns` = [t_before_ns, t_state_obs_ns]: the process died inside this interval. `t_state_obs_ns` is the
  first poll (period `state_poll_period_ns`) that saw the expected state; `state_first_poll` says whether the very
  first poll already saw it. `t_dead_obs_ns` is an alias of `t_state_obs_ns` for SIGKILL: an OBSERVATION time, an
  upper bound of the death instant, never the death instant itself.
- `login_*` stamps are this host's clock. `offset_bounds_from_kill_ns` bounds (victim clock minus login clock) from
  the causal order send <= before <= after <= return; `clock_probe` (taken after the fault) gives an independent
  midpoint estimate with its half round trip as the uncertainty.

Usage (login node or any host that can ssh to the victim node):
  kill_stamp.py --world-map <path> --tp-rank <N> [--instance <name>] --out <victim_death.json>
                [--signal KILL|STOP|CONT] [--dry-run] [--ssh-timeout-s 60] [--remote-python <path>]
The record is written atomically to --out and printed as one JSON object on stdout, on every path, refusals
included; if the write fails the printed copy carries `record_written: false` and the masked outcome code. Exit codes: 0 signal delivered and the expected state observed (or a dry run); 1 internal error
(the record carries it); 2 usage; 3 refused or definitively not delivered (nothing was signalled); 4 delivered but
the state was not observed, or DELIVERY UNKNOWN (a transport failure: the signal may still land; `delivered` is
null and `delivery_unknown` is true); 5 the record could not be written to --out (it was printed; the masked
fault outcome code is in `rc_reason`). `delivered` is TRI-STATE: true, false, or null with `delivery_unknown` true.
"""
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("E38_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))
SIGNALS = {"KILL": signal.SIGKILL, "STOP": signal.SIGSTOP, "CONT": signal.SIGCONT}
STATE_WAIT_S = 5.0
STATE_POLL_S = 0.002
FUTURE_SLACK_S = 60.0
# Tool-local identity marker. SGLang names the scheduler process "sglang::scheduler..." with setproctitle
# (python/sglang/srt/managers/scheduler.py). "python" alone is NOT accepted here: it would
# admit every python process on the node (the tuple was ("sglang", "python")).
EXPECT_CMDLINE = ("sglang",)
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10"]
E37_EQUIVALENCE = {
    "same": ["resolver ghostserve.xnode_kill.resolve_active_scheduler", "SIGKILL through xnode_kill.sigkill_pid",
             "executed on the victim node", "ssh transport (GHOSTSERVE_KILL_TRANSPORT=ssh)"],
    "stricter_refusals": ["more than one active candidate", "member flagged dead", "unreadable /proc cmdline",
                          "cmdline must contain 'sglang' (the earlier injector also accepted 'python')", "world map stamped in the future",
                          "pid resolved by the caller differs from the pid resolved on the victim node"],
    "added_after_the_signal": ["state poll up to 5 s at a 2 ms period", "one clock-probe ssh session"],
}


def _xnode_kill():
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from ghostserve import xnode_kill  # noqa: E402  (stdlib-only module)
    return xnode_kill


def _short(host):
    return str(host or "").split(".")[0]


def _candidates(wm, tp_rank, instance):
    """Every ACTIVE member at this tp_rank (and instance, when given), dead ones included so they can be refused."""
    out, unparsable = [], []
    for key, m in (wm.get("members") or {}).items():
        try:
            if m.get("role") != "active" or int(m.get("tp_rank", -1)) != int(tp_rank):
                continue
        except (AttributeError, TypeError, ValueError):
            unparsable.append(str(key))  # a malformed member could hide a second candidate: the caller refuses
            continue
        if instance is not None and m.get("instance") != instance:
            continue
        out.append((key, m))
    return out, unparsable


def _resolve(xk, world_map_path, tp_rank, instance, max_age_s):
    """Returns (pid, host, instance_resolved, error). Refuses on any ambiguity; never signals."""
    try:
        wm = xk.load_world_map(world_map_path)
    except Exception as e:  # noqa: BLE001
        return None, None, None, "world map unreadable: %s: %s" % (type(e).__name__, e)
    try:
        age = xk.world_map_age_s(wm)
    except Exception as e:  # noqa: BLE001
        return None, None, None, "world map has no usable generated_at: %s: %s" % (type(e).__name__, e)
    if age > max_age_s:
        return None, None, None, "world map is %.0f s old (limit %d): stale, refusing" % (age, max_age_s)
    if age < -FUTURE_SLACK_S:
        return None, None, None, "world map is stamped %.0f s in the future: refusing" % (-age)
    cands, unparsable = _candidates(wm, tp_rank, instance)
    if unparsable:
        return None, None, None, "world map has unparsable members %s: cannot prove a unique victim" % unparsable
    if not cands:
        return None, None, None, "no active scheduler with tp_rank=%s instance=%s" % (tp_rank, instance)
    if len(cands) > 1:
        return None, None, None, ("ambiguous: %d active members at tp_rank=%s instance=%s (%s); pass --instance" % (
            len(cands), tp_rank, instance, ", ".join("%s:%s" % (k, m.get("instance")) for k, m in cands)))
    key, member = cands[0]
    if member.get("dead"):
        return None, None, None, "member %s is already flagged dead in the world map: refusing" % key
    try:
        pid, host = xk.resolve_active_scheduler(wm, tp_rank, instance=instance)
    except Exception as e:  # noqa: BLE001
        return None, None, None, "resolver failed: %s: %s" % (type(e).__name__, e)
    if pid is None or not host or int(pid) != int(member.get("pid", -1)):
        return None, None, None, "resolver disagrees with the unique candidate %s (pid %s)" % (key, member.get("pid"))
    return int(pid), _short(host), member.get("instance"), None


def _proc_state(pid):
    """One-letter state from /proc/<pid>/stat, or 'gone'."""
    try:
        with open("/proc/%d/stat" % int(pid), "rb") as f:
            data = f.read().decode("utf-8", "replace")
        return data[data.rindex(")") + 2]
    except (OSError, ValueError, IndexError):
        return "gone"


def _pidfd_syscall(nr, *args):
    # pidfd_send_signal is 424 and pidfd_open is 434 in the unified syscall table (aarch64 and x86_64 alike). The
    # conda python builds on these hosts lack os.pidfd_open, so the raw syscall is the only route. OSError maps errno
    # ESRCH to ProcessLookupError.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    r = libc.syscall(ctypes.c_long(nr), *args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def _pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(int(pid))
    import ctypes
    return _pidfd_syscall(434, ctypes.c_int(int(pid)), ctypes.c_uint(0))


def _pidfd_send_signal(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    import ctypes
    return _pidfd_syscall(424, ctypes.c_int(fd), ctypes.c_int(int(sig)), ctypes.c_void_p(None), ctypes.c_uint(0))


def _proc_starttime(pid):
    """Field 22 of /proc/<pid>/stat (clock ticks since boot), recorded so a reader can check pid identity."""
    try:
        with open("/proc/%d/stat" % int(pid), "rb") as f:
            data = f.read().decode("utf-8", "replace")
        return int(data[data.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _state_ok(sig_name, state):
    if sig_name == "KILL":
        return state in ("Z", "X", "gone")
    if sig_name == "STOP":
        return state in ("T", "t")
    return state not in ("T", "t", "Z", "X", "gone")  # CONT: runnable or sleeping again


def remote_exec(args):
    """Runs ON the victim node. Re-resolves the victim with the shared resolver and refuses on any mismatch."""
    out = {"host": _short(os.uname().nodename), "pid": None, "cmdline": None, "victim_starttime_ticks": None,
           "t_before_ns": None, "t_after_ns": None, "t_state_obs_ns": None, "state_after": None,
           "state_first_poll": None, "delivered": False, "state_observed": False, "error": None,
           "instance_resolved": None}
    try:
        xk = _xnode_kill()
    except Exception as e:  # noqa: BLE001
        out["error"] = "cannot import ghostserve.xnode_kill on the victim node: %s: %s" % (type(e).__name__, e)
        return out, 3
    pid, host, inst, err = _resolve(xk, args.world_map, args.tp_rank, args.instance, args.max_age_s)
    out["pid"], out["instance_resolved"] = pid, inst
    if err:
        out["error"] = err
        return out, 3
    if host != out["host"]:
        out["error"] = "refusing: pid %s lives on '%s', this node is '%s'" % (pid, host, out["host"])
        return out, 3
    if args.expect_pid is not None and int(args.expect_pid) != int(pid):
        out["error"] = "refusing: caller resolved pid %s, this node resolved pid %s" % (args.expect_pid, pid)
        return out, 3
    pidfd = None
    if args.expect_starttime is not None:
        # Identity-bound delivery (default off): the pidfd pins one process before its start time is compared, so a
        # pid reused after this point can never receive the signal.
        out["expected_starttime_ticks"] = int(args.expect_starttime)
        try:
            pidfd = _pidfd_open(pid)
        except Exception as e:  # noqa: BLE001
            out["error"] = "not delivered: pidfd_open(%s) failed: %s: %s" % (pid, type(e).__name__, e)
            return out, 3
    cmdline = xk.proc_cmdline(pid)
    out["cmdline"] = cmdline
    out["victim_starttime_ticks"] = _proc_starttime(pid)
    if cmdline is None or not any(s in cmdline for s in EXPECT_CMDLINE):
        out["error"] = "refusing: pid %s cmdline %r carries none of %r" % (pid, cmdline, EXPECT_CMDLINE)
        if pidfd is not None:
            os.close(pidfd)
        return out, 3
    if pidfd is not None and out["victim_starttime_ticks"] != int(args.expect_starttime):
        out["error"] = "refusing: pid %s start time %s is not the expected %s" % (
            pid, out["victim_starttime_ticks"], args.expect_starttime)
        os.close(pidfd)
        return out, 3
    try:
        if pidfd is not None:
            t0 = time.time_ns()
            _pidfd_send_signal(pidfd, SIGNALS[args.signal])
            t1 = time.time_ns()
        elif args.signal == "KILL":
            t0 = time.time_ns()
            xk.sigkill_pid(pid)  # the one shared os.kill(pid, SIGKILL)
            t1 = time.time_ns()
        else:
            sig = SIGNALS[args.signal]
            t0 = time.time_ns()
            os.kill(int(pid), sig)
            t1 = time.time_ns()
    except ProcessLookupError as e:
        out["error"] = "not delivered: no such process %s (%s)" % (pid, e)
        return out, 3
    except Exception as e:  # noqa: BLE001
        out["error"] = "signal call failed, not delivered: %s: %s" % (type(e).__name__, e)
        return out, 3
    finally:
        if pidfd is not None:
            os.close(pidfd)
    out["t_before_ns"], out["t_after_ns"], out["delivered"] = t0, t1, True
    deadline = time.monotonic() + STATE_WAIT_S
    state = _proc_state(pid)
    out["state_first_poll"] = _state_ok(args.signal, state)
    while not _state_ok(args.signal, state) and time.monotonic() < deadline:
        time.sleep(STATE_POLL_S)
        state = _proc_state(pid)
    out["t_state_obs_ns"] = time.time_ns()
    out["state_after"] = state
    out["state_observed"] = _state_ok(args.signal, state)
    if not out["state_observed"]:
        out["error"] = "signal delivered but state %r is not the expected one after %.1f s" % (state, STATE_WAIT_S)
        return out, 4
    return out, 0


def _write_atomic(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = "%s.tmp.%s.%d" % (path, _short(os.uname().nodename), os.getpid())
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _ssh(host, remote_cmd, timeout_s):
    ssh = os.environ.get("E38_SSH", "ssh")
    return subprocess.run([ssh] + SSH_OPTS + [host, remote_cmd], capture_output=True, text=True, timeout=timeout_s)


def _clock_probe(host, timeout_s):
    """One victim clock read bracketed by two local reads, taken AFTER the fault. Best effort, never fatal."""
    try:
        p0 = time.time_ns()
        pr = _ssh(host, "date +%s%N", timeout_s)
        p1 = time.time_ns()
        toks = re.findall(r"(?m)^\s*(\d{16,20})\s*$", pr.stdout)  # ignore banner noise
        if len(toks) != 1:  # zero or several candidates: refuse to guess which one is the clock
            return {"error": "expected exactly one clock token, saw %d (rc=%s)" % (len(toks), pr.returncode),
                    "tokens_seen": len(toks)}
        v = int(toks[0])
        return {"login_t0_ns": p0, "victim_ns": v, "login_t1_ns": p1, "offset_est_ns": v - (p0 + p1) // 2,
                "offset_uncertainty_ns": (p1 - p0) // 2, "taken": "after the fault"}
    except Exception as e:  # noqa: BLE001
        return {"error": "%s: %s" % (type(e).__name__, e)}


def _new_record(args):
    return {"schema": "e38.victim_death.dryrun.v1" if args.dry_run else "e38.victim_death.v1",
            "dry_run": bool(args.dry_run), "synthetic_stamps": bool(args.dry_run), "world_map": args.world_map,
            "tp_rank": int(args.tp_rank), "instance": args.instance, "signal": args.signal, "host": None, "pid": None,
            "cmdline": None, "victim_starttime_ticks": None, "t_before_ns": None, "t_after_ns": None,
            "t_state_obs_ns": None, "t_dead_obs_ns": None, "death_interval_ns": None,
            "state_poll_period_ns": int(STATE_POLL_S * 1e9), "state_first_poll": None, "state_after": None,
            "login_host": _short(os.uname().nodename), "login_t_send_ns": None, "login_t_return_ns": None,
            "offset_bounds_from_kill_ns": None, "clock_probe": None, "transport": "ssh", "delivered": False,
            "delivery_unknown": False, "state_observed": False, "error": None,
            "instance_resolved": None, "ssh_returncode": None, "ssh_stderr_tail": None, "rc_reason": None,
            "record_written": True,
            "pid_identity": "cmdline-marker-only: victim_starttime_ticks is captured post hoc and compared against "
                            "nothing (the frozen runtime publishes no start time in the world map), so pid recycling "
                            "is made unlikely by the map age, host, role and marker guards but is not excluded",
            "e37_equivalence": E37_EQUIVALENCE,
            "death_note": "the process died inside death_interval_ns = [t_before_ns, t_state_obs_ns] on the victim "
                          "clock; t_after_ns is when the signal call returned and t_dead_obs_ns is when the dead state "
                          "was first OBSERVED (poll period state_poll_period_ns): neither is the death instant",
            "clock_note": "t_* are the victim node CLOCK_REALTIME (time.time_ns, the clock date +%s.%N reads); login_* "
                          "are this host; offset_bounds_from_kill_ns bounds victim minus login clock from the causal "
                          "order of the kill call; clock_probe is an independent estimate taken after the fault"}


def _drive(args, rec):
    if args.dry_run:
        now = time.time_ns()
        rec.update(host="dryhost", pid=0, cmdline="dry-run sglang::scheduler", t_before_ns=now,
                   t_after_ns=now + 40000, t_state_obs_ns=now + 2500000, state_first_poll=False,
                   state_after="gone" if args.signal == "KILL" else ("T" if args.signal == "STOP" else "S"),
                   login_t_send_ns=now - 150000000, login_t_return_ns=now + 160000000, transport="none")
        return 0
    try:
        xk = _xnode_kill()
    except Exception as e:  # noqa: BLE001
        rec["error"] = "cannot import ghostserve.xnode_kill: %s: %s" % (type(e).__name__, e)
        return 3
    pid, host, inst, err = _resolve(xk, args.world_map, args.tp_rank, args.instance, args.max_age_s)
    rec["host"], rec["pid"], rec["instance_resolved"] = host, pid, inst
    if err:
        rec["error"] = err
        return 3
    remote = [args.remote_python, os.path.abspath(__file__), "--remote-exec", "--world-map",
              os.path.abspath(args.world_map), "--tp-rank", str(args.tp_rank), "--signal", args.signal,
              "--expect-pid", str(pid), "--max-age-s", str(args.max_age_s)]
    if args.instance is not None:
        remote += ["--instance", args.instance]
    if args.expect_starttime is not None:
        remote += ["--expect-starttime", str(args.expect_starttime)]
        rec["expected_starttime_ticks"] = int(args.expect_starttime)
        rec["pid_identity"] = ("pidfd-bound: the victim node opens a pidfd on the resolved pid, refuses unless its start "
                               "time equals expected_starttime_ticks, and signals only through that pidfd (read "
                               "delivered for whether it did)")
        rec["e37_equivalence"] = dict(E37_EQUIVALENCE, same=[
            "SIGKILL through pidfd_send_signal on the pidfd (not xnode_kill.sigkill_pid)"
            if s.startswith("SIGKILL") else s for s in E37_EQUIVALENCE["same"]],
            stricter_refusals=E37_EQUIVALENCE["stricter_refusals"] + [
                "pidfd_open fails, or the start time differs from expected_starttime_ticks"])
    remote_cmd = "E38_REPO=%s %s" % (shlex.quote(REPO), " ".join(shlex.quote(x) for x in remote))
    rc = 4
    try:
        rec["login_t_send_ns"] = time.time_ns()
        r = _ssh(host, remote_cmd, args.ssh_timeout_s)
        rec["login_t_return_ns"] = time.time_ns()
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        if not lines:
            raise RuntimeError("no JSON from the victim node (rc=%s): %s" % (r.returncode, r.stderr[-400:]))
        got = json.loads(lines[-1])
        for k in ("cmdline", "victim_starttime_ticks", "t_before_ns", "t_after_ns", "t_state_obs_ns", "state_after",
                  "state_first_poll", "delivered", "state_observed", "error"):
            rec[k] = got.get(k)
        rec["ssh_returncode"], rec["ssh_stderr_tail"] = r.returncode, r.stderr[-300:]
        rc = r.returncode if r.returncode in (0, 3, 4) else 4
        if rc != r.returncode:
            rec["rc_reason"] = "ssh returned %s, outside the victim-side codes 0, 3, 4: folded into 4" % r.returncode
        if rec["delivered"] is None:  # the victim side itself could not say: never read that as not delivered
            rec["delivery_unknown"] = True
        if got.get("host") and _short(got.get("host")) != host:
            rec["error"] = "victim node reports host %r, expected %r" % (got.get("host"), host)
            rc = 3 if rec["delivered"] is False else 4
        if rc == 0 and not (rec["delivered"] is True and rec["state_observed"] is True):
            rc = 4
    except Exception as e:  # noqa: BLE001
        # The local ssh client failed or timed out. The remote python may still run: the signal can land AFTER this
        # record is written. Never report that as "not delivered".
        rec["login_t_return_ns"] = time.time_ns()
        rec["delivered"], rec["delivery_unknown"] = None, True
        rec["error"] = "transport: %s: %s (DELIVERY UNKNOWN: the signal may still land)" % (type(e).__name__, e)
        rc = 4
    rec["clock_probe"] = _clock_probe(host, min(20, args.ssh_timeout_s))
    return rc


def main():
    ap = argparse.ArgumentParser(description="death-stamped fault injector")
    ap.add_argument("--world-map", required=True)
    ap.add_argument("--tp-rank", required=True, type=int)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--signal", default="KILL", choices=sorted(SIGNALS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ssh-timeout-s", type=int, default=60)
    ap.add_argument("--max-age-s", type=int, default=21600)
    ap.add_argument("--remote-python", default=sys.executable)
    ap.add_argument("--remote-exec", action="store_true", help="internal: run on the victim node")
    ap.add_argument("--expect-pid", type=int, default=None, help="internal: the pid the caller resolved")
    ap.add_argument("--expect-starttime", type=int, default=None,
                    help="the victim's /proc start time (stat field 22) the caller observed: pidfd-bound delivery")
    args = ap.parse_args()

    if args.remote_exec:
        try:
            out, rc = remote_exec(args)
        except Exception as e:  # noqa: BLE001
            out, rc = {"delivered": None, "instance_resolved": None,
                       "error": "victim-side internal error: %s: %s" % (type(e).__name__, e)}, 4
        print(json.dumps(out, sort_keys=True))
        return rc
    if not args.out:
        ap.error("--out is required")

    rec = _new_record(args)
    try:
        rc = _drive(args, rec)
    except Exception as e:  # noqa: BLE001
        rec["error"] = "internal error: %s: %s" % (type(e).__name__, e)
        if rec["login_t_send_ns"] is not None:
            rec["delivered"], rec["delivery_unknown"] = None, True
        rc = 1
    if rec["t_before_ns"] is not None and rec["t_state_obs_ns"] is not None and (rec["state_observed"] or args.dry_run):
        rec["death_interval_ns"] = [rec["t_before_ns"], rec["t_state_obs_ns"]]
        if args.signal == "KILL":
            rec["t_dead_obs_ns"] = rec["t_state_obs_ns"]
    if None not in (rec["t_before_ns"], rec["t_after_ns"], rec["login_t_send_ns"], rec["login_t_return_ns"]):
        rec["offset_bounds_from_kill_ns"] = [rec["t_after_ns"] - rec["login_t_return_ns"],
                                             rec["t_before_ns"] - rec["login_t_send_ns"]]
    try:
        _write_atomic(args.out, rec)
    except Exception as e:  # noqa: BLE001
        rec["record_written"] = False
        rec["rc_reason"] = ((rec["rc_reason"] + "; ") if rec["rc_reason"] else "") + (
            "exit 5 masks the fault outcome code %d; read delivered and state_observed" % rc)
        print(json.dumps(rec, sort_keys=True))
        sys.stderr.write("kill_stamp.py: record NOT written to %s (%s: %s); the fault outcome code was %d\n" % (
            args.out, type(e).__name__, e, rc))
        return 5
    print(json.dumps(rec, sort_keys=True))
    return rc


if __name__ == "__main__":
    sys.exit(main())
