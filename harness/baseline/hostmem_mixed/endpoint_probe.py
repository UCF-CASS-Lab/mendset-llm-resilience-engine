"""Endpoint probe for draw_baseline.sh, run on a node as `python3 - <port> <pid>` with this file
on stdin. Prints one JSON object:
  listeners  the pids of this user's processes that hold a LISTEN socket on <port> (0: none asked), from /proc/net/tcp
             and tcp6 and the processes' fd links
  ancestors  <pid> and its parents up to pid 1 (empty when <pid> is 0 or gone)
  launch     {pid: [SLURM_JOB_ID, SLURM_STEP_ID]} from /proc/<pid>/environ, for every listener and for <pid>
The driver binds A's url to the target with it: the port is the topology's instance port, a listener on it is an
ancestor of the target scheduler on one host, or both run in the same Slurm job step across hosts."""
import json
import os
import sys

port, pid = int(sys.argv[1]), int(sys.argv[2])


def inodes():
    out = set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = open(name).read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            f = row.split()
            if f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                out.add(f[9])
    return out


def listeners():
    want, out = inodes(), []
    if not want:
        return out
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            for fd in os.listdir("/proc/%s/fd" % p):
                link = os.readlink("/proc/%s/fd/%s" % (p, fd))
                if link.startswith("socket:[") and link[8:-1] in want:
                    out.append(int(p))
                    break
        except OSError:
            continue
    return sorted(out)


def ancestors(p):
    chain = []
    while p > 1:
        try:
            data = open("/proc/%d/stat" % p).read()
        except OSError:
            break
        chain.append(p)
        p = int(data[data.rindex(")") + 2:].split()[1])
    return chain


def launch(p):
    try:
        env = dict(x.split("=", 1) for x in open("/proc/%d/environ" % p, "rb").read().decode("utf-8", "replace")
                   .split("\0") if "=" in x)
    except OSError:
        return None
    return [env.get("SLURM_JOB_ID"), env.get("SLURM_STEP_ID")]


ls = listeners() if port else []
print(json.dumps({"port": port, "pid": pid, "listeners": ls, "ancestors": ancestors(pid) if pid else [],
                  "launch": {str(p): launch(p) for p in ls + ([pid] if pid else [])}}))
