#!/usr/bin/env python3
"""The endpoint binding decision of draw_baseline.sh, split out so it is unit tested.
Usage: endpoint_bind.py <probe of the A host> <probe of the target host> <target pid> <out json> <one_host 1|0>
(the probes are endpoint_probe.py outputs). Prints "ok" or the reason. A listener on the A port is BOUND when it is
an ancestor of the target scheduler (one host), or when it runs in the target's Slurm job step (both ids known). The
endpoint is bound when there is at least one listener and EVERY listener is bound."""
import json
import sys


def bind(a, t, pid, one_host):
    """Returns (ok, record, message)."""
    ls = a.get("listeners") or []
    key = (t.get("launch") or {}).get(str(pid))
    step_ok = bool(key) and None not in key
    anc = [x for x in ls if one_host and x in (t.get("ancestors") or [])]
    same = [x for x in ls if step_ok and (a.get("launch") or {}).get(str(x)) == key]
    unbound = [x for x in ls if x not in anc and x not in same]
    ok = bool(ls) and not unbound
    rec = {"probe_a_host": a, "probe_target_host": t, "listener_is_ancestor": anc, "same_slurm_step": same,
           "unbound_listeners": unbound, "bound": ok}
    if ok:
        msg = "ok"
    elif not ls:
        msg = "nothing listens on port %s of the A host" % a.get("port")
    else:
        msg = ("listeners %s on the A port are not the target's launch (not an ancestor of pid %d, Slurm step %s)"
               % (unbound, pid, key))
    return ok, rec, msg


def main():
    try:
        a, t = json.loads(sys.argv[1]), json.loads(sys.argv[2])
    except ValueError:
        print("the endpoint probe gave no answer")
        return 0
    ok, rec, msg = bind(a, t, int(sys.argv[3]), sys.argv[5] == "1")
    with open(sys.argv[4], "w") as f:
        json.dump(rec, f, indent=1)
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
