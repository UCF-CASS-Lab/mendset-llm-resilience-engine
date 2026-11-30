#!/usr/bin/env python3
"""guarded stop entry. Installed as harness/lib/stop_entry.py.

  stop_entry.py --world-map W --instance I --tp-rank N --out O [--signal KILL|STOP|CONT] [--dry-run]
                [--ssh-timeout-s S] [--max-age-s S] [--remote-python P] [--expect-starttime T]
  (--expect-starttime is the option of kill_stamp.py, passed through. A kill_stamp.py without it stops
  at its own argument parse, before any process is resolved.)
"""
import hashlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("E38_REPO") or os.path.abspath(os.path.join(HERE, "..", ".."))
KILL_STAMP = os.path.join(REPO, "harness", "lib", "kill_stamp.py")
VALUED = ("--world-map", "--instance", "--tp-rank", "--out", "--signal", "--ssh-timeout-s", "--max-age-s",
          "--remote-python", "--expect-starttime")
REQUIRED = ("--world-map", "--instance", "--tp-rank", "--out")
RANK_RE = re.compile(r"[1-9][0-9]{0,3}\Z", re.ASCII)
INT_RE = re.compile(r"[1-9][0-9]{0,6}\Z", re.ASCII)
NUM = {"--ssh-timeout-s": INT_RE, "--max-age-s": INT_RE,
       "--expect-starttime": re.compile(r"[1-9][0-9]{0,19}\Z", re.ASCII)}
EQ_FORM = ("--ssh-timeout-s", "--max-age-s")  # the only options also accepted as --opt=value


class Refused(Exception):
    pass


def parse(argv):
    opts, flags, i = {}, set(), 0
    while i < len(argv):
        a = argv[i]
        if a == "--dry-run":
            if a in flags:
                raise Refused("option --dry-run given twice")
            flags.add(a)
            i += 1
            continue
        o, eq, v = a.partition("=")
        if eq and o in EQ_FORM:
            step = 1
        elif a in VALUED:
            o, step = a, 2
            if i + 1 >= len(argv):
                raise Refused("option %s needs a value" % a)
            v = argv[i + 1]
        else:
            raise Refused("option %r is not accepted by the guarded stop entry" % a)
        if o in opts:
            raise Refused("option %s given twice" % o)
        opts[o] = v
        i += step
    missing = [o for o in REQUIRED if o not in opts]
    if missing:
        raise Refused("missing required option(s) %s" % ", ".join(missing))
    if "--signal" in opts and opts["--signal"] not in ("KILL", "STOP", "CONT"):
        raise Refused("signal %r" % opts["--signal"])
    for o, rx in NUM.items():
        if o in opts and not rx.match(opts[o]):
            raise Refused("%s %r is not a positive integer" % (o, opts[o]))
    return opts, flags


def _ident(m):
    """The process a member names, as kill_stamp resolves it: (short hostname, pid), the host case folded."""
    return str(m.get("hostname") or "").split(".")[0].lower(), m.get("pid")


def check_target(world_map, instance, rank_s):
    """Returns (rank, n, raw bytes of the map). Reads the world map ONCE: no process is resolved here."""
    if not RANK_RE.match(rank_s):
        raise Refused("tp rank %r is not a plain nonzero decimal (rank 0 is never stopped)" % rank_s)
    rank = int(rank_s)
    try:
        with open(world_map, "rb") as f:
            raw = f.read()
        wm = json.loads(raw)
    except (OSError, ValueError) as e:
        raise Refused("world map %s does not load: %s: %s" % (world_map, type(e).__name__, e))
    members = wm.get("members") if isinstance(wm, dict) else None
    if not isinstance(members, dict) or not members:
        raise Refused("world map %s has no members" % world_map)
    ranks, sizes, seen = [], set(), {}
    for key, m in members.items():
        if not isinstance(m, dict):
            raise Refused("world map member %s is not an object" % key)
        ident = _ident(m)
        if type(ident[1]) is int:
            if ident in seen:
                raise Refused("world map members %s and %s name one process %s:%d" % ((seen[ident], key) + ident))
            seen[ident] = key
        if m.get("role") != "active" or m.get("instance") != instance:
            continue
        r, n = m.get("tp_rank"), m.get("tp_size")
        if type(r) is not int or type(n) is not int:
            raise Refused("active member %s of instance %s has a non-integer tp_rank or tp_size" % (key, instance))
        if type(ident[1]) is not int or ident[1] < 2 or not ident[0]:
            raise Refused("active member %s of instance %s has no integer pid and hostname" % (key, instance))
        ranks.append(r)
        sizes.add(n)
    if not ranks:
        raise Refused("instance %r has no active member in the world map" % instance)
    if len(sizes) != 1:
        raise Refused("active members of instance %s disagree on tp_size: %s" % (instance, sorted(sizes)))
    n = sizes.pop()
    if n < 2 or n != len(ranks) or sorted(ranks) != list(range(n)):  # n == len(ranks) first: range(n) stays bounded
        raise Refused("active members of instance %s hold tp ranks %s, not exactly 0..%d" % (
            instance, sorted(ranks), n - 1))
    if not 1 <= rank <= n - 1:
        raise Refused("tp rank %d is outside 1..%d of instance %s (rank 0 is never stopped)" % (rank, n - 1, instance))
    return rank, n, raw


def _write(path, data, mode=0o644):
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.chmod(path + ".tmp", mode)
    os.replace(path + ".tmp", path)


def refuse_record(opts, why):
    from types import SimpleNamespace
    rank = int(opts["--tp-rank"]) if RANK_RE.match(opts.get("--tp-rank", "")) else -1
    extra = dict(error="refused by the guarded stop entry: %s" % why, refused_by="stop_entry",
                 tp_rank_given=opts.get("--tp-rank"))
    try:
        sys.path.insert(0, os.path.dirname(KILL_STAMP))
        import kill_stamp as ks  # noqa: E402  (read only: the record schema and the atomic write)
        ns = SimpleNamespace(dry_run=False, world_map=opts.get("--world-map"), tp_rank=rank,
                             instance=opts.get("--instance"), signal=opts.get("--signal", "KILL"))
        rec = ks._new_record(ns)
        rec.update(extra)
        ks._write_atomic(opts["--out"], rec)
    except Exception as e:  # noqa: BLE001  (kill_stamp missing or broken: nothing was signalled either way)
        rec = dict(extra, schema="e38.victim_death.v1", delivered=False, tp_rank=rank, signal=opts.get("--signal"),
                   instance=opts.get("--instance"), world_map=opts.get("--world-map"),
                   record_error="kill_stamp %s not usable: %s: %s" % (KILL_STAMP, type(e).__name__, e))
        _write(opts["--out"], json.dumps(rec, sort_keys=True).encode())
    print(json.dumps(rec, sort_keys=True))


def main(argv):
    opts = {}
    try:
        opts, flags = parse(argv)
        rank, n, raw = check_target(opts["--world-map"], opts["--instance"], opts["--tp-rank"])
    except Refused as e:
        sys.stderr.write("stop_entry: REFUSED: %s\n" % e)
        if opts.get("--out") is None:
            for i, a in enumerate(argv[:-1]):
                if a == "--out":
                    opts["--out"] = argv[i + 1]
        if opts.get("--out"):
            refuse_record(opts, str(e))
        return 3
    snap = os.path.abspath(opts["--out"] + ".world_map.json")
    _write(snap, raw, 0o444)
    _write(opts["--out"] + ".entry.json", json.dumps(
        {"schema": "e39.stop_entry.v2", "world_map": os.path.abspath(opts["--world-map"]), "world_map_snapshot": snap,
         "world_map_sha256": hashlib.sha256(raw).hexdigest(), "instance": opts["--instance"], "tp_rank": rank,
         "tp_size": n, "checked_at": time.time(), "kill_stamp": KILL_STAMP}, indent=1, sort_keys=True).encode())
    canon = dict(opts, **{"--tp-rank": str(rank), "--world-map": snap})
    args = [sys.executable, KILL_STAMP]
    for o in VALUED:
        if o in opts:
            args += [o, canon[o]]
    args += sorted(flags)
    sys.stdout.flush()
    os.execv(sys.executable, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
