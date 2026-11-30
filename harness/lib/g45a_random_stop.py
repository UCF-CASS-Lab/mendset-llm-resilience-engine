#!/usr/bin/env python3
"""random-stop placement. Installed as
harness/lib/random_stop.py beside the guarded stop entry (harness/lib/stop_entry.py).

  random_stop.py plan   --case C --seed S --ranks 1,2,3 --tp N --delay-max-s W --flags off|admit
                        --control none|flip_live|omit_live:E --out PLAN.json
  random_stop.py verify PLAN.json [--registered LIST]
  random_stop.py slot   PLAN.json K --world-map W --instance I     prints "<rank> <delay_ms>"

Rules:
  - exactly 5 slots (a rerun of an INVALID draw reuses its slot)
  - ranks: distinct plain decimals in 1..tp-1. Rank 0 is refused (it writes the commit marker and leads recovery)
  - balanced: every rank of the list is stopped floor(5/m) or ceil(5/m) times, the ranks that get the extra slot
    and the order of the slots are seeded
  - delay: uniform on [0, W) seconds at millisecond resolution, one independent draw per slot
  - `slot` verifies the plan, then checks the slot's rank against the world map with the stop entry's own
    check_target (rank 0 and out of range refused, the map's active members exactly 0..n-1), and that n equals the
    plan's tp. Nothing is signalled here: the stop itself goes through stop_entry.py.
Randomness comes from sha256 over (case, seed, purpose, index), never from Python's random module, so a plan
reproduces on any host and Python version. Exit 0 ok, 3 refused, 2 usage.

  random_stop.py plan2 --case C --seed S --case-index K --flags off|admit --control none|flip_live|omit_live:E --out P
  - a 4-rank instance, draw j (slot j + 1) of case k stops rank ((j + k) mod 3) + 1, so rank 0 is never a target
  - the stop is a token position of the interrupted streams, 200 + (int(sha256(slot id)[:8], 16) mod 501), uniform
    over 200 to 700, the slot id "<case>|<seed>|<k>|<slot>". `slot` prints "<rank> <stop token>" for a v2 plan.
"""
import hashlib
import json
import os
import re
import sys

SCHEMA = "e39.random_stop_plan.v1"
SLOTS = 5
CASE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z", re.ASCII)
SEED_RE = re.compile(r"(0|[1-9][0-9]{0,19})\Z", re.ASCII)
RANK_RE = re.compile(r"[1-9][0-9]{0,3}\Z", re.ASCII)
DELAY_RE = re.compile(r"(0|[1-9][0-9]?)(\.[0-9]{1,3})?\Z", re.ASCII)
DELAY_MAX_S = 60.0
FLAGS = ("off", "admit")
CONTROL_RE = re.compile(r"(none|flip_live|omit_live:[0-9]{1,9}|omit:[0-9]{1,9})\Z", re.ASCII)


class Refused(Exception):
    pass


def _u64(case, seed, purpose, i):
    h = hashlib.sha256(("%s|%s|%s|%d" % (case, seed, purpose, i)).encode()).digest()
    return int.from_bytes(h[:8], "big")


def _canon(x):
    return json.dumps(x, sort_keys=True)


def derive(case, seed, ranks, tp, delay_max_s, flags, control):
    if flags not in FLAGS or not CONTROL_RE.match(control if isinstance(control, str) else ""):
        raise Refused("flags %r or control %r is not one of %s and none|flip_live|omit_live:E" % (flags, control, FLAGS))
    if not CASE_RE.match(case or ""):
        raise Refused("case %r is not a plain name of at most 64 characters" % case)
    if not SEED_RE.match(str(seed)):
        raise Refused("seed %r is not a plain decimal of at most 20 digits" % seed)
    if type(tp) is not int or not 2 <= tp <= 1024:
        raise Refused("tp %r is not an integer from 2 to 1024" % tp)
    if not ranks or len(set(ranks)) != len(ranks) or any(type(r) is not int for r in ranks):
        raise Refused("ranks %r are not distinct integers" % (ranks,))
    if any(not 1 <= r <= tp - 1 for r in ranks):
        raise Refused("ranks %r must lie in 1..%d (rank 0 is never stopped)" % (ranks, tp - 1))
    if not (isinstance(delay_max_s, float) and 0 < delay_max_s <= DELAY_MAX_S):
        raise Refused("delay_max_s %r is not a number in (0, %g]" % (delay_max_s, DELAY_MAX_S))
    ranks = sorted(ranks)
    m = len(ranks)
    seq = [r for r in ranks for _ in range(SLOTS // m)]
    seq += sorted(ranks, key=lambda r: (_u64(case, seed, "extra", r), r))[:SLOTS % m]
    order = sorted(range(len(seq)), key=lambda i: (_u64(case, seed, "order", i), i))
    span_ms = int(round(delay_max_s * 1000))
    slots = [{"slot": k + 1, "rank": seq[i], "delay_ms": _u64(case, seed, "delay", k + 1) * span_ms >> 64}
             for k, i in enumerate(order)]
    params = {"case": case, "seed": str(seed), "ranks": ranks, "tp": tp, "delay_max_s": delay_max_s,
              "flags": flags, "control": control}
    return {"schema": SCHEMA, **params, "slots": slots,
            "params_sha256": hashlib.sha256(_canon(params).encode()).hexdigest()}


SCHEMA2 = "e39.random_stop_plan.v2"
SCHEMA_CONTEXT = "e39.random_stop_plan.h8_context.v1"
STOP_TOKENS = (200, 700)


def derive2(case, seed, case_index, flags, control):
    derive(case, seed, [1, 2, 3], 4, 1.0, flags, control)  # the same checks of case, seed, flags and control
    if type(case_index) is not int or not 0 <= case_index <= 999:
        raise Refused("case index %r is not an integer from 0 to 999" % (case_index,))
    lo, hi = STOP_TOKENS
    slots = [{"slot": j + 1, "rank": (j + case_index) % 3 + 1,
              "stop_token": lo + int(hashlib.sha256(("%s|%s|%d|%d" % (case, seed, case_index, j + 1)).encode())
                                     .hexdigest()[:8], 16) % (hi - lo + 1)} for j in range(SLOTS)]
    params = {"case": case, "seed": str(seed), "case_index": case_index, "ranks": [1, 2, 3], "tp": 4,
              "stop_tokens": [lo, hi], "flags": flags, "control": control}
    return {"schema": SCHEMA2, **params, "slots": slots,
            "params_sha256": hashlib.sha256(_canon(params).encode()).hexdigest()}


def derive_context(case, seed, case_index, flags, control):
    """Revision-4 TP context: 512 outputs, unchanged 256-token recovery headroom.
    """
    base = derive2(case, seed, case_index, flags, control)
    if not re.fullmatch(r'DTP_[A-Z0-9]+_C(?:8|30|32|128)(?:B3)?(?:_SG[0-9]+(?:p[0-9]+)?)?', case):
        raise Refused('context plan needs a TP context case')
    params = {k: v for k, v in base.items() if k not in ('schema', 'slots', 'params_sha256')}
    params.update(stop_tokens=[200, 256], max_new=512, headroom=256)
    slots = [dict(slot=j, rank=(j - 1 + case_index) % 3 + 1,
                  stop_token=200 + int(hashlib.sha256(f'{case}|{seed}|{case_index}|{j}'.encode()).hexdigest()[:8], 16) % 57)
             for j in range(1, 6)]
    return dict(schema=SCHEMA_CONTEXT, **params, slots=slots,
                params_sha256=hashlib.sha256(_canon(params).encode()).hexdigest())


SCHEMA_CONTEXT_H9 = "e39.random_stop_plan.h9_context.v1"
# the dense TP context cells on v19d2b. (model, shape): (max_new, first, last stop token). The 512-token
# plan ends before the pre-stop chain (about 4.5 to 6 s after the first token) and the stop (2.0 to 2.3 s), so every
# h8_context draw was INVALID. Sized for at most 10 s from the first token to the reach loop, the stop lead H9_LEAD_S,
# hit to death 1.1 to 3.5 s, and decode rates up to 63 (L70B C128), 100 (L70B C8, C32), 190 (Q3MOE C128) and 280
# (Q3MOE C8, C32) tokens per second: first >= rate x (10 + lead), last + rate x 1.5 <= max_new - 256. L70B C128 is
# capped by its pool, 122880 + 1536 <= 0.95 x 131072. Both C128 values equal the B4 anchors' max_new (1536, 3584).
H9_CONTEXT = {('L70B', 'C8'): (2560, 1200, 2100), ('L70B', 'C32'): (2560, 1200, 2100), ('L70B', 'C128'): (1536, 760, 1150),
              ('Q3MOE', 'C8'): (6144, 3400, 5400), ('Q3MOE', 'C32'): (6144, 3400, 5400), ('Q3MOE', 'C128'): (3584, 2300, 3000)}
H9_CONTEXT.update({('G45A', 'C8'): (8448, 3400, 5400), ('G45A', 'C32'): (8448, 3400, 5400), ('G45A', 'C128'): (6400, 2300, 3000)})
H9_CONTEXT.update({('Q235', 'C128'): (2560, 1200, 2100), ('Q235', 'C256'): (2560, 1200, 2100)})
H9_LEAD_S = 2.0


def derive_context_h9(case, seed, case_index, flags, control):
    """TP context: the h8_context rank rotation and seed hash over the wider window of H9_CONTEXT."""
    base = derive2(case, seed, case_index, flags, control)
    m = re.fullmatch(r'DTP_(L70B|Q3MOE|G45A|Q235)_(C8|C32|C128|C256)(?:B3)?', case)
    if not m:
        raise Refused('context plan needs a DTP_<L70B|Q3MOE>_<C8|C32|C128>[B3] case')
    max_new, lo, hi = H9_CONTEXT[m.groups()]
    params = {k: v for k, v in base.items() if k not in ('schema', 'slots', 'params_sha256')}
    params.update(stop_tokens=[lo, hi], max_new=max_new, headroom=256, stop_lead_s=H9_LEAD_S)
    slots = [dict(slot=j, rank=(j - 1 + case_index) % 3 + 1,
                  stop_token=lo + int(hashlib.sha256(f'{case}|{seed}|{case_index}|{j}'.encode()).hexdigest()[:8], 16) % (hi - lo + 1))
             for j in range(1, 6)]
    return dict(schema=SCHEMA_CONTEXT_H9, **params, slots=slots,
                params_sha256=hashlib.sha256(_canon(params).encode()).hexdigest())


def load(path, registered=None):
    try:
        with open(path, "rb") as f:
            raw = f.read()
        plan = json.loads(raw)
    except (OSError, ValueError) as e:
        raise Refused("plan %s does not load: %s" % (path, e))
    if not isinstance(plan, dict) or plan.get("schema") not in (SCHEMA, SCHEMA2, SCHEMA_CONTEXT, SCHEMA_CONTEXT_H9):
        raise Refused("plan %s is not a %s or %s" % (path, SCHEMA, SCHEMA2))
    if plan["schema"] in (SCHEMA2, SCHEMA_CONTEXT, SCHEMA_CONTEXT_H9):
        derive_fn = {SCHEMA_CONTEXT: derive_context, SCHEMA_CONTEXT_H9: derive_context_h9}.get(plan['schema'], derive2)
        want = derive_fn(plan.get("case"), plan.get("seed"), plan.get("case_index"), plan.get("flags"), plan.get("control"))
    else:
        want = derive(plan.get("case"), plan.get("seed"), plan.get("ranks"), plan.get("tp"), plan.get("delay_max_s"),
                      plan.get("flags"), plan.get("control"))
    if _canon(plan) != _canon(want):
        raise Refused("plan %s differs from the plan its parameters derive (edited or another version)" % path)
    if registered is not None:
        sha = hashlib.sha256(raw).hexdigest()
        try:
            with open(registered) as f:
                rows = [ln.split() for ln in f if ln.strip()]
        except OSError as e:
            raise Refused("the registration list %s does not load: %s" % (registered, e))
        if not any(len(x) == 2 and x[0] == sha and os.path.basename(x[1]) == os.path.basename(path) for x in rows):
            raise Refused("plan %s (sha256 %s) is not on the registration list %s" % (path, sha, registered))
    return plan


def slot(path, k, world_map, instance):
    plan = load(path)
    if not re.fullmatch(r"[1-5]", k or "", re.ASCII):
        raise Refused("slot %r is not 1 to 5" % k)
    s = plan["slots"][int(k) - 1]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stop_entry  # noqa: E402  (the guarded entry's own target check, read only)
    try:
        rank, n, _ = stop_entry.check_target(world_map, instance, str(s["rank"]))
    except stop_entry.Refused as e:
        raise Refused("world map: %s" % e)
    if n != plan["tp"]:
        raise Refused("the world map holds %d active ranks of %s, the plan was made for %d" % (n, instance, plan["tp"]))
    return rank, s["stop_token"] if plan["schema"] in (SCHEMA2, SCHEMA_CONTEXT, SCHEMA_CONTEXT_H9) else s["delay_ms"]


def _opt(argv, name, conv=str):
    if argv.count(name) != 1 or argv.index(name) + 1 >= len(argv):
        raise Refused("option %s must be given exactly once with a value" % name)
    return conv(argv[argv.index(name) + 1])


def main(argv):
    try:
        if argv[:1] == ["plan"]:
            known = {"--case", "--seed", "--ranks", "--tp", "--delay-max-s", "--flags", "--control", "--out"}
            if len(argv) != 17 or set(argv[1::2]) != known:
                raise Refused("plan needs exactly %s" % " ".join(sorted(known)))
            ranks = _opt(argv, "--ranks").split(",")
            if not all(RANK_RE.match(r) for r in ranks):
                raise Refused("ranks %r are not plain nonzero decimals (rank 0 is never stopped)" % ranks)
            tp, w = _opt(argv, "--tp"), _opt(argv, "--delay-max-s")
            if not RANK_RE.match(tp) or not DELAY_RE.match(w):
                raise Refused("tp %r or delay %r is not a plain decimal" % (tp, w))
            plan = derive(_opt(argv, "--case"), _opt(argv, "--seed"), [int(r) for r in ranks], int(tp), float(w),
                          _opt(argv, "--flags"), _opt(argv, "--control"))
            out = _opt(argv, "--out")
            if os.path.exists(out):
                raise Refused("plan %s exists, a plan is written once" % out)
            with open(out, "x") as f:
                json.dump(plan, f, indent=1, sort_keys=True)
                f.write("\n")
            print(json.dumps(plan["slots"]))
        elif argv[:1] == ["plan2"]:
            known = {"--case", "--seed", "--case-index", "--flags", "--control", "--out"}
            if len(argv) != 13 or set(argv[1::2]) != known:
                raise Refused("plan2 needs exactly %s" % " ".join(sorted(known)))
            k = _opt(argv, "--case-index")
            if not re.fullmatch(r"(0|[1-9][0-9]{0,2})", k, re.ASCII):
                raise Refused("case index %r is not a plain decimal from 0 to 999" % k)
            plan = derive2(_opt(argv, "--case"), _opt(argv, "--seed"), int(k), _opt(argv, "--flags"),
                           _opt(argv, "--control"))
            out = _opt(argv, "--out")
            with open(out, "x") as f:  # a plan is written once
                json.dump(plan, f, indent=1, sort_keys=True)
                f.write("\n")
            print(json.dumps(plan["slots"]))
        elif argv[:1] == ["verify"] and len(argv) == 2:
            print(json.dumps(load(argv[1])["slots"]))
        elif argv[:1] == ["verify"] and len(argv) == 4 and argv[2] == "--registered":
            print(json.dumps(load(argv[1], argv[3])["slots"]))
        elif argv[:1] == ["slot"] and len(argv) == 7 and set(argv[3::2]) == {"--world-map", "--instance"}:
            rank, delay = slot(argv[1], argv[2], _opt(argv, "--world-map"), _opt(argv, "--instance"))
            print(rank, delay)
        else:
            sys.stderr.write(__doc__)
            return 2
    except Refused as e:
        sys.stderr.write("random_stop: REFUSED: %s\n" % e)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
