#!/usr/bin/env python3
"""Read, validate and save one stop snapshot without an intervening SSH call.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

FRESH_S = 1.0
DEATH_DELAY_S = 10.5
POLL_S = 0.1
# At least one progress write period of migrate_client.py (about 1.05 s) plus one poll.
SELECTION_S = 1.5


def window(cell):
    rate = cell.get('stop_window', {}).get('decode_tok_s')
    if (isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(rate) or rate <= 0):
        raise ValueError('window.decode_tok_s: register a finite positive measured decode ceiling')
    cap = cell['max_new'] - cell['headroom']
    reserve = math.ceil(rate * (FRESH_S + DEATH_DELAY_S))
    hi = cap - reserve
    minimum = cell['at_token'] + cell['headroom'] + reserve + math.ceil(rate * SELECTION_S)
    if cell['max_new'] < minimum:
        raise ValueError(f'window.max_new: {cell["max_new"]} < {minimum}, death_cap={cap}, '
                         f'reserve={reserve}, readiness_hi={hi}, K={cell["at_token"]}')
    return dict(decode_tok_s=rate, fresh_s=FRESH_S, death_delay_s=DEATH_DELAY_S,
                reserve_tokens=reserve, death_cap=cap, readiness_hi=hi,
                minimum_max_new=minimum, poll_s=POLL_S)


def check(p, lo, hi, n, nb, now, fresh):
    """Return 0 ready, 1 wait, or 2 terminal refusal, with named failed rules."""
    if not isinstance(p, dict):
        return 2, 'progress.schema: expected an object'
    bad = []
    terminal = False
    for key, count, boolean in (('tokens', n, False), ('ended', n, True), ('migrated', n, False),
                                ('b_load_tokens', nb, False), ('b_load_ended', nb, True)):
        values = p.get(key)
        if not isinstance(values, list) or len(values) != count:
            bad.append(f'{key}.count: expected {count}, got {values!r}')
        elif any(type(v) is not (bool if boolean else int) or (not boolean and v < 0) for v in values):
            return 2, f'{key}.type: expected {"booleans" if boolean else "nonnegative integers"}'
    if bad:
        return 1, ' | '.join(bad)
    stamp = p.get('t')
    if type(stamp) not in (int, float) or not math.isfinite(stamp):
        bad.append('freshness.timestamp: missing or nonfinite')
    elif not 0 <= now - stamp <= fresh:
        bad.append(f'freshness.age: {now - stamp:.6f}s outside [0,{fresh}]')
    if max(p['tokens']) > hi:
        bad.append(f'tokens.upper: max={max(p["tokens"])} > readiness_hi={hi}, min={min(p["tokens"])}, K={lo}')
        terminal = True
    if min(p['tokens']) < lo:
        bad.append(f'tokens.lower: min={min(p["tokens"])} < K={lo}')
    for key in ('ended', 'migrated', 'b_load_ended'):
        if any(p[key]):
            bad.append(f'{key}.live: {p[key]}')
            terminal = True
    if nb and min(p['b_load_tokens']) < 1:
        bad.append(f'b_load_tokens.lower: min={min(p["b_load_tokens"])} < 1')
    return (2 if terminal else 1 if bad else 0), ' | '.join(bad) or 'ready'


def long_gone(p, cell):
    """the long requests of the stopped rank finished before the stop, refuse."""
    return bool(cell.get('long_min_tokens') and cell.get('long_inflight_required', True)
                and not (type(p.get('long_inflight')) is int and p['long_inflight'] >= 1))


def mixed(p, cell, now):
    """Returns (code, reason, fire record): 0 fire, 1 wait, 2 terminal (the stop missed the prefill, not a result)."""
    m = cell['mixed']
    rows = p.get('long_state')
    if not isinstance(rows, list) or not rows:
        return 1, 'mixed.long_state: no long request of the stopped rank yet', None
    stream, prompt, tokens, t_send, ended = rows[0]
    if ended or tokens:
        return 2, 'mixed.missed: the named request (stream %d) %s before the fire' % (
            stream, 'ended' if ended else 'had its first token'), None
    if not isinstance(t_send, (int, float)):
        return 1, 'mixed.t_send: the named request is not sent yet', None
    full = prompt / m['prefill_tok_s']
    age = now - t_send
    if age < m['committed_tokens'] / m['prefill_tok_s']:
        return 1, 'mixed.early: age %.1f s < %d tokens at %.1f tok/s' % (age, m['committed_tokens'], m['prefill_tok_s']), None
    if age > m['fraction_max'] * full:
        return 2, 'mixed.missed: age %.1f s > %.2f x %.1f s with no token' % (age, m['fraction_max'], full), None
    return 0, 'ready', {'schema': 'e39.b4fmx.fire.v1', 'selector': m['selector'], 'stream': stream,
                        'prompt_tokens': prompt, 'age_s': round(age, 3), 'predicted_prefill_s': round(full, 3),
                        'predicted_committed_tokens': int(prompt * age / full), 't_fire': now,
                        'anchor_tokens': p['tokens']}


def wait_ready(args):
    cell = json.loads(Path(args.cell).read_text()) if args.cell else {}
    hi, fresh = args.upper, 3.0
    if args.window:
        w = json.loads(Path(args.window).read_text())
        hi, fresh = w['readiness_hi'], w['fresh_s']
        if w['death_cap'] != args.upper:
            raise ValueError('window.death_cap: differs from MAX_NEW - HEADROOM')
    deadline = time.monotonic() + args.timeout
    last = 'progress.read: no snapshot yet'
    snapshot = Path(args.snapshot)
    temporary = snapshot.with_suffix('.tmp')
    while time.monotonic() < deadline:
        try:
            os.kill(args.client_pid, 0)
        except ProcessLookupError:
            return 2, f'client.alive: client exited, last={last}'
        try:
            raw = Path(args.progress).read_bytes()
            p = json.loads(raw)
        except (OSError, ValueError) as exc:
            code, last = 1, f'progress.read: {exc}'
        else:
            code, last = check(p, args.at_token, hi, args.streams, args.receiver_streams, time.time(), fresh)
            # B4FMX: the long request arrives after the anchors, mixed() tells not yet sent (wait) from ended (terminal)
            if code == 0 and not cell.get('mixed') and long_gone(p, cell):
                code, last = 2, 'long.inflight: the long requests of the stopped rank finished before the stop'
            fire = None
            if code == 0 and cell.get('mixed'):
                code, last, fire = mixed(p, cell, time.time())
            if code == 0:
                # Save exactly the bytes checked. Never recopy the changing producer file.
                temporary.write_bytes(raw)
                temporary.replace(snapshot)
                code, last = check(p, args.at_token, hi, args.streams, args.receiver_streams, time.time(), fresh)
                if code == 0 and fire:
                    (snapshot.parent / 'mixed_fire.json').write_text(json.dumps(fire, indent=1) + '\n')
                if code == 0:
                    return 0, 'ready'
                snapshot.unlink()
            if code == 2:
                return code, last
        time.sleep(POLL_S)
    return 1, f'readiness.timeout: {args.timeout}s, last={last}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress', required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--window')
    parser.add_argument('--at-token', type=int, required=True)
    parser.add_argument('--upper', type=int, required=True)
    parser.add_argument('--streams', type=int, required=True)
    parser.add_argument('--receiver-streams', type=int, required=True)
    parser.add_argument('--client-pid', type=int, required=True)
    parser.add_argument('--timeout', type=float, required=True)
    parser.add_argument('--cell', help='the resolved cell.json: long_min_tokens')
    args = parser.parse_args()
    try:
        if args.streams < 1 or args.receiver_streams < 0 or args.client_pid < 1:
            raise ValueError('readiness.arguments: invalid stream count or client pid')
        code, reason = wait_ready(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        code, reason = 2, f'readiness.error: {exc}'
    if code:
        print(reason)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
