#!/usr/bin/env python3
"""where the long request on the stopped DP rank of Flash DP4 EP4 stands in
its chunked prefill, the trigger the h11pf driver fires on, and where the stop landed. Standard library only.

Line rule (metrics_reporter.py:525-560): the
'Prefill batch' line of a DP rank is printed after its forward, on that rank's own scheduler ('DP<r> TP<r> EP<r>]').
#pending-token is the chunked request's tokens left plus the rank's waiting queue. The run of the named request (prompt
length P, started at second s): its first chunk is the first line of rank r stamped at or after s - 2 with pending > 0
and new + cached + pending >= P. Every later line of rank r is its next chunk until the run holds P tokens (a chunked
request is continued first and fills the chunk budget). printed = cached + the sum of #new-token of the run, the tokens
whose forward is done. The next chunk is in flight. Stamps are America/Chicago whole seconds.

Usage: h13_prefill_stop.py landed <draw folder>    prints the landing (pf_landing) as one JSON object
"""
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CHI = ZoneInfo(os.environ['MENDSET_LOG_TZ']) if os.environ.get('MENDSET_LOG_TZ') else None
STOP_AT_RE = re.compile(r'^(prefill|mixed):([1-9][0-9]{3,6})$')
PF_RE = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d) TP\d EP\d\] Prefill batch(?: \[\d+\])?, #new-seq: (\d+), '
                   r'#new-token: (\d+), #cached-token: (\d+), .*?#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+),')
OOM = re.compile(r'Out of memory|out of memory|OutOfMemoryError')
TAIL = 64 << 20  # the run needs its first chunk line: the live log up to the end of the first long prefill is about 2 MB
FRESH_S = 6  # the newest chunk line at most this old (whole-second stamps, a 1M-context chunk takes about 1 s)
CHUNK = 2048
MARGIN = 4 * CHUNK  # the named prompt holds N plus 4 chunks, so N is mid-prefill
BAND = (0.5, 1.5)


def in_band(r, n):
    return BAND[0] * n <= r['printed'] <= BAND[1] * n


class Miss(Exception):
    """The stop can no longer land where the selector asks (no stop is sent, the draw is not a result)."""


def stop_at(value):
    m = STOP_AT_RE.match(value or '')
    if not m:
        raise ValueError('stop_at must be prefill:<tokens> or mixed:<tokens>, 1000 to 9999999 tokens')
    return m[1], int(m[2])


def stamp(s):
    return datetime.strptime(s, '%Y-%m-%d %H:%M:%S').replace(tzinfo=CHI).timestamp()


def prefill_lines(lines, rank):
    """The Prefill batch lines of one DP rank: dicts with i (index in lines), t and the counters."""
    out = []
    for i, ln in enumerate(lines):
        m = PF_RE.match(ln) if 'Prefill batch' in ln else None
        if m and int(m[2]) == rank:
            out.append(dict(i=i, t=stamp(m[1]), new_seq=int(m[3]), new=int(m[4]), cached=int(m[5]), running=int(m[6]),
                            queue=int(m[7]), pending=int(m[8])))
    return out


def tail_lines(path, n=TAIL):
    with open(path, 'rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - n))
        lines = f.read().decode(errors='replace').splitlines()
    return lines[1:] if size > n else lines  # the first line of a cut tail is partial


def run(lines, rank, prompt_len, start_s, upto=None):
    """The chunk run of the named request in lines[:upto] (module rule)."""
    out = dict(found=False, printed=0, cached=0, chunks=0, chunk_tokens=None, done=False, consistent=True, last=None)
    for b in prefill_lines(lines[:upto] if upto is not None else lines, rank):
        if not out['found']:
            if (b['t'] >= int(start_s) - 1 and b['new_seq'] == 1 and b['pending'] > 0 and b['new'] >= min(CHUNK, prompt_len - b['cached'])
                    and b['new'] + b['cached'] + b['pending'] >= prompt_len):
                out.update(found=True, printed=b['cached'] + b['new'], cached=b['cached'], chunks=1, chunk_tokens=b['new'], last=b)
            continue
        left = prompt_len - out['printed']
        out['consistent'] &= b['new'] + b['pending'] >= left and (b['new'] == out['chunk_tokens'] or b['new'] >= left)
        out.update(printed=out['printed'] + b['new'], chunks=out['chunks'] + 1, last=b)
        if out['printed'] >= prompt_len:
            break
    if out['found']:
        out['done'] = out['printed'] >= prompt_len
        out['printed'] = min(out['printed'], prompt_len)  # the last chunk can also carry a waiting request's prompt
    return out


def in_flight_chunk(r, prompt_len):
    if not r['found'] or r['done']:
        return None
    return dict(index=r['chunks'] + 1, first_token=r['printed'], tokens=min(r['chunk_tokens'], prompt_len - r['printed']))


def ledger(bg_path):
    """{client id: {'start': record, 'end': record or None}} of the long-load client (h11_longload.py)."""
    reqs = {}
    for ln in Path(bg_path).read_text(errors='replace').splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue  # the partial last line of a live ledger
        if not isinstance(r, dict) or 'id' not in r:
            continue
        if r.get('ev') == 'start':
            reqs.setdefault(r['id'], {'start': r, 'end': None})
        elif r['id'] in reqs and r.get('ev') == 'end':
            reqs[r['id']]['end'] = r
    return reqs


def named_long(bg_path, rank, min_tokens):
    """The one in-flight long request routed to the stopped rank, if its prompt holds min_tokens or more."""
    live = [v['start'] for v in ledger(bg_path).values() if v['start'].get('dp_rank') == rank and v['end'] is None]
    if len(live) != 1:
        return None
    return live[0] if int(live[0].get('prompt_len') or 0) >= min_tokens else None


def state(log_path, bg_path, rank, mode, n, now):
    """(named, run, age) with every rule of the selector checked. Raises Miss when the stop can no longer land."""
    named = named_long(bg_path, rank, n + MARGIN)
    if named is None:
        raise Miss('no single in-flight long request of %d prompt tokens or more on rank %d' % (n + MARGIN, rank))
    r = run(tail_lines(log_path), rank, named['prompt_len'], named['t_ns'] / 1e9)
    if r['found'] and r['done']:
        raise Miss('%s computed its whole prompt (%d)' % (named['id'], named['prompt_len']))
    if r['found'] and named['prompt_len'] - r['printed'] < 2 * (r['chunk_tokens'] or CHUNK):
        raise Miss('%s has less than 2 chunks left (%d of %d)' % (named['id'], r['printed'], named['prompt_len']))
    if r['found'] and (mode == 'prefill' and r['last']['running'] != 0 or mode == 'mixed' and r['last']['running'] < 1):
        raise Miss('%s: %d decode requests resident on rank %d at the newest chunk' % (mode, r['last']['running'], rank))
    return named, r, (now - r['last']['t'] if r['found'] else None)


def ready(r, age):
    return r['found'] and r['consistent'] and not r['done'] and age is not None and -2 <= age <= FRESH_S


def record(mode, n, named, r, tokens, rank):
    reqs = [dict(id=named['id'], kind='named long', rank=rank, phase='prefill', prompt_len=named['prompt_len'],
                 printed_tokens=r['printed'], printed_chunks=r['chunks'])]
    reqs += [dict(id='pinned stream %d' % i, kind='pinned', phase='decode' if t else 'queued, no token', tokens=t)
             for i, t in enumerate(tokens)]
    last = r['last']
    return dict(stop_at='%s:%d' % (mode, n), named=dict(id=named['id'], prompt_len=named['prompt_len'], start_ns=named['t_ns'],
                dp_rank=rank, item=named.get('item'), turn=named.get('turn')),
                printed_tokens=r['printed'], printed_chunks=r['chunks'], cached_tokens=r['cached'], chunk_tokens=r['chunk_tokens'],
                chunk_in_flight=in_flight_chunk(r, named['prompt_len']), newest_line_stamp=last['t'],
                newest_line=dict(running_req=last['running'], queue_req=last['queue'], pending_token=last['pending']),
                requests=reqs, rule='printed = forward done on the stopped DP rank (h13_prefill_stop), the commit can lag one '
                                    'chunk. The landing of record is pf_landing.json (the last chunk line before the death)')


def requests_by_rank(lines, bg_path, start_ns_max):
    """The phase of every in-flight long request of every rank at the stop (the survivors' long requests included)."""
    out = []
    for v in ledger(bg_path).values():
        s = v['start']
        if v['end'] is not None or s['t_ns'] > start_ns_max:
            continue
        r = run(lines, s['dp_rank'], s['prompt_len'], s['t_ns'] / 1e9)
        out.append(dict(id=s['id'], kind='long', rank=s['dp_rank'], prompt_len=s['prompt_len'],
                        phase='prefill' if r['found'] and not r['done'] else 'decode' if r['done'] else 'waiting',
                        printed_tokens=r['printed'] if r['found'] else 0))
    return out


def started(lines, bg_path):
    rows = requests_by_rank(lines, bg_path, 1 << 62)
    return bool(rows) and all(x['phase'] == 'prefill' for x in rows), rows


def landed(d):
    """pf_landing: the named request's run before the death on the stopped rank (bounds over the death's whole second),
    the spare's run after its resume, the tokens computed again, each request at the fire and its end, and the gate text.
    Read after the draw. missed is False only when the run was surely still in prefill at the death."""
    d = Path(d)
    pl = json.loads((d / 'placement.json').read_text())['prefill_stop']
    nm = pl['named']
    rank, P = nm['dp_rank'], nm['prompt_len']
    ts = json.loads((d / 'target_stop.json').read_text())
    lo_ns, hi_ns = ts['death_interval_ns']  # the victim clock, the clock of the server stamps (same node)
    act = (d / 'sglang_active_X.log').read_text(errors='replace').splitlines()
    sp = (d / 'sglang_spare_SX.log').read_text(errors='replace').splitlines() if (d / 'sglang_spare_SX.log').is_file() else []
    mine = prefill_lines(act, rank)
    cut = lambda sec: next((b['i'] for b in mine if b['t'] > sec), None)
    sure = run(act, rank, P, nm['start_ns'] / 1e9, upto=cut(int(lo_ns / 1e9) - 1))  # lines of seconds before the death's
    maybe = run(act, rank, P, nm['start_ns'] / 1e9, upto=cut(int(hi_ns / 1e9)))   # with the death's own seconds
    missed = (True if not sure['found'] or sure['done'] else None if maybe['done'] else False)
    out = dict(stop_at=pl['stop_at'], named=nm, at_fire=dict(printed_tokens=pl['printed_tokens'], chunk_in_flight=pl['chunk_in_flight']),
               printed_tokens_at_stop=dict(lo=sure['printed'] if sure['found'] else None, hi=maybe['printed'] if maybe['found'] else None),
               chunk_in_flight_at_stop=in_flight_chunk(maybe, P), missed=missed,
               retained=missed is False)
    ri = next((k for k, s in enumerate(sp) if '[E39_RESUME] role=spare' in s), None)
    spl = prefill_lines(sp[ri:], rank) if ri is not None else []
    hi = out['printed_tokens_at_stop']['hi']
    k0 = next((k for k, b in enumerate(spl) if b['pending'] > 0 and 0 < b['new'] + b['pending'] <= P + 65536
               and hi is not None and P - b['new'] - b['pending'] <= hi + CHUNK), None)
    first = spl[k0] if k0 is not None else None
    chain = [first] if first else []  # the spare's chunks of the named request: each line's pending drops by its new tokens
    for b in spl[k0 + 1:] if first else []:
        if b['pending'] != chain[-1]['pending'] - b['new'] and not (b['pending'] == 0 and b['new'] >= chain[-1]['pending']):
            break
        chain.append(b)
        if b['pending'] == 0:
            break
    out['spare_first_chunk'] = None if first is None else dict(line=ri + first['i'] + 1, new=first['new'], cached=first['cached'],
                                                               pending=first['pending'], queue_req=first['queue'])
    kept = None if first is None else max(0, P - first['new'] - first['pending'])
    exact = first is not None and first['queue'] == 0
    cm = [int(m[1]) for s in sp for m in [re.search(r'\[E39_RPV4\] rid=%s resumed mid-prompt on the spare: committed=(\d+) prompt=%d '
                                                    % (re.escape(nm['id']), P), s)] if m]
    use = len(cm) == 1 and hi is not None and cm[0] <= hi + CHUNK and (kept is None or cm[0] >= kept)
    if use:
        kept, exact = cm[0], True
    out['committed_prefix_source'] = 'E39_RPV4 line' if use else 'spare first chunk line' if first else None
    out['committed_prefix_tokens'] = kept if exact else None
    out['committed_prefix_tokens_lower_bound'] = kept
    out['prefill_recomputed_tokens'] = hi - kept if exact and hi is not None else None
    out['spare_prefill_tokens_observed'] = sum(b['new'] for b in chain) if chain else None
    out['spare_prefill_complete'] = bool(chain) and chain[-1]['pending'] == 0
    out['resume_kind'] = (None if not exact or hi is None or missed is not False else 'from token 0' if kept == 0
                          else 'from committed chunks' if kept >= (out['printed_tokens_at_stop']['lo'] or 0) - 2 * CHUNK else 'from a shorter prefix')
    out['fence'] = [s.strip()[:300] for s in sp if '[E39H3_FENCE]' in s][:12]  # Flash: the fenced replay of the partial prompt
    out['h1'] = [s.strip()[:300] for s in act if '[E39_H1]' in s][:12]  # the survivors' own partial requests
    out['rpv4'] = [s.strip()[:300] for s in sp if '[E39_RPV4]' in s][:12]  # the FLASHRESUME resume lines, when the build has them
    oom = [s.strip()[:200] for s in act + sp if OOM.search(s)]
    out['out_of_memory'] = oom[:4] or None
    reqs = ledger(d / 'background.jsonl')
    rows = []
    for q in pl.get('requests_by_rank') or []:
        e = (reqs.get(q['id']) or {}).get('end') or {}
        row = dict(q, phase_basis='at the fire', client_ttft_s=e.get('ttft_s'), completion=e.get('completion'), error=e.get('error') or None)
        if q['id'] == nm['id']:
            row.update(committed_prefix_tokens=out['committed_prefix_tokens'], prefill_recomputed_tokens=out['prefill_recomputed_tokens'])
        rows.append(row)
    send = ts.get('login_t_send_ns')
    try:
        ss = json.loads((d / 'streams.json').read_text())['streams']
        w = json.loads((d / 'watermarks.json').read_text())['tokens']
        for s in ss:
            a = s.get('arrivals') or []
            nxt = [x for x in a if send and x[1] * 1e9 > send]
            rows.append(dict(id='pinned stream %d' % s['stream'], kind='pinned', rank=s.get('rank_asked'), phase_basis='at the fire',
                             phase='decode' if w[s['stream']] else 'queued, no token', tokens_at_fire=w[s['stream']],
                             first_token_after_stop_send_s=round(nxt[0][1] - send / 1e9, 3) if nxt else None,
                             ttft_s=round(a[0][1] - s['t_start'], 3) if a and isinstance(s.get('t_start'), (int, float)) else None,
                             completion='complete' if s.get('done') is True and not s.get('error') else 'incomplete'))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        rows.append(dict(kind='pinned', why='streams.json or watermarks.json unreadable', completion='unknown'))
    try:
        g = json.loads((d / 'gate_counts.json').read_text())['parties']
        rec = [re.search(r'records=(\d+) agreed=(\d+)', ' '.join(p.get('digest') or [])) for p in g.values()]
        ok = sum(p.get('passed') is True for p in g.values())
        gate = 'the strict digest gate passed %d of %d on %d of %d' % (min(int(m[2]) if m else 0 for m in rec),
                                                                       max(int(m[1]) if m else 0 for m in rec), ok, len(g))
    except (OSError, ValueError, KeyError, TypeError):
        gate = 'no gate_counts.json'
    for row in rows:
        row['digest_verdict'] = gate
    out['requests'] = rows
    out['gate'] = gate
    census = any(r.get('id') == nm['id'] for r in rows) and any(r.get('kind') == 'pinned' for r in rows)
    out['outcome'] = ('OUT_OF_MEMORY' if out['out_of_memory'] else 'STOP_MISSED_THE_PREFILL' if missed is True else
                      'LANDING_AMBIGUOUS' if missed is None else
                      'ALL_RESUMED' if census and all(r.get('completion') == 'complete' for r in rows) else 'NOT_ALL_RESUMED')
    return out


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != 'landed':
        sys.exit(__doc__)
    print(json.dumps(landed(sys.argv[2]), indent=1))
