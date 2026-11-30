"""where a named long request stands in its chunked prefill on a dense TP
instance, read from the TP0 'Prefill batch' lines of its server log (SGLang prints them on TP0 only, and under TP every
rank holds the same requests, so the lines describe the stopped rank too).
"""
import json
import os
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CHI = ZoneInfo(os.environ['MENDSET_LOG_TZ']) if os.environ.get('MENDSET_LOG_TZ') else None
STAMP = r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0(?: EP0)?\] '
PREFILL = re.compile(STAMP + r'Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), '
                     r'.*#queue-req: (\d+), #pending-token: (\d+),')
H1 = re.compile(STAMP + r"\[E39_H1\] rolled back to epoch (\d+): extend steps \[([^\]]*)\], requeued \[([^\]]*)\], "
                r"retained \[([^\]]*)\], waiting (\d+), radix_leaked_rows (\S+)")
RESUME = re.compile(STAMP + r'\[E39_RESUME\] role=survivor ')
OOM = re.compile(r'Out of memory|out of memory|OutOfMemoryError')


def stamp(s):
    return datetime.strptime(s, '%Y-%m-%d %H:%M:%S').replace(tzinfo=CHI).timestamp()


def batches(lines):
    """(i, t, new_seq, new, cached, queue, pending) of every TP0 Prefill batch line, i its 0-based index in lines."""
    for i, ln in enumerate(lines):
        m = PREFILL.match(ln) if 'Prefill batch' in ln else None
        if m:
            yield (i, stamp(m[1])) + tuple(int(m[k]) for k in range(2, 7))


def run(lines, prompt_len, start_s, stop_at=None, chunk=8192):
    """The chunk run of the request (module rule) in lines[:stop_at]: found, committed tokens (cached plus every printed
    chunk), chunks printed, the chunk size, done (the run holds prompt_len), the last line's stamp and index, consistent."""
    out = dict(found=False, committed=0, cached=0, chunks=0, chunk_tokens=None, done=False, last_t=None, last_i=None,
               first_i=None, consistent=True)
    for i, t, seqs, new, cached, queue, pending in batches(lines[:stop_at] if stop_at is not None else lines):
        if not out['found']:
            if t >= int(start_s) and seqs == 1 and new + cached + pending >= prompt_len and new >= min(chunk, prompt_len - cached):
                out.update(found=True, committed=cached + new, cached=cached, chunks=1, chunk_tokens=new,
                           last_t=t, last_i=i, first_i=i, done=cached + new >= prompt_len)
            continue
        if out['done']:
            break
        left = prompt_len - out['committed']
        out['consistent'] &= new + pending >= left and (new == out['chunk_tokens'] or new >= left)
        out.update(committed=out['committed'] + new, chunks=out['chunks'] + 1, last_t=t, last_i=i)
        out['done'] = out['committed'] >= prompt_len
    out['committed'] = min(out['committed'], prompt_len)  # the last chunk can also carry a waiting request's prompt
    return out


def in_flight_chunk(r, prompt_len):
    """(index from 1, first token, tokens) of the chunk after the printed run, None when the run is absent or done."""
    if not r['found'] or r['done']:
        return None
    return r['chunks'] + 1, r['committed'], min(r['chunk_tokens'], prompt_len - r['committed'])


def named_long(background_jsonl, min_tokens):
    """The in-flight request (a start event with no end event) with the largest prompt, if it holds min_tokens or more."""
    starts, ended = {}, set()
    for ln in Path(background_jsonl).read_text(errors='replace').splitlines():
        try:
            e = json.loads(ln)
        except ValueError:
            continue  # a partial last line of a live ledger
        if e.get('ev') == 'start':
            starts[e['id']] = e
        elif e.get('ev') == 'end':
            ended.add(e.get('id'))
    live = [e for k, e in starts.items() if k not in ended and int(e.get('prompt_len') or 0) >= min_tokens]
    return max(live, key=lambda e: (e['prompt_len'], e['t_ns'])) if live else None


def after_stop(lines, prompt_len, rid, start_s, waiting_tokens=0):
    h1 = next(((i, m) for i, ln in enumerate(lines) for m in [H1.match(ln)] if m), None)
    out = dict(h1=None, retained=False, committed_prefix_tokens=None, prefill_recomputed_tokens=None,
               out_of_memory=None, first_after_resume=None)
    if h1 is None:
        return out
    i, m = h1
    retained = [x.strip().strip("'\"") for x in m[5].split(',') if x.strip()]
    out['h1'] = dict(epoch=int(m[2]), extend_steps=[int(x) for x in m[3].split(',') if x.strip()], retained=retained,
                     waiting=int(m[6]), radix_leaked_rows=m[7], line=i + 1)
    out['retained'] = rid in retained
    res = next((k for k in range(i, len(lines)) if RESUME.match(lines[k])), None)
    if res is None:
        return out
    oom = next((k for k in range(res, len(lines)) if OOM.search(lines[k])), None)
    out['out_of_memory'] = None if oom is None else dict(line=oom + 1, text=lines[oom][:200])
    first = next((b for b in batches(lines[res:])), None)
    if first is not None:
        _, t, seqs, new, cached, queue, pending = first
        out['first_after_resume'] = dict(line=res + first[0] + 1, new=new, cached=cached, queue=queue, pending=pending)
        if seqs == 1:
            out['committed_prefix_tokens'] = prompt_len - (new + pending) + waiting_tokens
    before = run(lines, prompt_len, start_s, stop_at=i)
    out['run_before_rollback'] = {k: before[k] for k in ('found', 'committed', 'chunks', 'chunk_tokens', 'done', 'consistent')}
    if before['found'] and out['committed_prefix_tokens'] is not None:
        out['prefill_recomputed_tokens'] = before['committed'] - out['committed_prefix_tokens']
    return out


if __name__ == '__main__':  # self-check on a synthetic run: chunks of 8192 of a 30000-token prompt, a waiting 41
    import sys
    L = ['[2026-10-25 13:29:%02d TP0 EP0] Prefill batch, #new-seq: 1, #new-token: %d, #cached-token: 0, token usage: 0.01, '
         '#running-req: 0, #queue-req: 1, #pending-token: %d, cuda graph: True, input throughput (token/s): 1.0'
         % (10 + k, n, p) for k, (n, p) in enumerate(((8192, 30000 - 8192 + 41), (8192, 30000 - 16384 + 41)))]
    r = run(L, 30000, stamp('2026-10-25 13:29:10'))
    assert (r['found'], r['committed'], r['chunks'], r['done'], r['consistent']) == (True, 16384, 2, False, True), r
    assert in_flight_chunk(r, 30000) == (3, 16384, 8192)
    print('h13_prefill_progress selfcheck OK', file=sys.stderr)
