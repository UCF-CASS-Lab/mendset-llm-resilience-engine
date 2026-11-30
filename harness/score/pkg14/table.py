#!/usr/bin/env python3
"""32 rows (512K mixed added), an arm with no counted draw
copies its columns from results/e39_h13_table.csv as printed, the table columns
in order then only the new names (H14COLS), the grid e39_h14_grid.csv, the run-time peer check. text follows.
5 and 7 of the paper data package: the results table, the work kept and lost, the correctness.

Usage: table.py --selfcheck | --build [--out DIR]
"""
import argparse
import copy
import csv
import importlib.util
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

H12_TABLE = 'results/e39_h12_table.csv'
H12_GRID = 'results/e39_h12_grid.csv'
STALL = C.K14 / 'mixed_stall.py'
PEERS = C.K14 / 'peers_h14.py'  # the tool, re-pointed at run time
PREV_TABLE = 'results/e39_h13_table.csv'
TWIN_READ = C.K14 / 'twin_read.py'
PIDS = Path('/sys/fs/cgroup/user.slice/user-%d.slice/pids.current' % os.getuid())
OKV = ('RECOVERED', 'MIXED_RESUMED')
FAULT_CASES = ('standard', 'mixed', 'pure prefill')
NA_NOT_TWIN_CELL = 'no counted follow-up no-fault twin of this cell and context in the index'
GATE_RE = re.compile(r'passed (\d+) of (\d+) on (\d+) of (\d+)')
MIXCOLS = ('stop_to_256th_max_over_decoding_s', 'stop_to_256th_median_over_decoding_s', 'long_ttft_s',
           'long_ttft_minus_twin_s')
H14ARM = ('stop_kind', 'minus_twin_long_ttft_s', 'minus_twin_stopped_i256_s', 'minus_twin_survivor_i256_s', 'twin_id',
          'survivors_n', 'survivor_tokens_kept', 'survivor_tokens_recomputed', 'idle_ttft_s')
H14MIX = ('minus_twin_long_ttft_s', 'minus_twin_stopped_i256_s', 'minus_twin_survivor_i256_s', 'twin_id', 'survivors_n',
          'survivor_tokens_kept', 'survivor_tokens_recomputed')
H14COLS = ['Mendset_flags'] + ['%s_%s' % (a, f) for a in C.ARMS for f in H14ARM] + ['B4F_receiver_state']
_MODS = {}


def mod(name, path):
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[name] = m
    return _MODS[name]


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def clean(t):
    """A forbidden character copied from a source file is replaced, never written."""
    return str(t).replace(chr(0x2014), '-').replace(chr(0x3B), ',')


def rel(p):
    return str(p).replace(str(C.R) + '/', '')


def agg(pairs, unit='s', nd=3):
    """pairs [(rec, value)] of the counted draws in time order: the value when one draw counts, else the first-5 text."""
    f = C.first5([dict(r, _v=v) for r, v in pairs], lambda r: r['_v'])
    if f['n'] == 1 and f['n_value'] == 1:
        return round(f['median'], nd)
    return C.fmt5(f, unit, nd)


def per_draw(vals):
    """one value when the counted draws agree, else each draw's value in draw order (table_h12.per_draw rule)."""
    vals = [str(v) for v in vals]
    return vals[0] if len(set(vals)) == 1 else ' and '.join(v or 'empty' for v in vals)


def wait_ok():
    """The helper rule before a heavy command: wait in 60 s steps while PAUSE_HELPERS exists or pids.current is above 500."""
    while C.PAUSE.exists():
        time.sleep(60)


def hicache(R, rec):
    """The B4F driver's hicache_readings.json of a draw (tokens_restored, tier.tier_read), or {}."""
    return (C.read_json(Path(R) / rec['draw_dir'] / 'hicache_readings.json') if rec.get('draw_dir') else None) or {}


# ---------- the layout ----------

def h12_columns(R=C.R):
    with open(Path(R) / H12_TABLE, newline='') as fh:
        return next(csv.reader(fh))


def prev_columns(R=C.R):
    with open(Path(R) / PREV_TABLE, newline='') as fh:
        return next(csv.reader(fh))


def prev_rows(R=C.R):
    if 'prev' not in _H12:
        with open(Path(R) / PREV_TABLE, newline='') as fh:
            _H12['prev'] = list(csv.DictReader(fh))
    return _H12['prev']


def table_columns(R=C.R):
    """The table columns in their order, then only the new names (no repeat)."""
    cols = prev_columns(R) + [c for c in H14COLS if c not in prev_columns(R)]
    cols += [C.KP_ARMS[0] + c[len('Mendset'):] for c in cols if c.startswith('Mendset_')]
    assert len(cols) == len(set(cols)), [c for c in cols if cols.count(c) > 1]
    return cols


def grid_cols(R=C.R):
    with open(Path(R) / H12_GRID, newline='') as fh:
        return next(csv.reader(fh))


_H12 = {}


def h12_rows(R=C.R):
    if 'table' not in _H12:
        with open(Path(R) / H12_TABLE, newline='') as fh:
            _H12['table'] = list(csv.DictReader(fh))
    return _H12['table']


# ---------- per-draw readings ----------

def pause_of(rec, sr):
    """(pause or None, NA text) of one draw from its score row."""
    if not sr:
        return None, C.NA('no score of record: %s' % rec.get('score_reason'))
    p = sr.get('pause_s')
    if num(p):
        return p, None
    if 'no long request' in str(p):
        return None, C.NA(C.NA_NO_LONG)
    return None, C.NA('the scorer printed %s' % clean(p))


def grid_row(rec, sr, R=C.R):
    """The grid fields of a score row (score_h12.fill, imported, on a copy)."""
    if not sr:
        return {}
    sh = mod('score_h12', C.K14.parent / 'lib/score_h12.py')
    try:
        return sh.fill([], grid_cols(R), copy.deepcopy(sr), rel(rec['score']['path']), False)
    except (KeyError, TypeError, AttributeError) as e:
        return {'reason': 'score_h12.fill failed on this row: %r' % e}


def gate_counts(text):
    m = GATE_RE.search(str(text or ''))
    return tuple(int(x) for x in m.groups()) if m else None


def committed_from_log(R, did, pf):
    """the committed length and recomputed tokens of a null landing, from the whole server log."""
    sys.path.insert(0, str(C.K14.parent / 'lib'))
    PP = mod('h13_prefill_progress', C.K14.parent / 'lib/h13_prefill_progress.py')
    d = Path(R) / 'logs/E39/h5' / ('drill_' + did)
    nm = pf['landing']['named']
    a = PP.after_stop((d / 'sglang_active_X.log').read_text(errors='replace').splitlines(), nm['prompt_len'], nm['id'],
                      nm['start_ns'] / 1e9)
    return a['committed_prefix_tokens'], a['prefill_recomputed_tokens'], 'logs/E39/h5/drill_%s/sglang_active_X.log' % did


# the survivor extend rollback requeues a survivor rank's own mid-prompt request from token 0
RE_RANK = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) [^\]]*\] ')
RE_H1 = re.compile(r'\[E39_H1\] rolled back to epoch (\d+): extend steps \[([^\]]*)\], requeued \[[^\]]*\] \(mid-prompt (\S+?)\)')
RE_CHUNK = re.compile(r'Prefill batch, #new-seq: \d+, #new-token: (\d+), #cached-token: (\d+), .*#pending-token: (\d+)')
RE_SNAP = re.compile(r'\[DSV4_SURVIVOR_COPY\] host_adoption_snapshot commit_epoch=(\d+)')


def survivor_requeues(lines):
    """{rid: reading} of every '[E39_H1] ... requeued [...] (mid-prompt <rid>)' line of a data-parallel server log.
    A chunk line's epoch is the commit_epoch of the next host_adoption_snapshot line of its rank (the chunk logged before
    commit_epoch=E is epoch E, as the stopped rank's own spare line '[E39_RPV4] committed=N epoch=E' shows on the 9 Flash
    drills of verify/). The committed prefix ends at the last chunk of the rank before the requeue whose
    epoch is at most the rollback epoch. Each rolled-back extend step drops its in-flight chunk: its logged chunk line if
    one has that epoch, else (the step died before its Prefill batch line) min(the committed chunk's #new-token, the
    pending tokens). A chunk line after the committed one with no snapshot has no known epoch and fails the reading. The
    restart is the next chunk line of the rank, its prompt length is pending + new + cached.
    Line numbers count from 1 (grep -n). A reading that fails a check carries 'error' with the reason."""
    chunks, open_c, h1s = defaultdict(list), {}, []
    for n, line in enumerate(lines, 1):
        m = RE_RANK.match(line)
        if not m:
            continue
        rank, body = int(m[2]), line[m.end():]
        c = RE_CHUNK.search(body)
        if c:
            chunks[rank].append(dict(line=n, t=m[1], new=int(c[1]), cached=int(c[2]), pending=int(c[3]), epoch=None))
            open_c[rank] = chunks[rank][-1]
            continue
        s = RE_SNAP.search(body)
        if s and open_c.get(rank):
            open_c.pop(rank)['epoch'] = int(s[1])
            continue
        h = RE_H1.search(body)
        if h:
            h1s.append(dict(rank=rank, line=n, t=m[1], epoch=int(h[1]), rid=h[3], n_before=len(chunks[rank]),
                            steps={int(x) for x in h[2].replace(' ', '').split(',') if x}))
    out = {}
    for h in h1s:
        before, after = chunks[h['rank']][:h['n_before']], chunks[h['rank']][h['n_before']:]
        r = dict(rank=h['rank'], requeue_line=h['line'], requeue_t=h['t'], rollback_epoch=h['epoch'],
                 extend_steps=sorted(h['steps']))
        out[h['rid']] = r
        com = [c for c in before if c['epoch'] is not None and c['epoch'] <= h['epoch']]
        if not com or not after:
            r['error'] = 'no committed chunk line before the requeue' if not com else 'no restart chunk line after the requeue'
            continue
        c0, rs = com[-1], after[0]
        late = [c for c in before if c['line'] > c0['line']]
        unk = [c['line'] for c in late if c['epoch'] is None]
        if unk:
            r['error'] = 'the chunk line %d after the committed line %d has no host_adoption_snapshot, its epoch is unknown' % (
                unk[0], c0['line'])
            continue
        left, dropped, logged, unlogged = c0['pending'], 0, [], []
        for e in sorted(h['steps']):
            c = next((c for c in late if c['epoch'] == e), None)
            if c is None:  # the step died before its Prefill batch line: its chunk is the next one of the chain
                n = min(c0['new'], left)
                unlogged.append(e)
            elif c['pending'] != left - c['new']:  # a logged dropped chunk continues the committed chain of the request
                r['error'] = 'the dropped chunk at line %d does not continue the chain of line %d' % (c['line'], c0['line'])
                break
            else:
                n = c['new']
                logged.append(c)
            dropped, left = dropped + n, left - n
        if 'error' in r:
            continue
        prompt = rs['pending'] + rs['new'] + rs['cached']
        r.update(prompt=prompt, committed=prompt - c0['pending'], committed_line=c0['line'], committed_t=c0['t'],
                 dropped=dropped, dropped_lines=[c['line'] for c in logged], dropped_unlogged_steps=unlogged,
                 chunk=c0['new'], restart_line=rs['line'], restart_t=rs['t'], restart_cached=rs['cached'],
                 restart_pending=rs['pending'], never_ran_lines=[c['line'] for c in late if c not in logged])
        r['recomputed'] = max(0, r['committed'] + r['dropped'] - rs['cached'])
    return out


def long_min(R, rec):
    """(long_min_tokens, source text) of a Mendset mixed drill: the one value the mixed baseline cell files of the same
    cell (the drill queue head)
    carry, else (None, why)."""
    # the drill queues write 512K where the cell files write 512 (FL.AX512KH.MCMX against FL.AX512H.B4F)
    head = '.'.join(str(rec.get('queue') or '').split('.')[:2]).replace('512K', '512')
    fs = next((x for x in (sorted((Path(R) / h).glob('b4*/cells/%s.*.json' % head)) for h in ('logs/E39/h14', 'logs/E39/h13'))
               if x), []) if head.count('.') == 1 else []  # the cells first
    vals = {(C.read_json(f) or {}).get('long_min_tokens') for f in fs} - {None}
    if len(vals) != 1:
        return None, 'False for every survivor, the baseline cell files of %s give long_min_tokens %s' % (
            head or 'no queue', ' '.join(map(str, sorted(vals))) or 'none')
    v = vals.pop()
    return v, 'prompt at least long_min_tokens %d of the %d baseline cell files %s/b4*/cells/%s.*.json' % (
        v, len(fs), fs[0].parents[2].relative_to(Path(R)), head)


def add_survivors(R, rec, out):
    """every survivor request the E39_H1 rollback requeued gets its phase, committed prefix, recomputed tokens
    and TTFT from the drill's own files. The stopped rank's named request keeps its own values."""
    dd = rec['draw_dir']
    out['survivors'] = []
    try:
        rq = survivor_requeues((Path(R) / dd / 'sglang_active_X.log').read_bytes().decode(errors='replace').split('\n'))  # grep -n lines
    except OSError as e:
        out['errors'].append('the survivor requeue read failed: %r' % e)
        return
    ev = [json.loads(x) for x in (Path(R) / dd / 'background.jsonl').read_text().splitlines() if x.strip()] if (
        Path(R) / dd / 'background.jsonl').is_file() else []
    starts = {e['id']: e for e in ev if e.get('ev') == 'start'}
    ends = {e['id']: e for e in ev if e.get('ev') == 'end'}
    log = '%s/sglang_active_X.log' % dd
    lmin, lsrc = long_min(R, rec)
    for rid, s in sorted(rq.items()):
        q = next((x for x in out['requests'] if x['id'] == rid), None)
        if q is not None and q['kind'] == 'named long':
            continue  # the stopped rank's named request keeps its own values
        if q is None:  # a requeued request the per-request print does not list still counts
            en = ends.get(rid) or {}
            q = dict(id=rid, kind='background', long=False, phase=None, prompt=(starts.get(rid) or {}).get('prompt_len'),
                     tokens_at_stop=None, committed=None, restored=None, recomputed=None, ttft=en.get('ttft_s'),
                     pause=None, resumed=en.get('completion'), source='%s/background.jsonl' % dd, committed_source=None,
                     key=rid)
            out['requests'].append(q)
        bg_rank = (starts.get(rid) or {}).get('dp_rank')
        err = s.get('error') or (
            'the restart prompt length %s differs from the request prompt length %s' % (s['prompt'], q['prompt'])
            if q['prompt'] is not None and s['prompt'] != q['prompt'] else
            'the requeue rank DP%d differs from the background.jsonl dp_rank %s' % (s['rank'], bg_rank)
            if bg_rank is not None and bg_rank != s['rank'] else None)
        q['phase'] = 'prefill'
        # the long flag of the baseline rows of the cell: prompt at least the cell's long_min_tokens (b4mx_print.py)
        q['long'] = bool(lmin is not None and num(q['prompt']) and q['prompt'] >= lmin)
        if err:
            why = C.NA('the survivor rollback requeued this request at %s:%d, %s' % (log, s['requeue_line'], err))
            q.update(committed=why, recomputed=why, committed_source=why)
            out['errors'].append('survivor %s: %s' % (rid, err))
        else:
            q.update(committed=s['committed'], recomputed=s['recomputed'],
                     committed_source='%s:%d, the last committed chunk of DP%d before the stop (epoch at most %d, the '
                                      'rollback epoch of the E39_H1 requeue at :%d)' % (
                                          log, s['committed_line'], s['rank'], s['rollback_epoch'], s['requeue_line']))
            q['source'] = '%s, %s:%d restart with #cached-token: %d and #pending-token: %d, recomputed = committed %d ' \
                          'plus the dropped in-flight chunk %d (logged lines %s, extend steps %s with no Prefill batch ' \
                          'line, each min(the chunk %d, the pending tokens)) minus the cached %d, long flag %s' % (
                              q['source'] or dd, log, s['restart_line'], s['restart_cached'], s['restart_pending'],
                              s['committed'], s['dropped'], ' '.join(map(str, s['dropped_lines'])) or 'none',
                              ' '.join(map(str, s['dropped_unlogged_steps'])) or 'none', s['chunk'], s['restart_cached'],
                              lsrc)
        out['survivors'].append(dict(s, id=rid, ttft=q['ttft'], error=err))


def survivor_sum(md):
    """(note, recomputed tokens summed over every request of the draw or the NA text) of one Mendset mixed draw:
    the named request's own count plus every survivor request the E39_H1 rollback requeued."""
    sv = md.get('survivors') or []
    nx = next((q['recomputed'] for q in md['requests'] if q.get('kind') == 'named long'), None)
    parts = ['%s on DP%d recomputed %d (committed %d plus the dropped in-flight chunk %d), TTFT %s s' % (
        s['id'], s['rank'], s['recomputed'], s['committed'], s['dropped'], round(s['ttft'], 3) if num(s['ttft']) else
        C.NA('no client TTFT')) if not s['error'] else '%s: %s' % (s['id'], C.NA(s['error'])) for s in sv]
    note = 'survivor requests requeued from token 0 by the survivor extend rollback: %s' % (
        ', '.join(parts) if parts else 'none (no E39_H1 mid-prompt requeue in sglang_active_X.log)')
    if not num(nx):
        return note, C.NA('the named request has no recomputed count, so the sum over the requests cannot be made')
    if any(s['error'] for s in sv):
        return note, C.NA('a survivor requeue reading failed a check (%s)' % ', '.join(s['error'] for s in sv if s['error']))
    return note, nx + sum(s['recomputed'] for s in sv)


def mixed_draw(R, rec, sr):
    """Per-request rows and the stall summary of one mixed draw (mixed_stall.py and the arm's per-request print)."""
    ms = mod('mixed_stall', STALL)
    d = Path(R) / rec['draw_dir']
    out = {'requests': [], 'stall': {}, 'long_ttft': None, 'errors': []}
    try:
        rows, meta = (ms.mendset if rec['kind'] == 'drill' else ms.baseline)(d)
        out['stall'] = {r['stream']: r for r in rows}
        out['long_ttft'] = meta.get('long_client_ttft_s')
        out['stall_source'] = '%s %s (%s)' % (rel(STALL), rec['draw_dir'], meta.get('ttft_source'))
    except Exception as e:  # a draw folder the tool cannot read prints the reason, never stops the package
        out['errors'].append('mixed_stall.py failed: %r' % e)
    if rec['kind'] == 'drill':
        pf = (sr or {}).get('prefill_stop_h13') or {}
        src = rel(rec['score']['path']) + ' prefill_stop_h13' if pf else None
        for q in pf.get('requests', []):
            c, x, csrc = q.get('committed_prefix_tokens'), q.get('prefill_recomputed_tokens'), src
            if q.get('kind') == 'named long' and c is None and pf.get('landing', {}).get('named'):
                try:
                    c, x, csrc = committed_from_log(R, rec['draw_id'], pf)
                    csrc += ' (from the log)'
                except (OSError, KeyError, TypeError) as e:
                    out['errors'].append('the log recompute failed: %r' % e)
            key = int(q['id'].rsplit(' ', 1)[1]) if q.get('kind') == 'pinned' else q.get('id')
            out['requests'].append(dict(id=q.get('id'), kind=q.get('kind'), long=q.get('kind') == 'named long',
                                        phase=q.get('phase_at_stop'), prompt=q.get('prompt_len'),
                                        tokens_at_stop=q.get('tokens_at_stop'), committed=c, restored=None, recomputed=x,
                                        ttft=q.get('client_ttft_s'), pause=q.get('pause_s'), resumed=q.get('completion') or q.get('done'),
                                        source=csrc, committed_source=csrc, key=key))
        add_survivors(R, rec, out)
    else:
        mr = C.read_json(d / 'mixed_readings.json')
        src = rec['draw_dir'] + '/mixed_readings.json'
        if not mr:
            try:
                mr, src = mod('b4mx_print', C.K14.parent / 'lib/b4mx_print.py').main(str(d)), \
                    'harness/score/lib/b4mx_print.py ' + rec['draw_dir']
            except Exception as e:  # the print cannot read the folder: the reason is printed
                out['errors'].append('b4mx_print.py failed: %r' % e)
                mr = {}
        for q in mr.get('requests', []):
            out['requests'].append(dict(id='s%s' % q.get('stream'), kind=q.get('kind'), long=bool(q.get('long')),
                                        phase=q.get('phase_at_stop'), prompt=q.get('prompt_tokens'),
                                        tokens_at_stop=q.get('tokens_on_active'), committed=q.get('committed_at_stop'),
                                        restored=q.get('tokens_restored'), recomputed=q.get('tokens_recomputed'),
                                        ttft=q.get('client_ttft_s'), pause=q.get('pause_s'), resumed=q.get('resumed'),
                                        source=src, committed_source=q.get('committed_source'), key=q.get('stream')))
        # the long TTFT is the stream the stop targeted (mixed_fire.json), mixed_stall.baseline() takes the first long one
        ns = (C.read_json(d / 'mixed_fire.json') or {}).get('stream')
        nq = next((q for q in out['requests'] if ns is not None and q['key'] == ns), None)
        if nq is not None and nq['long'] and nq['phase'] == 'prefill' and num(nq['ttft']):
            out['long_ttft'] = nq['ttft']
            why = 'the long TTFT of stream %d, the stream mixed_fire.json names, from %s' % (ns, src)
        else:
            why = 'the long TTFT of the first long prefill request in stream order (mixed_stall.baseline), %s' % (
                'mixed_fire.json names no stream' if ns is None else
                'the stream %s mixed_fire.json names is not a long request in prefill with a client TTFT' % ns)
        out['stall_source'] = '%s, %s' % (out.get('stall_source') or 'mixed_stall.py gave no rows', why)
    s256 =[r['stop_to_256th_token_s'] for r in out['stall'].values()]
    out['s256'] = [v for v in s256 if num(v)]
    out['s256_missing'] = len(s256) - len(out['s256'])
    return out


_TW = {}


def twin_ttft(R, t):
    if t['draw_id'] not in _TW:
        m = str(t.get('twin_matched_draw') or '')
        md = Path(R) / 'logs/E39/h5' / ('drill_' + m)
        if not t.get('draw_dir') or not m or m.startswith('NA (') or not md.is_dir():
            _TW[t['draw_id']] = (None, 'the twin %s has no draw folder or no matched mixed drill (%s)' % (t['draw_id'], m or 'none'))
        else:
            wait_ok()
            p = subprocess.run(['nice', '-n', '19', 'timeout', '600', str(C.PY), '-B', str(TWIN_READ), str(Path(R) / t['draw_dir']),
                                str(md)], capture_output=True, text=True)
            try:
                v = json.loads(p.stdout).get('long_client_ttft_s')
            except ValueError:
                v = None
            _TW[t['draw_id']] = ((v, '%s %s %s long_client_ttft_s' % (rel(TWIN_READ), t['draw_dir'], rel(md))) if num(v) else (
                None, 'twin_read.py gave no long-request TTFT for the twin %s (rc %s, %s)' % (
                    t['draw_id'], p.returncode, p.stderr.strip()[-200:] or 'no stderr')))
    return _TW[t['draw_id']]


def twin_ref(R, index, cell, ctx):
    """(median long TTFT of the first 5 counted twins of the mixed cell, source) or (None, NA text)."""
    tw = sorted(twins_of(index, cell, ctx), key=C.chrono_key)[:5]
    if not tw:
        return None, C.NA(NA_NOT_TWIN_CELL)
    got = [twin_ttft(R, t) for t in tw]
    tv = [v for v, _ in got if num(v)]
    if not tv:
        return None, C.NA(clean(', '.join(x for _, x in got)))
    return statistics.median(tv), 'twin long TTFT %s s, the median of %d twin(s): %s' % (
        round(statistics.median(tv), 3), len(tv), ', '.join(x for v, x in got if num(v)))


def peer_check(R, rec):
    """The tier peer check of one B4F draw, re-pointed (peers_h14.py: the lane nodes from the node map
    and placement.json, the addresses from DNS, the receiver bind checked), (output line, rc, source) or the NA reason."""
    if rec.get('status') == 'not finished':
        return C.NA('the draw has not finished, a post-draw check needs its end'), None, None
    if rec.get('kind') != 'b4':
        return C.NA('not a B4-kind draw folder'), None, None
    out = C.W / 'out/peers'
    wait_ok()
    p = subprocess.run(['nice', '-n', '19', 'timeout', '600', str(C.PY), '-I', '-B', str(PEERS), '--repo', str(R), '--draw',
                        rec['draw_id'], '--out', str(out)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    j = C.read_json(out / ('peers_%s.json' % rec['draw_id']))
    if p.returncode == 2 or not j:
        last = (p.stdout.strip().splitlines() or ['no output, stderr: %s' % p.stderr.strip()[-200:]])[-1]
        return C.NA('peers_h14.py refused (rc %s): %s' % (p.returncode, clean(last))), None, rel(out)
    line = '%s, receiver %s bind %s %s' % (j['peer_check_line'], j['receiver_host'], j['receiver_bind'],
                                           'ok' if j['receiver_bind_ok'] else 'FOREIGN')
    return clean(line), p.returncode, rel(out / ('peers_%s.json' % rec['draw_id']))


_X = {}


def mix14():
    """mixed_h14.py, imported once."""
    if 'm' not in _X:
        sys.path.insert(0, str(C.K14))
        import mixed_h14 as X  # noqa: E402
        _X['m'] = X
    return _X['m']


def receiver_state(R, rec):
    c = C.read_json(Path(R) / rec['draw_dir'] / 'cell.json') if rec.get('draw_dir') else None
    v = (c or {}).get('receiver_load')
    return ('busy (cell.json receiver_load %s)' % v) if v else 'idle (cell.json names no receiver load)'



KP_NOT_RUN = {'standard': 'no counted keep-prefix draw of this row yet (the keep-prefix rows on the k1 builds)',
              'mixed': 'no keep-prefix row of the mixed case (the keep-prefix rows stop in decode, the standard case)'}


def arm_columns(R, index, recs, arm, h12cols, sc):
    """The <arm>_ columns of one table row from the counted draws of the arm, and the row-reason note."""
    rs5 = sorted(recs, key=C.chrono_key)[:5]
    extra = [r['draw_id'] for r in sorted(recs, key=C.chrono_key)[5:]]
    srows = {r['draw_id']: sc(r) for r in rs5}
    pz = {r['draw_id']: pause_of(r, srows[r['draw_id']]) for r in rs5}
    ok = [r for r in rs5 if r.get('verdict') in OKV and pz[r['draw_id']][0] is not None]
    shown = ok or ([r for r in rs5] if all(r.get('verdict') in OKV for r in rs5) else rs5[:1])
    if ok:
        ps = [pz[r['draw_id']][0] for r in ok]
        pause = round(statistics.median(ps), 3)
        note = '%d of %d recovered with a pause%s' % (len(ok), len(rs5), ', range %s to %s' % (min(ps), max(ps)) if len(ps) > 1 else '')
    else:
        pause = pz[rs5[0]['draw_id']][1]
        note = '%s (%s, %s)' % (rs5[0].get('verdict'), rs5[0]['draw_id'], pause)
    out = {'%s_pause_s' % arm: pause, '%s_verdict' % arm: str(shown[0].get('verdict')) + ''.join(
        ' (%s %s)' % (r['draw_id'], r['verdict_reread']) for r in shown if r.get('verdict_reread')),
           '%s_draw_id' % arm: ' '.join(r['draw_id'] for r in shown)}
    grids = [grid_row(r, srows[r['draw_id']], R) for r in shown]
    smet = mod('table_h12', C.K14.parent / 'lib/table_h12.py')
    sms = [smet.smet(srows[r['draw_id']]) if srows[r['draw_id']] else {} for r in shown]
    pre = 'B4_' if arm == 'B4F' else 'Mendset_' if arm in C.KP_ARMS else arm + '_'
    for c in h12cols:
        if not c.startswith(pre) or c[len(pre):] in ('pause_s', 'verdict', 'draw_id'):
            continue
        f = c[len(pre):]
        src = sms if f in smet.SMET else grids
        got = [x.get(f, '') for x in src]
        if arm == 'B4F' and f == 'tokens_restored':  # a mixed B4F score row has none: the driver's hicache_readings.json
            got = [g if g not in ('', None) else hicache(R, r).get(f, '') for g, r in zip(got, shown)]
        out['%s_%s' % (arm, f)] = per_draw(got)
    if arm in C.MC_ARMS:
        out['%s_arm' % arm] = str((srows[shown[0]['draw_id']] or {}).get('arm') or 'M-C')
    # a mixed baseline draw names its stop in mixed_readings.json selector, never the standard stop
    out['%s_stop' % arm] = per_draw([r.get('stop_at') or (r.get('mixed') or {}).get('selector') or (
        'the standard stop (decode)' if r.get('case') == 'standard' else C.NA('the draw records no stop selector'))
        for r in shown])
    out['%s_pin_srt' % arm] = ' '.join(sorted({str(r.get('pin_srt')) for r in shown}))
    out['%s_hold' % arm] = '14'
    out['%s_source' % arm] = ' '.join(sorted({rel((r.get('score') or {}).get('path') or r.get('source')) for r in shown}))
    X = mix14()
    out['%s_stop_kind' % arm] = per_draw([r.get('case') for r in shown])
    out['%s_idle_ttft_s' % arm] = per_draw([X.idle(Path(R) / r['draw_dir'], r['kind']) if r.get('draw_dir') else
                                            C.NA('no draw folder') for r in shown])
    if arm in C.MC_ARMS:
        out['%s_flags' % arm] = per_draw([X.flags(R, r['kind'], Path(R) / r['draw_dir'], srows[r['draw_id']])['flags_text']
                                         if r.get('draw_dir') and r.get('kind') == 'drill' else C.NA('not a drill folder')
                                         for r in shown])
    if arm == 'B4F':
        out['B4F_receiver_state'] = per_draw([receiver_state(R, r) for r in shown])
    notes = ['%s counted draws: %s' % (arm, note)]
    if extra:
        notes.append('%s extra draws after the first 5, not counted: %s' % (arm, ' '.join(extra)))
    for r in rs5:
        if r.get('verdict_reread'):
            notes.append('%s %s: %s' % (arm, r['draw_id'], r['verdict_reread']))
        if C.LABELS.get(r['draw_id']):
            notes.append('%s %s: %s' % (arm, r['draw_id'], C.LABELS[r['draw_id']]))
    return out, notes, rs5


def blank_reason(arm, f, hold):
    """The NA reason of a table cell the source leaves blank."""
    if f.startswith('nofault_'):
        return C.NA('the fault rows carry no no-fault pair in the follow-up campaign, item 8 prints the cost of protection' if hold == '14'
                    else 'the earlier-campaign table prints no no-fault pair for this arm')
    if arm in C.MC_ARMS + ('B4', 'RB') and f in ('tier_bytes', 'tier_medium', 'tier_read_s', 'copy_complete_at_stop',
                                                'tokens_restored'):
        return C.NA('%s has no KV tier, the scorer prints this field for the tier arms B4K and B4F only' % arm)
    return C.NA('the score row of the counted draw has no value for this field' if hold == '14'
                else 'the earlier-campaign table prints no value for this field')


def arm_reused(R, recs, arm, h12cols, row_key):
    """the <arm>_ columns copied from the table row of the same model, dataset, load, context and case,
    whose arm draw ids are the reused draws, as that table prints them, with the reuse hold label."""
    ids = {r['draw_id'] for r in recs}
    mdl, ds, ctx, load, case = row_key
    hit = next((x for x in prev_rows(R) if (x['model'], x['dataset'], x['load'], x['context'], x['stop']) == row_key and
                set(x.get('%s_draw_id' % arm, '').split()) == ids), None)
    if not hit:
        return {'%s_pause_s' % arm: C.NA('no main-campaign table row carries the reused draws %s' % ' '.join(sorted(ids)))}, [
            '%s reused from the main campaign: no main-campaign table row carries the draws' % arm], recs
    out = {c: hit[c] for c in prev_columns(R) if c.startswith(arm + '_') or (arm == 'Mendset' and c == 'Mendset_arm')}
    holds = sorted({r.get('hold') for r in recs})
    out['%s_hold' % arm] = ' and '.join(holds)
    out['%s_source' % arm] = '%s (row %s), %s' % (PREV_TABLE, ' '.join(row_key), hit.get('%s_source' % arm))
    notes = ['%s %s (no counted follow-up draw): draws %s, copied from the main-campaign table as printed' % (
        arm, ' and '.join(holds), ' '.join(sorted(ids)))]
    notes += ['main-campaign table: ' + x for x in hit['row_reason'].split('. ') if x.startswith(arm + ' ')]
    return out, notes, recs


def mixed_columns(R, index, recs, arm, cell, ctx, mixcache, sc):
    """The four mixed-case columns of one arm from its counted mixed draws."""
    rs5 = sorted(recs, key=C.chrono_key)[:5]
    md = {r['draw_id']: mixcache(r) for r in rs5}
    s_max = [(r, max(md[r['draw_id']]['s256'])) for r in rs5 if md[r['draw_id']]['s256']]
    s_med = [(r, statistics.median(md[r['draw_id']]['s256'])) for r in rs5 if md[r['draw_id']]['s256']]
    ttft = [(r, md[r['draw_id']]['long_ttft']) for r in rs5 if num(md[r['draw_id']]['long_ttft'])]
    out = {}
    na_s = C.NA('no decoding request of the counted draws reached its 256th token after the stop in streams.json')
    out['%s_stop_to_256th_max_over_decoding_s' % arm] = agg(s_max) if s_max else na_s
    out['%s_stop_to_256th_median_over_decoding_s' % arm] = agg(s_med) if s_med else na_s
    out['%s_long_ttft_s' % arm] = agg(ttft) if ttft else C.NA('no long request with a client TTFT in the counted draws')
    ref, tsrc = twin_ref(R, index, cell, ctx)
    if ref is None:
        out['%s_long_ttft_minus_twin_s' % arm] = tsrc
    else:
        out['%s_long_ttft_minus_twin_s' % arm] = agg([(r, v - ref) for r, v in ttft]) if ttft else C.NA(
            'no long request with a client TTFT in the counted draws')
    X = mix14()
    tw = sorted(twins_of(index, cell, ctx), key=C.chrono_key)
    tdir = Path(R) / tw[0]['draw_dir'] if tw and tw[0].get('draw_dir') else None
    rd = {}
    for r in rs5:
        try:
            rd[r['draw_id']] = X.readings(Path(R), r['draw_id'], tdir, sc(r))
        except Exception as e:  # a reader that cannot read the folder prints the reason, never stops the package
            rd[r['draw_id']] = {'error': 'mixed_h14.py failed: %r' % e}
    for f in ('minus_twin_long_ttft_s', 'minus_twin_stopped_i256_s', 'minus_twin_survivor_i256_s', 'survivors_n'):
        vals = [(r, rd[r['draw_id']].get(f)) for r in rs5]
        nums = [(r, v) for r, v in vals if num(v)]
        out['%s_%s' % (arm, f)] = agg(nums, unit='s' if f.endswith('_s') else '') if nums and len(nums) == len(vals) else \
            per_draw([v if v is not None else C.NA(rd[r['draw_id']].get('error') or 'no value') for r, v in vals])
    out['%s_twin_id' % arm] = per_draw([rd[r['draw_id']].get('twin_id') or C.NA('no twin read') for r in rs5])
    for f, k in (('survivor_tokens_kept', 'kept'), ('survivor_tokens_recomputed', 'recomputed')):
        per = []
        for r in rs5:
            sv = rd[r['draw_id']].get('survivors')
            if sv is None:
                per.append((r, C.NA(rd[r['draw_id']].get('error') or 'no survivor reading')))
            elif all(num(s.get(k)) for s in sv):
                per.append((r, sum(s[k] for s in sv)))
            else:
                bad = [str(s.get(k)) for s in sv if not num(s.get(k))]
                per.append((r, ('missing (reason: %s)' if all(b.startswith('missing') for b in bad) else 'NA (reason: %s)') % (
                    'a survivor of %s has no %s count (%s)' % (r['draw_id'], k, '; '.join(bad)))))
        nums = [(r, v) for r, v in per if num(v)]
        out['%s_%s' % (arm, f)] = agg(nums, unit='', nd=0) if len(nums) == len(per) and nums else per_draw([v for _, v in per])
    errs = sorted({e for r in rs5 for e in md[r['draw_id']]['errors']})
    miss = sum(md[r['draw_id']]['s256_missing'] for r in rs5)
    notes = ['%s mixed: %s' % (arm, ', '.join(errs))] if errs else []
    if ref is not None:
        notes.append('%s mixed: %s' % (arm, tsrc))
    if miss:
        notes.append('%s mixed: %d decoding request(s) never reached the 256th token after the stop' % (arm, miss))
    for r in rs5:
        if r.get('kind') == 'drill':
            note, tot = survivor_sum(md[r['draw_id']])
            notes.append('%s mixed %s: %s, tokens recomputed summed over every request %s. %s_tokens_recomputed is the '
                         'scorer upper bound over every Prefill batch line after the stop, survivors included' % (
                             arm, r['draw_id'], note, tot, arm))
    return out, notes


def twins_of(index, cell, ctx):
    """The counted TWMX twins of a mixed cell (index case 'twin')."""
    import index as I
    return [t for t in I.twins(index).get(cell.split('.')[0], []) if t.get('cell_key') == cell and t.get('context') == ctx
            and t.get('case') == 'twin']


def build_table(R, index, mixcache, sc):
    cols = table_columns(R)
    h12cols = h12_columns(R)
    by = defaultdict(list)
    for r in index:
        if r.get('record') in ('draw', 'reuse') and r.get('status') == 'counted':
            by[(r.get('cell_key'), r.get('context'), r.get('case'), r.get('arm'), r['record'])].append(r)
    gaps = {(r['cell_key'], r['context'], r['case'], r['arm']): r for r in index if r.get('record') == 'gap'}
    rows, values = [], []
    for cell, ctx, case in C.TABLE_ROWS:
        mc, dc, lc = cell.split('.')
        mdl, ds, load = C.MODELS[mc], C.DATASETS[dc], C.LOADS[lc]
        row = {'model': mdl, 'dataset': ds, 'load': load, 'band': ctx, 'context': ctx, 'stop': case}
        notes, filled, pend = [], 0, []
        for arm in C.ARMS + C.KP_ARMS[:1]:
            h13 = by.get((cell, ctx, case, arm, 'draw'), [])
            reuse = by.get((cell, ctx, case, arm, 'reuse'), [])
            label = None
            rcomp = [r for r in reuse if r.get('reused_from') == 'h13_index']
            if h13 or rcomp:
                got, nt, counted = arm_columns(R, index, h13 or rcomp, arm, h12cols, sc)
                if not h13:
                    got['%s_hold' % arm] = '13 reused'
                    nt = [x.replace('%s counted draws: ' % arm, '%s main-campaign draws reused (no counted follow-up draw, the main-campaign table has no '
                                    '%s %s row, computed from the score of record: the main-campaign score, else the kit score of a draw the main campaign '
                                    'never scored, the path is in %s_source): ' % (arm, ctx, case, arm))
                          for x in nt]
            elif reuse:
                got, nt, counted = arm_reused(R, reuse, arm, h12cols, (mdl, ds, load, ctx, case))
                got['%s_stop_kind' % arm] = case
                got.update({'%s_%s' % (arm, f): C.NA('a reused arm (%s), the main-campaign table has no such column' % got.get(
                    '%s_hold' % arm)) for f in ('idle_ttft_s',) + H14MIX})
                if arm == 'Mendset':
                    got['Mendset_flags'] = C.NA('a reused arm, the main-campaign table has no flags column')
                if arm == 'B4F':
                    got['B4F_receiver_state'] = 'idle (a main-campaign B4F row, the busy receiver is new in the follow-up campaign)'
            else:
                g = gaps.get((cell, ctx, case, arm)) or ({'reason': C.NA(KP_NOT_RUN[case]), 'source': 'out/index.json (no counted draw of this arm)'} if arm in C.KP_ARMS else {})
                fb = (g.get('fallback_standard') or {})
                std = [x for x in index if x.get('draw_id') in fb.get('draw_ids', []) and x.get('record') in ('draw', 'reuse')]
                if fb and std:  # the mixed RB row has not run, its standard-stop value is printed with the label
                    label = fb['label']
                    std_h13 = [x for x in std if x['record'] == 'draw']
                    got, nt, counted = (arm_columns(R, index, std_h13, arm, h12cols, sc) if std_h13 else
                                        arm_reused(R, std, arm, h12cols, (mdl, ds, load, ctx, 'standard')))
                    got['%s_verdict' % arm] = '%s (%s)' % (got.get('%s_verdict' % arm), label)
                    got['%s_pause_s' % arm] = '%s (%s)' % (got.get('%s_pause_s' % arm), label)
                    nt = ['%s: the mixed row has not run (%s). The standard-stop value is printed, labelled "%s"' % (
                        arm, g.get('reason'), label)] + nt
                else:
                    got = {'%s_pause_s' % arm: g.get('reason') or C.NA('no counted draw and no gap record'),
                           '%s_verdict' % arm: 'not run', '%s_draw_id' % arm: 'none', '%s_build' % arm: 'none',
                           '%s_pin_srt' % arm: 'none', '%s_hold' % arm: '14',
                           '%s_source' % arm: g.get('source') or 'no gap record in the index',
                           '%s_stop_kind' % arm: 'not run'}
                    nt, counted = ['%s: not run, %s' % (arm, g.get('reason'))], []
            row.update(got)
            notes += nt
            filled += bool(counted) and str(got.get('%s_verdict' % arm)).split(' ')[0] in OKV and not label and arm in C.ARMS
            if case == 'mixed':
                if counted and not label and (h13 or rcomp):
                    mx, mn = mixed_columns(R, index, counted, arm, cell, ctx, mixcache, sc)
                    row.update(mx)
                    notes += mn
                elif counted and not label:  # a reused mixed arm: its mixed columns are copied from the table
                    pass
                else:
                    why = ('the mixed %s row has not run, the standard stop printed in its place has no long request '
                           'mid-prefill' % arm) if label else 'the mixed %s row has not run' % arm
                    row.update({'%s_%s' % (arm, f): C.NA(why) for f in MIXCOLS + H14MIX})
            else:
                row.update({'%s_%s' % (arm, f): C.NA('a standard-stop row, the mixed-case columns apply to the mixed rows')
                            for f in MIXCOLS + H14MIX})
            pend.append((arm, counted, label))
        row['row_status'] = 'done' if filled == len(C.ARMS) else 'not run' if all(
            row.get('%s_verdict' % a) == 'not run' for a in C.ARMS) else 'partial'
        row['row_reason'] = clean('. '.join(notes))
        for c in cols:  # a value that cannot exist prints its reason, never a blank
            v = row.get(c)
            if v is None or v == '' or v == 'empty':
                a = c.split('_')[0]
                row[c] = (C.NA('not run, the reason is in %s_pause_s' % a) if row.get('%s_verdict' % a) == 'not run' else
                          blank_reason(a, c[len(a) + 1:], row.get('%s_hold' % a)))
            elif 'empty' in str(v).split(' and '):
                row[c] = ' and '.join(x if x != 'empty' else C.NA('no value in this draw') for x in str(v).split(' and '))
            row[c] = clean(row[c])
        rows.append(row)
        for arm, counted, label in pend:
            for f in ('pause_s', 'verdict', 'draw_id', 'digest_gate', 'pause_n_min_max', 'context_at_stop',
                      'tokens_restored', 'tokens_recomputed', 'lost_requests') + MIXCOLS:
                k = '%s_%s' % (arm, f)
                values.append(C.value('h14.table.%s.%s.%s.%s.%s' % (cell, ctx, case, arm, f), row[k],
                                      's' if f.endswith('_s') else 'tokens' if f.startswith(('tokens', 'context')) else '',
                                      counted, 'results/e39_h14_table.csv, %s' % row['%s_source' % arm],
                                      'table.py: first 5 counted in time order, pause_s of record,'
                                      ' mixed rows by mixed_stall.py, the baseline long TTFT of the stream'
                                      ' mixed_fire.json names, else the first long one', label or '', hold=row['%s_hold' % arm]))
    return {'columns': cols, 'rows': rows}, values



KL_COLS = ['model', 'dataset', 'load', 'context', 'case', 'arm', 'hold', 'n_counted', 'draw_ids', 'extra_ids', 'build',
           'pin_srt', 'tokens_restored', 'tokens_recomputed', 'tokens_recomputed_rule', 'requests_lost', 'context_at_stop',
           'per_draw', 'source', 'basis']
MR_COLS = ['model', 'dataset', 'load', 'context', 'arm', 'draw_id', 'hold', 'build', 'pin_srt', 'draw_verdict', 'request',
           'kind', 'long', 'phase_at_stop', 'prompt_tokens', 'tokens_at_stop', 'committed_at_stop', 'tokens_restored',
           'tokens_recomputed', 'ttft_s', 'pause_s', 'stop_to_256th_token_s', 'resumed', 'ttft_minus_twin_s',
           'committed_source', 'source', 'basis']


def kl_field(R, rs, sc, f):
    pairs = [(r, (sc(r) or {}).get(f)) for r in rs]
    if f == 'tokens_restored':  # a mixed B4F score row has none: the driver's hicache_readings.json (0 is a value)
        pairs = [(r, v if num(v) or r.get('arm') != 'B4F' else hicache(R, r).get(f)) for r, v in pairs]
    nums = [(r, v) for r, v in pairs if num(v)]
    if nums:
        return agg(nums, unit='', nd=3)
    v = pairs[0][1] if pairs else None
    if v is None and f == 'tokens_restored' and rs and rs[0].get('arm') in C.MC_ARMS + ('B4', 'RB'):
        return blank_reason(rs[0]['arm'], f, rs[0].get('hold'))
    return C.NA('the score row has no %s field' % f if v is None else clean(v))


def build_kept_lost(R, index, sc, mixcache=None):
    groups = defaultdict(list)
    for r in index:
        if r.get('record') in ('draw', 'reuse') and r.get('status') == 'counted' and r.get('case') in FAULT_CASES and (
                C.in_table(r.get('cell_key'), r.get('context'), r.get('case')) or (
                r.get('cell_key') in C.CELLS8 and r.get('case') != 'standard')):
            groups[(r['cell_key'], r['context'], r['case'], r['arm'], r['record'])].append(r)
    keys = {k[:4] for k in groups} | {(c, x, k, a) for c, x, k in C.TABLE_ROWS for a in C.ARMS}
    order = {k: i for i, k in enumerate(C.TABLE_ROWS)}
    rows, values = [], []
    gaps = {(r['cell_key'], r['context'], r['case'], r['arm']): r for r in index if r.get('record') == 'gap'}
    for cell, ctx, case, arm in sorted(keys, key=lambda k: (order.get(k[:3], 99), k, (C.ARMS + C.KP_ARMS).index(k[3]))):
        mc, dc, lc = cell.split('.')
        rs = groups.get((cell, ctx, case, arm, 'draw')) or groups.get((cell, ctx, case, arm, 'reuse')) or []
        base = {'model': C.MODELS[mc], 'dataset': C.DATASETS[dc], 'load': C.LOADS[lc], 'context': ctx, 'case': case, 'arm': arm}
        if not rs:
            g = gaps.get((cell, ctx, case, arm)) or {}
            why = g.get('reason') or C.NA('no counted draw')
            rows.append(dict({c: why for c in KL_COLS}, **base, hold='14', n_counted=0, draw_ids='none',
                             extra_ids='none', build='none', pin_srt='none', source=g.get('source') or 'no gap record in the index',
                             basis='index gap record: no counted main-campaign draw and no earlier-campaign draw to reuse'))
            for f in ('tokens_restored', 'tokens_recomputed', 'requests_lost', 'context_at_stop'):
                values.append(C.value('h14.kept_lost.%s.%s.%s.%s.%s' % (cell, ctx, case, arm, f), why,
                                      'requests' if f == 'requests_lost' else 'tokens', [], rows[-1]['source'], rows[-1]['basis']))
            continue
        allr = sorted(rs, key=C.chrono_key)
        r5 = allr[:5]
        rows.append(dict(
            base, hold=r5[0]['hold'], n_counted=len(r5), draw_ids=' '.join(r['draw_id'] for r in r5),
            extra_ids=' '.join(r['draw_id'] for r in allr[5:]) or C.NA('no draw after the first 5'),
            build=' '.join(sorted({str(r.get('build')) for r in r5})), pin_srt=' '.join(sorted({str(r.get('pin_srt')) for r in r5})),
            tokens_restored=kl_field(R, r5, sc, 'tokens_restored'), tokens_recomputed=kl_field(R, r5, sc, 'tokens_recomputed'),
            tokens_recomputed_rule=clean(next((sc(r).get('tokens_recomputed_rule') for r in r5 if (sc(r) or {}).get(
                'tokens_recomputed_rule')), C.NA('the score rows print no rule, the count is the scorer value'))),
            requests_lost=kl_field(R, r5, sc, 'lost_requests'), context_at_stop=kl_field(R, r5, sc, 'context_at_stop'),
            per_draw=clean('. '.join('%s: restored %s, recomputed %s, lost %s, context %s' % (
                r['draw_id'], *((sc(r) or {}).get(f, 'none') for f in ('tokens_restored', 'tokens_recomputed', 'lost_requests',
                                                                        'context_at_stop'))) for r in r5) + ''.join(
                '. %s recomputed summed over every request of the instance %s, %s' % (r['draw_id'], *survivor_sum(mixcache(r))[::-1])
                for r in r5 if mixcache and r.get('case') == 'mixed' and r.get('kind') == 'drill')),
            source=' '.join(sorted({rel((r.get('score') or {}).get('path') or '') for r in r5} | {
                '%s/hicache_readings.json' % r['draw_dir'] for r in r5 if arm == 'B4F' and hicache(R, r)})),
            basis='table.py: first 5 counted in time order, the score row fields, the median when every draw has a number'))
        for f in ('tokens_restored', 'tokens_recomputed', 'requests_lost', 'context_at_stop'):
            values.append(C.value('h14.kept_lost.%s.%s.%s.%s.%s' % (cell, ctx, case, arm, f), rows[-1][f],
                                  'requests' if f == 'requests_lost' else 'tokens', r5, rows[-1]['source'], rows[-1]['basis']))
    return {'columns': KL_COLS, 'rows': [{k: clean(v) for k, v in r.items()} for r in rows]}, values


def build_mixed_requests(R, index, mixcache, sc):
    rows, values = [], []
    mixed = [r for r in index if r.get('record') == 'draw' and r.get('case') == 'mixed' and r.get('status') == 'counted']
    for r in sorted(mixed, key=lambda r: (r['cell_key'], r['context'], C.ARMS.index(r['arm']) if r['arm'] in C.ARMS else 9,
                                          C.chrono_key(r))):
        md = mixcache(r)
        mc, dc, lc = r['cell_key'].split('.')
        ref, tsrc = twin_ref(R, index, r['cell_key'], r['context'])
        for q in md['requests'] or [{}]:
            st = md['stall'].get(q.get('key')) or {}
            if not q:
                q = {'id': C.NA('no per-request print: %s' % ', '.join(md['errors']))}
            if q.get('long') and q.get('phase') == 'prefill':
                d = (round(q['ttft'] - ref, 3) if ref is not None and num(q.get('ttft')) else
                     tsrc if ref is None else C.NA('the long request has no client TTFT'))
            else:
                d = C.NA('only the long request mid-prefill at the stop compares with the twin')
            phase = q.get('phase')
            row = dict(model=C.MODELS[mc], dataset=C.DATASETS[dc], load=C.LOADS[lc], context=r['context'], arm=r['arm'],
                       draw_id=r['draw_id'], hold=r['hold'], build=r.get('build'), pin_srt=r.get('pin_srt'),
                       draw_verdict=r.get('verdict'), request=q.get('id'), kind=q.get('kind'), long=q.get('long'),
                       phase_at_stop=phase, prompt_tokens=q.get('prompt'), tokens_at_stop=q.get('tokens_at_stop'),
                       committed_at_stop=q.get('committed'), tokens_restored=q.get('restored'),
                       tokens_recomputed=q.get('recomputed'), ttft_s=q.get('ttft'), pause_s=q.get('pause'),
                       stop_to_256th_token_s=st.get('stop_to_256th_token_s') if st else None, resumed=q.get('resumed'),
                       ttft_minus_twin_s=d, committed_source=q.get('committed_source'),
                       source='%s, %s%s' % (q.get('source') or r.get('draw_dir'), md.get('stall_source') or 'mixed_stall.py gave no rows',
                                            ', ' + tsrc if ref is not None else ''),
                       basis='table.py: the arm per-request print (score_h13pf.py for Mendset, mixed_readings.json or '
                             'b4mx_print.py for the baselines), stall from mixed_stall.py, the log recompute for a null landing')
            na = {'prompt_tokens': 'the per-request print has no prompt length for this request',
                  'tokens_at_stop': 'the per-request print has no token count at the stop for this request',
                  'committed_at_stop': ('score_h13pf.py prints tokens at the stop, not the committed length, for a decode '
                                        'request (its KV is rebuilt from parity)' if r['arm'] == 'Mendset' and phase == 'decode'
                                        else 'no committed length in the per-request print'),
                  'tokens_restored': ('score_h13pf.py prints no per-request restored count' if r['arm'] == 'Mendset'
                                      else 'no tier reading for this request'),
                  'tokens_recomputed': ('score_h13pf.py prints the recomputed count for the long request only'
                                        if r['arm'] == 'Mendset' else 'no recompute reading for this request'),
                  'ttft_s': 'a request in decode at the stop has no TTFT after it' if phase == 'decode' else 'no client TTFT',
                  'pause_s': 'a request in prefill at the stop has no token gap' if phase == 'prefill' else 'no pause',
                  'stop_to_256th_token_s': ('a request in prefill at the stop is not a decoding request' if phase == 'prefill'
                                            else 'the request never reached its 256th token after the stop' if st else
                                            'mixed_stall.py has no row for this request'),
                  'resumed': 'no resume flag', 'committed_source': 'no committed length', 'long': 'no long flag',
                  'kind': 'no kind', 'phase_at_stop': 'no phase'}
            for k, why in na.items():
                if row.get(k) is None:
                    row[k] = C.NA(why)
            rows.append({k: clean(round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
            rid = str(q.get('id')).replace(' ', '_')
            for f in ('committed_at_stop', 'tokens_recomputed', 'ttft_s', 'stop_to_256th_token_s', 'ttft_minus_twin_s'):
                values.append(C.value('h14.mixed_req.%s.%s.%s' % (r['draw_id'], rid, f), row[f],
                                      's' if f.endswith('_s') else 'tokens', r, rows[-1]['source'], rows[-1]['basis']))
    gaps = {(g['cell_key'], g['context'], g['arm']): g for g in index if g.get('record') == 'gap' and g.get('case') == 'mixed'}
    reuse = defaultdict(list)
    for g in index:
        if g.get('record') == 'reuse' and g.get('case') == 'mixed' and g.get('status') == 'counted':
            reuse[(g['cell_key'], g['context'], g['arm'])].append(g)
    for cell, ctx in [(c, x) for c, x, k in C.TABLE_ROWS if k == 'mixed']:  # 1M and 512K mixed
        for arm in C.ARMS:
            if any(m['cell_key'] == cell and m['arm'] == arm and m['context'] == ctx for m in mixed):
                continue
            rq = mixed_reused(R, reuse.get((cell, ctx, arm), []))
            if rq:
                rows += rq
                continue
            g = gaps.get((cell, ctx, arm)) or {}
            why = g.get('reason') or C.NA('no counted mixed draw of this arm' + (
                ' (reused draws %s have no row in results/e39_h13_mixed_requests.csv)' % ' '.join(
                    x['draw_id'] for x in reuse[(cell, ctx, arm)]) if reuse.get((cell, ctx, arm)) else ''))
            mc, dc, lc = cell.split('.')
            rows.append(dict({c: why for c in MR_COLS}, model=C.MODELS[mc], dataset=C.DATASETS[dc], load=C.LOADS[lc],
                             context=ctx, arm=arm, draw_id='none', hold='14', build='none', pin_srt='none',
                             source=clean(g.get('source') or 'no gap record in the index'),
                             basis='index gap record: no counted mixed draw of this arm'))
    return {'columns': MR_COLS, 'rows': [{k: clean(v) for k, v in r.items()} for r in rows]}, values


def mixed_reused(R, recs):
    if 'mr13' not in _H12:
        with open(Path(R) / 'results/e39_h13_mixed_requests.csv', newline='') as fh:
            _H12['mr13'] = list(csv.DictReader(fh))
    hold = {r['draw_id']: r.get('hold') for r in recs}
    return [dict(x, hold=hold[x['draw_id']], source='results/e39_h13_mixed_requests.csv (reused, as printed), ' + x['source'])
            for x in _H12['mr13'] if x['draw_id'] in hold]



CR_COLS = ['kind', 'draw_id', 'queue', 'model', 'cell', 'context', 'case', 'arm', 'status', 'verdict', 'gate_text',
           'gate_records_passed', 'gate_records_total', 'gate_ranks_passed', 'gate_ranks_total', 'control_verdict',
           'control_cause', 'control_detail', 'peer_check_line', 'peer_check_rc', 'tier_hit_rate', 'tier_read_bytes',
           'tier_read_s', 'tier_read_GB_per_s', 'lane', 'build', 'pin_srt', 'hold', 'source', 'basis']


def build_correctness(R, index, sc, peers=peer_check):
    rows, values = [], []
    draws = sorted((r for r in index if r.get('record') == 'draw'), key=C.chrono_key)
    for r in draws:
        base = dict(draw_id=r['draw_id'], queue=r.get('queue'), model=r.get('model'), cell=r.get('cell_key'),
                    context=r.get('context'), case=r.get('case'), arm=r.get('arm'), status=r.get('status'),
                    verdict=r.get('verdict') if not r.get('verdict_reread') else '%s (%s)' % (r['verdict'], r['verdict_reread']),
                    lane=r.get('lane'), build=r.get('build'), pin_srt=r.get('pin_srt'), hold='14')
        sr = sc(r) or {}
        if r.get('arm') in C.MC_ARMS and r.get('case') != 'control':
            pf = sr.get('prefill_stop_h13') or {}
            text = (pf.get('digest_gate') or {}).get('text') or sr.get('digest_gate')
            src = rel(r['score']['path']) if r.get('score') else None
            if r.get('case') in ('no-fault', 'twin'):  # no fault, no recovery: the scorer's gate field is not a gate reading
                text = None
            if not text:
                m = re.search(r'the strict digest gate [^.]*', r.get('lane_verdict') or '')
                text, src = (m[0], r.get('verdict_source')) if m else (None, None)
            if not text:
                text = C.NA(('a no-fault twin (the companion of its mixed cell) has no recovery and no gate' if r.get('case') == 'twin'
                             else 'a no-fault row has no recovery and no gate') if r.get('case') in ('no-fault', 'twin') else
                            'no gate text in the score row or the lane verdict (status %s)' % r.get('status'))
            g = gate_counts(text)
            row = dict(base, kind='mendset digest gate', gate_text=text, source=src or r.get('source'),
                       basis='the score row digest_gate (prefill_stop_h13.digest_gate on a mixed or prefill row), else '
                             'the lane verdict line')
            g = g or [text if str(text).startswith('NA (') else C.NA(
                'the gate text has no counts of the form passed N of N on M of M')] * 4
            row.update(gate_records_passed=g[0], gate_records_total=g[1], gate_ranks_passed=g[2], gate_ranks_total=g[3])
            rows.append(row)
        elif r.get('case') == 'control':
            d = Path(R) / (r.get('draw_dir') or '')
            hv, hc, cj = (C.read_json(d / n) or {} for n in ('h7_verdict.json', 'h7_cause.json', 'control.json'))
            fv = (d / 'final_verdict.txt').read_text(errors='replace').split(' Reader:')[0].rstrip('.') if (d / 'final_verdict.txt').is_file() else None
            detail = '%s. control.json: control %s, applied_line %s, parties parked by digest %d of %d, qualified %s' % (
                fv or C.NA('no final_verdict.txt'), cj.get('control'), cj.get('applied_line'),
                sum(bool(x) for x in cj.get('parties_parked_by_digest') or []), len(cj.get('parties_parked_by_digest') or []),
                cj.get('qualified'))
            rows.append(dict(base, kind='planted-fault control', control_verdict='%s (why %s)' % (hv.get('verdict'), hv.get('why')) if hv.get('verdict') else C.NA(
                                 'no h7_verdict.json in %s yet, the control has not ended (index status %s)' % (
                                     r.get('draw_dir'), r.get('status'))),
                             control_cause='%s: %s' % (hc.get('cause'), hc.get('evidence')) if hc.get('cause') else C.NA(
                                 'no h7_cause.json cause in %s yet (index status %s)' % (r.get('draw_dir'), r.get('status'))), control_detail=detail,
                             gate_text=C.NA('the control plants a KV flip, the gate must read a mismatch and park'),
                             source=' '.join('%s/%s' % (r.get('draw_dir'), n) for n in (
                                 'h7_verdict.json', 'h7_cause.json', 'control.json', 'final_verdict.txt')),
                             basis='h7_verdict.json verdict PARKED_AS_DESIGNED is the pass of a planted-fault control'))
            rr = r.get('h7_reread') or {}
            if r.get('status') == 'parked control' and rr.get('verdict') == 'PARKED_AS_DESIGNED':
                rows[-1].update(control_verdict='%s, read again once: %s (%s)' % (rows[-1]['control_verdict'], rr['verdict'],
                                                                                 rr.get('source')),
                                source=rows[-1]['source'] + ' ' + str(rr.get('source')),
                                basis=rows[-1]['basis'] + ', or a once re-read file whose original is the h7 reading (%s)' % rr.get('rule'))
        if r.get('arm') == 'B4F':
            line, rc, src = peers(R, r)
            th = sr.get('tier_hit') or {}
            tr = (hicache(R, r).get('tier') or {}).get('tier_read') or {}
            why = C.NA(tr.get('why') or 'no tier_read in %s/hicache_readings.json (status %s)' % (r.get('draw_dir'), r.get('status')))
            rows.append(dict(base, kind='B4F tier peer check', peer_check_line=line,
                             peer_check_rc=rc if rc is not None else C.NA('the check did not run'),
                             tier_hit_rate=th.get('rate') if th.get('rate') is not None else C.NA(
                                 'the score row has no tier_hit rate (status %s)' % r.get('status')),
                             **{c: tr[k] if num(tr.get(k)) else why for c, k in (
                                 ('tier_read_bytes', 'bytes'), ('tier_read_s', 'read_s'), ('tier_read_GB_per_s', 'gbps'))},
                             source='%s, %s, %s/hicache_readings.json' % (
                                 src, rel(r['score']['path']) if r.get('score') else 'no score of record', r.get('draw_dir')),
                             basis='tier_peers.py over put.log and get.log with both lane nodes and extra_allowed '
                                   'of nodes_hsn.json, tier_hit of the score row, bytes, read_s and gbps of '
                                   'hicache_readings.json tier.tier_read (the B4F driver)'))
    for row in rows:
        for c in CR_COLS:
            if row.get(c) is None:
                row[c] = C.NA('not a field of a %s row' % row['kind'] if c.startswith(('gate_', 'control_', 'peer_', 'tier_'))
                              else 'no value in the index record')
        rec = next(x for x in draws if x['draw_id'] == row['draw_id'])
        for f in ('gate_text', 'gate_records_passed', 'gate_records_total', 'gate_ranks_passed', 'gate_ranks_total',
                  'control_verdict', 'peer_check_line', 'tier_hit_rate', 'tier_read_GB_per_s'):
            if not str(row[f]).startswith('NA (reason: not a field'):
                values.append(C.value('h14.correct.%s.%s.%s' % (row['kind'].replace(' ', '_'), row['draw_id'], f), row[f],
                                      'GB/s' if f.endswith('per_s') else '', rec, row['source'], row['basis']))
    return {'columns': CR_COLS, 'rows': [{k: clean(v) for k, v in r.items()} for r in rows]}, values


# ---------- the grid ----------

def build_grid(R, index, sc):
    cols = grid_cols(R) + ['context', 'case', 'hold', 'record']
    rows = []
    for r in sorted((x for x in index if x.get('record') in ('draw', 'reuse', 'gap') and C.in_table(
            x.get('cell_key'), x.get('context'), x.get('case'))), key=lambda x: (x.get('cell_key') or '', x.get('context') or '',
                                                                                x.get('case') or '', x.get('arm') or '',
                                                                                C.chrono_key(x))):
        g = dict.fromkeys(cols, '')
        if r['record'] != 'gap' and r.get('score'):
            g.update(grid_row(r, sc(r), R))
        g.update(model=r.get('model'), dataset=r.get('dataset'), band=r.get('context'), level=r.get('load'),
                 arm=r.get('arm'), draw_id=r.get('draw_id'), context=r.get('context'), case=r.get('case'),
                 hold=r.get('hold'), record=r['record'],
                 status={'draw': 'DONE', 'reuse': 'REUSED', 'gap': 'not run'}[r['record']],
                 verdict=r.get('verdict') or g.get('verdict') or C.NA('no verdict'),
                 reason=clean('%s%s' % (r.get('status_reason') or '', ('. ' + str(g.get('reason'))) if g.get('reason') else '')))
        rows.append({c: clean(g.get(c)) if g.get(c) not in (None, '') else C.NA('no value in the %s record' % r['record'])
                     for c in cols})
    return {'columns': cols, 'rows': rows}


# ---------- module contract ----------

def build(index, R=C.R, peers=peer_check):
    R = Path(R)
    sc = lambda r: C.score_row(r)  # noqa: E731
    cache = {}

    def mixcache(r):
        if r['draw_id'] not in cache:
            cache[r['draw_id']] = mixed_draw(R, r, sc(r))
        return cache[r['draw_id']]
    t1, v1 = build_table(R, index, mixcache, sc)
    t2, v2 = build_kept_lost(R, index, sc, mixcache)
    t3, v3 = build_mixed_requests(R, index, mixcache, sc)
    t4, v4 = build_correctness(R, index, sc, peers)
    t5 = build_grid(R, index, sc)
    vals = v1 + v2 + v3 + v4
    for v in vals:
        x = v['value']
        if isinstance(x, str) and re.fullmatch(r'-?\d+(\.\d+)?', x):  # a CSV cell that is one number stays a number
            x = float(x) if '.' in x else int(x)
        v['value'] = clean(x) if isinstance(x, str) else x
    return {'tables': {'e39_h14_table.csv': t1, 'e39_h14_kept_lost.csv': t2, 'e39_h14_mixed_requests.csv': t3,
                       'e39_h14_correctness.csv': t4, 'e39_h14_grid.csv': t5}, 'values': vals}


def write_tables(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in res['tables'].items():
        tmp = out / (name + '.tmp')
        with open(tmp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, t['columns'])
            w.writeheader()
            w.writerows(t['rows'])
        bad = C.check_text(tmp.read_text())
        assert not bad, (name, bad)
        tmp.replace(out / name)
    (out / 'table_values.json').write_text(json.dumps(res['values'], indent=1, default=str) + '\n')


def survivor_selfcheck():
    """on the real drills and on synthetic lines."""
    h5 = 'logs/E39/h5/drill_V18_H13%sMCF13P_0%s'
    rd = lambda did: (C.R / (h5 % did) / 'sglang_active_X.log').read_bytes().decode(errors='replace').split('\n')  # noqa: E731
    hi = survivor_requeues(rd(('FLAX1MH', 3)))
    ids = {'h11-3366532-0-0-0-240': 0, 'h11-3366532-1-0-0-363': 1, 'h11-3366532-2-0-0-321': 2}
    assert {k: v['rank'] for k, v in hi.items()} == ids, hi.keys()
    # the chunk logged before commit_epoch=608 is epoch 608 (verify/: the stopped rank's spare prints
    # committed=409600 epoch=608, its own chunk line before commit_epoch=608 gives 409600), step 609 died unlogged
    for v in hi.values():  # the report: 786880 minus the 379328 tokens left is 407552 committed
        assert 'error' not in v and v['recomputed'] == 409600 and v['prompt'] == 786880, v
        assert (v['restart_t'], v['restart_cached'], v['restart_pending']) == ('2026-10-25 20:44:04', 0, 784832), v
        assert (v['committed'], v['dropped'], v['extend_steps'], v['dropped_unlogged_steps']) == (407552, 2048, [609], [609]), v
    d0 = hi['h11-3366532-0-0-0-240']  # grep -n: requeue :7460, restart :7801, the last committed chunk :7300
    assert (d0['requeue_line'], d0['restart_line'], d0['dropped_lines'], d0['committed_line']) == (7460, 7801, [], 7300), d0
    assert {v['restart_line'] for v in hi.values()} == {7801, 7802, 7803}
    assert survivor_requeues(rd(('FLAX1ML', 1))) == {}  # the low cell: no requeue, survivors untouched
    lb = survivor_requeues(rd(('FLLB1MH', 1)))['h11-3366532-0-0-0-0']  # extend steps []: the last chunk never ran
    assert (lb['dropped'], lb['never_ran_lines'], lb['committed_line'], lb['prompt']) == (0, [], 5793, 870100), lb
    assert lb['recomputed'] == lb['committed'] == 870100 - 421588 == 448512, lb
    # add_survivors and survivor_sum on the high drill, the named request keeps its own values
    rec = {'draw_dir': h5 % ('FLAX1MH', 3), 'kind': 'drill', 'queue': 'FL.AX1MH.MCMX.H13-s2.q'}
    assert long_min(C.R, rec)[0] == 786432 and long_min(C.R, {})[0] is None
    assert long_min(C.R, {'queue': 'FL.AX512KH.MCMX.H13-s1.q'})[0] == 393216
    assert 'files logs/E39/h14/b4*' in long_min(C.R, {'queue': 'FL.AX512KH.MCMX.H14-s1.q'})[1]  # the cells first
    assert 'files logs/E39/h13/b4*' in long_min(C.R, rec)[1]  # no 1M cell: the ones
    q = lambda i, k, ph, p, tt, c, x: dict(id=i, kind=k, long=k == 'named long', phase=ph, prompt=p, tokens_at_stop=None,  # noqa: E731
                                           committed=c, restored=None, recomputed=x, ttft=tt, pause=None, resumed='complete',
                                           source='pf', committed_source='pf', key=i)
    out = {'requests': [q('h11-3366532-3-0-0-304', 'named long', 'prefill', 787648, 257.68, 409600, 0)] + [
        q(i, 'background', 'no token', 786880, 429.6, None, None) for i in ids if i != 'h11-3366532-2-0-0-321'], 'errors': []}
    add_survivors(C.R, rec, out)
    assert not out['errors'] and len(out['requests']) == 4 and len(out['survivors']) == 3, out
    nm = out['requests'][0]
    assert (nm['committed'], nm['recomputed'], nm['committed_source']) == (409600, 0, 'pf'), nm
    for x in out['requests'][1:]:
        assert (x['phase'], x['recomputed'], x['committed'], x['long']) == ('prefill', 409600, 407552, True), x
        assert ':7460' in x['committed_source'] or x['id'] != 'h11-3366532-0-0-0-240', x
    added = out['requests'][-1]  # not in the print: its TTFT and prompt come from background.jsonl
    assert added['id'] == 'h11-3366532-2-0-0-321' and round(added['ttft'], 3) == 429.783 and added['prompt'] == 786880, added
    note, tot = survivor_sum(out)
    assert tot == 3 * 409600 == 1228800 and 'DP0 recomputed 409600' in note and not C.check_text(note), (tot, note)
    low = {'requests': [q('n', 'named long', 'prefill', 787648, 160.2, 528384, 0)], 'errors': []}
    add_survivors(C.R, {'draw_dir': h5 % ('FLAX1ML', 1), 'kind': 'drill'}, low)
    assert low['survivors'] == [] and survivor_sum(low)[1] == 0 and 'none' in survivor_sum(low)[0], low
    # synthetic: a dropped chunk that does not continue the committed chain is refused, never counted
    L = ['[2026-01-01 00:00:0%d DP1 TP1 EP1] %s' % (i, x) for i, x in enumerate([
        'Prefill batch, #new-seq: 1, #new-token: 10, #cached-token: 0, x, #pending-token: 90, cuda graph: False',
        '[DSV4_SURVIVOR_COPY] host_adoption_snapshot commit_epoch=4 reqs=1',
        'Prefill batch, #new-seq: 1, #new-token: 10, #cached-token: 0, x, #pending-token: 80, cuda graph: False',
        '[DSV4_SURVIVOR_COPY] host_adoption_snapshot commit_epoch=5 reqs=1',
        'Prefill batch, #new-seq: 1, #new-token: 10, #cached-token: 0, x, #pending-token: 75, cuda graph: False',
        '[DSV4_SURVIVOR_COPY] host_adoption_snapshot commit_epoch=6 reqs=1',
        "[E39_H1] rolled back to epoch 5: extend steps [6], requeued ['r'] (mid-prompt r), merged []",
        'Prefill batch, #new-seq: 1, #new-token: 10, #cached-token: 0, x, #pending-token: 90, cuda graph: False'])]
    assert 'does not continue' in survivor_requeues(L)['r']['error']
    L[4] = L[4].replace('pending-token: 75', 'pending-token: 70')
    s = survivor_requeues(L)['r']  # the logged step 6 chunk (line 5) is dropped, line 3 is the committed one
    assert (s['committed'], s['dropped'], s['recomputed'], s['prompt'], s['dropped_lines'], s['committed_line']) == (
        20, 10, 30, 100, [5], 3), s
    s = survivor_requeues(L[:4] + L[6:])['r']  # step 6 died before its Prefill batch line: min(chunk 10, pending 80)
    assert (s['dropped'], s['recomputed'], s['dropped_lines'], s['dropped_unlogged_steps']) == (10, 30, [], [6]), s
    assert 'epoch is unknown' in survivor_requeues(L[:5] + L[6:])['r']['error']  # a chunk line with no snapshot
    L[2] = L[2].replace('pending-token: 80', 'pending-token: 5')
    assert survivor_requeues(L[:4] + L[6:])['r']['dropped'] == 5  # the last chunk is the pending tokens
    print('survivor selfcheck ok')


def selfcheck():
    global TWIN_READ
    import tempfile
    cols = table_columns()
    h12 = h12_columns()
    assert cols[:len(h12)] == h12 and len(h12) == 191, len(h12)
    assert sum(c.startswith('B4F_') for c in cols) == sum(c.startswith('B4_') for c in h12) + 3 + 4 + 10  # the 9 H14ARM names and B4F_receiver_state
    assert len(cols) == len(set(cols)), 'duplicate column'
    assert gate_counts('the strict digest gate passed 96 of 96 on 4 of 4') == (96, 96, 4, 4) and gate_counts('x') is None
    rec = lambda i, t: {'draw_id': 'd%d' % i, 'start_et': '2026-10-25 1%d:00:00 EDT' % t}  # noqa: E731
    assert agg([(rec(1, 1), 2.5)]) == 2.5
    assert agg([(rec(1, 1), 2.0), (rec(2, 2), 4.0), (rec(3, 3), 9.0)]) == '4.0 s (2.0 to 9.0, 3 of 3)'
    assert per_draw(['a', 'a']) == 'a' and per_draw(['a', 'b']) == 'a and b'
    assert pause_of({}, {'pause_s': 'not in log (no long request in flight on the stopped rank at the death)'})[1] == C.NA(C.NA_NO_LONG)
    assert pause_of({}, {'pause_s': 8.0}) == (8.0, None) and pause_of({'score_reason': 'x'}, None)[1].startswith('NA (reason: no score')
    assert clean('a' + chr(0x3B) + chr(0x2014)) == 'a,-'
    survivor_selfcheck()
    # the baseline long TTFT is the stream mixed_fire.json names (7, 579.926 s), not the first long one (580.361 s)
    rb = mixed_draw(C.R, {'draw_dir': 'logs/E39/h8/b4/draw_V18_H13FLAX1MHMXRBR9H13_01', 'kind': 'b4'}, None)
    assert rb['long_ttft'] == 579.926 and 'stream 7, the stream mixed_fire.json names' in rb['stall_source'], rb['stall_source']
    with tempfile.TemporaryDirectory() as t:
        Rt = Path(t)
        stub = Rt / 'twin_read_stub.py'
        stub.write_text('import json, sys\nprint(json.dumps({"long_client_ttft_s": 3.0, "twin": sys.argv[1]}))\n')
        TWIN_READ, keep = stub, TWIN_READ
        for n in ('drill_TW', 'drill_MX'):
            (Rt / 'logs/E39/h5' / n).mkdir(parents=True)
        tw = {'record': 'draw', 'draw_id': 'TW', 'draw_dir': 'logs/E39/h5/drill_TW', 'twin': True, 'case': 'twin',
              'status': 'counted', 'model_code': 'Q30', 'cell_key': 'Q30.AX.ONE', 'context': '1M', 'twin_matched_draw': 'MX',
              'start_et': '2026-10-25 10:00:00 EDT'}
        assert twin_ttft(Rt, tw)[0] == 3.0 and twin_ttft(Rt, dict(tw, draw_id='TX', twin_matched_draw='gone'))[0] is None
        assert twin_ref(Rt, [tw], 'Q30.AX.ONE', '1M')[0] == 3.0
        assert twin_ref(Rt, [], 'Q30.AX.ONE', '1M') == (None, C.NA(NA_NOT_TWIN_CELL))
        assert twin_ref(Rt, [tw], 'FL.AX.L', '1M') == (None, C.NA(NA_NOT_TWIN_CELL))
        TWIN_READ = keep
        # a synthetic index: one counted Mendset draw with a score file, and gaps for the other arms of the row
        sp = Rt / 'score_h13.json'
        srow = {'draw_id': 'V18_H13FLAX1MLMCX_01', 'arm': 'M-C', 'verdict': 'RECOVERED', 'pause_s': 8.0,
                'digest_gate': 'passed 167 of 167 on 4 of 4', 'tokens_recomputed': 0, 'lost_requests': 0,
                'context_at_stop': 800000, 'point': 'AX1ML', 'model': 'FL', 'status': 'not computed here'}
        mxid = 'V18_H13FLAX1MLMIXBX_01'
        mrow = {'draw_id': mxid, 'arm': 'B4F', 'verdict': 'RECOVERED', 'pause_s': 'not in log (%s)' % C.NA_NO_LONG,
                'tokens_recomputed': 798951, 'lost_requests': 0, 'tier_hit': {'rate': 0.0}}
        sp.write_text(json.dumps({'rows': [srow, mrow]}))
        md = Rt / 'logs/E39/h8/b4' / ('draw_' + mxid)
        md.mkdir(parents=True)
        (md / 'mixed_readings.json').write_text(json.dumps({'verdict': 'MIXED_RESUMED', 'requests': []}))
        (md / 'hicache_readings.json').write_text(json.dumps({'tokens_restored': 0, 'tier': {'tier_read': {
            'gets': 0, 'bytes': 0, 'read_s': None, 'gbps': None, 'why': 'no receiver get of a needed key after the stop'}}}))
        m = {'record': 'draw', 'hold': '14', 'draw_id': srow['draw_id'], 'cell_key': 'FL.AX.L', 'context': '1M',
             'case': 'standard', 'arm': 'Mendset', 'status': 'counted', 'verdict': 'RECOVERED', 'kind': 'drill',
             'start_et': '2026-10-25 12:00:00 EDT', 'build': 'b1', 'pin_srt': 'p1', 'score': {'path': str(sp)},
             'source': 's', 'model': 'DeepSeek-V4-Flash', 'queue': 'FL.AX1ML.MC.H13-s1.q', 'lane': 'G'}
        g = [{'record': 'gap', 'cell_key': 'FL.AX.L', 'context': '1M', 'case': 'standard', 'arm': a, 'status': 'gap',
              'reason': C.NA('gap %s' % a)} for a in C.ARMS[1:]]
        b4f = dict(m, draw_id='V18_H13FLAX1MLB4FX_01', arm='B4F', kind='b4', score=None, status='not finished')
        mx = dict(m, draw_id=mxid, case='mixed', arm='B4F', kind='b4', verdict='MIXED_RESUMED', build='b2', pin_srt='p2',
                  draw_dir=str(md), queue='FL.AX1ML.B4FMX.R9H13-s1.q', mixed={'selector': 'mixed:393216'})  # absolute: build() reads the real R
        mb = dict(m, draw_id='V18_H13FLAX1MLMCF13P_09', case='mixed', status='missed band', verdict='DRILL_INCOMPLETE',
                  score=None, lane_verdict='DRILL_INCOMPLETE: the strict digest gate has 0 complete passing parties of 4')
        idx = [m, b4f, mx, mb] + g
        res = build(idx, peers=lambda R, r: ('peers 2 outside none', 0, 'x'))
        t1 = res['tables']['e39_h14_table.csv']
        assert len(t1['rows']) == 32 and t1['columns'] == cols  # 32 rows
        row = next(x for x in t1['rows'] if (x['model'], x['dataset'], x['load'], x['context'], x['stop']) == (
            'DeepSeek-V4-Flash', 'AgentX', 'low', '1M', 'standard'))
        assert row['Mendset_pause_s'] == '8.0' and row['Mendset_hold'] == '14' and row['Mendset_draw_id'] == srow['draw_id'], row
        assert row['Mendset_digest_gate'] == 'passed 167 of 167 on 4 of 4' and row['B4_verdict'] == 'not run', row
        assert row['B4_pause_s'] == C.NA('gap B4') and row['row_status'] == 'partial'
        assert (row['B4_draw_id'], row['B4_build'], row['B4_pin_srt'], row['B4_hold']) == ('none', 'none', 'none', '14'), row
        mrw = next(x for x in t1['rows'] if (x['load'], x['context'], x['stop']) == ('low', '1M', 'mixed'))
        assert (mrw['B4F_verdict'], mrw['B4F_tokens_restored'], mrw['B4F_hold']) == ('MIXED_RESUMED', '0', '14'), mrw
        assert mrw['B4F_stop'] == 'mixed:393216', mrw['B4F_stop']
        assert row['Mendset_long_ttft_s'].startswith('NA (reason: a standard-stop row')
        assert all(v != '' for x in t1['rows'] for v in x.values())
        cr = res['tables']['e39_h14_correctness.csv']['rows']
        mg = next(x for x in cr if x['kind'] == 'mendset digest gate' and x['draw_id'] == srow['draw_id'])
        assert (mg['gate_records_passed'], mg['gate_ranks_total']) == ('167', '4'), mg
        pc = next(x for x in cr if x['kind'] == 'B4F tier peer check')
        assert pc['peer_check_line'] == 'peers 2 outside none' and pc['peer_check_rc'] == '0', pc
        mt = next(x for x in cr if x['draw_id'] == mxid)
        assert (mt['tier_read_bytes'], mt['tier_read_s']) == ('0', C.NA('no receiver get of a needed key after the stop')), mt
        assert mt['tier_read_GB_per_s'] == mt['tier_read_s'] and mt['tier_hit_rate'] == '0.0', mt
        mbr = next(x for x in cr if x['draw_id'] == mb['draw_id'])
        assert mbr['gate_text'].startswith('the strict digest gate has 0') and 'passed N of N' in mbr['gate_records_passed'], mbr
        kl = res['tables']['e39_h14_kept_lost.csv']['rows']
        km = next(x for x in kl if (x['arm'], x['load'], x['context'], x['case']) == ('B4F', 'low', '1M', 'mixed'))
        assert (km['tokens_restored'], km['tokens_recomputed'], km['requests_lost']) == ('0', '798951', '0'), km
        kg = next(x for x in kl if (x['arm'], x['load'], x['context'], x['case']) == ('B4', 'low', '1M', 'standard'))
        assert (kg['hold'], kg['draw_ids'], kg['build'], kg['tokens_restored']) == ('14', 'none', 'none', C.NA('gap B4')), kg
        k = next(x for x in kl if x['arm'] == 'Mendset' and x['context'] == '1M' and x['case'] == 'standard' and x['load'] == 'low')
        assert k['tokens_recomputed'] == '0' and k['requests_lost'] == '0' and k['context_at_stop'] == '800000', k
        assert k['tokens_restored'] == blank_reason('Mendset', 'tokens_restored', '14'), k
        assert len(kl) == 32 * 5, len(kl)  # 32 rows
        mq = res['tables']['e39_h14_mixed_requests.csv']['rows']
        assert len(mq) == 16 * 5 and sum(x['draw_id'] == 'none' and x['hold'] == '14' for x in mq) == 16 * 5 - 1, mq[:2]  # 1M and 512K mixed
        assert 'None' not in mq[0]['source'], mq[0]
        assert all(v['hold'] in ('14', '12 reused') for v in res['values'])
        rq = mixed_reused(C.R, [{'draw_id': 'V18_H13FLAX1MHMIXBR9H13_01', 'hold': '13 reused'}])
        assert len(rq) == 9 and {x['hold'] for x in rq} == {'13 reused'} and rq[0]['context'] == '1M', rq[:1]
        assert all(x['source'].startswith('results/e39_h13_mixed_requests.csv') for x in rq), rq[0]['source']
        assert mixed_reused(C.R, [{'draw_id': 'V18_H13NONE_01', 'hold': '13 reused'}]) == []
        assert all(v['value'] not in ('', None) and all(v[f] for f in ('draw_id', 'build', 'pin_srt', 'hold'))
                   for v in res['values'])
        keys = [v['key'] for v in res['values']]
        assert len(keys) == len(set(keys)), 'duplicate value key'
        assert any(v['key'] == 'h14.table.FL.AX.L.1M.standard.Mendset.pause_s' and v['draw_id'] == srow['draw_id']
                   and v['build'] == 'b1' and v['hold'] == '14' for v in res['values'])
        write_tables(res, Rt / 'out')
        for f in res['tables']:
            assert not C.check_text((Rt / 'out' / f).read_text())
    kc = table_columns()
    km = [c for c in kc if c.startswith('Mendset_')]
    assert [c for c in kc if c.startswith(C.KP_ARMS[0] + '_')] == [C.KP_ARMS[0] + c[len('Mendset'):] for c in km], kc
    assert kc.index(C.KP_ARMS[0] + '_pause_s') > max(kc.index(c) for c in kc if not c.startswith(C.KP_ARMS[0]))
    print('table selfcheck ok')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--no-score', action='store_true', help='index without starting a scorer')
    ap.add_argument('--out', default=str(C.W / 'out/table'))
    a = ap.parse_args(argv)
    if a.selfcheck:
        selfcheck()
        return 0
    if a.build:
        import index as I
        idx = I.load(C.R, score=not a.no_score)
        res = build(idx)
        write_tables(res, a.out)
        for name, t in res['tables'].items():
            print('%s: %d rows, %d columns' % (name, len(t['rows']), len(t['columns'])))
        t1 = res['tables']['e39_h14_table.csv']['rows']
        print('table row_status: %s' % ', '.join('%s %d' % (s, sum(r['row_status'] == s for r in t1))
                                                 for s in sorted({r['row_status'] for r in t1})))
        print('values %d, wrote %s' % (len(res['values']), a.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
