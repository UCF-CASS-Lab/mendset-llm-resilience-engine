#!/usr/bin/env python3
"""two published readings of a draw that the fault scorer cannot give, read only, never a draw folder written.
Usage: rowfix_h14.py --repo R --draw ID [--reread | --twin-of INDEX]   (prints one line, exit 0) | --selfcheck
"""
import argparse
import datetime
import functools
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idle_read_h14 as IR  # noqa: E402

OOM = 'out of memory'
READER_SCHEMA = 'e39.h14.reader_reread.v1'
OVERRUN = ['the reader exited 124']  # the driver's reader bound ran out
RESTORE_RE = re.compile(r'\[E39_KP\] restored role=spare|\[E39_KEEP_PREFIX\] spare installed')  # Flash, Qwen3-30B

TOOL = Path(__file__).resolve().parent / 'reread14.py'
TOOL_SHA256 = '58341b65c67528bc1c304fca833776549b78bf775cfe528e5fc0fd13f7827e09'
WORD = {'RECOVERED': 'RECOVERED', 'RECOVERY_INCOMPLETE': 'INCOMPLETE'}  # the score_h11 verdict word of a driver status
NOFAULT_CASES = ('no-fault', 'twin')


def js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def reread(R, did, tool_sha=None):
    """(record, None) for a re-read that counts, else (None, reason)."""
    rel = 'docs/E39/h14/reread/reread_%s.json' % did
    x = js(Path(R) / rel)
    if x is None:
        return None, 'no re-read record %s' % rel
    res = Path(R) / 'logs/E39/h5' / ('drill_' + did) / 'result.json'
    own = (js(res) or {}).get('status')
    why = [w for ok, w in (
        (x.get('draw') == did, 'the record names draw %s' % x.get('draw')),
        (x.get('tool_sha256') == TOOL_SHA256, 'tool hash %s is not the pinned tool %s' % (x.get('tool_sha256'), TOOL_SHA256[:16])),
        ((tool_sha or sha(TOOL)) == TOOL_SHA256, 'the installed tool %s no longer has hash %s' % (TOOL, TOOL_SHA256[:16])),
        (own is not None and x.get('old_status') == own, 'old_status %s is not the result.json status %s' % (x.get('old_status'), own)),
        (sha(res) == (x.get('original_files') or {}).get('result.json'), 'result.json changed since the re-read'),
        (x.get('status_changed') is True and x.get('new_status') != x.get('old_status'), 'the re-read changes nothing'),
        (x.get('new_status') in WORD, 'new_status %s has no verdict word' % x.get('new_status'))) if not ok]
    return (None, '%s: %s' % (rel, ', '.join(why))) if why else (dict(x, _source=rel), None)


def reread_text(x, driver_verdict):
    return 'read again once under the tool re-read rule: %s in %s, tool %s %s, driver verdict %s (%s)' % (
        x['new_status'], x['_source'], Path(x.get('tool') or TOOL).name, TOOL_SHA256[:16], driver_verdict, x.get('old_status'))


def drill(R, did):
    return Path(R) / 'logs/E39/h5' / ('drill_%s' % did)


def _ts(line):
    m = re.match(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', line)
    return m.group(1) if m else None


@functools.lru_cache(maxsize=None)
def oom(R, did):
    if not re.match(r'V18_H\d+Q30', str(did)):
        return None
    logs = {}
    for f in sorted(drill(R, did).glob('sglang_*.log')):
        b = f.read_bytes()
        if b'pool memory leak detected' in b or b'radix_leaked_rows' in b:
            logs[f.name] = b.decode(errors='replace').split('\n')  # grep -n line numbers
    h1 = [(n, i, int(m.group(1)), ln) for n, ls in logs.items() for i, ln in enumerate(ls)
          for m in [re.search(r'\[E39_H1\] rolled back .*radix_leaked_rows (\d+)', ln)] if m and int(m.group(1)) > 0]
    t1 = min((_ts(ln) for _, _, _, ln in h1 if _ts(ln)), default=None)
    if t1 is None:
        return None
    leak = [(n, i, _ts(ln)) for n, ls in logs.items() for i, ln in enumerate(ls)
            if 'pool memory leak detected' in ln and (_ts(ln) or '') >= t1]
    if not leak:
        return None  # the kept tree owns the rows again: no leak line, not this end
    first = min(leak, key=lambda x: (x[2], x[0] != 'sglang_active_X.log', x[1]))
    after = [(n, i) for n, ls in logs.items() for i, ln in enumerate(ls) if 'Prefill batch' in ln and (
        (n == first[0] and i > first[1]) or (n != first[0] and (_ts(ln) or '') > first[2]))]
    for f in sorted(drill(R, did).glob('sglang_*.log')):  # a log with no leak text can still admit a request
        if f.name not in logs:
            after += [(f.name, i) for i, ln in enumerate(f.read_text(errors='replace').splitlines())
                      if 'Prefill batch' in ln and (_ts(ln) or '') > first[2]]
    if after:
        return None  # a request was admitted after the leak: no stall
    res = js(drill(R, did) / 'result.json') or {}
    if res.get('status') == 'RECOVERED':
        return None  # every request served (a leak line at the server's end): not an out-of-memory end
    cnt = {}
    for n, _, _ in leak:
        cnt[n] = cnt.get(n, 0) + 1
    return {'label': OOM, 'rows': sorted({r for _, _, r, _ in h1}),
            'h1_lines': ['%s:%d' % (n, i + 1) for n, i, _, _ in sorted(h1)],
            'h1_text': h1[0][3][:220], 'leak_lines': cnt, 'first_leak': '%s:%d' % (first[0], first[1] + 1),
            'prefill_after_first_leak': 0, 'result_status': res.get('status'), 'result_missing': res.get('missing'),
            'rule': 'the out-of-memory rule'}


def oom_text(e):
    return ('%s: [E39_H1] radix_leaked_rows %s (%s), then %s, no Prefill batch line after the first (%s), result.json '
            '%s, never a pass (%s)' % (OOM, ' '.join(map(str, e['rows'])), ', '.join(e['h1_lines']), ', '.join(
                '%d "pool memory leak detected" lines in %s' % (c, n) for n, c in sorted(e['leak_lines'].items())),
                e['first_leak'], e['result_status'], e['rule']))


def _newest(d):
    t = None
    for root, _, files in os.walk(d):
        for f in files:
            try:
                m = os.lstat(os.path.join(root, f)).st_mtime
            except OSError:
                continue
            t = m if t is None or m > t else t
    return t


def _et(s):
    """'YYYY-MM-DD HH:MM EDT' (or EST) as an epoch, else None."""
    m = re.fullmatch(r'(\d{4}-\d\d-\d\d \d\d:\d\d) E[DS]T', str(s))
    return datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M').replace(
        tzinfo=ZoneInfo('America/New_York')).timestamp() if m else None


def reader_named(d):
    """(path, sha256) of the one reader line in the drill's provenance.txt, else (None, None)."""
    try:
        t = (Path(d) / 'provenance.txt').read_text(errors='replace')
    except OSError:
        return None, None
    hits = re.findall(r'^([0-9a-f]{64})  (\S*_reader_\S*\.py)$', t, re.M)
    return (hits[0][1], hits[0][0]) if len(hits) == 1 else (None, None)


def reader_reread(R, did):
    rel = 'docs/E39/h14/reread/reader_reread_%s.json' % did
    x = js(Path(R) / rel)
    if not isinstance(x, dict):
        return None, 'no reader re-read record %s' % rel
    d = drill(R, did)
    res = js(d / 'result.json') or {}
    try:
        h7b = (d / 'h7_verdict.json').read_bytes()
    except OSError:
        h7b = None
    name, hsh = reader_named(d)
    orig, rr = x.get('original_h7') or {}, x.get('reread_h7') or {}
    t, newest = _et(x.get('recorded')), _newest(d)
    why = [w for ok, w in (
        (x.get('schema') == READER_SCHEMA, 'schema %s is not %s' % (x.get('schema'), READER_SCHEMA)),
        (x.get('draw') == did, 'the record names draw %s' % x.get('draw')),
        (hsh is not None and x.get('reader') == name and x.get('reader_sha256') == hsh,
         'reader %s %s is not the reader of the drill provenance.txt (%s %s)' % (
             x.get('reader'), str(x.get('reader_sha256'))[:16], name, str(hsh)[:16])),
        (h7b is not None and (json.dumps(orig) + '\n').encode() == h7b, 'original_h7 is not h7_verdict.json byte for byte'),
        (orig.get('verdict') == 'READER_ERROR' and orig.get('global_stop') == OVERRUN,
         'the original reading %s %s is not a reader overrun' % (orig.get('verdict'), orig.get('global_stop'))),
        (rr.get('verdict') == 'SUCCESS' and rr.get('global_stop') == [],
         'the re-read verdict is %s with global stop %s' % (rr.get('verdict'), rr.get('global_stop'))),
        (res.get('status') == 'RECOVERED' and x.get('result_status') == 'RECOVERED',
         'result.json status %s, record result_status %s' % (res.get('status'), x.get('result_status'))),
        (res.get('gate_ok') is True, 'result.json gate_ok %s' % res.get('gate_ok')),
        (x.get('drill_unchanged') is True and t is not None and newest is not None and newest <= t,
         'the drill changed since the re-read (newest drill file %s, record time %s, drill_unchanged %s)' % (
             newest, x.get('recorded'), x.get('drill_unchanged')))) if not ok]
    return (None, '%s: %s' % (rel, ', '.join(why))) if why else (dict(x, _source=rel), None)


def reader_text(x):
    return 'read again once under the reader re-read rule: reader %s in %s, reader %s %s, original reader verdict %s (%s)' % (
        x['reread_h7']['verdict'], x['_source'], Path(x['reader']).name, x['reader_sha256'][:16],
        x['original_h7']['verdict'], ', '.join(x['original_h7']['global_stop']))


def h7_of(R, did):
    return (js(drill(R, did) / 'h7_verdict.json') or {}).get('verdict')


def counted(R, did):
    y, _ = reader_reread(R, did)
    if y:
        return 'RECOVERED', reader_text(y), True
    x, _ = reread(R, did)
    if x:
        return WORD[x['new_status']], reread_text(x, WORD[x['old_status']]), x['new_status'] == 'RECOVERED'
    return None


def idle_text(R, did):
    d = drill(R, did)
    if not IR.is_idle_kind(d):
        return None
    kp = IR.kp_word(d)
    e = oom(str(R), did)
    fa = (js(d / 'background.idle.json') or {}).get('first_after_stop') or []
    v = [s['ttft_s'] for s in fa if s.get('success') is True and isinstance(s.get('ttft_s'), (int, float))]
    if e:
        t = 'idle-session TTFT none, %s' % OOM
    elif not v:
        t = 'idle-session TTFT none (background.idle.json has no successful first_after_stop turn)'
    else:
        t = 'idle-session TTFT %s s (%d of %d idle sessions, background.idle.json first_after_stop)' % (
            ('%.3f' % v[0]) if len(v) == 1 else '%.3f to %.3f' % (min(v), max(v)), len(v), len(fa))
    t += ', keep-prefix flag %s' % kp
    if kp != 'off':
        ln = next(((i, s) for i, s in enumerate((d / 'sglang_spare_SX.log').read_text(errors='replace').splitlines())
                   if RESTORE_RE.search(s)), None) if (d / 'sglang_spare_SX.log').is_file() else None
        t += (', restore line sglang_spare_SX.log:%d "%s"' % (ln[0] + 1, ln[1][ln[1].find('] [') + 2:][:200])
              if ln else ', no keep-prefix restore line in sglang_spare_SX.log')
    return t


def apply_row(R, row, tool_sha=None):
    did = row.get('draw_id')
    e = oom(str(R), did)
    if e:
        return dict(row, verdict=OOM, verdict_driver=row.get('verdict'), cause_driver=row.get('cause'), cause=oom_text(e),
                    out_of_memory=e)
    if h7_of(R, did) == 'READER_ERROR' and row.get('verdict') == 'RECOVERED':
        y, why = reader_reread(R, did)
        blk = {'source': y and y['_source'], 'reader': (y or {}).get('reader'), 'reader_sha256': (y or {}).get('reader_sha256'),
               'original_h7': (y or {}).get('original_h7'), 'reread_h7_verdict': y and y['reread_h7']['verdict'],
               'decision': 'the reader re-read rule', 'counted': bool(y), 'why_not': why}
        return dict(row, verdict='RECOVERED' if y else 'READER_ERROR', verdict_driver='READER_ERROR', cause_driver=row.get('cause'),
                    cause=reader_text(y) if y else 'h7_verdict.json READER_ERROR on a RECOVERED result.json, no counted reader '
                    're-read (the reader re-read rule): %s' % why, reread=blk)
    x, _ = reread(R, did, tool_sha)
    if x is None or row.get('verdict') != WORD.get(x['old_status']):
        return row
    return dict(row, verdict=WORD[x['new_status']], verdict_driver=row.get('verdict'), cause_driver=row.get('cause'),
                cause=reread_text(x, row.get('verdict')),
                reread={'source': x['_source'], 'tool': x.get('tool'), 'tool_sha256': x.get('tool_sha256'),
                        'old_status': x.get('old_status'), 'new_status': x.get('new_status'), 'decision': 'the tool re-read rule',
                        'reader_verdict': (x.get('reader') or {}).get('verdict')})


def nofault_row(R, row):
    m = re.search(r'(TWMX|NFM|NFC0)[A-Z0-9]*_\d+$', str(row.get('draw_id')))
    if not m:
        return row
    fv = (Path(R) / 'logs/E39/h5' / ('drill_%s' % row['draw_id']) / 'final_verdict.txt')
    w = (fv.read_text(errors='replace').split(':')[0].split() or ['none'])[0] if fv.is_file() else 'none (no final_verdict.txt)'
    what = ('a no-fault twin, the companion of its mixed cell (its minus twin reads it)' if m.group(1) == 'TWMX' else
            'a no-fault arm of a pair (its receipt reads it)')
    return dict(row, verdict=w, status='%s: no stop and no recovery, never a fault drill' % what,
                fault_scorer_not_applicable={'verdict': row.get('verdict'), 'status': row.get('status')})


def twin_of(index, did):
    """The draw folder of the first counted twin of the draw's cell and context (pkg14 table twins_of), else (None, why)."""
    recs = [r for r in (js(index) or {}).get('records', []) if r.get('record') == 'draw']
    me = next((r for r in recs if r.get('draw_id') == did), None)
    if me is None:
        return None, 'the draw is not in %s yet (the next package run indexes it)' % index
    if me.get('case') != 'mixed':
        return None, 'not a mixed draw (case %s)' % me.get('case')
    tw = sorted((r for r in recs if r.get('twin') and r.get('case') == 'twin' and r.get('status') == 'counted'
                 and r.get('model_code') == me.get('model_code') and r.get('cell_key') == me.get('cell_key')
                 and r.get('context') == me.get('context') and r.get('draw_dir')),
                key=lambda r: (r.get('start_et') or '9999', r.get('draw_id') or ''))
    if not tw:
        return None, 'no counted twin of %s %s in %s' % (me.get('cell_key'), me.get('context'), index)
    return tw[0]['draw_dir'], 'the first counted twin %s of %s %s (%s)' % (tw[0]['draw_id'], me.get('cell_key'), me.get('context'), index)


def selfcheck():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        R = Path(t)
        d = R / 'logs/E39/h5/drill_D1'
        d.mkdir(parents=True)
        (d / 'result.json').write_text(json.dumps({'status': 'RECOVERY_INCOMPLETE'}))
        rr = R / 'docs/E39/h14/reread'
        rr.mkdir(parents=True)
        rec = {'draw': 'D1', 'tool': str(TOOL), 'tool_sha256': TOOL_SHA256, 'old_status': 'RECOVERY_INCOMPLETE',
               'new_status': 'RECOVERED', 'status_changed': True, 'reader': {'verdict': 'SUCCESS'},
               'original_files': {'result.json': sha(d / 'result.json')}}
        put = lambda **k: (rr / 'reread_D1.json').write_text(json.dumps(dict(rec, **k)))
        row = {'draw_id': 'D1', 'verdict': 'INCOMPLETE', 'cause': 'h7 FAIL'}
        put()
        g = apply_row(R, row, TOOL_SHA256)
        assert (g['verdict'], g['verdict_driver'], g['cause_driver']) == ('RECOVERED', 'INCOMPLETE', 'h7 FAIL'), g
        assert 'reread_D1.json' in g['cause'] and TOOL_SHA256[:16] in g['cause'] and 'tool re-read rule' in g['cause'], g
        assert apply_row(R, row, 'x' * 64) == row  # the tool file changed: no re-read counts
        for bad in ({'tool_sha256': 'y' * 64}, {'old_status': 'RECOVERED'}, {'status_changed': False},
                    {'new_status': 'RECOVERY_INCOMPLETE'}, {'draw': 'D2'}, {'new_status': 'PARKED'},
                    {'original_files': {'result.json': 'z'}}):
            put(**bad)
            assert apply_row(R, row, TOOL_SHA256) == row, bad
        put()
        assert apply_row(R, dict(row, verdict='FAIL'), TOOL_SHA256)['verdict'] == 'FAIL'  # not the verdict it read
        (d / 'result.json').write_text(json.dumps({'status': 'RECOVERED'}))
        assert apply_row(R, row, TOOL_SHA256) == row  # result.json status is not old_status
        assert apply_row(R, {'draw_id': 'D9', 'verdict': 'INCOMPLETE'}, TOOL_SHA256)['verdict'] == 'INCOMPLETE'
        ix = R / 'index.json'
        base = {'record': 'draw', 'model_code': 'FL', 'cell_key': 'FL.AX.H', 'context': '1M', 'status': 'counted'}
        ix.write_text(json.dumps({'records': [
            dict(base, draw_id='M1', case='mixed', start_et='2026-10-26 10:00:00 EDT'),
            dict(base, draw_id='B1', case='mixed', start_et='2026-10-26 09:00:00 EDT'),
            dict(base, draw_id='T2', case='twin', twin=True, draw_dir='logs/E39/h5/drill_T2', start_et='2026-10-26 12:00:00 EDT'),
            dict(base, draw_id='T1', case='twin', twin=True, draw_dir='logs/E39/h5/drill_T1', start_et='2026-10-26 11:00:00 EDT'),
            dict(base, draw_id='T0', case='twin', twin=True, draw_dir='x', status='failed', start_et='2026-10-26 08:00:00 EDT'),
            dict(base, draw_id='S1', case='standard'),
            dict(base, draw_id='M5', case='mixed', context='512K')]}))
        assert twin_of(ix, 'M1')[0] == twin_of(ix, 'B1')[0] == 'logs/E39/h5/drill_T1'  # one twin for every arm of the cell
        assert twin_of(ix, 'S1')[0] is None and twin_of(ix, 'M5')[0] is None and twin_of(ix, 'ZZ')[0] is None
        selfcheck_d(R)
    print('rowfix_h14 selfcheck ok')
    return 0


def selfcheck_d(R):
    def h1(t, n):
        return '[2026-10-26 %s TP0 EP0] [E39_H1] rolled back to epoch 5: extend steps [], radix_leaked_rows %d' % (t, n)
    leak = lambda t: '[2026-10-26 %s TP0 EP0] pool memory leak detected! [full] total=8, available=2' % t
    pre = lambda t: '[2026-10-26 %s TP0 EP0] Prefill batch, #new-seq: 1' % t
    cases = {'V18_H14Q30O_01': ([h1('10:00:00', 9), leak('10:00:05'), leak('10:00:06')], True),
             'V18_H14Q30O_02': ([h1('10:00:00', 9), leak('10:00:05'), pre('10:00:06')], False),  # admitted after
             'V18_H14Q30O_03': ([h1('10:00:00', 9), pre('10:00:06')], False),  # no leak line (kept tree)
             'V18_H14Q30O_04': ([h1('10:00:00', 0), leak('10:00:05')], False),  # no leaked row
             'V18_H14Q30O_05': ([leak('09:00:05'), h1('10:00:00', 9)], False),  # the leak line is before the rollback
             'V18_H14FLO_01': ([h1('10:00:00', 9), leak('10:00:05')], False)}  # not Qwen3-30B
    for did, (lines, want) in cases.items():
        d = drill(R, did)
        d.mkdir(parents=True)
        (d / 'sglang_active_X.log').write_text('\n'.join(lines) + '\n')
    (drill(R, 'V18_H14Q30O_01') / 'sglang_spare_SX.log').write_text(leak('10:00:05').replace('TP0', 'TP2') + '\n')
    (drill(R, 'V18_H14Q30O_06')).mkdir()
    (drill(R, 'V18_H14Q30O_06') / 'sglang_active_X.log').write_text('\n'.join([h1('10:00:00', 9), leak('10:00:05')]) + '\n')
    (drill(R, 'V18_H14Q30O_06') / 'sglang_spare_SX.log').write_text(pre('10:00:07') + '\n')  # admitted in another log
    cases['V18_H14Q30O_06'] = (None, False)
    for did in cases:
        (drill(R, did) / 'result.json').write_text(json.dumps({'status': 'RECOVERY_INCOMPLETE'}))
    d7 = drill(R, 'V18_H14Q30O_07')  # every request served, the leak lines at the end of the run
    d7.mkdir()
    (d7 / 'sglang_active_X.log').write_text('\n'.join([h1('10:00:00', 9), leak('10:00:05')]) + '\n')
    (d7 / 'result.json').write_text(json.dumps({'status': 'RECOVERED'}))
    cases['V18_H14Q30O_07'] = (None, False)
    for did, (_, want) in cases.items():
        assert bool(oom(str(R), did)) is want, did
    e = oom(str(R), 'V18_H14Q30O_01')
    assert e['leak_lines'] == {'sglang_active_X.log': 2, 'sglang_spare_SX.log': 1} and e['h1_lines'] == ['sglang_active_X.log:1'], e
    g = apply_row(R, {'draw_id': 'V18_H14Q30O_01', 'verdict': 'RECOVERED'})
    assert g['verdict'] == OOM and g['verdict_driver'] == 'RECOVERED' and 'radix_leaked_rows 9' in g['cause'], g
    # the reader re-read: a planted drill and record, then one change per check
    did = 'V18_H14Q30RR_01'
    d = drill(R, did)
    d.mkdir(parents=True)
    rd = 'scripts/e39/lib/h10_x_reader_y.py'
    o7 = {'verdict': 'READER_ERROR', 'rc': 124, 'global_stop': OVERRUN}
    files = {'result.json': json.dumps({'status': 'RECOVERED', 'gate_ok': True}),
             'h7_verdict.json': json.dumps(o7) + '\n', 'provenance.txt': '%s  %s\n%s  scripts/e39/x.sh\n' % ('a' * 64, rd, 'b' * 64)}
    for n, t in files.items():
        (d / n).write_text(t)
        os.utime(d / n, (1e9, 1e9))
    now = datetime.datetime.now(ZoneInfo('America/New_York'))
    rec = {'schema': READER_SCHEMA, 'draw': did, 'recorded': now.strftime('%Y-%m-%d %H:%M %Z'), 'reader': rd,
           'reader_sha256': 'a' * 64, 'drill_unchanged': True, 'original_h7': o7,
           'reread_h7': {'verdict': 'SUCCESS', 'global_stop': []}, 'result_status': 'RECOVERED'}
    rp = Path(R) / 'docs/E39/h14/reread' / ('reader_reread_%s.json' % did)
    put = lambda **k: rp.write_text(json.dumps(dict(rec, **k)))
    row = {'draw_id': did, 'verdict': 'RECOVERED'}
    put()
    g = apply_row(R, row)
    assert g['verdict'] == 'RECOVERED' and g['reread']['counted'] and 'reader re-read rule' in g['cause'] and 'READER_ERROR' in g['cause'], g
    assert counted(R, did)[0] == 'RECOVERED' and counted(R, did)[2] is True
    for bad in ({'draw': 'X'}, {'schema': 'v0'}, {'reader_sha256': 'c' * 64}, {'reader': 'scripts/e39/lib/other_reader_z.py'},
                {'original_h7': dict(o7, rc=1)}, {'original_h7': {'verdict': 'READER_ERROR', 'global_stop': OVERRUN, 'rc': 124}},
                {'reread_h7': {'verdict': 'FAIL', 'global_stop': []}}, {'reread_h7': {'verdict': 'SUCCESS', 'global_stop': ['x']}},
                {'result_status': 'RECOVERY_INCOMPLETE'}, {'drill_unchanged': False}, {'recorded': '2001-09-08 20:00 EDT'},
                {'recorded': 'soon'}):
        put(**bad)
        g = apply_row(R, row)
        assert g['verdict'] == 'READER_ERROR' and not g['reread']['counted'] and g['verdict_driver'] == 'READER_ERROR', bad
        assert counted(R, did) is None, bad
    put()
    (d / 'result.json').write_text(json.dumps({'status': 'RECOVERED', 'gate_ok': False}))
    assert apply_row(R, row)['verdict'] == 'READER_ERROR'
    (d / 'result.json').write_text(json.dumps({'status': 'RECOVERED', 'gate_ok': True}))
    os.utime(d / 'result.json', (now.timestamp() + 120, now.timestamp() + 120))
    assert apply_row(R, row)['verdict'] == 'READER_ERROR'
    os.utime(d / 'result.json', (1e9, 1e9))
    assert apply_row(R, row)['verdict'] == 'RECOVERED'
    assert apply_row(R, dict(row, verdict='INCOMPLETE')) == dict(row, verdict='INCOMPLETE')  # not a RECOVERED result
    (d / 'provenance.txt').write_text(files['provenance.txt'] + '%s  scripts/e39/lib/two_reader_b.py\n' % ('d' * 64))
    assert apply_row(R, row)['verdict'] == 'READER_ERROR'
    rp.unlink()
    g = apply_row(R, row)
    assert g['verdict'] == 'READER_ERROR' and 'no reader re-read record' in g['cause'], g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=os.environ.get('MENDSET_SCORE_VIEW') or '.')
    ap.add_argument('--draw')
    ap.add_argument('--reread', action='store_true')
    ap.add_argument('--twin-of')
    ap.add_argument('--selfcheck', action='store_true')
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    if a.twin_of:
        d, why = twin_of(a.twin_of, a.draw)
        print('%s|%s' % (str(Path(a.repo) / d) if d else '', why))  # '|': an empty dir field survives read
    elif a.reread:
        x, why = reread(a.repo, a.draw)
        print(('REREAD %s: %s' % (a.draw, reread_text(x, WORD[x['old_status']]))) if x else 'REREAD %s: none counted (%s)' % (a.draw, why))
        y, why = reader_reread(a.repo, a.draw)
        if y or not why.startswith('no reader re-read record') or h7_of(a.repo, a.draw) == 'READER_ERROR':
            print('REREAD %s: %s' % (a.draw, ('counted, ' + reader_text(y)) if y else 'reader re-read not counted (%s), h7 %s' % (
                why, h7_of(a.repo, a.draw))))
        e = oom(str(a.repo), a.draw)
        if e:
            print('OOM %s: %s' % (a.draw, oom_text(e)))
        t = idle_text(a.repo, a.draw)
        if t:
            print('IDLE %s: %s' % (a.draw, t))
    return 0


if __name__ == '__main__':
    sys.exit(main())
