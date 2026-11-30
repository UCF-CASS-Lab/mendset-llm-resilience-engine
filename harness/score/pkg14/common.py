#!/usr/bin/env python3
"""Shared helpers of the paper data package.
"""
import datetime
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

R = Path(os.environ.get('MENDSET_SCORE_VIEW') or os.getcwd())
S = Path(__file__).resolve().parents[1] / "pkg"
K14 = Path(__file__).resolve().parent
W = Path(os.environ.get('MENDSET_SCORE_OUT') or os.getcwd())
S14 = W
PY = Path(sys.executable)
SCORER = K14 / 'score_h14.py'
SCORER_PF = K14 / 'score_h14pf.py'
PAUSE = S14 / 'PAUSE_HELPERS'
NODES_JSON = W / 'out/peers/nodes_hsn_h14.json'  # written at run time by /peers_h14.py from the node map and DNS
ET = ZoneInfo('America/New_York')

MODELS = {'FL': 'DeepSeek-V4-Flash', 'Q30': 'Qwen3-30B-A3B-Instruct-2507', 'GR': 'Llama-3-70B-Instruct-Gradient-1048k', 'GO': 'gpt-oss-120b'}
DATASETS = {'AX': 'AgentX', 'LB': 'LongBench v2', 'SY': 'synthetic', 'S': 'synthetic'}
LOADS = {'L': 'low', 'M': 'medium', 'H': 'high', 'ONE': 'one', '': 'none'}
CTX = {'1M': '1M', '512': '512K', '512K': '512K', '256': '256K', '256K': '256K', '128K': '128K'}
ARMS = ('Mendset', 'B4F', 'B4', 'B4K', 'RB')
CELLS8 = ('FL.AX.L', 'FL.AX.M', 'FL.AX.H', 'FL.LB.L', 'FL.LB.M', 'FL.LB.H', 'Q30.AX.ONE', 'Q30.LB.ONE')
TABLE_CASES = (('1M', 'standard'), ('512K', 'standard'), ('1M', 'mixed'), ('512K', 'mixed'))  # 512K mixed
TABLE_ROWS = tuple((c, x, k) for c in CELLS8 for x, k in TABLE_CASES)  # 32 rows: cell, context, case
# the third field of a queue name: (arm, case). A token not listed is read by unknown_token().
TOKENS = {'MC': ('Mendset', 'standard'), 'MCMX': ('Mendset', 'mixed'), 'MCPM': ('Mendset', 'mixed'),
          'MCPF': ('Mendset', 'pure prefill'), 'MCCTRL': ('Mendset', 'control'), 'MCCTL': ('Mendset', 'control'),
          'B4F': ('B4F', 'standard'), 'B4': ('B4', 'standard'), 'B4K': ('B4K', 'standard'), 'RB': ('RB', 'standard'),
          'B4FMX': ('B4F', 'mixed'), 'B4MX': ('B4', 'mixed'), 'B4KMX': ('B4K', 'mixed'), 'RBMX': ('RB', 'mixed'),
          'NFM': ('Mendset', 'no-fault'), 'NFC0': ('C0', 'no-fault'), 'KNFC0': ('C0', 'no-fault'),
          'B4KNF': ('B4K', 'no-fault'), 'P3C0A': ('C0', 'no-fault'), 'P3C0S': ('C0', 'no-fault'),
          'TWMX': ('Mendset', 'twin')}
CTL4 = ('KPCTL',)
KP4 = {'KP': 'M-C keep prefix on', 'KPI': 'M-C keep prefix on', 'KPI0': 'M-C keep prefix off'}
KP_ARMS = ('M-C keep prefix on', 'M-C keep prefix off')
MC_ARMS = ('Mendset',) + KP_ARMS
# the verdicts of a mixed baseline draw (mixed_readings.json of b4mx_print.py), never the word 'mixed'
MIXV_VERDICTS = ('MIXED_RESUMED', 'MIXED_MISSED', 'NOT_RESUMED', 'OUT_OF_MEMORY', 'LOGS_MISSING')
LABELS = {'V18_H12FLLB1MHB4KR9H12_01': 'slow Lustre: the file-tier prefetch from the shared Lustre filesystem ran far'
          ' slower than in the other Flash 1M B4K draws, and the restart in the same window was slow too'}
NA_NO_LONG = 'no long request in flight on the stopped rank at the death'
NA_NO_TWIN = 'the no-fault twin of the mixed case has not run yet'


def NA(reason):
    return 'NA (reason: %s)' % reason


def now_et():
    return datetime.datetime.now(ET).strftime('%Y-%m-%d %H:%M:%S %Z')


def fmt_ts(t):
    return datetime.datetime.fromtimestamp(t, ET).strftime('%Y-%m-%d %H:%M:%S %Z')


def mtime_et(p):
    return fmt_ts(os.path.getmtime(p))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def unknown_token(tok):
    """A queue token not in TOKENS: a no-fault row when it names NF, C0 or TW (a twin), else other."""
    if any(x in tok for x in ('NF', 'C0', 'TW')):
        arm = 'Mendset' if tok.startswith(('NFM', 'MCNF', 'MNF')) else 'C0' if 'C0' in tok else 'unknown'
        return arm, 'no-fault'
    return 'unknown', 'other'


def parse_cell(name, stop_at=None):
    f = name.split('.')
    out = {'name': name, 'model_code': f[0], 'model': MODELS.get(f[0]), 'dataset_code': None, 'dataset': None,
           'context': None, 'load_code': None, 'load': None, 'cell_key': None, 'arm_token': f[2] if len(f) > 2 else None,
           'arm': 'unknown', 'case': 'other', 'twin': False}
    m = re.fullmatch(r'(AX|LB|SY|S)(1M|512K?|256K?|128K)(L|M|H|ONE)?', f[1]) if len(f) > 1 else None
    if m:
        out.update(dataset_code=m[1], dataset=DATASETS[m[1]], context=CTX[m[2]], load_code=m[3] or '',
                   load=LOADS[m[3] or ''], cell_key='%s.%s.%s' % (f[0], m[1], m[3] or ''))
    elif len(f) > 1 and f[1].startswith('W4'):
        out.update(dataset_code=f[1], dataset='synthetic (%s shape)' % f[1], cell_key='%s.%s' % (f[0], f[1]))
    if out['model'] is None or out['arm_token'] is None:
        return out
    tok = out['arm_token']
    arm, case = TOKENS.get(tok) or unknown_token(tok)
    if tok == 'MC' and len(f) > 3 and f[3] in CTL4:
        arm, case = 'Mendset', 'control'
    elif tok == 'MC' and len(f) > 3 and f[3] in KP4:
        arm = KP4[f[3]]
    if arm == 'Mendset' and case in ('standard', 'mixed', 'pure prefill') and stop_at:
        case = 'mixed' if stop_at.startswith('mixed') else 'pure prefill' if stop_at.startswith('prefill') else case
    out.update(arm=arm, case=case, twin=case == 'twin' or case == 'no-fault' and ('MX' in tok or 'TW' in tok))
    return out


def in_table(cell_key, context, case):
    return (cell_key, context, case) in TABLE_ROWS


def chrono_key(rec):
    """Time order of a draw record: the lane-log start (Eastern text, sortable), then the draw id."""
    return (rec.get('start_et') or '9999', rec.get('draw_id') or '')


def first5(recs, value, ok=lambda r: True, key=chrono_key):
    """the first 5 records in time order count. The value is the median of value(r) over the counted records
    where ok(r) holds and value(r) is a number. Returns dict(median, min, max, n_value, n, draw_ids, extra_ids)."""
    rs = sorted(recs, key=key)
    head, extra = rs[:5], rs[5:]
    vals = [value(r) for r in head if ok(r)]
    vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return {'median': statistics.median(vals) if vals else None, 'min': min(vals) if vals else None,
            'max': max(vals) if vals else None, 'n_value': len(vals), 'n': len(head),
            'draw_ids': [r.get('draw_id') for r in head], 'extra_ids': [r.get('draw_id') for r in extra]}


def fmt5(f, unit='s', nd=3):
    """'median X s (min to max, n of N)' or NA with the reason."""
    if f['median'] is None:
        return NA('no counted draw with a value' if f['n'] else 'no counted draw')
    # a count (no unit) prints whole as 787648, never 787648.0. A value with a unit keeps the float text the modules check
    r = lambda v: int(v) if not unit and float(v).is_integer() else round(v, nd)
    return '%s%s (%s to %s, %d of %d)' % (r(f['median']), ' ' + unit if unit else '', r(f['min']), r(f['max']),
                                          f['n_value'], f['n'])


_ROWS = {}


def score_row(draw_id_or_rec, index=None):
    rec = draw_id_or_rec
    if isinstance(rec, str):
        rec = next((x for x in index or () if x.get('draw_id') == rec and x.get('record') in ('draw', 'reuse')), None)
    sc = (rec or {}).get('score') or {}
    p = sc.get('path')
    if not p:
        return None
    if p not in _ROWS:
        j = read_json(p) or {}
        _ROWS[p] = {x.get('draw_id'): x for x in j.get('rows', [])}
    return _ROWS[p].get(rec['draw_id'])


def lane_nodes(lane, nodes_json=NODES_JSON):
    return list((read_json(nodes_json) or {}).get('lanes', {}).get(lane, []))


def allowed_addresses(lane, nodes_json=NODES_JSON):
    """The tier peer check allowlist of a lane: every address of both lane nodes plus extra_allowed."""
    j = read_json(nodes_json) or {}
    out = []
    for n in j.get('lanes', {}).get(lane, []):
        out += j.get(n, '').split()
    return out + j.get('extra_allowed', '').split()


def hold_label(holds):
    """'14', '13 reused' or '12 reused' (the only three labels). A group that holds draws of several prints each, joined
    by 'and'."""
    hs = {str(h) for h in holds if h}
    return ' and '.join(h for h in ('14', '13 reused', '12 reused') if h in hs) or None


def value(key, val, unit, rec_or_ids, source, basis, note='', build=None, pin_srt=None, hold=None):
    """One value dict of the module contract. rec_or_ids: an index record or a list of them (counted draws).
    Provenance is never null: a value with no counted draw carries draw_id, build and pin_srt 'none', hold '14', and its
    reason in note (the NA text of the value when the caller gives no note)."""
    rs = rec_or_ids if isinstance(rec_or_ids, list) else [rec_or_ids] if rec_or_ids else []
    ids = ' '.join(str(r.get('draw_id')) for r in rs if r.get('draw_id') and r.get('draw_id') != 'none')
    if not ids:
        why = note or (val[len('NA (reason: '):-1] if isinstance(val, str) and val.startswith('NA (reason: ') else
                       'no counted draw')
        return {'key': key, 'value': val, 'unit': unit, 'draw_id': 'none', 'build': build or 'none',
                'pin_srt': pin_srt or 'none', 'hold': hold or '14', 'source': source or NA('no source named'),
                'basis': basis, 'note': why}
    j = lambda f: ' '.join(sorted({str(r.get(f)) for r in rs if r.get(f)})) or NA('the counted draw records name no %s' % f)
    return {'key': key, 'value': val, 'unit': unit, 'draw_id': ids, 'build': build or j('build'),
            'pin_srt': pin_srt or j('pin_srt'), 'hold': hold or hold_label(r.get('hold') for r in rs) or '14',
            'source': source, 'basis': basis, 'note': note}


def na_value(key, reason, unit, source, basis):
    """The value dict of a value with no counted draw: NA (reason) with the never-null provenance of value()."""
    return value(key, NA(reason), unit, [], source, basis, note=reason)


def check_text(text):
    """The forbidden characters of every file this package writes (an em dash and a semicolon)."""
    return [c for c in (chr(0x2014), chr(0x3B)) if c in text]


def selfcheck():
    c = parse_cell('FL.AX1MH.B4FMX.R9H13-s1.q')
    assert (c['model'], c['dataset'], c['context'], c['load'], c['arm'], c['case'], c['cell_key']) == (
        'DeepSeek-V4-Flash', 'AgentX', '1M', 'high', 'B4F', 'mixed', 'FL.AX.H'), c
    c = parse_cell('Q30.AX512KONE.MC.D13C', 'mixed:196608')
    assert (c['context'], c['load'], c['arm'], c['case'], c['cell_key']) == ('512K', 'one', 'Mendset', 'mixed', 'Q30.AX.ONE')
    assert parse_cell('FL.LB512M.B4F.R9H13-s1.q')['context'] == '512K'
    assert parse_cell('FL.AX1MH.MC.F13P', 'prefill:393216')['case'] == 'pure prefill'
    assert parse_cell('Q30.S1M.MCCTL.H13-s1.q')['case'] == 'control'
    assert parse_cell('FL.W4X.MCCTRL.H13-s1.q')['case'] == 'control'
    assert parse_cell('Q30.S1M.MC.KPCTL.H14-s1.q')['case'] == 'control'
    assert parse_cell('FL.W4XK.MC.KPCTL.H14-s1.q')['case'] == 'control'
    assert parse_cell('FL.AX1MH.MC.KP.H14-s1.q')['case'] == 'standard' and parse_cell('Q30.S1M.MC.D13K')['case'] == 'standard'
    for q, a in (('Q30.AX1MONE.MC.KP.H14-s1.q', 'M-C keep prefix on'), ('FL.AX1MHI.MC.KPI.H14-s1.q', 'M-C keep prefix on'),
                 ('FL.AX1MHI0.MC.KPI0.H14-s1.q', 'M-C keep prefix off'), ('Q30.S1M.MC.KPCTL.H14-s1.q', 'Mendset'),
                 ('Q30.AX1MONE.MC.H13-s1.q', 'Mendset'), ('Q30.AX1MONE.MC.D13K', 'Mendset')):
        assert parse_cell(q)['arm'] == a, (q, parse_cell(q))
    assert parse_cell('Q30.AX1MONE.MC.KP.H14-s1.q')['cell_key'] == 'Q30.AX.ONE' and set(KP4.values()) == set(KP_ARMS)
    t = parse_cell('FL.AX1MH.NFMX.H13-s1.q')
    assert t['case'] == 'no-fault' and t['twin'] and t['arm'] == 'Mendset', t
    assert parse_cell('FL.AX1MH.NFC0.F13CH13-s1.q')['twin'] is False
    assert parse_cell('G3ROW.GPU.Q.H13-s1.q')['case'] == 'other'
    assert len(TABLE_ROWS) == 32 and len(set(TABLE_ROWS)) == 32
    recs = [{'draw_id': 'd%d' % i, 'start_et': '2026-10-25 1%d:00:00 EDT' % i, 'v': v} for i, v in enumerate([5, 1, 3, 9, 7, 2])]
    f = first5(recs, lambda r: r['v'])
    assert f['n'] == 5 and f['median'] == 5 and (f['min'], f['max']) == (1, 9) and f['extra_ids'] == ['d5'], f
    f = first5(recs, lambda r: r['v'], ok=lambda r: r['v'] > 4)
    assert f['n_value'] == 3 and f['median'] == 7, f
    assert first5([], lambda r: 1)['median'] is None and fmt5(first5([], lambda r: 1)).startswith('NA (reason: ')
    assert NA('x') == 'NA (reason: x)'
    assert check_text('a' + chr(0x3B)) and not check_text('plain, text.')
    v = value('h14.x', 1, 's', [{'draw_id': 'a', 'build': 'b1', 'hold': '14'}, {'draw_id': 'c', 'build': 'b1', 'hold': '14'}], 'f', 'r')
    assert v['draw_id'] == 'a c' and v['build'] == 'b1' and v['hold'] == '14'
    v = value('h14.x', 1, 's', [{'draw_id': 'a', 'hold': '12 reused'}, {'draw_id': 'c', 'hold': '14'}], 'f', 'r')
    assert v['hold'] == '14 and 12 reused' and v['build'].startswith('NA (reason: '), v
    for v in (value('h14.x', NA('why'), 's', [], 'f', 'r'), na_value('h14.x', 'why', 's', 'f', 'r'),
              value('h14.x', NA('why'), 's', {'record': 'gap', 'draw_id': 'none', 'hold': '14'}, 'f', 'r')):
        assert (v['draw_id'], v['build'], v['pin_srt'], v['hold'], v['note']) == ('none', 'none', 'none', '14', 'why'), v
        assert None not in v.values(), v
    assert fmt5(first5([{'v': 787648}, {'v': 787648}], lambda r: r['v']), '') == '787648 (787648 to 787648, 2 of 2)'
    assert fmt5(first5([{'v': 2.0}, {'v': 9.0}], lambda r: r['v'])) == '5.5 s (2.0 to 9.0, 2 of 2)'
    t = parse_cell('FL.AX1MH.TWMX.H13-s1.q')
    assert (t['case'], t['twin'], t['arm'], t['cell_key'], t['context']) == ('twin', True, 'Mendset', 'FL.AX.H', '1M'), t
    assert parse_cell('Q30.AX1MONE.TWMX.H13-s1.q')['cell_key'] == 'Q30.AX.ONE'
    if NODES_JSON.is_file():  # written by the first peers_h14.py run
        a = allowed_addresses('G')
        assert a and set(lane_nodes('G')) <= set(read_json(NODES_JSON)) and a[-1] in read_json(NODES_JSON)['extra_allowed'], a
    print('common selfcheck ok')


if __name__ == '__main__':
    if '--selfcheck' in sys.argv:
        selfcheck()
