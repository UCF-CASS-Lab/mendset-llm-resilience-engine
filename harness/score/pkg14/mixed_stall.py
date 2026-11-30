#!/usr/bin/env python3
"""The stall each decoding request saw after the stop of a mixed draw (a stop while one long request was mid-prefill).

Usage: mixed_stall.py <out_prefix> <draw or drill folder>...   (prints a markdown table, writes <out_prefix>.json and .md)
       mixed_stall.py --selfcheck
"""
import importlib.util, json, os, sys
from pathlib import Path

REPO = Path(os.environ.get('MENDSET_SCORE_VIEW') or os.getcwd())
B4MX = Path(__file__).resolve().parents[1] / 'lib' / 'b4mx_print.py'
PF = Path(__file__).resolve().parents[1] / 'pkg' / 'score_h13pf.py'


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stall(arr, stop):
    """arr: (token index, t_s). Returns the stall fields after `stop` (s)."""
    arr = sorted(arr, key=lambda x: x[1])
    before = [x for x in arr if x[1] <= stop]
    after = [x for x in arr if x[1] > stop]
    n0 = before[-1][0] if before else 0
    pairs = list(zip(arr, arr[1:]))[len(before) - 1:] if before else list(zip(arr, arr[1:]))
    gaps = [(q[1] - p[1], p[0]) for p, q in pairs]
    big = max(gaps) if gaps else (None, None)
    t256 = next((x[1] - stop for x in after if x[0] >= n0 + 256), None)
    r = lambda v: None if v is None else round(v, 3)
    return {'tokens_before_stop': n0, 'first_gap_s': r(gaps[0][0]) if before and gaps else None,
            'stop_to_first_token_s': r(after[0][1] - stop) if after else None,
            'max_gap_s': r(big[0]), 'max_gap_after_token': big[1],
            'sum_gaps_over_1s_s': r(sum(g for g, _ in gaps if g > 1.0)), 'stop_to_256th_token_s': r(t256)}


def baseline(d):
    mr = d / 'mixed_readings.json'
    pr = json.loads(mr.read_text()) if mr.is_file() else _mod('b4mx_print', B4MX).main(str(d))
    stop = pr['stop_login_s']
    led = {s['stream']: s for s in json.loads((d / 'streams.json').read_text())['streams']}
    arm = pr.get('arm') or json.loads((d / 'cell.json').read_text()).get('method')
    # the named long request is the one on the stopped rank (named_stream), not the first long request in prefill
    named = pr.get('named_stream')
    longr = [r for r in pr['requests'] if r.get('long') and r['phase_at_stop'] == 'prefill'
             and (named is None or r.get('stream') == named)]
    rows = []
    for q in pr['requests']:
        if q['phase_at_stop'] != 'decode':
            continue
        s = led[q['stream']]
        arr = [(x[0], x[1]) for x in s['arrivals']]
        rows.append(dict(arm=arm, draw=d.name, stream=q['stream'], kind=q.get('kind'), rank=q.get('rank'),
                         completed=bool(s.get('completed')), **stall(arr, stop)))
    src = mr.name if mr.is_file() else 'b4mx_print.py main()'
    return rows, {'draw': d.name, 'arm': arm, 'stop_s': stop, 'stop_source': src + ' stop_login_s',
                  'long_client_ttft_s': longr[0].get('client_ttft_s') if longr else None, 'ttft_source': src}


def mendset(d):
    pf = _mod('score_h13pf', PF).prefill_fields(REPO, d.name[len('drill_'):])
    stop = json.loads((d / 'target_stop.json').read_text())['login_t_send_ns'] / 1e9
    pins = {s['stream']: s for s in json.loads((d / 'streams.json').read_text())['streams']}
    bg = [json.loads(x) for x in (d / 'background.jsonl').read_text().splitlines() if x.strip()]
    ends = {e['id']: e for e in bg if e.get('ev') == 'end'}
    rows, longr = [], None
    for q in pf.get('requests', []):
        if q['kind'] == 'named long':
            longr = q
        if q.get('phase_at_stop') != 'decode':
            continue
        if q['kind'] == 'pinned':
            sid = int(q['id'].rsplit(' ', 1)[1])
            s = pins[sid]
            arr, rank, done = [(x[0], x[1]) for x in s['arrivals']], s.get('rank_asked'), bool(s.get('done'))
        else:
            e = ends[q['id']]
            sid, arr = q['id'], [(c[1], c[0] / 1e9) for c in e['chunks']]
            rank, done = e.get('dp_rank'), e.get('completion') == 'complete'
        rows.append(dict(arm='M-C mixed', draw=d.name, stream=sid, kind=q['kind'], rank=rank, completed=done,
                         **stall(arr, stop)))
    return rows, {'draw': d.name, 'arm': 'M-C mixed', 'stop_s': stop, 'stop_source': 'target_stop.json login_t_send_ns',
                  'long_client_ttft_s': longr.get('client_ttft_s') if longr else None,
                  'ttft_source': 'score_h13pf.py prefill_fields() named long row (background.jsonl end ttft_s)',
                  'outcome': pf.get('outcome')}


COLS = ['arm', 'draw', 'stream', 'kind', 'rank', 'tokens_before_stop', 'first_gap_s', 'stop_to_first_token_s',
        'max_gap_s', 'max_gap_after_token', 'sum_gaps_over_1s_s', 'stop_to_256th_token_s', 'completed']


def selfcheck():
    # tokens 1..5 every 0.1 s from 0, stop at 1.0, token 6 at 3.0, 7..9 at 3.1..3.3, token 10 at 8.3, then 0.01 s steps
    arr = [(i, 0.1 * (i - 1)) for i in range(1, 6)] + [(6, 3.0), (7, 3.1), (8, 3.2), (9, 3.3), (10, 8.3)]
    arr += [(i, 8.3 + 0.01 * (i - 10)) for i in range(11, 301)]
    s = stall(arr, 1.0)
    assert s['tokens_before_stop'] == 5 and s['max_gap_after_token'] == 9, s
    assert abs(s['first_gap_s'] - 2.6) < 1e-6 and abs(s['stop_to_first_token_s'] - 2.0) < 1e-6, s
    assert abs(s['max_gap_s'] - 5.0) < 1e-6 and abs(s['sum_gaps_over_1s_s'] - 7.6) < 1e-6, s
    assert abs(s['stop_to_256th_token_s'] - 9.81) < 1e-6, s  # token 261 at 8.3 + 2.51
    assert stall(arr[:8], 1.0)['stop_to_256th_token_s'] is None
    print('selfcheck ok')


def main(a):
    if a == ['--selfcheck']:
        return selfcheck()
    out, rows, draws = Path(a[0]), [], []
    for p in map(Path, a[1:]):
        r, m = (mendset if p.name.startswith('drill_') else baseline)(p)
        rows += r
        draws.append(m)
    md = ['| ' + ' | '.join(COLS) + ' |', '|' + '---|' * len(COLS)]
    md += ['| ' + ' | '.join(str(r[c]) for c in COLS) + ' |' for r in rows]
    md += ['', '| arm | draw | long request client TTFT (s) | source |', '|---|---|---|---|']
    md += ['| %s | %s | %s | %s |' % (m['arm'], m['draw'], m['long_client_ttft_s'], m['ttft_source']) for m in draws]
    text = '\n'.join(md)
    print(text)
    out.with_suffix('.md').write_text(text + '\n')
    out.with_suffix('.json').write_text(json.dumps({'schema': 'e39.h13.mixed_stall.v1', 'draws': draws, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
