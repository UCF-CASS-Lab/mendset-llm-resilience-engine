#!/usr/bin/env python3
"""draw scores: the scorer score_h13.py copied with
output paths and schema, every rule and field unchanged.

Usage: score_h14.py [--repo R] [--out ROOT] --draw ID [ID ...] [--twin DRAW=TWIN_DIR ...]
Writes under --out (default the repo): (merged by draw id, a rescore replaces its row),
/<draw_id>.csv, /<draw_id>.json. Reads draw folders only.

Rules added (one rule for every arm):
- B4F tier fields (which score_h12 fills for B4K only): tokens_restored from the tier hit
  (hicache_readings.json recovery requests), tier_bytes and tier_files from tier_receipt.json tier_bytes and tier_keys
  (the put.log totals at the draw end), tier_read_s and tier_read_bytes from tier_completeness.json tier_read (the
  receiver's get.log, first to last get after the stop), copy_complete_at_stop from tier_completeness.json, tier_medium
  from tier_receipt.json medium. B4K tier_read_s is the file observation (b4k_reader), a different measure.
- rate: 1 s bins of delivered tokens from the first request sent to the last token of the draw
  cut at 300 s before the stop is dropped), columns t_from_stop_s, all_tok_s, interrupted_tok_s.
- whole_run (item 5): requests sent, completed and lost, output tokens, and output tokens per second over the whole draw
  (first send to last token), before the stop, from the stop to the resume of the last interrupted stream, and after it.
  arrivals_after_resume_s: the last request start minus that resume (item 5 asks for at least 360 s).
- load windows (item 6): over every request of the instance, per cohort (long, anchor) and all together. before = the
  first request sent to the stop (last_300 = the 300 s before the stop), during = the stop to the resume of the last
  interrupted stream, after = that resume to the last token. TTFT p50 and p99 of the requests whose first token falls in
  the window, TPOT p50 and p99 over the per-token inter-token gaps that end in the window (each stream's death-spanning
  gap excluded, it is the pause), output tokens per second, and the request and gap counts. p99 is the max under 100
  samples (b4_metrics.quantiles).
- prefix_hit_h13: the prefix_hit reader (the Prefill batch lines of the draw's
  server logs, cached over new plus cached tokens, America/Chicago whole-second stamps) over the item 6 windows: before =
  the first request sent to the stop (the value the metrics check requires), last_300 = the 300 s before the stop (the
  window, printed beside it, not applicable when it holds no Prefill batch line), after = the resume of the last
  interrupted stream to the last token. The prefix_hit field stays as scored.
- whole_run.arrivals_exhausted: the proof that every item of the draw's own registered subset
  slot was sent on every rank (distinct request keys per rank, against all the slot's turns per dp_rank, which
  h11_longload.lb12_deal keeps), so no later arrival can exist. Only a LongBench subset is finite (one cycle).
  None for any other schema (AgentX cycles), when items were left, or when the subset is unreadable.
"""
import argparse, datetime, hashlib, json, math, sys
from pathlib import Path
from zoneinfo import ZoneInfo

CODE = Path(__file__).resolve().parents[3]
CTX = {}
A_LAST_MAX_S = 2.0  # a router-interrupted segment's last token later than hi + 2 s is not the death's (seen: hi + 0.33 s)


def setup(repo):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
    sys.dont_write_bytecode = True
    import score_h12 as H
    rate_h12 = H.rate_bins

    def rate_bins(ss, interrupted, S0):  # the bins kept for steady_ratio, the inputs kept for the rules
        CTX.update(ss=ss, interrupted=set(interrupted), S0=S0)
        return rate_h12(ss, interrupted, S0)
    H.rate_bins = rate_bins
    logs_h12 = H.server_logs

    def server_logs(repo, d, kind, lo, hi):  # the paths kept, the inputs kept for the windows
        CTX.update(repo=repo, d=d, logs=lambda lo2, hi2: logs_h12(repo, d, kind, lo2, hi2))
        return logs_h12(repo, d, kind, lo, hi)
    H.server_logs = server_logs
    streams_h12, classify_h12 = H.load_streams, H.classify

    def load_streams(F, d, kind):  # adds a_last: the last token the dead instance delivered (router-interrupted A segment)
        ss = streams_h12(F, d, kind)
        if kind == 'b4':
            # a second pass over streams.json (up to 961 MB), cheaper than forking score_h12.load_streams
            cut = {o['stream']: g[0].get('t_last') for o in F.iter_streams(d / 'streams.json')
                   if o.get('instance', 'A') == 'A' for g in [o.get('segments') or [{}]] if g[0].get('router_interrupted')}
            for s in ss:
                s['a_last'] = cut.get(s['id'])
        return ss
    H.load_streams = load_streams

    def classify(F, s, w):  # the death-spanning gap starts at a_last when the delivery lag passes hi + SLACK_S
        a = s.get('a_last')
        if isinstance(a, (int, float)) and w['hi'] < a <= w['hi'] + A_LAST_MAX_S:
            w = dict(w, hi=a)
        return classify_h12(F, s, w)
    H.classify = classify
    return H


def prefix_hit_h13(H, d, paths, wins):
    """score_h12.prefix_hit's line rule over the windows {name: (test(t), text)}, t the line's whole-second stamp."""
    acc = {g: [0, 0] for g in wins}
    for p in paths:
        with open(p, errors='replace') as fh:
            for ln in fh:
                m = H.PREFILL.match(ln) if 'Prefill batch' in ln else None
                if not m:
                    continue
                t = H.log_t(m.group(1))
                for g, (inside, _) in wins.items():
                    if inside(t):
                        acc[g][0] += int(m.group(3))
                        acc[g][1] += int(m.group(2)) + int(m.group(3))
    files = [p.name if p.parent == d else str(p) for p in paths]
    out = {g: H.r3(c / n) if n else H.nil('no Prefill batch line %s in %s' % (wins[g][1], ', '.join(files) or
                                                                              'no server log of the draw'))
           for g, (c, n) in acc.items()}
    if not acc['last_300'][1]:  # the sub-window is printed beside the before value, never required
        out['last_300'] = 'not applicable (no Prefill batch line %s, %s)' % (wins['last_300'][1], 'the before window holds %d'
                                                                              ' prefilled tokens' % acc['before'][1])
    out['windows_from_stop_s'] = {g: wins[g][1] for g in wins}
    out['files'] = files
    return out


def exhausted_proof(repo, d, ss):
    try:
        if (d / 'cell.json').is_file():  # B4 kind: the cell names the subset, its slot and load=<kind>:<sessions per rank>
            c = json.loads((d / 'cell.json').read_text())
            sub, slot, k = Path(c['subset']), c['slot'], int(str(c['load']).split(':')[1])
        else:  # drill: draw.json h11_load
            c = json.loads((d / 'draw.json').read_text())
            sub, slot, k = Path(c['h11_load']['subset']), c['slot'], int(c['h11_load']['sessions_per_rank'])
        sj = json.loads((sub if sub.is_absolute() else repo / sub).read_text())
        # only the LongBench subset is finite (h11_longload max_cycles 1), AgentX and LongBench cycle
        if sj.get('schema') != 'e39.h12.longbench_subset.v1' or not 1 <= k <= sj['sessions_per_rank_max']:
            return None
        items = {}
        for x in sj['slots']:
            for s in x['sessions'] if x['slot'] == slot else ():  # lb12_deal deals every slot turn, rank totals kept
                items[s['dp_rank']] = items.get(s['dp_rank'], 0) + len(s['turns'])
    except (OSError, KeyError, ValueError, IndexError, TypeError, AttributeError):
        return None
    sent = {}
    for s in ss:
        if s['cohort'] == 'long' and s['start'] is not None:  # a resent request counts once
            sent.setdefault(s['rank'] if s['rank'] is not None else 0, set()).add(s['key'])
    if not items or any(len(sent.get(rk, ())) < n for rk, n in items.items()):
        return None
    return '%s slot %s: every item sent (%s)' % (sub.name, slot, ', '.join(
        'rank %s %d of %d' % (rk, len(sent.get(rk, ())), n) for rk, n in sorted(items.items())))


def bins_full(ss, interrupted, S0):
    starts = [s['start'] for s in ss if s['start'] is not None]
    bins = {int(math.floor(min(starts) - S0)): [0, 0]} if starts else {}
    for s in ss:
        prev = 0
        for t, tok in s['pts']:
            d, prev = max(0, tok - prev), max(prev, tok)
            b = bins.setdefault(int(math.floor(t - S0)), [0, 0])
            b[0] += d
            if s['id'] in interrupted:
                b[1] += d
    return bins


def write_rate(path, bins):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as fh:
        fh.write('t_from_stop_s,all_tok_s,interrupted_tok_s\n')
        for k in range(min(bins), max(bins) + 1) if bins else ():
            fh.write('%d,%d,%d\n' % (k, *bins.get(k, [0, 0])))
    return sum(1 for _ in path.open()) - 1


def b4f_tier(H, repo, r):
    """The B4F tier fields (module rule). Other arms keep the values."""
    if r.get('arm') == 'B4KMX' and r.get('draw_dir'):
        b4k_mixed_tier(H, repo, r)
    if r.get('arm') not in ('B4F', 'B4FMX') or not r.get('draw_dir'):
        return
    d = repo / r['draw_dir']
    r['tokens_restored'] = (r.get('tier_hit') or {}).get('restored', H.nil('hicache_readings.json recovery requests'))
    if r['arm'] == 'B4FMX' and not isinstance(r['tokens_restored'], int):  # the B4F driver's own reading, 0 a value
        r['tokens_restored'], _ = H.first_key(d, ('hicache_readings.json',), ('tokens_restored',))
    r['tier_bytes'], _ = H.first_key(d, ('tier_receipt.json',), ('tier_bytes',))
    r['tier_files'], _ = H.first_key(d, ('tier_receipt.json',), ('tier_keys',))
    r['copy_complete_at_stop'], _ = H.first_key(d, ('tier_completeness.json', 'hicache_readings.json'),
                                                ('copy_complete_at_stop',))
    r['tier_medium'], _ = H.first_key(d, ('tier_receipt.json',), ('medium',))
    tr, _ = H.first_key(d, ('tier_completeness.json',), ('tier_read',))
    ok = isinstance(tr, dict)
    r['tier_read_s'] = H.r3(tr.get('read_s')) if ok and tr.get('read_s') is not None else H.nil('tier_completeness.json tier_read.read_s')
    r['tier_read_bytes'] = tr.get('bytes') if ok and tr.get('bytes') is not None else H.nil('tier_completeness.json tier_read.bytes')
    r['tier_rule_b4f'] = 'score_h13.py b4f_tier (module rule)'


def b4k_mixed_tier(H, repo, r):
    """rule: the score_h12 B4K tier reads, unchanged, for a mixed B4K row (arm B4KMX), tokens_restored printed even
    when 0."""
    d = repo / r['draw_dir']
    r['tokens_restored'] = (r.get('tier_hit') or {}).get('restored')
    if not isinstance(r['tokens_restored'], int):
        r['tokens_restored'], _ = H.first_key(d, ('hicache_readings.json',), ('tokens_restored', 'restored'))
    r['tier_bytes'], _ = H.first_key(d, ('tier_cleanup.json', 'tier_receipt.json'), ('published_bytes', 'tier_bytes', 'bytes'))
    r['tier_files'], _ = H.first_key(d, ('tier_cleanup.json', 'tier_receipt.json'), ('published_files', 'tier_files', 'files'))
    r['tier_read_s'], _ = H.first_key(d, ('tier_receipt.json', 'tier_cleanup.json', 'hicache_readings.json'),
                                      ('tier_read_s', 'read_s', 'file_observation_s'))
    r['copy_complete_at_stop'], _ = H.first_key(d, ('tier_receipt.json', 'hicache_readings.json', 'summary.json'),
                                                ('copy_complete_at_stop',))
    r['tier_medium'], _ = H.first_key(d, ('tier_receipt.json',), ('medium', 'root'))
    r['tier_rule_b4k_mixed'] = 'score_h14.py b4k_mixed_tier (the score_h12 B4K reads)'


def h13_fields(H, bm, r, out, did):
    ss, S0, inter = CTX['ss'], CTX['S0'], CTX['interrupted']
    # the per-stream death-spanning gap (the scorer's span_gap, rounded to 1 ms in the row, so compared within 2 ms)
    death = {p['id']: (p.get('t_prev'), p.get('t_next')) for p in r.get('streams', []) if p.get('class') == 'gap'}
    R = max((b for a, b in death.values() if b is not None), default=None)
    t_first = min((s['start'] for s in ss if s['start'] is not None), default=None)
    t_last = max((t for s in ss for t, _ in s['pts']), default=None)
    if t_first is None or t_last is None:
        return {'status': 'no request start or no token'}
    win = {'before': (t_first, S0), 'last_300': (S0 - 300, S0), 'during': (S0, R if R is not None else S0),
           'after': (R, t_last) if R is not None else None}
    acc = {c: {w: {'ttft': [], 'tpot': [], 'tok': 0, 'req': 0} for w in win} for c in ('long', 'anchor', 'all')}
    for s in ss:
        dg = death.get(s['id'])
        for c in (s['cohort'], 'all'):
            if c not in acc:
                continue
            for w, span in win.items():
                if span is None:
                    continue
                lo, hi = span
                if s['pts'] and lo <= s['pts'][0][0] < hi + (1e-9 if w == 'after' else 0):
                    acc[c][w]['req'] += 1
                    if s['start'] is not None:
                        acc[c][w]['ttft'].append(s['pts'][0][0] - s['start'])
                for i, (t1, k1) in enumerate(s['pts']):
                    if not (lo <= t1 < hi or (w == 'after' and t1 == hi)):
                        continue
                    t0, k0 = s['pts'][i - 1] if i else (None, 0)
                    acc[c][w]['tok'] += max(0, k1 - k0)
                    if i and k1 > k0 and not (dg and abs(t0 - dg[0]) < 2e-3 and abs(t1 - dg[1]) < 2e-3):  # the first chunk is the TTFT
                        acc[c][w]['tpot'] += [(t1 - t0) / (k1 - k0)] * (k1 - k0)
    lw = {}
    for c, ws in acc.items():
        lw[c] = {}
        for w, a in ws.items():
            if win[w] is None:
                lw[c][w] = 'not applicable (no resume)'
                continue
            dur = win[w][1] - win[w][0]
            row = {'window_s': H.r3(dur), 'requests': a['req'], 'gaps': len(a['tpot']), 'output_tokens': a['tok'],
                   'output_tok_s': H.r3(a['tok'] / dur) if dur > 0 else None}
            for m in ('ttft', 'tpot'):
                q = bm.quantiles(a[m])
                row[m] = {'p50_s': H.r3(q['p50']), 'p99_s': H.r3(q['p99'] if q['p99'] is not None else q['max']),
                          'p99_label': q['p99_label'], 'n': q['n']}
            lw[c][w] = row
    bins = bins_full(ss, inter, S0)
    rp = out / 'docs/E39/h14/figdata/rate' / (did + '.csv')
    rows = write_rate(rp, bins)
    tok = lambda lo, hi: sum(max(0, k1 - k0) for s in ss for (t0, k0), (t1, k1) in zip([(None, 0)] + s['pts'], s['pts'])
                             if lo <= t1 < hi or t1 == hi == t_last)
    span = lambda lo, hi: H.r3(tok(lo, hi) / (hi - lo)) if hi is not None and lo is not None and hi > lo else None
    starts = [s['start'] for s in ss if s['start'] is not None]
    whole = {'requests_sent': len(starts), 'completed': sum(1 for s in ss if s['done']), 'lost': r.get('lost_requests'),
             'output_tokens': tok(t_first, t_last), 'first_send_from_stop_s': H.r3(t_first - S0),
             'last_token_from_stop_s': H.r3(t_last - S0), 'resume_last_from_stop_s': H.r3(R - S0) if R else None,
             'tok_s_whole': span(t_first, t_last), 'tok_s_before': span(t_first, S0),
             'tok_s_stop_to_resume': span(S0, R) if R else None, 'tok_s_after': span(R, t_last) if R else None,
             'arrivals_after_resume_s': H.r3(max(starts) - R) if R and starts else None, 'arrivals_rule_s': 360}
    whole['arrivals_exhausted'] = exhausted_proof(CTX['repo'], CTX['d'], ss)
    wp = out / 'docs/E39/h14/whole_run' / (did + '.json')
    wp.parent.mkdir(parents=True, exist_ok=True)
    wp.write_text(json.dumps(whole, indent=1) + '\n')
    # windows on the server log clock: a line stamped second s holds lines from s to s + 1, so the first send's
    # own second counts (stamp > t_first - 1), last_300 and after keep the bounds
    wins = {'before': (lambda t: t_first - 1 < t < S0, 'from the first request sent (%+.1f s) to the stop' % (t_first - S0)),
            'last_300': (lambda t: S0 - H.BEFORE_S <= t < S0, 'in the %.0f s before the stop' % H.BEFORE_S),
            'after': ((lambda t: R <= t <= t_last) if R is not None else (lambda t: False),
                      'from the resume (%s s) to the last token (%+.1f s)' % (whole['resume_last_from_stop_s'], t_last - S0))}
    phh = prefix_hit_h13(H, CTX['d'], CTX['logs'](t_first - 1, t_last), wins)
    return {'load_windows_h13': lw, 'whole_run': whole, 'whole_run_json': str(wp.relative_to(out)), 'prefix_hit_h13': phh,
            'rate_csv_h13': str(rp.relative_to(out)) if rows > 0 else 'no rows', 'rate_rows_h13': rows,
            'rate_span_s': [min(bins) if bins else None, max(bins) if bins else None]}


def ablation(repo, did, r):
    d = repo / 'logs/E39/h5' / ('drill_' + did)
    reg = d / 'h10_registration.json'
    if not reg.is_file():
        return
    raw = reg.read_bytes()
    want = json.loads((d / 'draw.json').read_text()).get('h10_registration_sha256') if (d / 'draw.json').is_file() else None
    if want is not None and hashlib.sha256(raw).hexdigest() != want:
        raise ValueError('%s: h10_registration.json differs from draw.json h10_registration_sha256' % did)
    if json.loads(raw).get('ablation'):
        r['ablation'], r['arm'] = json.loads(raw)['ablation'], 'M-C ablation'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--repo', default=str(CODE))
    ap.add_argument('--out')
    ap.add_argument('--draw', nargs='+', required=True)
    ap.add_argument('--twin', nargs='*', default=[])
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    out = Path(a.out).resolve() if a.out else repo
    H = setup(repo)
    S, F = H.libs(repo)
    F.selftest()
    bm = S.load_b4_metrics(repo)
    twins = dict(t.split('=', 1) for t in a.twin)
    sp = out / 'docs/E39/h14/score_h14.json'
    old = json.loads(sp.read_text()) if sp.exists() else {'rows': []}
    rows = {x['draw_id']: x for x in old['rows']}
    for did in a.draw:
        sys.stderr.write('scoring %s\n' % did)
        CTX.clear()
        r = H.score_draw(S, F, bm, repo, out / 'docs/E39/h14/h12rule', did, twins)
        b4f_tier(H, repo, r)
        if r.get('status') == 'computed' and CTX:
            r['h13'] = h13_fields(H, bm, r, out, did)
        ablation(repo, did, r)
        r['rule_h13'] = 'score_h13.py'
        r['rule_h14'] = 'score_h14.py (a copy of score_h13.py, h14 paths)'
        rows[did] = r
    gen = datetime.datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M:%S %Z')
    res = {'schema': 'e39.h14.score.v1', 'generated': gen, 'rule_h12': H.__doc__.split('Rules, the same for every arm:')[1].split(
        'Writes under')[0].strip(), 'rule_h13': __doc__.split('Rules added')[1].strip(), 'rows': list(rows.values())}
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp = sp.with_name(sp.name + '.tmp')
    tmp.write_text(json.dumps(res, indent=1, default=str) + '\n')
    tmp.replace(sp)
    print('%s rows=%d scored=%s' % (sp, len(rows), ' '.join('%s:%s' % (d, rows[d].get('status')) for d in a.draw)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
