#!/usr/bin/env python3
"""The draw index of the paper data package. The starts
are read from the first line of G.lane.log, the scores from score folders, and an
arm with no counted draw reuses the table arm (h13_reuse).
The draw index of the paper data package.
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
sys.path.insert(0, str(C.W / 'h14'))
import rowfix_h14 as RF  # noqa: E402

TS = r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (?:EDT|EST)'
RE_START_LANE = re.compile(TS + r' start (\S+) lane (\S+) plan (\S+) slot (\S+)\s*(.*)$')
RE_START_B4 = re.compile(TS + r' start (\S+) point (\S+) launch (\d+) A (\S+) stop rank (\d+)')
RE_VERDICT = re.compile(TS + r' verdict (\S+): (.*)$')
RE_RESULT = re.compile(TS + r' result (\S+) valid (\d+) not_interrupted (\d+): (.*)$')
RE_MIXV = re.compile(TS + r' (B4FMX|B4MX|B4KMX|RBMX) (\S+): (\S+) ?(.*)$')
RE_QSTART = re.compile(TS + r' queue \S+ starts on \S+: A (\w+):(\w+):')
RE_ANY_TS = re.compile(TS)
SCORE_STATUSES = ('counted', 'parked control', 'no stop reached')
SCOPE_CASES = ('no-fault', 'control', 'twin')
NOSTOP = 'no target_stop.json death window'


def qdir(R):
    return Path(R) / 'logs/E39/h8/queue'


def read_queues(R):
    """{queue name: header dict} for every *.q file, with the row draw id and the marker state."""
    out = {}
    for q in sorted(qdir(R).glob('*.q')):
        lines = q.read_text(errors='replace').splitlines()
        h = {'queue': q.name, 'queue_file': str(q.relative_to(R)), 'comments': [], 'row': None, 'draw_id': None}
        for ln in lines:
            if ln.startswith('#!'):
                k, _, v = ln[2:].partition(' ')
                h.setdefault('hdr', {}).setdefault(k, v.strip())
            elif ln.startswith('#'):
                h['comments'].append(ln[1:].strip())
            elif ln.strip() and h['row'] is None:
                h['row'], h['draw_id'] = ln.strip(), ln.split()[0]
        h['marker'] = next(({'kind': s, 'text': (q.parent / (q.name + '.' + s)).read_text(errors='replace').strip()[:300]}
                            for s in ('DONE', 'FAIL', 'SKIP') if (q.parent / (q.name + '.' + s)).exists()), None)
        m = re.search(r'stop_at=(\S+)', h['row'] or '')
        h['stop_at'] = m[1] if m else None
        m = re.search(r'build=(\S+)', h['row'] or '')
        h['row_build'] = m[1] if m else None
        out[q.name] = h
    return out


def plan_lanes(R):
    """{queue name: [lanes whose plan lists it]}"""
    out = defaultdict(list)
    for lane in ('G', 'R', 'Q'):
        p = qdir(R) / (lane + '.plan')
        for ln in p.read_text().splitlines() if p.exists() else ():
            for t in ln.split():
                if t.endswith('.q') and not ln.lstrip().startswith('#'):
                    out[t].append(lane)
    return out


def scan_logs(R, t0):
    """Start, end and verdict events of every draw from the lane, slot and queue logs, at or after t0."""
    ev = defaultdict(lambda: {'starts': [], 'verdicts': [], 'results': [], 'mixv': [], 'qstart': None})
    files = [qdir(R) / ('%s.lane.log' % l) for l in 'GRQ'] + [qdir(R) / ('%s.slot.%s.log' % (l, s)) for l in 'GRQ'
                                                             for s in ('active', 'spare')] + sorted(qdir(R).glob('*.q.log'))
    qlast = {}
    for f in files:
        if not f.exists():
            continue
        slot = f.name.split('.')[2] if '.slot.' in f.name else None
        qname = f.name[:-4] if f.name.endswith('.q.log') else None
        qs = None
        for i, ln in enumerate(f.read_text(errors='replace').splitlines(), 1):
            m = RE_ANY_TS.match(ln)
            if not m or m[1] < t0:
                continue
            src = '%s:%d' % (f.relative_to(R), i)
            if qname:
                qlast[qname] = (m[1], src)
            x = RE_QSTART.match(ln)
            if x:
                qs = (x[2], x[3])
            x = RE_START_LANE.match(ln)
            if x:
                ev[x[2]]['starts'].append({'t': x[1], 'lane': x[3], 'plan': x[4], 'slot': slot or 'lane', 'src': src, 'rest': x[6]})
                continue
            x = RE_START_B4.match(ln)
            if x:
                ev[x[2]]['starts'].append({'t': x[1], 'lane': qs[0] if qs else None, 'node': x[5], 'stop_rank': int(x[6]),
                                           'launch': int(x[4]), 'slot': 'b4', 'src': src, 'queue_log': qname})
                continue
            x = RE_VERDICT.match(ln)
            if x:
                ev[x[2]]['verdicts'].append({'t': x[1], 'text': x[3].strip(), 'src': src})
                continue
            x = RE_RESULT.match(ln)
            if x:
                ev[x[2]]['results'].append({'t': x[1], 'valid': int(x[3]), 'not_interrupted': int(x[4]), 'text': x[5].strip(),
                                            'src': src})
                continue
            x = RE_MIXV.match(ln)
            if x:
                ev[x[3]]['mixv'].append({'t': x[1], 'kind': x[2], 'verdict': x[4], 'text': x[5][:400], 'src': src})
    return ev, qlast


def score_candidates(R):
    """Every score_h13.json the package may read: [(mtime, path, {draw_id: row summary})]."""
    globs = [C.W.glob('runs/*/docs/E39/h14/score_h14.json'), C.W.glob('scores/*/docs/E39/h14/score_h14.json')]
    out = []
    for p in (p for g in globs for p in g):
        j = C.read_json(p)
        if not j:
            continue
        rows = {}
        for x in j.get('rows', []):
            rows[x.get('draw_id')] = {k: x.get(k) for k in ('status', 'verdict', 'arm', 'build', 'pin_srt', 'tree', 'pause_s',
                                                             'cause', 'ablation')}
            rows[x['draw_id']]['has_pf'] = 'prefill_stop_h13' in x
            rows[x['draw_id']]['has_h13'] = 'h13' in x
        out.append((os.path.getmtime(p), p, j.get('generated'), rows))
    return sorted(out, key=lambda t: -t[0])


def pick_score(did, needs_pf, cands, t_sc, t_pf):
    for mt, p, gen, rows in cands:
        r = rows.get(did)
        if r is None or mt < t_sc or (needs_pf and (not r['has_pf'] or mt < t_pf)):
            continue
        return {'path': str(p), 'file_mtime': C.fmt_ts(mt), 'generated': gen, 'scorer': str(C.SCORER_PF if needs_pf else C.SCORER),
                'row': r}
    older = [p for mt, p, gen, rows in cands if did in rows]
    return {'older': [str(p) for p in older]} if older else None


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def clean(v):
    return None if v is None or (isinstance(v, str) and v.startswith('not in log')) else v


def status_of(r):
    sc = (r.get('score') or {}).get('row') or {}
    if not r.get('end_et'):
        mk = r.get('queue_marker')
        if mk:  # the queue ended (DONE or FAIL marker) and the draw wrote no end line
            return 'invalid', 'queue %s marker with no verdict or result line: %s' % (mk['kind'], mk['text'])
        return 'not finished', 'started %s, no verdict or result line yet' % r['start_et']
    if r['case'] == 'other':
        return 'other', 'not a package row (queue %s)' % r.get('queue')
    if r['case'] == 'control':
        if r.get('h7_verdict') == 'PARKED_AS_DESIGNED':
            return 'parked control', 'h7_verdict.json PARKED_AS_DESIGNED (a safety control, never a dataset result)'
        rr = r.get('h7_reread') or {}
        if r.get('h7_verdict') == 'INVALID' and rr.get('original') == 'INVALID' and rr.get('verdict') == 'PARKED_AS_DESIGNED':
            return 'parked control', ('h7_verdict.json %s, read again once: PARKED_AS_DESIGNED in %s (reader %s %s, rule: %s). '
                                      'The original h7_verdict.json is kept' % (r.get('h7_verdict'), rr.get('source'),
                                      rr.get('reader'), str(rr.get('reader_sha256'))[:16], rr.get('rule')))
        if r.get('h7_verdict') == 'INVALID':
            return 'control invalid', 'h7_verdict.json INVALID: the control reading is invalid, not a gate that missed a fault'
        return 'control failed', 'h7_verdict.json %s' % r.get('h7_verdict')
    pw = r.get('placement_why') or ''
    if 'missed the prefill' in pw:
        return 'missed band', 'placement.json: %s' % pw
    mx = r.get('mixed') or {}
    if r['kind'] == 'b4' and r['case'] == 'mixed':  # the verdict of mixed_readings.json (b4mx_print.py) decides
        v = mx.get('verdict')
        if not mx:
            mk = r.get('queue_marker')
            return ('invalid', 'queue %s marker and no mixed_readings.json' % mk['kind']) if mk else (
                'not finished', 'no mixed_readings.json yet (the mixed print runs after the driver)')
        if v == 'LOGS_MISSING':
            return 'invalid', 'mixed_readings.json LOGS_MISSING: no failed or receiver log, never a pass'
        if v == 'MIXED_MISSED' or mx.get('case_landed') is not True:
            return 'missed band', 'mixed_readings.json %s, case_landed %s: not a result of the case (%s)' % (
                v, mx.get('case_landed'), mx.get('miss_reason'))
        if r.get('anchors_valid') is not True:
            return 'invalid', 'the anchors summary reads valid %s: %s' % (r.get('anchors_valid'), r.get('invalid_reasons'))
        if v == 'MIXED_RESUMED':
            return 'counted', 'mixed_readings.json MIXED_RESUMED, case_landed true'
        # landed (b4mx_queue_h13.sh landed()), the arm did not resume: an outcome of the case, never a pass
        return 'counted', 'mixed_readings.json %s, case_landed true: the case landed and the arm did not resume' % v
    if mx and mx.get('case_landed') is False:
        return 'missed band', 'mixed_readings.json case_landed false: %s' % mx.get('miss_reason')
    lv = r.get('lane_verdict') or ''
    if r.get('h7_verdict') == 'INVALID' or lv.startswith('INVALID') or 'INVALID' in str(sc.get('cause') or ''):
        return 'invalid', 'verdict %s, h7 %s, score cause %s' % (lv[:120], r.get('h7_verdict'), sc.get('cause'))
    if r['kind'] == 'b4':
        if r.get('valid') == 0 or r.get('summary_valid') is False:
            return 'invalid', 'driver valid false: %s' % (r.get('invalid_reasons') or r.get('result_text'))
        if r.get('valid') is None:
            mk = r.get('queue_marker') or {}
            return 'invalid', 'no driver result line, queue %s: %s' % (mk.get('kind'), mk.get('text'))
    if r['case'] in ('no-fault', 'twin'):
        return ('counted', 'no-fault row ran its load') if lv.startswith('SUCCESS') else ('failed', 'verdict %s' % lv[:160])
    if str(sc.get('status') or '').startswith(NOSTOP):
        return 'no stop reached', 'score status: %s (no fault injected)' % sc.get('status')
    if r['kind'] == 'b4' and r.get('not_interrupted'):
        return 'counted', C.NA_NO_LONG
    return 'counted', 'reached its stop, verdict %s' % (r.get('verdict') or lv[:60])


def make_draw_records(R, queues, ev, qlast, plans):
    by_id = {h['draw_id']: h for h in queues.values() if h['draw_id']}
    recs = []
    for did, e in sorted(ev.items()):
        if not e['starts']:
            continue
        h = by_id.get(did) or {}
        hdr = h.get('hdr', {})
        st = sorted(e['starts'], key=lambda s: s['t'])
        s0 = st[0]
        kind = 'b4' if (Path(R) / 'logs/E39/h8/b4' / ('draw_' + did)).is_dir() or s0['slot'] == 'b4' else 'drill'
        dd = Path(R) / 'logs/E39/h8/b4' / ('draw_' + did) if kind == 'b4' else Path(R) / 'logs/E39/h5' / ('drill_' + did)
        reg = C.read_json(dd / 'h10_registration.json') or {}
        stop_at = reg.get('stop_at') or h.get('stop_at')
        cell = C.parse_cell(h.get('queue') or hdr.get('cell') or did, stop_at)
        lane = s0.get('lane') or (hdr.get('eligible') or '').split(' ')[0] or None
        r = {'record': 'draw', 'hold': '14', 'draw_id': did, 'queue': h.get('queue'), 'queue_file': h.get('queue_file'),
             'cell_header': hdr.get('cell'), 'seed': hdr.get('seed'), 'group': hdr.get('group'), 'eligible': hdr.get('eligible'),
             'row': h.get('row'), 'stop_at': stop_at, 'queue_marker': h.get('marker'),
             'plan_lanes': plans.get(h.get('queue'), []), 'kind': kind, 'lane': lane,
             'nodes': C.lane_nodes(lane) if lane else [], 'slot': s0['slot'], 'start_et': s0['t'] + ' EDT',
             'start_source': s0['src'], 'starts': len(st), 'stop_rank': s0.get('stop_rank'),
             'draw_dir': str(dd.relative_to(R)) if dd.is_dir() else None, 'comment': ' '.join(h.get('comments', []))[:600]}
        r.update({k: cell[k] for k in ('model_code', 'model', 'dataset', 'context', 'load', 'cell_key', 'arm', 'case',
                                       'arm_token')})
        r['twin'] = bool(cell['twin'] or (cell['case'] == 'no-fault' and (
            'twin' in r['comment'].lower() or (stop_at or '').startswith('mixed'))))
        v = sorted(e['verdicts'], key=lambda x: x['t'])
        res = sorted(e['results'], key=lambda x: x['t'])
        mv = sorted(e['mixv'], key=lambda x: x['t'])
        r['lane_verdict'] = v[-1]['text'][:400] if v else None
        r['verdict_source'] = (v or res or [{}])[-1].get('src')
        if res:
            r.update(valid=res[-1]['valid'], not_interrupted=res[-1]['not_interrupted'], result_text=res[-1]['text'])
        else:
            r.update(valid=None, not_interrupted=None)
        mv = [x for x in mv if x['verdict'] in C.MIXV_VERDICTS]  # 'mixed validation landed_resumed' is not a verdict line
        if mv:
            r['mixed_line'] = {'verdict': mv[-1]['verdict'], 'text': mv[-1]['text'], 'src': mv[-1]['src']}
        end = (mv[-1]['t'] if mv else res[-1]['t'] if res else v[-1]['t'] if v else None)
        mk = h.get('marker')
        if end is None and kind == 'b4' and mk and h.get('queue') in qlast:  # a B4 queue that ended with no result line
            end = qlast[h['queue']][0]
        r['end_et'] = end + ' EDT' if end else None
        r['h7_verdict'] = (C.read_json(dd / 'h7_verdict.json') or {}).get('verdict')
        rr = sorted((Path(R) / 'docs/E39/h14').glob('*/control_reread_%s.json' % did))
        if rr:
            x = (C.read_json(rr[0]) or {}) if len(rr) == 1 else {}  # two files: no re-read is taken
            y = x.get('reread') or {}
            r['h7_reread'] = {'verdict': x.get('verdict'), 'original': y.get('original'), 'reader': y.get('reader'),
                              'reader_sha256': y.get('reader_sha256'), 'rule': y.get('rule'),
                              'source': ', '.join(str(p.relative_to(R)) for p in rr)}
        pl = C.read_json(dd / 'placement.json') or {}
        r['placement_why'] = pl.get('why') if pl.get('valid') is False else None
        sm = C.read_json(dd / 'summary.json')
        r['summary_valid'] = sm.get('valid') if sm else None
        r['invalid_reasons'] = sm.get('invalid_reasons') if sm else None
        mr = C.read_json(dd / 'mixed_readings.json')
        r['mixed'] = {k: mr.get(k) for k in ('verdict', 'case_landed', 'miss_reason', 'selector')} if mr else None
        sa = C.read_json(dd / 'summary_anchors.json')  # the anchors' own summary, kept by the B4MX mixed validation
        r['anchors_valid'] = sa.get('valid') if sa else r['summary_valid']
        lvw = (r['lane_verdict'] or '').split(':')[0].split(' ')[0] or None
        mxv = (r['mixed'] or {}).get('verdict') or (mv[-1]['verdict'] if mv else None)
        r['verdict'] = (mxv if kind == 'b4' and r['case'] == 'mixed' else
                        ('RECOVERED' if 'recovered True' in res[-1]['text'] else 'NOT_RECOVERED') if res else lvw)
        r['verdict_file'] = str((dd / 'mixed_readings.json').relative_to(R)) if mr and kind == 'b4' else None
        if r['case'] == 'twin':
            tc = next((C.read_json(Path(R) / t) for t in (r.get('row') or '').split()[1:] if t.endswith('.json')), None) or {}
            m = tc.get('matched') or {}
            r['twin_matched_draw'] = m.get('draw') or C.NA('the twin cell file names no matched draw')
            r['twin_matched_queue'] = m.get('queue') or C.NA('the twin cell file names no matched queue')
        r['build_row'] = h.get('row_build')
        recs.append(r)
    return recs


def needs_pf(R, r):
    return r['kind'] == 'drill' and bool((C.read_json(Path(R) / r['draw_dir'] / 'h10_registration.json') or {}).get('stop_at')) \
        if r.get('draw_dir') else False


def in_scope(r):
    return C.in_table(r['cell_key'], r['context'], r['case']) or r['case'] in SCOPE_CASES or r['twin']


def draw_build(R, r):
    """build, srt and tree from the draw folder's draw.json or cell.json, else the cell file the queue row names."""
    files = [Path(R) / r['draw_dir'] / n for n in ('draw.json', 'cell.json')] if r.get('draw_dir') else []
    files += [Path(R) / t for t in (r.get('row') or '').split()[1:3] if t.endswith('.json')]
    for f in files:
        j = C.read_json(f) or {}
        got = {k: j[k] for k in ('build', 'srt', 'pin_srt', 'tree') if isinstance(j.get(k), str)}
        if got.get('build'):
            return dict(got, _src=str(f.relative_to(R)))
    return {}


def attach_scores(R, recs, cands):
    t_sc, t_pf = os.path.getmtime(C.SCORER), os.path.getmtime(C.SCORER_PF)
    sha = {str(C.SCORER): C.sha256(C.SCORER), str(C.SCORER_PF): C.sha256(C.SCORER_PF)}
    for r in recs:
        pf = needs_pf(R, r)
        s = pick_score(r['draw_id'], pf, cands, t_sc, t_pf)
        r['needs_pf'] = pf
        if s and 'path' in s:
            s['scorer_sha256'] = sha[s['scorer']]
            if pf:
                s['scorer_merged'], s['scorer_merged_sha256'] = str(C.SCORER), sha[str(C.SCORER)]
            r['score'] = s
            r['score_reason'] = 'of record: written %s, after the scorer of record (installed %s)' % (
                s['file_mtime'], C.mtime_et(C.SCORER_PF if pf else C.SCORER))
        else:
            r['score'] = None
            r['score_reason'] = ('only older score files (written before the scorer of record): %s' % ' '.join(s['older'])
                                 if s else 'no score file has this draw')
        row = (r['score'] or {}).get('row') or {}
        fb = draw_build(R, r)
        r['build'] = clean(row.get('build')) or r['build_row'] or fb.get('build') or C.NA(
            'no build in the score row, the queue row or the draw and cell files')
        r['pin_srt'] = clean(row.get('pin_srt')) or fb.get('srt') or fb.get('pin_srt') or C.NA(
            'no pin_srt in the score row or the draw and cell files')
        r['tree'] = clean(row.get('tree')) or fb.get('tree') or C.NA('no tree in the score row or the draw and cell files')
        r['build_source'] = 'score row' if clean(row.get('build')) else 'queue row' if r['build_row'] else fb.get('_src')
        if row.get('verdict') and not (r['kind'] == 'b4' and r['case'] == 'mixed') and r['case'] not in RF.NOFAULT_CASES:
            r['verdict'] = row['verdict']
        x = RF.apply_row(R, {'draw_id': r['draw_id'], 'verdict': r['verdict']}) if r['kind'] == 'drill' else {}
        if x.get('reread') or x.get('out_of_memory'):
            r['verdict'], r['verdict_driver'], r['verdict_reread'] = x['verdict'], x['verdict_driver'], x['cause']
        sa = str(row.get('arm') or '')
        mapped = 'Mendset' if sa.startswith('M-C') else (sa[:-2] if sa.endswith('MX') else sa) or None  # B4FMX is the B4F arm
        r['score_arm'] = row.get('arm')
        r['arm_check'] = ('agree' if mapped in (None, r['arm']) or r['case'] in SCOPE_CASES or (
            mapped == 'Mendset' and r['arm'] in C.KP_ARMS) else
                          'differs: queue %s, score %s' % (r['arm'], sa))
        if sa == 'M-C stop mixed' and r['case'] != 'mixed' or sa == 'M-C stop in prefill' and r['case'] != 'pure prefill':
            r['arm_check'] = 'differs: queue case %s, score arm %s' % (r['case'], sa)
        r['status'], r['status_reason'] = status_of(r)
        if r.get('verdict_reread'):
            r['status_reason'] += '. %s' % r['verdict_reread']
        r['in_scope'] = in_scope(r)
        r['label'] = C.LABELS.get(r['draw_id'])
        r['source'] = r['start_source']
        r['basis'] = 'index.py: main-campaign start line, queue row, status rules of record'


def wait_pause():
    while C.PAUSE.exists():
        time.sleep(60)


def score_jobs(R, recs, log):
    sha = {str(C.SCORER): C.sha256(C.SCORER), str(C.SCORER_PF): C.sha256(C.SCORER_PF)}
    jobs = []
    for r in recs:
        if r['score'] or not r['in_scope'] or r['status'] not in SCORE_STATUSES:
            continue
        d = C.W / 'scores' / r['draw_id']
        sc = C.SCORER_PF if r['needs_pf'] else C.SCORER
        f = d / 'FAILED'
        if f.exists() and (C.read_json(f) or {}).get('scorer_sha256') == sha[str(sc)]:
            r['score_reason'] += '. The scorer failed here before: %s' % (C.read_json(f) or {}).get('why')
            continue
        jobs.append((r, d, sc))
    run = []
    while jobs or run:
        for x in list(run):
            p, r, d, sc, fh, t = x
            if p.poll() is None:
                continue
            fh.close()
            run.remove(x)
            ok = p.returncode == 0 and (d / 'docs/E39/h14/score_h14.json').exists()
            info = {'draw_id': r['draw_id'], 'rc': p.returncode, 'scorer': str(sc), 'scorer_sha256': sha[str(sc)],
                    'ended': C.now_et(), 'wall_s': round(time.time() - t, 1), 'why': None if ok else 'rc %s, see run.log' % p.returncode}
            (d / ('DONE' if ok else 'FAILED')).write_text(json.dumps(info) + '\n')
            log.write('%s %s %s rc %s wall %s s\n' % (C.now_et(), 'scored' if ok else 'FAILED', r['draw_id'], p.returncode,
                                                       info['wall_s']))
            log.flush()
        while jobs and len(run) < 2:
            wait_pause()
            r, d, sc = jobs.pop(0)
            d.mkdir(parents=True, exist_ok=True)
            for m in ('DONE', 'FAILED'):
                (d / m).unlink(missing_ok=True)
            fh = open(d / 'run.log', 'w')
            cmd = ['nice', '-n', '19', 'timeout', '1200', str(C.PY), '-B', str(sc), '--repo', str(R), '--out', str(d),
                   '--draw', r['draw_id']]
            fh.write(' '.join(cmd) + '\n')
            fh.flush()
            run.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(d)), r, d, sc, fh, time.time()))
            log.write('%s start %s with %s\n' % (C.now_et(), r['draw_id'], sc.name))
            log.flush()
        time.sleep(5)


def h12_reuse_unused(R, recs, queues, plans):  # only, h13_reuse replaces it
    """Reuse and gap records of the 24 table rows (module docstring)."""
    rc = import_path('rc_h12', Path(R) / 'scripts/e39/h12/results_csv_h12.py')
    th = import_path('table_h12', Path(R) / 'scripts/e39/h12/table_h12.py')
    sp = Path(R) / 'docs/E39/h12/score_h12.json'
    res = json.loads(sp.read_text())
    ovp = Path(R) / 'docs/E39/h12/b4k_overlap.json'
    ov = {d for d, v in json.loads(ovp.read_text()).items() if v['overlapped_with']}
    cases, notc = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for r in res['rows']:  # the table_h12.py filter
        c = r.get('case')
        if not c or r.get('verdict') in ('QUEUED', 'RUNNING', None) or 'INVALID' in str(r.get('cause')):
            continue
        k = (c['model'], c['dataset'], c['band'], c['level'])
        if r['draw_id'] in ov:
            notc[k + (c['arm'],)].append('%s overlapped another B4K draw on the shared tier' % r['draw_id'])
        elif str(r.get('status')).startswith(th.NOSTOP):
            notc[k + (c['arm'],)].append('%s refused before the stop, no fault injected' % r['draw_id'])
        else:
            cases[k][c['arm']].append(r)
    counted = defaultdict(list)
    for r in recs:
        if r['record'] == 'draw' and r['status'] == 'counted':
            counted[(r['cell_key'], r['context'], r['case'], r['arm'])].append(r)
    started = defaultdict(list)
    for r in recs:
        started[(r['cell_key'], r['context'], r['case'], r['arm'])].append(r)
    qstate = defaultdict(list)
    for h in queues.values():
        c = C.parse_cell(h['queue'], h.get('stop_at'))
        if 'H13' not in h['queue'] or not c['cell_key']:
            continue
        mk = h['marker']['kind'] if h['marker'] else None
        qstate[(c['cell_key'], c['context'], c['case'], c['arm'])].append('%s %s%s' % (
            h['queue'], mk or ('pending on lane plan %s' % ' '.join(plans[h['queue']]) if plans.get(h['queue']) else 'not on a lane plan'),
            '' if not h['marker'] else ''))
    out = []
    for cell, ctx, case in C.TABLE_ROWS:
        mc, dc, lc = cell.split('.')
        k = (C.MODELS[mc], C.DATASETS[dc], ctx, C.LOADS[lc])
        for arm in C.ARMS:
            key = (cell, ctx, case, arm)
            if counted.get(key):
                continue
            base = {'cell_key': cell, 'context': ctx, 'case': case, 'arm': arm, 'model': k[0], 'dataset': k[1],
                    'load': k[3], 'model_code': mc, 'in_scope': True, 'twin': False}
            h13 = ['%s %s (%s)' % (r['draw_id'], r['status'], r['status_reason']) for r in started.get(key, [])]
            qs = qstate.get(key, [])
            names = rc.MENDSET if arm == 'Mendset' else (arm,)
            got = None
            if case == 'standard':
                for n in names:  # table_h12.py: the first RECOVERED arm in the order M-C, M-G, M-V
                    if cases[k].get(n):
                        v, ok, note = rc.arm_value(cases[k][n])
                        if got is None or ok:
                            got = (n, v, ok, note)
                        if ok:
                            break
            if got:
                n, v, ok, note = got
                rs5 = sorted(cases[k][n], key=rc.chrono)[:5]
                for i, x in enumerate(rs5):
                    out.append(dict(base, record='reuse', hold='12 reused', draw_id=x['draw_id'], h12_arm=n,
                                    build=x.get('build') or C.NA('no build in score_h12.json'),
                                    pin_srt=x.get('pin_srt') or C.NA('no pin_srt in score_h12.json'),
                                    tree=x.get('tree') or C.NA('no tree in score_h12.json'), verdict=x.get('verdict'),
                                    pause_s=x.get('pause_s'), draw_dir=x.get('draw_dir'), order_in_first5=i + 1,
                                    h12_value=v, h12_recovered=ok, h12_note=note, status='counted',
                                    status_reason='earlier-campaign draw %d of %d counted for this arm (results_csv_h12.arm_value)' % (
                                        i + 1, len(rs5)),
                                    label=C.LABELS.get(x['draw_id']), not_counted_h12=notc.get(k + (n,), []),
                                    h13_draws=h13, queues=qs, kind='b4' if 'h8/b4' in str(x.get('draw_dir')) else 'drill',
                                    score={'path': str(sp), 'file_mtime': C.mtime_et(sp), 'generated': res.get('generated'),
                                           'scorer': str(Path(R) / 'scripts/e39/h12/score_h12.py'), 'row': {
                                               kk: x.get(kk) for kk in ('status', 'verdict', 'arm', 'build', 'pin_srt',
                                                                        'tree', 'pause_s', 'cause')}},
                                    source=str(sp.relative_to(R)),
                                    basis='earlier-campaign reuse: no counted main-campaign draw of this arm, table_h12.py and '
                                          'results_csv_h12.py rules (first 5 in time order, pause the median of the RECOVERED)'))
                continue
            if case == 'mixed':
                why = 'the mixed case does not exist in the earlier campaign (the earlier-campaign draws used the standard stop)'
            elif arm == 'B4F':
                why = 'B4F is new in the main campaign, no earlier-campaign draw'
            else:
                why = 'no counted earlier-campaign draw of this cell and context'
                if notc.get(k + (names[0],)):
                    why += ' (' + ', '.join(notc[k + (names[0],)]) + ')'
            parts = [why] + (['main-campaign draws: ' + ', '.join(h13)] if h13 else ['no main-campaign draw started']) + (
                ['queues: ' + ', '.join(qs)] if qs else ['no main-campaign queue'])
            out.append(dict(base, record='gap', hold='14', draw_id='none', build='none', pin_srt='none', tree='none',
                            status='gap', status_reason='. '.join(parts), reason=C.NA('. '.join(parts)), h13_draws=h13,
                            queues=qs, source='. '.join(
                                ['queue state: ' + ', '.join(qs) if qs else 'no main-campaign queue in logs/E39/h8/queue'] +
                                ['main-campaign draws: ' + ', '.join(h13)] * bool(h13) + [str(sp.relative_to(R))]),
                            basis='no counted main-campaign draw and no earlier-campaign draw to reuse'))
    for g in out:  # a mixed RB row that does not run prints the standard-stop RB value with this label
        if g['record'] == 'gap' and g['case'] == 'mixed' and g['arm'] == 'RB':
            std = [x['draw_id'] for x in recs + out if x.get('record') in ('draw', 'reuse') and x.get('status') == 'counted'
                   and (x.get('cell_key'), x.get('context'), x.get('case'), x.get('arm')) == (g['cell_key'], g['context'],
                                                                                            'standard', 'RB')]
            g['fallback_standard'] = {'draw_ids': std, 'label': 'standard stop, restart-dominated'}
    return out


PREV_TABLE = 'results/e39_h13_table.csv'
H13_INDEX = C.S / 'PKG/out/index.json'


def h13_reuse(R, recs, queues, plans):
    """The hold label is '13 reused' or '12 reused'.
    Else a gap with its reason (a row new in, an arm the table prints not run, or a printed standard-stop
    fallback)."""
    p = Path(R) / PREV_TABLE
    with open(p, newline='') as fh:
        prev = {(x['model'], x['dataset'], x['load'], x['context'], x['stop']): x for x in csv.DictReader(fh)}
    h13 = {x['draw_id']: x for x in json.loads(H13_INDEX.read_text())['records'] if x.get('record') in ('draw', 'reuse')}
    counted, started, qstate = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in recs:
        k = (r['cell_key'], r['context'], r['case'], r['arm'])
        started[k].append(r)
        if r['record'] == 'draw' and r['status'] == 'counted':
            counted[k].append(r)
    for h in queues.values():
        c = C.parse_cell(h['queue'], h.get('stop_at'))
        if 'H14' not in h['queue'] or not c['cell_key']:
            continue
        mk = h['marker']['kind'] if h['marker'] else None
        qstate[(c['cell_key'], c['context'], c['case'], c['arm'])].append('%s %s' % (
            h['queue'], mk or ('pending on lane plan %s' % ' '.join(plans[h['queue']]) if plans.get(h['queue']) else 'not on a lane plan')))
    out = []
    for cell, ctx, case in C.TABLE_ROWS:
        mc, dc, lc = cell.split('.')
        k = (C.MODELS[mc], C.DATASETS[dc], C.LOADS[lc], ctx, case)
        pr = prev.get(k)
        for arm in C.ARMS:
            key = (cell, ctx, case, arm)
            if counted.get(key):
                continue
            base = {'cell_key': cell, 'context': ctx, 'case': case, 'arm': arm, 'model': k[0], 'dataset': k[1],
                    'load': k[2], 'model_code': mc, 'in_scope': True, 'twin': False}
            h14 = ['%s %s (%s)' % (r['draw_id'], r['status'], r['status_reason']) for r in started.get(key, [])]
            qs = qstate.get(key, [])
            ids = str((pr or {}).get('%s_draw_id' % arm) or 'none').split()
            got = [h13.get(i) for i in ids if i != 'none']
            same = [x for x in got if x and (x.get('cell_key'), x.get('context'), x.get('case'), x.get('arm')) == key]
            if ids != ['none'] and got and len(same) == len(ids):
                for i, x in enumerate(same):
                    out.append(dict(x, record='reuse', hold='13 reused' if x.get('hold') == '13' else x.get('hold'),
                                    reused_record=x.get('record'), reused_hold=x.get('hold'), order_in_table=i + 1,
                                    h14_draws=h14, queues=qs, prev_table_row=' '.join(k),
                                    status_reason='main-campaign table arm, draw %d of %d as results/e39_h13_table.csv prints '
                                                  'it (%s)' % (i + 1, len(same), x.get('status_reason')),
                                    source='%s (row %s), %s' % (PREV_TABLE, ' '.join(k), x.get('source')),
                                    basis='main-campaign reuse: no counted follow-up draw of this arm, the arm of the main-campaign '
                                          'table row with its main-campaign package index record'))
                continue
            h13c = sorted((x for x in h13.values() if x.get('record') == 'draw' and x.get('hold') == '13' and
                           x.get('status') == 'counted' and (x.get('cell_key'), x.get('context'), x.get('case'),
                                                             x.get('arm')) == key), key=C.chrono_key)
            if pr is None and h13c:
                for i, x in enumerate(h13c):
                    out.append(dict(x, record='reuse', hold='13 reused', reused_record='draw', reused_hold='13',
                                    reused_from='h13_index', in_scope=True, order_in_table=i + 1, h14_draws=h14, queues=qs,
                                    prev_table_row='none (the main-campaign table has no %s %s row)' % (ctx, case),
                                    status_reason='main-campaign counted draw %d of %d of this cell, context, case and arm in %s, '
                                                  'the main-campaign table has no %s %s row (%s)' % (
                                                      i + 1, len(h13c), H13_INDEX, ctx, case, x.get('status_reason')),
                                    source='%s (record %s), %s' % (H13_INDEX, x['draw_id'], x.get('source')),
                                    basis='main-campaign reuse: no counted follow-up draw of this arm and no main-campaign table row, the '
                                          'counted main-campaign index draws with their scores of record'))
                continue
            if pr is None:
                h13x = sorted((x for x in h13.values() if x.get('record') == 'draw' and (
                    x.get('cell_key'), x.get('context'), x.get('case'), x.get('arm')) == key), key=C.chrono_key)
                why = 'a table row new in the follow-up campaign (the main-campaign table has no %s %s row), %s' % (ctx, case, (
                    'the main-campaign index draws of this arm, none counted: ' + ', '.join('%s %s' % (
                        x['draw_id'], x.get('status')) for x in h13x)) if h13x else 'no main-campaign index draw of this arm')
            elif ids == ['none'] or str(pr.get('%s_verdict' % arm)) == 'not run':
                why = 'the main-campaign table prints %s not run (%s)' % (arm, str(pr.get('%s_pause_s' % arm))[:300])
            else:
                why = ('the main-campaign table prints %s draws %s that are not of this cell, context and case (%s)' % (
                    arm, ' '.join(ids), str(pr.get('%s_verdict' % arm))[:200]))
            parts = [why] + (['follow-up draws: ' + ', '.join(h14)] if h14 else ['no follow-up draw started']) + (
                ['queues: ' + ', '.join(qs)] if qs else ['no follow-up queue'])
            out.append(dict(base, record='gap', hold='14', draw_id='none', build='none', pin_srt='none', tree='none',
                            status='gap', status_reason='. '.join(parts), reason=C.NA('. '.join(parts)), h14_draws=h14,
                            queues=qs, source='. '.join(['queue state: ' + ', '.join(qs) if qs else
                                                         'no follow-up queue in logs/E39/h8/queue', PREV_TABLE]),
                            basis='no counted follow-up draw, no main-campaign table arm and no counted main-campaign index draw to reuse'))
    for g in out:  # a mixed RB row that does not run prints the standard-stop RB value with this label
        if g['record'] == 'gap' and g['case'] == 'mixed' and g['arm'] == 'RB':
            std = [x['draw_id'] for x in recs + out if x.get('record') in ('draw', 'reuse') and x.get('status') == 'counted'
                   and (x.get('cell_key'), x.get('context'), x.get('case'), x.get('arm')) == (g['cell_key'], g['context'],
                                                                                            'standard', 'RB')]
            g['fallback_standard'] = {'draw_ids': std, 'label': 'standard stop, restart-dominated'}
    return out


def load(R=C.R, score=True, write=True):
    R = Path(R)
    t0 = RE_ANY_TS.match((qdir(R) / 'G.lane.log').read_text(errors='replace').splitlines()[0])[1]
    queues, plans = read_queues(R), plan_lanes(R)
    ev, qlast = scan_logs(R, t0)
    recs = make_draw_records(R, queues, ev, qlast, plans)
    attach_scores(R, recs, score_candidates(R))
    if score and any(not r['score'] and r['in_scope'] and r['status'] in SCORE_STATUSES for r in recs):
        (C.W / 'out').mkdir(parents=True, exist_ok=True)
        with open(C.W / 'out/score_runs.log', 'a') as log:
            score_jobs(R, recs, log)
        attach_scores(R, recs, score_candidates(R))
    recs += h13_reuse(R, recs, queues, plans)
    h13_reuse_scores(R, recs, score)
    if write:
        write_out(recs, t0)
    return recs


def h13_reuse_scores(R, recs, score=True):
    rz = [r for r in recs if r.get('reused_from') == 'h13_index' and not r.get('score')]
    if score and rz:
        (C.W / 'out').mkdir(parents=True, exist_ok=True)
        with open(C.W / 'out/score_runs.log', 'a') as log:
            score_jobs(R, rz, log)
    t_sc, t_pf = os.path.getmtime(C.SCORER), os.path.getmtime(C.SCORER_PF)
    cands = score_candidates(R) if rz else []
    for r in rz:
        sc = C.SCORER_PF if r['needs_pf'] else C.SCORER
        s = pick_score(r['draw_id'], r['needs_pf'], cands, t_sc, t_pf)
        if s and 'path' in s:
            s['scorer_sha256'] = C.sha256(sc)
            if r['needs_pf']:
                s['scorer_merged'], s['scorer_merged_sha256'] = str(C.SCORER), C.sha256(C.SCORER)
            r['score'] = s
            r['score_reason'] = ('kit score: the main campaign printed no score of this draw (outside its table), %s wrote it %s' % (
                sc.name, s['file_mtime']))
        else:
            r['score_reason'] = '%s. No kit score either (%s)' % (r.get('score_reason'), 'not scored, --no-score' if not score
                                                                    else 'see out/score_runs.log')


def twins(index):
    """{model_code: [finished counted twin draw records]}: the no-fault twins of the mixed case."""
    out = defaultdict(list)
    for r in index:
        if r.get('record') == 'draw' and r.get('twin') and r.get('status') == 'counted':
            out[r['model_code']].append(r)
    return dict(out)


def write_out(recs, t0):
    out = C.W / 'out'
    out.mkdir(parents=True, exist_ok=True)
    meta = {'generated': C.now_et(), 'hold14_first_line': t0 + ' EDT', 'scorer': str(C.SCORER),
            'scorer_sha256': C.sha256(C.SCORER), 'scorer_pf': str(C.SCORER_PF), 'scorer_pf_sha256': C.sha256(C.SCORER_PF),
            'scorer_installed': C.mtime_et(C.SCORER), 'scorer_pf_installed': C.mtime_et(C.SCORER_PF)}
    txt = json.dumps({'meta': meta, 'records': recs}, indent=1, default=str) + '\n'
    md = [
        '# Follow-up paper package index', '',
        'Generated %s by PKG/pkg/index.py. Scorer of record %s (sha256 %s, installed %s), mixed and prefill rows %s (sha256 %s,'
        ' installed %s). Starts read from the lane, slot and queue logs from %s EDT on.' % (
            meta['generated'], C.SCORER, meta['scorer_sha256'][:16], meta['scorer_installed'], C.SCORER_PF,
            meta['scorer_pf_sha256'][:16], meta['scorer_pf_installed'], t0), '',
        '## Counts per arm, cell, context and case', '',
        '| cell | context | case | arm | records | counted | scored | other statuses |', '|---|---|---|---|---|---|---|---|']
    g = defaultdict(list)
    for r in recs:
        g[(r.get('cell_key') or 'other', r.get('context') or '', r.get('case') or '', r.get('arm') or '', r['record'])].append(r)
    for (cell, ctx, case, arm, rec), rs in sorted(g.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        oth = Counter(r['status'] for r in rs if r['status'] != 'counted')
        md.append('| %s | %s | %s | %s | %s %d | %d | %d | %s |' % (
            cell, ctx, case, arm, rec, len(rs), sum(r['status'] == 'counted' for r in rs), sum(bool(r.get('score')) for r in rs),
            ', '.join('%s %d' % kv for kv in sorted(oth.items())) or 'none'))
    md += ['', '## Main-campaign draws', '', '| draw | queue | lane | start | end | arm | case | status | verdict | build | score |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted((r for r in recs if r['record'] == 'draw'), key=C.chrono_key):
        md.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            r['draw_id'], r['queue'], r['lane'], r['start_et'], r['end_et'] or C.NA('not finished'), r['arm'], r['case'],
            r['status'], r['verdict'], r['build'], (r['score'] or {}).get('path', '').replace(str(C.S) + '/', '') or 'none'))
    md += ['', '## In-scope draws without a score of record', '']
    miss = [r for r in recs if r['record'] == 'draw' and r['in_scope'] and not r['score']]
    md += ['- %s (%s): %s. %s' % (r['draw_id'], r['status'], r['status_reason'], r['score_reason']) for r in miss] or ['- none']
    md += ['', '## Main-campaign reuse and gaps of the 32 table rows', '']
    for r in recs:
        if r['record'] == 'reuse':
            md.append('- reuse %s %s %s %s: %s (%s, build %s, verdict %s, pause_s %s)%s' % (
                r['cell_key'], r['context'], r['case'], r['arm'], r['draw_id'], r['hold'], r['build'], r['verdict'],
                ((r.get('score') or {}).get('row') or {}).get('pause_s', r.get('pause_s')), ', ' + r['label'] if r.get('label') else ''))
        elif r['record'] == 'gap':
            md.append('- gap %s %s %s %s: %s' % (r['cell_key'], r['context'], r['case'], r['arm'], r['reason']))
    mdt = '\n'.join(md) + '\n'
    bad = C.check_text(txt) + C.check_text(mdt)
    if bad:  # a forbidden character from a source file is replaced, never written
        txt, mdt = (t.replace(chr(0x2014), '-').replace(chr(0x3B), ',') for t in (txt, mdt))
    for name, t in (('index.json', txt), ('index.md', mdt)):
        tmp = out / (name + '.tmp')
        tmp.write_text(t)
        tmp.replace(out / name)


def selfcheck():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        R = Path(t)
        q = R / 'logs/E39/h8/queue'
        q.mkdir(parents=True)
        (R / 'logs/E39/h5/drill_V18_H13FLAX1MLMCF13P_01').mkdir(parents=True)
        (R / 'logs/E39/h5/drill_V18_H13FLAX1MLMCF13P_01/h10_registration.json').write_text('{"stop_at": "mixed:10"}')
        (R / 'logs/E39/h5/drill_V18_H13FLAX1MLMCF13P_01/h7_verdict.json').write_text('{"verdict": "SUCCESS"}')
        (R / 'logs/E39/h8/b4/draw_V18_H13FLAX1MLB4FR9H13_01').mkdir(parents=True)
        (R / 'logs/E39/h8/b4/draw_V18_H13FLAX1MLB4FR9H13_01/summary.json').write_text('{"valid": true}')
        (q / 'FL.AX1ML.MCMX.H13-s1.q').write_text('#!cell FL.AX1ML.MC.F13P\n#!seed 1\n# a comment\n'
                                                  'V18_H13FLAX1MLMCF13P_01 G p 1 admit build=v18x stop_at=mixed:10\n')
        (q / 'FL.AX1ML.B4F.R9H13-s1.q').write_text('#!cell FL.AX1ML.B4F.R9\nV18_H13FLAX1MLB4FR9H13_01 cell.json 3\n')
        (q / 'FL.AX1MH.NFMX.H13-s1.q').write_text('#!cell FL.AX1MH.NFMX.H13\nV18_H13FLAX1MHNFMX_01 G cell 1 off\n')
        (q / 'FL.AX1MH.NFMX.H13-s1.q.DONE').write_text('')
        (q / 'G.plan').write_text('FL.AX1ML.MCMX.H13-s1.q\nb4 FL.AX1ML.B4F.R9H13-s1.q own\n')
        (q / 'G.lane.log').write_text(
            '2026-10-25 11:00:00 EDT runner start\n'
            '2026-10-25 12:00:00 EDT start V18_H13FLAX1MLMCF13P_01 lane G plan p slot 1 admit build=v18x\n'
            '2026-10-25 12:30:00 EDT verdict V18_H13FLAX1MLMCF13P_01: RECOVERED: the strict digest gate passed\n')
        (q / 'G.slot.active.log').write_text('2026-10-25 13:00:00 EDT start V18_H13FLAX1MHNFMX_01 lane G plan c slot 1 off \n'
                                             '2026-10-25 13:20:00 EDT verdict V18_H13FLAX1MHNFMX_01: SUCCESS ran its load\n')
        (q / 'FL.AX1ML.B4F.R9H13-s1.q.log').write_text(
            '2026-10-24 10:00:00 EDT start V18_OLD_01 point x launch 1 A node01 stop rank 3 K 1\n'
            '2026-10-25 14:00:00 EDT queue /x/FL.AX1ML.B4F.R9H13-s1.q starts on login01: A G:node01:scripts/x, receivers\n'
            '2026-10-25 14:05:00 EDT start V18_H13FLAX1MLB4FR9H13_01 point x launch 1 A node01 stop rank 3 K 1\n')
        for i, (mxv, landed) in enumerate((('MIXED_RESUMED', 'true'), ('MIXED_MISSED', 'false'), ('NOT_RESUMED', 'true')), 1):
            did = 'V18_H13Q30AX1MONEMXB4D3H13_0%d' % i
            dd = R / 'logs/E39/h8/b4' / ('draw_' + did)
            dd.mkdir(parents=True)
            (dd / 'mixed_readings.json').write_text('{"verdict": "%s", "case_landed": %s, "miss_reason": "m%d"}' % (mxv, landed, i))
            (dd / 'summary.json').write_text('{"valid": %s}' % ('true' if i == 1 else 'false'))
            (dd / 'summary_anchors.json').write_text('{"valid": true}')
            (q / ('Q30.AX1MONE.B4MX.D3H13-s%d.q' % i)).write_text('#!cell Q30.AX1MONE.B4MX.D3H13\n%s cell.json 3\n' % did)
            with open(q / ('Q30.AX1MONE.B4MX.D3H13-s%d.q.log' % i), 'w') as f:
                f.write('2026-10-25 15:0%d:00 EDT start %s point x launch 1 A node02 stop rank 2 K 64\n' % (i, did) +
                        '2026-10-25 15:3%d:00 EDT B4MX %s: %s s0 anchor decode\n' % (i, did, mxv) +
                        '2026-10-25 15:3%d:00 EDT B4MX %s: mixed validation landed_resumed (anchors valid 1)\n' % (i, did) +
                        '2026-10-25 15:3%d:00 EDT result %s valid %d not_interrupted 0: recovered True\n' % (i, did, i == 1))
        (R / 'logs/E39/h13/twinmx/cells').mkdir(parents=True)
        (R / 'logs/E39/h13/twinmx/cells/FL.AX1MH.TWMX.F13PH13-s1.json').write_text(
            '{"build": "v18rc10eh13c2", "srt": "s2", "matched": {"draw": "V18_H13FLAX1MHMCF13P_03", "queue": "FL.AX1MH.MCMX.H13-s2.q"}}')
        (q / 'FL.AX1MH.TWMX.H13-s1.q').write_text('#!cell FL.AX1MH.TWMX.F13PH13\n'
                                                  'V18_H13FLAX1MHTWMXF13P_01 G logs/E39/h13/twinmx/cells/FL.AX1MH.TWMX.F13PH13-s1.json 1 off\n')
        with open(q / 'G.slot.active.log', 'a') as f:
            f.write('2026-10-25 16:00:00 EDT start V18_H13FLAX1MHTWMXF13P_01 lane G plan t slot 1 off\n'
                    '2026-10-25 16:40:00 EDT verdict V18_H13FLAX1MHTWMXF13P_01: SUCCESS the M arm ran its load\n')
        queues, plans = read_queues(R), plan_lanes(R)
        ev, ql = scan_logs(R, '2026-10-25 11:00:00')
        assert 'V18_OLD_01' not in ev
        recs = make_draw_records(R, queues, ev, ql, plans)
        for r in recs:
            r['score'] = None
            r['build'] = r['build_row']
            r['status'], r['status_reason'] = status_of(r)
            r['in_scope'] = in_scope(r)
        d = {r['draw_id']: r for r in recs}
        m = d['V18_H13FLAX1MLMCF13P_01']
        assert (m['arm'], m['case'], m['context'], m['cell_key'], m['lane'], m['status'], m['verdict'], m['in_scope']) == (
            'Mendset', 'mixed', '1M', 'FL.AX.L', 'G', 'counted', 'RECOVERED', True), m
        assert m['end_et'] == '2026-10-25 12:30:00 EDT' and m['stop_at'] == 'mixed:10' and m['build'] == 'v18x'
        b = d['V18_H13FLAX1MLB4FR9H13_01']
        assert (b['kind'], b['arm'], b['case'], b['lane'], b['status']) == ('b4', 'B4F', 'standard', 'G', 'not finished'), b
        n = d['V18_H13FLAX1MHNFMX_01']
        assert n['twin'] and n['case'] == 'no-fault' and n['status'] == 'counted' and n['slot'] == 'active', n
        tw = d['V18_H13FLAX1MHTWMXF13P_01']
        assert (tw['case'], tw['twin'], tw['arm'], tw['cell_key'], tw['context'], tw['status'], tw['in_scope']) == (
            'twin', True, 'Mendset', 'FL.AX.H', '1M', 'counted', True), tw
        assert tw['twin_matched_draw'] == 'V18_H13FLAX1MHMCF13P_03' and draw_build(R, tw)['build'] == 'v18rc10eh13c2'
        assert twins(recs) == {'FL': [n, tw]}
        x1, x2, x3 = (d['V18_H13Q30AX1MONEMXB4D3H13_0%d' % i] for i in (1, 2, 3))
        assert (x1['verdict'], x1['status'], x1['case'], x1['arm']) == ('MIXED_RESUMED', 'counted', 'mixed', 'B4'), x1
        assert x1['mixed_line']['verdict'] == 'MIXED_RESUMED' and x1['end_et'].startswith('2026-10-25 15:31')
        assert (x2['verdict'], x2['status']) == ('MIXED_MISSED', 'missed band') and 'not a result of the case' in x2['status_reason']
        assert (x3['verdict'], x3['status']) == ('NOT_RESUMED', 'counted'), x3
        assert status_of(dict(x1, mixed=dict(x1['mixed'], verdict='LOGS_MISSING')))[0] == 'invalid'
        assert status_of(dict(x1, anchors_valid=False))[0] == 'invalid'
        assert status_of(dict(x1, mixed=None, queue_marker=None))[0] == 'not finished'
        assert status_of(dict(b, queue_marker={'kind': 'FAIL', 'text': 'x'}))[0] == 'invalid'
        b['end_et'], b['valid'] = '2026-10-25 14:40:00 EDT', 0
        assert status_of(b)[0] == 'invalid'
        b['valid'], b['not_interrupted'] = 1, 1
        assert status_of(b) == ('counted', C.NA_NO_LONG)
        m['placement_why'] = 'stop missed the prefill: x'
        assert status_of(m)[0] == 'missed band'
        ctl = {'end_et': '2026-10-26 14:44:08 EDT', 'case': 'control', 'h7_verdict': 'INVALID'}
        assert status_of(ctl)[0] == 'control invalid', status_of(ctl)
        assert status_of(dict(ctl, h7_verdict='SERVED'))[0] == 'control failed'
        assert status_of(dict(ctl, h7_verdict='PARKED_AS_DESIGNED'))[0] == 'parked control'
        rr = {'verdict': 'PARKED_AS_DESIGNED', 'original': 'INVALID', 'source': 'docs/E39/h14/gatev/x.json'}
        assert status_of(dict(ctl, h7_reread=rr))[0] == 'parked control' and 'gatev/x.json' in status_of(dict(ctl, h7_reread=rr))[1]
        assert status_of(dict(ctl, h7_reread=dict(rr, original='SERVED')))[0] == 'control invalid'
        assert status_of(dict(ctl, h7_reread=dict(rr, verdict='INVALID')))[0] == 'control invalid'
        sv = dict(ctl, h7_verdict='SERVED', h7_reread=dict(rr, original='SERVED'))
        assert status_of(sv)[0] == 'control failed', status_of(sv)  # a served control is never re-read
        assert status_of(dict(ctl, h7_verdict=None, h7_reread=dict(rr, original=None)))[0] == 'control failed'
        assert pick_score('a', True, [(5, 'p', 'g', {'a': {'has_pf': False}})], 1, 1) == {'older': ['p']}
        assert pick_score('a', False, [(5, 'p', 'g', {'a': {'has_pf': False}})], 1, 1)['path'] == 'p'
        assert pick_score('a', False, [(0, 'p', 'g', {'a': {'has_pf': False}})], 1, 1) == {'older': ['p']}
    ru = [r for r in h13_reuse(C.R, [], {}, {}) if r['record'] == 'reuse' and r.get('reused_from') == 'h13_index']
    got = {(r['cell_key'], r['arm']): [x['draw_id'] for x in ru if (x['cell_key'], x['arm']) == (r['cell_key'], r['arm'])]
           for r in ru}
    assert {(r['context'], r['case'], r['hold'], r['in_scope'], r['status']) for r in ru} == {
        ('512K', 'mixed', '13 reused', True, 'counted')}, ru[:1]
    assert got[('FL.AX.H', 'Mendset')] == ['V18_H13FLAX512KHMCF13P_01'], got
    assert got[('Q30.AX.ONE', 'B4F')] == ['V18_H13Q30AX512ONEMIXBEH13_01', 'V18_H13Q30AX512ONEMIXBEH13_02'], got
    assert 'V18_H13FLAX512KLMCF13P_01' not in {r['draw_id'] for r in ru}  # invalid in
    h14 = [{'record': 'draw', 'status': 'counted', 'cell_key': 'FL.AX.H', 'context': '512K', 'case': 'mixed', 'arm': 'Mendset'}]
    assert not [r for r in h13_reuse(C.R, h14, {}, {}) if (r['cell_key'], r['context'], r['case'], r['arm']) == (
        'FL.AX.H', '512K', 'mixed', 'Mendset')]
    print('index selfcheck ok')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--no-score', action='store_true', help='index only, start no scorer')
    ap.add_argument('--repo', default=str(C.R))
    a = ap.parse_args(argv)
    if a.selfcheck:
        C.selfcheck()
        selfcheck()
        return 0
    if a.build:
        recs = load(a.repo, score=not a.no_score)
        c = Counter((r['record'], r['status']) for r in recs)
        print('records %d: %s' % (len(recs), ', '.join('%s %s %d' % (k[0], k[1], v) for k, v in sorted(c.items()))))
        miss = [r['draw_id'] for r in recs if r['record'] == 'draw' and r['in_scope'] and not r['score']]
        print('in-scope draws without a score of record: %s' % (' '.join(miss) or 'none'))
        print('wrote %s and %s' % (C.W / 'out/index.json', C.W / 'out/index.md'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
