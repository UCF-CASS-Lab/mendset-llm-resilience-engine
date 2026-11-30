#!/usr/bin/env python3
"""The draw index read from draw folders alone (no runner logs, no queue files).
"""
import datetime
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ID_RE = re.compile(r'^V\d+_(H\d+)(FL|Q30|GR|GO)(AX|LB|SY)(1M|512K?|256K?|128K)(ONE|L|M|H)?'
                   r'(TWMX|NFC0|NFM|KNFC0|B4KNF|P3C0A|P3C0S|MCCTRL|MCCTL|MCPF|MCPM|MCMX|MC|B4FMX|B4KMX|B4MX|RBMX|B4F|B4K|B4|RB)'
                   r'(\w*?)_(\d+)$')


def js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def first_line(p):
    try:
        with open(p, errors='replace') as fh:
            return fh.readline().strip()
    except OSError:
        return None


NOT_DRAWS = ('lanes', 'nf', 'tier', 'jit', 'hf_home')


def discover(runs, skip=()):
    """[(kind, draw_id, folder)] of every draw folder under runs (depth at most 5), sorted by id."""
    out, seen, real = [], set(), set()
    root = Path(runs).resolve()
    skip = {os.path.realpath(x) for x in skip}
    for dp, dn, fn in os.walk(root, followlinks=True):
        d = Path(dp)
        if len(d.relative_to(root).parts) > 5 or os.path.realpath(d) in skip:
            dn[:] = []
            continue
        if d == root:
            dn[:] = [x for x in dn if x not in NOT_DRAWS]
        names = set(fn)
        kind = None
        if 'h10_registration.json' in names or ('final_verdict.txt' in names and (d / 'arm' / 'arm.txt').is_file()):
            kind = 'drill'
        elif 'cell.json' in names and 'summary.json' in names:
            kind = 'b4'
        if not kind:
            continue
        dn[:] = []  # a draw folder holds no other draw
        if os.path.realpath(d) in real:
            continue
        real.add(os.path.realpath(d))
        did = re.sub(r'^(drill_|draw_)', '', d.name)
        if did in seen:
            raise SystemExit('two draw folders carry the id %s (one is %s)' % (did, d))
        seen.add(did)
        out.append((kind, did, d))
    return sorted(out, key=lambda t: t[1])


def link(dst, src):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src):
            return
        dst.unlink()
    dst.symlink_to(src)


def subset_of(kind, d):
    j = js(d / ('cell.json' if kind == 'b4' else 'draw.json')) or {}
    return j.get('subset') or (j.get('h11_load') or {}).get('subset')


QCELLS = {}  # draw id -> the cell stem of its no-fault queue line (<runs>/nf/draws/<cell stem>.q, written by nf_pair.sh)


def read_qcells(runs):
    """Fill QCELLS from <runs>/nf/draws/*.q: each line names a draw id first, the file name is the arm's cell stem."""
    QCELLS.clear()
    for q in sorted((Path(runs) / 'nf' / 'draws').glob('*.q')) if runs else ():
        for ln in q.read_text(errors='replace').splitlines():
            if ln.split():
                QCELLS[ln.split()[0]] = q.name[:-2]


def cell_of(kind, did, d):
    """The cell name of a draw (the queue grammar common.parse_cell reads)."""
    if kind == 'b4':
        c = (js(d / 'cell.json') or {}).get('cell')
        if c:
            return c
    else:
        reg = js(d / 'h10_registration.json') or {}
        g = re.match(r'^([^.]+)\.([^.]+)\.MC(KPI0|KPI|KP)\.(\S+)$', str(reg.get('group') or ''))
        if g:  # a keep-prefix row is its own arm: the fourth field of its name (FL.LB1MH.MCKP.F13KH14 -> FL.LB1MH.MC.KP.F13KH14)
            return '%s.%s.MC.%s.%s' % (g[1], g[2], g[3], g[4])
        if reg.get('cell'):
            return reg['cell']
        if did in QCELLS:
            return QCELLS[did]
    m = ID_RE.match(did)
    if m:
        return '%s.%s%s%s.%s.%s%s' % (m[2], m[3], m[4], m[5] or '', m[6], m[7], m[1])
    a = d / 'arm' / 'arm.txt'
    kv = dict(x.split('=', 1) for x in a.read_text(errors='replace').splitlines() if '=' in x) if a.is_file() else {}
    c = kv.get('case', '').split('.')
    if len(c) == 4 and kv.get('arm') in ('M', 'C0'):  # a no-fault arm: arm.txt case=FL.AX.1M.H, arm=M or C0, build
        return '%s.%s%s%s.%s.%s' % (c[0], c[1], c[2], c[3], 'NFM' if kv['arm'] == 'M' else 'NFC0', kv.get('build', 'x'))
    return did


def make_view(draws, view, data=None, frozen=None, runs=None):
    view = Path(view)
    gates = Path(runs) / 'nf' / 'gates' if runs else None
    read_qcells(runs)
    if runs:  # the markers name their pair folder as runs/nf/<pair>, relative to the clone
        link(view / 'runs', Path(runs).resolve())
    for old in (view / 'logs/E39/h14/gates').glob('nf.*.receipt'):
        old.unlink()
    if gates and gates.is_dir():
        for m in sorted(gates.glob('nf.*.receipt')):
            link(view / 'logs/E39/h14/gates' / m.name, m.resolve())
    for kind, did, d in draws:
        link(view / ('logs/E39/h8/b4/draw_' + did if kind == 'b4' else 'logs/E39/h5/drill_' + did), d)
        sub = subset_of(kind, d)
        if sub and not Path(sub).is_absolute():
            name = Path(sub).name
            near = [Path(data) / name, Path(data) / 'loads' / name] if data else []
            src = next((p for p in near + [d / name] if p.is_file()), None) or (
                next(Path(data).rglob(name), None) if data and Path(data).is_dir() else None)
            if src:
                link(view / sub, src)
        if kind == 'b4':
            c = js(d / 'cell.json') or {}
            if c.get('long_min_tokens') is not None and c.get('cell'):
                link(view / 'logs/E39/h13/b4runs/cells' / ('%s.%s.json' % (c['cell'], did)), d / 'cell.json')
    for name in ('e39_h12_table.csv', 'e39_h12_grid.csv'):
        link(view / 'results' / name, HERE / 'pkg' / 'data' / name)
    link(view / 'docs/E39/dpep_findings.md', HERE / 'pkg' / 'data' / 'hardware.txt')
    (view / 'logs/E39').mkdir(parents=True, exist_ok=True)
    (view / 'logs/E39/jobid.txt').write_text('%s\n' % (os.environ.get('SLURM_JOB_ID') or 'none'))
    from collections import Counter
    std, arms = {}, {}
    for kind, did, d in draws:
        code = cell_of(kind, did, d).split('.')[0]
        reg = js(d / 'h10_registration.json') or {}
        if kind == 'drill' and reg.get('build') and not reg.get('stop_at') and C_TOK(cell_of(kind, did, d)) == 'MC':
            std.setdefault(code, Counter())[reg['build']] += 1
        a = d / 'arm' / 'arm.txt'
        kv = dict(x.split('=', 1) for x in a.read_text(errors='replace').splitlines() if '=' in x) if a.is_file() else {}
        if kv.get('arm') == 'M' and kv.get('build'):
            arms.setdefault(code, Counter())[kv['build']] += 1
    pick = dict(frozen or {})
    for code in set(std) | set(arms):
        if code not in pick:
            pick[code] = (std.get(code) or arms[code]).most_common(1)[0][0]
    for code, b in pick.items():
        stem = {'FL': 'flash', 'Q30': 'q30'}.get(code)
        for g in ('logs/E39/h13/gates', 'logs/E39/h14/gates') if stem else ():
            m = view / g / ('%s.frozen.%s' % (stem, b))
            m.parent.mkdir(parents=True, exist_ok=True)
            for old in m.parent.glob(stem + '.frozen.*'):
                old.unlink()
            m.write_text('the build of record of %s\n' % code)


def C_TOK(cell):
    f = cell.split('.')
    return f[2] if len(f) > 2 else None


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stamp(ns):
    return datetime.datetime.fromtimestamp(ns / 1e9).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')


def start_of(kind, d):
    j = js(d / 'draw.json') or {}
    for k in ('t_start_ns', 't_ns'):
        if isinstance(j.get(k), int):
            return stamp(j[k])
    a = d / 'arm' / 'arm.txt'
    if a.is_file():
        kv = dict(x.split('=', 1) for x in a.read_text(errors='replace').splitlines() if '=' in x)
        if kv.get('t_start', '').isdigit():
            return stamp(int(kv['t_start']) * 10 ** 9)
    t = (js(d / 'target_stop.json') or {}).get('death_interval_ns')
    return stamp(t[0]) if t else None


def end_of(kind, d):
    for n in ('final_verdict.txt', 'draw.DONE', 'mixed_readings.json', 'summary.json'):
        if (d / n).is_file():
            return stamp(int((d / n).stat().st_mtime * 1e9))
    return None


def score_summary(path, did):
    j = js(path) or {}
    x = next((r for r in j.get('rows', []) if r.get('draw_id') == did), None)
    if x is None:
        return None
    s = {k: x.get(k) for k in ('status', 'verdict', 'arm', 'build', 'pin_srt', 'tree', 'pause_s', 'cause', 'ablation')}
    s['has_pf'], s['has_h13'] = 'prefill_stop_h13' in x, 'h13' in x
    return s


def records(view, lineage, scores, hold, twins=None, score_json='docs/E39/h13/score_h13.json'):
    view = Path(view)
    read_qcells(view / 'runs' if (view / 'runs').is_dir() else None)
    sys.path.insert(0, str(lineage))
    C = mod('common', Path(lineage) / 'common.py')
    sys.modules['common'] = C
    I = mod('index', Path(lineage) / 'index.py')
    sys.modules['index'] = I
    recs = []
    for kind, root in (('drill', view / 'logs/E39/h5'), ('b4', view / 'logs/E39/h8/b4')):
        for dd in sorted(root.glob('drill_*' if kind == 'drill' else 'draw_*')):
            did = dd.name.split('_', 1)[1]
            reg = js(dd / 'h10_registration.json') or {}
            stop_at = reg.get('stop_at') or (js(dd / 'draw.json') or {}).get('stop_at')
            cell_name = cell_of(kind, did, dd)
            cell = C.parse_cell(cell_name, stop_at)
            arm = {}
            if (dd / 'arm' / 'arm.txt').is_file():
                arm = dict(x.split('=', 1) for x in (dd / 'arm/arm.txt').read_text(errors='replace').splitlines() if '=' in x)
            pl = js(dd / 'placement.json') or {}
            r = {'record': 'draw', 'hold': hold, 'draw_id': did, 'queue': cell_name, 'queue_file': None,
                 'cell_header': cell_name, 'row': None, 'stop_at': stop_at, 'queue_marker': None, 'plan_lanes': [],
                 'kind': kind, 'lane': pl.get('physical_lane') or arm.get('lane'), 'nodes': [], 'slot': kind,
                 'start_et': start_of(kind, dd), 'start_source': str(dd.relative_to(view)), 'starts': 1,
                 'draw_dir': str(dd.relative_to(view)), 'comment': ''}
            r.update({k: cell[k] for k in ('model_code', 'model', 'dataset', 'context', 'load', 'cell_key', 'arm', 'case',
                                           'arm_token')})
            r['twin'] = bool(cell['twin'] or (cell['case'] == 'no-fault' and (stop_at or '').startswith('mixed')))
            r['end_et'] = end_of(kind, dd)
            r['h7_verdict'] = (js(dd / 'h7_verdict.json') or {}).get('verdict')
            r['h7_reread'] = js(dd / 'h7_reread.json')
            r['placement_why'] = pl.get('why') if pl.get('valid') is False else None
            sm = js(dd / 'summary.json')
            r['summary_valid'] = sm.get('valid') if sm else None
            r['invalid_reasons'] = sm.get('invalid_reasons') if sm else None
            mr = js(dd / 'mixed_readings.json')
            r['mixed'] = {k: mr.get(k) for k in ('verdict', 'case_landed', 'miss_reason', 'selector')} if mr else None
            sa = js(dd / 'summary_anchors.json')
            r['anchors_valid'] = sa.get('valid') if sa else r['summary_valid']
            if kind == 'drill':
                lv = first_line(dd / 'final_verdict.txt')
                r.update(lane_verdict=lv[:400] if lv else None, verdict_source=str(dd.relative_to(view)) + '/final_verdict.txt',
                         valid=None, not_interrupted=None)
                r['verdict'] = (lv or '').split(':')[0].split(' ')[0] or None
            else:
                r['lane_verdict'] = None
                if sm:  # the runner's result line: valid, and a stream of the stopped rank that was not interrupted
                    r['valid'] = int(bool(sm.get('valid')))
                    r['not_interrupted'] = int(any(str(x).startswith('stream ') and 'was not interrupted' in str(x)
                                                   for x in sm.get('invalid_reasons') or []))
                    r['result_text'] = 'recovered %s %s' % (sm.get('recovered'), '. '.join(sm.get('invalid_reasons') or [])
                                                            or 'no invalid reason')
                else:
                    r['valid'] = r['not_interrupted'] = None
                r['verdict_source'] = str(dd.relative_to(view)) + '/summary.json'
                mxv = (r['mixed'] or {}).get('verdict') if r['mixed'] and r['mixed'].get('verdict') in C.MIXV_VERDICTS else None
                r['verdict'] = mxv if r['case'] == 'mixed' else (
                    ('RECOVERED' if 'recovered True' in r.get('result_text', '') else 'NOT_RECOVERED') if sm else None)
            r['verdict_file'] = str((dd / 'mixed_readings.json').relative_to(view)) if mr and kind == 'b4' else None
            if r['case'] == 'twin':
                m = (twins or {}).get(did) or (js(dd / 'twin.json') or {}).get('matched', {}).get('draw')
                r['twin_matched_draw'] = m or C.NA('the twin names no matched draw (score_runs.py --twin or twin.json)')
                r['twin_matched_queue'] = C.NA('not read from a queue in the release index')
            r['build_row'] = arm.get('build')
            recs.append(r)
    for r in recs:
        p = Path(scores) / r['draw_id'] / score_json
        row = score_summary(p, r['draw_id']) if p.is_file() else None
        r['needs_pf'] = I.needs_pf(view, r)
        r['score'] = {'path': str(p), 'row': row} if row else None
        r['score_reason'] = 'scored by score_runs.py into %s' % p if row else 'no score row at %s' % p
        row = row or {}
        fb = I.draw_build(view, r)
        r['build'] = I.clean(row.get('build')) or r['build_row'] or fb.get('build') or C.NA(
            'no build in the score row or the draw files')
        r['pin_srt'] = I.clean(row.get('pin_srt')) or fb.get('srt') or fb.get('pin_srt') or C.NA(
            'no pin_srt in the score row or the draw files')
        r['tree'] = I.clean(row.get('tree')) or fb.get('tree') or C.NA('no tree in the score row or the draw files')
        r['build_source'] = 'score row' if I.clean(row.get('build')) else 'arm.txt' if r['build_row'] else fb.get('_src')
        if row.get('verdict') and not (r['kind'] == 'b4' and r['case'] == 'mixed'):
            r['verdict'] = row['verdict']
        sa = str(row.get('arm') or '')
        mapped = 'Mendset' if sa.startswith('M-C') else (sa[:-2] if sa.endswith('MX') else sa) or None
        r['score_arm'] = row.get('arm')
        r['arm_check'] = ('agree' if mapped in (None, r['arm']) or r['case'] in I.SCOPE_CASES else
                          'differs: cell %s, score %s' % (r['arm'], sa))
        r['status'], r['status_reason'] = I.status_of(r)
        r['in_scope'] = I.in_scope(r)
        r['label'] = C.LABELS.get(r['draw_id'])
        r['source'] = r['start_source']
        r['basis'] = 'index_runs.py: the draw folder files, status rules of record (index.status_of)'
    # a twin with no named match takes the first counted Mendset mixed draw of its cell and context in time order
    for r in recs:
        if r['case'] == 'twin' and str(r['twin_matched_draw']).startswith('NA ('):
            mx = sorted((x for x in recs if x['kind'] == 'drill' and x['arm'] == 'Mendset' and x['case'] == 'mixed'
                         and x['status'] == 'counted' and x['cell_key'] == r['cell_key'] and x['context'] == r['context']),
                        key=C.chrono_key)
            if mx:
                r['twin_matched_draw'] = mx[0]['draw_id']
    return recs
