#!/usr/bin/env python3
"""The rows made from the values of the paper data package.
"""
import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

PREFIX = 'M39h14-'
CAMPAIGN = None
FIELDS = ('id', 'value', 'unit', 'clock', 'model', 'campaign', 'source', 'basis', 'note')
# the characters append_rows refuses in a new row (a semicolon, an em dash, a table bar, line breaks), with their stand-ins
BAD = {chr(0x3B): ',', chr(0x2014): '-', '|': '/', '\n': ' ', '\r': ' '}
TWO = {chr(0x3B): ',', chr(0x2014): '-'}  # the two characters no file of the package carries
VALUE_KEYS = ('key', 'value', 'unit', 'draw_id', 'build', 'pin_srt', 'hold', 'source', 'basis', 'note')
GONE = 'NA (reason: the main-campaign package no longer prints this key)'


def repo_root():
    """the live repository (common.R), the package runs from the kit folder."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common as C
    return C.R


def job():
    """The job id of the run, read from the view, never a literal."""
    return (repo_root() / 'logs/E39/jobid.txt').read_text().split()[0]


def campaign():
    return 'follow-up campaign (job %s, a GH200 system)' % job()


def clean(x, n=None, bad=BAD):
    """x with every character of bad replaced and every non-finite float written as NA. n counts the replacements."""
    if isinstance(x, str):
        for a, b in bad.items():
            if a in x:
                if n is not None:
                    n[0] += x.count(a)
                x = x.replace(a, b)
        return x
    if isinstance(x, float) and not math.isfinite(x):
        if n is not None:
            n[0] += 1
        return 'NA (reason: not a finite number)'
    if isinstance(x, dict):
        return {clean(k, n, bad): clean(v, n, bad) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v, n, bad) for v in x]
    return x


def slug(key):
    s = re.sub(r'[^A-Za-z0-9_]+', '-', re.sub(r'^h14\.', '', key)).strip('-')
    return s.replace('-correction-', '-corrn-')


def blank(x):
    return x is None or (isinstance(x, str) and not x.strip())


def provenance(v):
    """(v with no null or blank value, draw_id, build, pin_srt, hold, source or basis, the list of fields filled)."""
    v, filled = dict(v), []
    nodraw = blank(v.get('draw_id')) or str(v['draw_id']).strip() == 'none'
    fill = {'value': 'NA (reason: the module gave no value)', 'draw_id': 'none',
            'source': 'NA (reason: the module names no source for this value)',
            'basis': 'NA (reason: the module names no basis for this value)'}
    for f in ('build', 'pin_srt', 'hold'):
        fill[f] = ('14' if f == 'hold' else 'none') if nodraw else 'NA (reason: the module names no %s for this value)' % f
    for f, text in fill.items():
        if blank(v.get(f)):
            v[f] = text
            filled.append(f)
    if blank(v.get('note')):
        v['note'] = 'none'
    return v, filled


def row_of(v, rid):
    """The manifest row of one package value (a value dict of the module contract plus module and model). No field of
    the row is null or blank (provenance())."""
    v = provenance(v)[0]
    ids = str(v['draw_id']).split()
    note = 'draw ids %s, build %s, pin_srt %s, hold %s.' % (' '.join(ids), v['build'], v['pin_srt'], v['hold'])
    if v['note'] != 'none':
        note += ' ' + str(v['note'])
    value = {'key': v['key'], 'value': v['value'], 'draw_ids': ids, 'build': v['build'], 'pin_srt': v['pin_srt'],
             'hold': v['hold'], 'module': v.get('module') or 'not named', 'qualified': False}
    return clean({'id': rid, 'value': value, 'unit': v.get('unit') or 'none',
                  'clock': 'follow-up paper package value %s, defined in results/README_h14.md' % v['key'],
                  'model': v.get('model') or 'not model specific', 'campaign': campaign(),
                  'source': v['source'], 'basis': v['basis'], 'note': note})


def effective(row, corrections):
    """The current reading of a published row: the row with every correction of it applied in order."""
    cur = json.loads(json.dumps(row))
    for c in corrections:
        for f, hc in c['value']['corrected_fields'].items():
            if f.startswith('value.'):
                cur['value'][f[6:]] = hc['current']
            else:
                cur[f] = hc['current']
    return cur


def diff(old, new):
    out = {}
    for f in FIELDS:
        if f in ('id', 'value'):
            continue
        if json.dumps(old.get(f)) != json.dumps(new.get(f)):
            out[f] = {'historical': old.get(f), 'current': new.get(f)}
    for k in sorted(set(old['value']) | set(new['value'])):
        if json.dumps(old['value'].get(k)) != json.dumps(new['value'].get(k)):
            out['value.' + k] = {'historical': old['value'].get(k), 'current': new['value'].get(k)}
    return out


def plan(values, published, written=None):
    """(kept, added): kept is every published row in its published order, untouched. added is the new rows: one
    per new key, and one correction per published key whose reading changed. values: the package values."""
    written = written or datetime.datetime.now(datetime.timezone.utc).astimezone(
        __import__('zoneinfo').ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')
    kept = [r for r in published if r['id'].startswith(PREFIX)]
    base = {r['value']['key']: r for r in kept if '-correction-' not in r['id']}
    corr = {}
    for r in kept:
        if '-correction-' in r['id']:
            corr.setdefault(r['value']['corrects'], []).append(r)
    used = {r['id'] for r in published}
    added = []
    vals = {}
    for v in values:
        assert v['key'] not in vals, 'duplicate value key %s' % v['key']
        vals[v['key']] = v
    for key in sorted(vals):
        if key in base:
            continue
        rid = PREFIX + slug(key)
        if rid in used:  # two keys with one slug: the later key gets a hash suffix, the published id stays
            rid += '-' + hashlib.sha1(key.encode()).hexdigest()[:8]
        assert rid not in used, rid
        used.add(rid)
        added.append(row_of(vals[key], rid))
    for key in sorted(base):
        b = base[key]
        cs = corr.get(b['id'], [])
        cur = effective(b, cs)
        new = row_of(vals[key], b['id']) if key in vals else dict(cur, value=dict(cur['value'], value=GONE))
        d = diff(cur, new)
        if not d:
            continue
        k = len(cs) + 1
        rid = PREFIX + 'correction-' + ('%d-' % k if k > 1 else '') + b['id'][len(PREFIX):]
        assert rid not in used, rid
        used.add(rid)
        added.append(clean({
            'id': rid, 'value': {'corrects': b['id'], 'written': written, 'corrected_fields': d,
                                 'correction_kind': 'a refresh of the main-campaign paper package after more draws, appended under'
                                                    ' a correction request: the corrected row stays unchanged',
                                 'current_interpretation': new['value']['value'], 'qualified': False},
            'unit': new['unit'], 'clock': new['clock'], 'model': new['model'], 'campaign': campaign(),
            'source': new['source'], 'basis': new['basis'], 'note': 'corrects %s. %s' % (b['id'], new['note'])}))
    for r in added:
        assert set(r) == set(FIELDS) and r['id'].startswith(PREFIX), r['id']
        json.dumps(r, allow_nan=False)
    return kept, added


def load_values(path):
    j = json.loads(Path(path).read_text())
    return j['values'] if isinstance(j, dict) else j


def rows(values_path=None, manifest_path=None):
    """Every row: the published ones verbatim, then the new ones."""
    root = repo_root()
    vp = Path(values_path or root / 'results/e39_h14_values.json')
    mp = Path(manifest_path or root / 'docs/E39/paper_manifest_e39.json')
    if not vp.exists():
        raise SystemExit('manifest_h14: no package values at %s' % vp)
    kept, added = plan(load_values(vp), json.loads(mp.read_text()) if mp.exists() else [])
    return kept + added


def new_rows(values_path, manifest_path):
    return plan(load_values(values_path), json.loads(Path(manifest_path).read_text()))[1]


def verify(before, after):
    """Every row of the manifest before is byte-identical (json.dumps per row) and in place after, and every added row is
    an M39h14 row. Returns a list of problems (empty when it holds)."""
    a, b = json.loads(Path(before).read_text()), json.loads(Path(after).read_text())
    bad = []
    if len(b) < len(a):
        bad.append('the manifest lost rows: %d before, %d after' % (len(a), len(b)))
    for i, r in enumerate(a):
        if i >= len(b) or json.dumps(r) != json.dumps(b[i]):
            bad.append('row %d (%s) changed or moved' % (i, r['id']))
    extra = b[len(a):]
    bad += ['added row %s is not an M39h14 row' % r['id'] for r in extra if not r['id'].startswith(PREFIX)]
    ids = [r['id'] for r in b]
    if len(ids) != len(set(ids)):
        bad.append('duplicate ids after')
    return bad


def selfcheck():
    import tempfile
    v = lambda k, val, **kw: dict({'key': k, 'value': val, 'unit': 's', 'draw_id': 'D1 D2', 'build': 'b', 'pin_srt': 'p',
                                   'hold': '14', 'source': 's', 'basis': 'r', 'note': '', 'module': 'm', 'model': 'X'}, **kw)
    vals = [v('h14.t.FL.AX.H.1M.standard.Mendset.pause_s', 1.5), v('h14.t.a-b', 'x' + chr(0x3B) + 'y|z'),
            v('h14.t.a.b', 2), v('h14.t.nan', float('nan'))]
    kept, added = plan(vals, [], written='W1')
    ids = [r['id'] for r in added]
    assert kept == [] and len(ids) == 4 and len(set(ids)) == 4, ids
    assert PREFIX + 't-FL-AX-H-1M-standard-Mendset-pause_s' in ids, ids
    assert any(i.startswith(PREFIX + 't-a-b-') for i in ids), ids  # the slug collision got a hash suffix
    txt = json.dumps(added)
    assert not any(c in txt for c in (chr(0x3B), chr(0x2014), '|')), txt
    assert all(set(r) == set(FIELDS) and r['value']['qualified'] is False for r in added)
    assert 'NA (reason: not a finite number)' in txt
    # never null: a value with no draw reads none, none, none, 13, one with draws and a missing field names the gap
    nul = row_of(v('h14.t.gap', None, draw_id=None, build=None, pin_srt=None, hold=None, source='', basis=None,
                   note=None, module=None), PREFIX + 'gap')
    assert (nul['value']['draw_ids'], nul['value']['build'], nul['value']['pin_srt'], nul['value']['hold']) == (
        ['none'], 'none', 'none', '14'), nul
    assert nul['value']['value'].startswith('NA (reason: ') and 'null' not in json.dumps(nul), nul
    assert provenance(v('h14.t.x', 1, build=''))[1] == ['build'] and provenance(v('h14.t.x', 0))[1] == []
    assert provenance(v('h14.t.x', 1, hold=None))[0]['hold'].startswith('NA (reason: ')
    pub = [{'id': 'M39-old', 'value': 1}] + added
    # a refresh with nothing changed adds nothing
    assert plan(vals, pub, written='W2')[1] == []
    # one value changed and one key gone: two corrections, the published rows kept verbatim
    vals2 = [dict(vals[0], value=1.7, draw_id='D1 D2 D3')] + vals[1:3]
    kept, add2 = plan(vals2, pub, written='W2')
    assert kept == added and len(add2) == 2, [r['id'] for r in add2]
    c = next(r for r in add2 if r['value']['corrects'].endswith('pause_s'))
    assert c['id'] == PREFIX + 'correction-t-FL-AX-H-1M-standard-Mendset-pause_s', c['id']
    assert c['value']['corrected_fields']['value.value'] == {'historical': 1.5, 'current': 1.7}, c
    assert '-correction-' in c['id'] and c['value']['written'] == 'W2'
    g = next(r for r in add2 if r is not c)
    assert g['value']['current_interpretation'] == GONE
    pub2 = pub + add2
    assert plan(vals2, pub2)[1] == []  # the corrected reading is now current
    kept, add3 = plan([dict(vals2[0], value=2.0)] + vals2[1:], pub2, written='W3')
    assert [r['id'] for r in add3] == [PREFIX + 'correction-2-t-FL-AX-H-1M-standard-Mendset-pause_s'], add3
    assert add3[0]['value']['corrected_fields']['value.value']['historical'] == 1.7
    # a new key after publication: one plain row, nothing else
    assert [r['id'] for r in plan(vals2 + [v('h14.t.new', 3)], pub2)[1]] == [PREFIX + 't-new']
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d, 'a.json'), Path(d, 'b.json')
        a.write_text(json.dumps(pub, indent=1))
        b.write_text(json.dumps(pub + add2, indent=1))
        assert verify(a, b) == []
        b.write_text(json.dumps([dict(pub[0], value=2)] + pub[1:] + [{'id': 'M39h9-x'}], indent=1))
        assert len(verify(a, b)) == 2, verify(a, b)
    print('manifest_h14 selfcheck ok')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--values', help='the package values.json')
    ap.add_argument('--manifest', help='the published manifest the rows are planned against')
    ap.add_argument('--out', help='write every M39h14 row (published and new) here')
    ap.add_argument('--new-out', help='write only the rows not yet published here (the --append-rows input)')
    ap.add_argument('--verify', nargs=2, metavar=('BEFORE', 'AFTER'))
    ap.add_argument('--count', help='print the number of rows of a row file')
    ap.add_argument('--md-check', nargs=3, metavar=('BUILDER', 'JSON', 'MD'),
                    help='exit 1 unless MD is the render_md() form of JSON under the patched builder')
    a = ap.parse_args(argv)
    if a.count:
        print(len(json.loads(Path(a.count).read_text())))
        return 0
    if a.md_check:
        import importlib.util
        s = importlib.util.spec_from_file_location('bm', a.md_check[0])
        bm = importlib.util.module_from_spec(s)
        s.loader.exec_module(bm)
        ok = bm.render_md(json.loads(Path(a.md_check[1]).read_text())).encode() == Path(a.md_check[2]).read_bytes()
        print('markdown is the generated form of the JSON: %s' % ok)
        return 0 if ok else 1
    if a.selfcheck:
        selfcheck()
        return 0
    if a.verify:
        bad = verify(*a.verify)
        print('\n'.join(bad) or 'VERIFY PASS: every earlier row byte-identical and in place, only M39h14 rows added')
        return 1 if bad else 0
    mp = Path(a.manifest)
    kept, added = plan(load_values(a.values), json.loads(mp.read_text()) if mp.exists() else [])
    for p, rs in ((a.out, kept + added), (a.new_out, added)):
        if p:
            Path(p).write_text(json.dumps(rs, indent=1, allow_nan=False) + '\n')
    print('M39h14 rows: %d published, %d new (%d corrections)' % (
        len(kept), len(added), sum('-correction-' in r['id'] for r in added)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
