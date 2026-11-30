#!/usr/bin/env python3
"""The driver of the paper data package.

1. index.load(R) (it scores new draws into PKG/scores), or the records of an index.json with --index-json.
2. build(index) of every package module: each *.py of the module folder that defines build(), except index, common,
   manifest_h14 and driver. A module that fails is reported and the others still run.
3. Writes <out>/results/<csv_name> for every table, <out>/values.json (every value of every module, with its module and
   model), <out>/ (every table for a human reader), <out>/results/ (the columns and the rules).
4. Writes the manifest rows with manifest_h14: <out>/manifest_h14_rows.json (every row against the published
   manifest of R) and <out>/manifest_h14_new_rows.json (only the rows not yet published).
It never writes R. It prints the count of values and of NA values per module. Exit code 3 when an expected module is
missing or failed or a contract check failed, after everything else is written.
Module defects the driver reports (each makes the module status 'defects' and the exit code 3, nothing is hidden):
- an empty or missing table cell. It is written as NA (reason: the module gave no value) only as a last resort, counted
  per table and column.
- a value with a null or blank value, draw_id, build, pin_srt, hold, source or basis,
  counted per field.
- a per-arm table that lacks a (cell, context, case, arm) of the 24 table rows and 5 arms, or a per-row table that lacks
  one of the 24 rows.
- a table column that cannot define (no module doc and no entry in columns_h14.DEFS).
"""
import argparse
import csv
import importlib.util
import io
import json
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import columns_h14 as D  # noqa: E402
import common as C  # noqa: E402
import manifest_h14 as M  # noqa: E402

EXPECTED = ('table', 'service', 'cost')
SKIP = {'index', 'common', 'manifest_h14', 'driver', 'columns_h14'}
MODEL_OF = {'FL': C.MODELS['FL'], 'Q30': C.MODELS['Q30'], 'GR': C.MODELS['GR']}
WIDE = 12  # a table with more columns is printed one block per row in
NOVAL = C.NA('the module gave no value')
HOLDS = ('14', '13 reused', '12 reused')
ARM_RE = re.compile(r'^(Mendset|B4F|B4K|B4|RB|M-C keep prefix on|M-C keep prefix off)_(.+)$')
SUFFIX = ('_min', '_max', '_n')
# tables with one row per (cell, context, case, arm) of the 24 table rows, and tables with one row per table row
PER_ARM = ('e39_h14_kept_lost.csv', 'e39_h14_pause_breakdown.csv', 'e39_h14_service.csv', 'e39_h14_stall_spread.csv',
           'e39_h14_standby.csv')
PER_ROW = ('e39_h14_table.csv', 'e39_h14_prefix.csv')
CODE_OF = {name: {v: k for k, v in d.items()} for name, d in (('model', C.MODELS), ('dataset', C.DATASETS),
                                                              ('load', C.LOADS))}


def is_na(x):
    return isinstance(x, str) and x.startswith('NA (reason:')


def cell_text(x):
    """A CSV or table cell: an empty cell is never written as a blank (run() counts it as a module defect)."""
    if M.blank(x):
        return NOVAL
    if isinstance(x, (list, tuple)):
        return ' '.join(cell_text(v) for v in x)
    if isinstance(x, dict):
        return json.dumps(x, sort_keys=True)
    if isinstance(x, bool):
        return str(x).lower()
    return str(x)


def find_modules(pkg):
    out = {}
    for p in sorted(Path(pkg).glob('*.py')):
        if p.stem in SKIP:
            continue
        if 'def build(' in p.read_text(errors='replace'):
            out[p.stem] = p
    return out


def import_module(name, path):
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec = importlib.util.spec_from_file_location('pkg_' + name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


def build_retry(mod, index, tries=3, wait_s=60):
    """mod.build(index), again after wait_s when a fork fails for the user process cap of the login node (EAGAIN)."""
    for i in range(tries):
        try:
            return mod.build(index)
        except BlockingIOError:
            if i == tries - 1:
                raise
            print('a module build hit the process cap (EAGAIN), retry in %d s' % wait_s, flush=True)
            time.sleep(wait_s)


def model_of(v, by_id):
    ms = sorted({by_id[d].get('model') for d in (v.get('draw_id') or '').split() if d in by_id and by_id[d].get('model')})
    if ms:
        return ', '.join(ms)
    toks = set(str(v.get('key', '')).split('.'))
    ms = sorted(m for c, m in MODEL_OF.items() if c in toks)
    return ', '.join(ms) or 'not model specific'


def check_result(name, res):
    """Contract problems of one module result (a list of text lines)."""
    bad = []
    if not isinstance(res, dict) or not isinstance(res.get('tables'), dict) or not isinstance(res.get('values'), list):
        return ['build() did not return dict(tables=dict, values=list)']
    for csv_name, t in res['tables'].items():
        if not csv_name.endswith('.csv') or '/' in csv_name:
            bad.append('table name %s is not a file name ending in .csv' % csv_name)
        if not isinstance(t, dict) or not isinstance(t.get('columns'), list) or not isinstance(t.get('rows'), list):
            bad.append('table %s has no columns list or rows list' % csv_name)
            continue
        extra = sorted({k for r in t['rows'] for k in r} - set(t['columns']))
        if extra:
            bad.append('table %s rows carry keys outside its columns: %s' % (csv_name, ' '.join(extra)))
    for v in res['values']:
        if not isinstance(v, dict) or set(v) != set(M.VALUE_KEYS):
            bad.append('a value dict without exactly the contract keys: %s' % (sorted(v) if isinstance(v, dict) else type(v)))
    return bad


def row_key(r):
    """(cell, context, case) of a table row: cell_key or cell, else the codes of model, dataset and load."""
    cell = r.get('cell_key') or r.get('cell')
    if not cell:
        codes = [CODE_OF[f].get(r.get(f)) for f in ('model', 'dataset', 'load')]
        cell = '.'.join(codes) if None not in codes else None
    return cell, r.get('context'), r.get('case') or r.get('stop')


def coverage(tables):
    bad = []
    for name, (mod, t) in sorted(tables.items()):
        if name in PER_ARM:
            want = [k + (a,) for k in C.TABLE_ROWS for a in C.ARMS]
            have = {row_key(r) + (r.get('arm'),) for r in t['rows']}
        elif name in PER_ROW:
            want, have = list(C.TABLE_ROWS), {row_key(r) for r in t['rows']}
        else:
            continue
        miss = [k for k in want if k not in have]
        if miss:
            bad.append((mod, 'table %s has no row for %d of %d (cell, context, case%s) keys, first: %s' % (
                name, len(miss), len(want), ', arm' if name in PER_ARM else '', ', '.join(' '.join(k) for k in miss[:6]))))
    return bad


def run(index, pkg, out, manifest, expected=EXPECTED):
    out = Path(out)
    (out / 'results').mkdir(parents=True, exist_ok=True)
    by_id = {r.get('draw_id'): r for r in index if r.get('record') in ('draw', 'reuse')}
    mods = find_modules(pkg)
    report, tables, values, problems = {}, {}, [], []
    for name in sorted(mods):
        rep = report[name] = {'status': 'ok', 'tables': [], 'values': 0, 'na': 0, 'blank_cells': 0, 'problems': []}
        try:
            res = build_retry(import_module(name, mods[name]), index)
        except Exception:  # one broken module must not stop the package
            rep['status'] = 'build failed'
            rep['problems'] = traceback.format_exc().strip().splitlines()[-3:]
            continue
        rep['problems'] = check_result(name, res)
        if rep['problems']:
            rep['status'] = 'contract check failed'
            if not isinstance(res, dict) or not isinstance(res.get('tables'), dict) or not isinstance(res.get('values'), list):
                continue
        for csv_name, t in res['tables'].items():
            if csv_name in tables:
                rep['problems'].append('table %s is also built by %s' % (csv_name, tables[csv_name][0]))
                rep['status'] = 'contract check failed'
                continue
            if isinstance(t, dict) and isinstance(t.get('columns'), list):
                tables[csv_name] = (name, t)
                rep['tables'].append(csv_name)
                empty = Counter(c for r in t['rows'] for c in t['columns'] if M.blank(r.get(c)))
                if empty:
                    rep['blank_cells'] += sum(empty.values())
                    rep['problems'].append('table %s: %d empty or missing cells written as %s, by column: %s' % (
                        csv_name, sum(empty.values()), NOVAL, ', '.join('%s %d' % kv for kv in sorted(empty.items()))))
        filled, holds = Counter(), Counter()
        for v in res['values']:
            if isinstance(v, dict) and set(v) == set(M.VALUE_KEYS):  # a value off the contract is reported, never published
                v, f = M.provenance(v)
                filled.update(f)
                if v['hold'] not in HOLDS:
                    holds[v['hold']] += 1
                values.append(dict(v, module=name, model=model_of(v, by_id)))
        if filled:
            rep['problems'].append('%d value fields null or blank, filled by manifest_h14.provenance(): %s' % (
                sum(filled.values()), ', '.join('%s %d' % kv for kv in sorted(filled.items()))))
        if holds:
            rep['problems'].append('values with a hold other than 14, 13 reused or 12 reused: %s' % ', '.join(
                '%s x%d' % kv for kv in sorted(holds.items())))
        if rep['problems'] and rep['status'] == 'ok':
            rep['status'] = 'defects'
    for mod, p in coverage(tables):
        report[mod]['problems'].append(p)
        if report[mod]['status'] == 'ok':
            report[mod]['status'] = 'defects'
    seen = Counter(v['key'] for v in values)
    dup = sorted(k for k, n in seen.items() if n > 1)
    if dup:
        problems.append('duplicate value keys (all copies dropped): %s' % ' '.join(dup[:20]))
        values = [v for v in values if seen[v['key']] == 1]
    values.sort(key=lambda v: v['key'])
    for v in values:
        report[v['module']]['values'] += 1
        report[v['module']]['na'] += is_na(v['value'])
    missing = [m for m in expected if m not in mods]
    n = [0]
    # the forbidden characters of every file written here are replaced, never written, and counted
    values = M.clean(values, n, M.TWO)
    write = lambda p, text: Path(p).write_text(M.clean(text, n, M.TWO))
    for csv_name, (name, t) in sorted(tables.items()):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(t['columns'])
        for r in t['rows']:
            w.writerow([M.clean(cell_text(r.get(c)), n, M.TWO) for c in t['columns']])
        write(out / 'results' / csv_name, buf.getvalue())
    write(out / 'values.json', json.dumps({'generated': C.now_et(), 'values': values}, indent=1, allow_nan=False,
                                          default=str) + '\n')
    text, undefined = readme(tables, values)
    if undefined:
        problems.append('README_h14.md has no definition for %d columns (no module doc, no columns_h14.DEFS entry): %s' % (
            len(undefined), ' '.join(undefined)))
    write(out / 'results/README_h14.md', text)
    write(out / 'package.md', package_md(tables, report, missing, problems))
    pub = json.loads(Path(manifest).read_text()) if Path(manifest).exists() else []
    kept, added = M.plan(values, pub)
    (out / 'manifest_h14_rows.json').write_text(json.dumps(kept + added, indent=1, allow_nan=False) + '\n')
    (out / 'manifest_h14_new_rows.json').write_text(json.dumps(added, indent=1, allow_nan=False) + '\n')
    summary = {'modules': report, 'missing': missing, 'problems': problems, 'replaced_chars': n[0], 'tables': len(tables),
               'values': len(values), 'na': sum(is_na(v['value']) for v in values), 'manifest_published': len(kept),
               'manifest_new': len(added), 'manifest_corrections': sum('-correction-' in r['id'] for r in added)}
    (out / 'driver_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def md_cell(x):
    return cell_text(x).replace('|', '/').replace('\n', ' ')


def package_md(tables, report, missing, problems):
    L = ['# Main-campaign paper data package', '',
         'Generated %s by PKG/pkg/driver.py from the draw index (PKG/out/index.json). Every value carries its draw ids,'
         ' build, pin_srt, hold and source in values.json. A value that cannot exist reads NA with its reason.' % C.now_et(),
         '', '## Modules', '', '| module | status | tables | values | NA values | empty cells written as NA | problems |',
         '|---|---|---|---|---|---|---|']
    for name, r in sorted(report.items()):
        L.append('| %s | %s | %s | %d | %d | %d | %s |' % (name, r['status'], ' '.join(r['tables']) or 'none', r['values'],
                                                            r['na'], r['blank_cells'], md_cell(' / '.join(r['problems']) or 'none')))
    L += ['| %s | missing | none | 0 | 0 | 0 | the module file does not exist yet |' % m for m in missing]
    if problems:
        L += ['', 'Package problems:', ''] + ['- ' + md_cell(p) for p in problems]
    for csv_name, (name, t) in sorted(tables.items()):
        cols = t['columns']
        L += ['', '## %s (module %s, %d rows)' % (csv_name, name, len(t['rows'])), '']
        if len(cols) <= WIDE:
            L += ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
            L += ['| ' + ' | '.join(md_cell(r.get(c)) for c in cols) + ' |' for r in t['rows']]
            continue
        for i, r in enumerate(t['rows'], 1):
            head = ' '.join(md_cell(r.get(c)) for c in cols[:3])
            L += ['### %s row %d: %s' % (csv_name, i, head), '', '| column | value |', '|---|---|']
            L += ['| %s | %s |' % (c, md_cell(r.get(c))) for c in cols]
            L.append('')
    return '\n'.join(L) + '\n'


RULES = """## Rules

- Every value is printed by code from the draw folders, the lane and queue logs and the score files. No value is typed.
  Each value in `e39_h14_values.json` carries its draw ids, build, pin_srt, hold (`14`, `13 reused` or `12 reused`), source file and
  basis (the rule).
- Pause: `pause_s` is the pause of record for every arm. `pause_stopped_s` of a B4-kind arm is never quoted as
  a pause. A NA pause with a draw means no long request was in flight on the stopped rank at the death.
- Draws: INVALID and overlapped draws are not counted. Per case the first five valid draws in time order count,
  printed as the median with the range (min to max) and the count. The pause is the median of the RECOVERED draws.
  Mendset is the first RECOVERED arm in the order M-C, M-G, M-V.
- Earlier-campaign reuse: where an arm of a cell and context has no counted main-campaign draw, the earlier-campaign draw of the same cell and
  context counts, labelled `12 reused`, with its own build and draw id from `docs/E39/h12/score_h12.json`.
- Mixed case (1M only): the stopped rank's long request is mid-prefill while the other streams decode. Mixed rows compare
  on the time from the stop to the 256th token and the long request's TTFT. Where a Mendset mixed draw's
  `pf_landing.json` has a null committed length, the committed length and the recomputed tokens come from
  `harness/score/lib/h13_prefill_progress.py` `after_stop()` on the whole `sglang_active_X.log`, labelled from the log.
  A mixed baseline draw's verdict is the verdict of its `mixed_readings.json` (MIXED_RESUMED, MIXED_MISSED,
  NOT_RESUMED, OUT_OF_MEMORY, LOGS_MISSING). MIXED_RESUMED with the case landed counts. MIXED_MISSED is not a result of
  the case and prints that reason. A mixed RB row that does not fit prints its standard-stop RB value labelled
  `standard stop, restart-dominated`. A value against the no-fault twin of the mixed case (the TWMX queues) reads NA
  until the twin has run.
- The slow-Lustre label belongs to V18_H12FLLB1MHB4KR9H12_01.
- A value with no counted draw reads NA with its reason and carries draw id `none`, build `none`, pin_srt `none`, hold
  `13`, and the file or queue state that says why as its source.
- NA always carries its reason. No cell is blank. A cell the module left empty reads `NA (reason: the module gave no
  value)` and the driver reports it as a module defect.

## Limits

- Single fault, one failover per launch, byte-perfect KV never byte-perfect output, and the open findings in
  the README.
- At most five draws per case. No confidence-bound claim is made from them.
"""


def definition(csv_name, col):
    """(DEFS key, (meaning, source, rule)) of a column, else (col, None)."""
    m = ARM_RE.match(col)
    keys = [csv_name + ':' + col, col] + ([csv_name + ':<arm>_' + m[2], '<arm>_' + m[2]] if m else [])
    k = next((k for k in keys if k in D.DEFS), None)
    return (k, D.DEFS[k]) if k else (col, None)


def value_bases(csv_names, values):
    """{csv name: {field: Counter(basis)}} from the values: the key item names the table, the last key
    field names the column (arm prefix removed). Exact item first, else the one table whose name starts or ends with it."""
    stems = {n: n[len('e39_h14_'):-len('.csv')] for n in csv_names}
    out = defaultdict(lambda: defaultdict(Counter))
    for v in values:
        parts = v['key'].split('.')
        hit = [n for n, s in stems.items() if s == parts[1]] or [
            n for n, s in stems.items() if s.startswith(parts[1]) or s.endswith(parts[1])]
        if len(hit) == 1 and isinstance(v.get('basis'), str) and v['basis'].strip():
            out[hit[0]][parts[-1]][v['basis']] += 1
    return out


def readme(tables, values):
    """(undefined columns). One row per column group: the per-arm copies of a field and its _min, _max
    and _n columns share a row, and the row names every column. The rule adds the basis the module prints on its values."""
    L = ['# Follow-up results tables', '',
         'The follow-up paper data package (job %s, a GH200 system), generated %s. The code is in'
         ' `harness/score/pkg14/` (`driver.py` runs the draw index and every module, `columns_h14.py` holds the column'
         ' definitions below, written from the module code). The manifest rows are the `M39h14-` rows of'
         ' the paper manifest.' % (M.job(), C.now_et()), '', '## Files', '']
    for csv_name, (name, t) in sorted(tables.items()):
        L.append('- `%s` (module %s): %s' % (csv_name, name, D.FILES.get(csv_name) or C.NA('no file description')))
    L.append('- `e39_h14_values.json`: every value of every table with its draw ids, build, pin_srt, hold, source and basis')
    bases = value_bases(tables, values)
    undefined = []
    for csv_name, (name, t) in sorted(tables.items()):
        doc, cols = t.get('doc') or {}, t['columns']
        groups = {}
        for c in cols:
            base = next((c[:-len(s)] for s in SUFFIX if c.endswith(s) and c[:-len(s)] in cols), c)
            k, d = (c, (doc[c], 'the module doc', 'the module doc')) if c in doc else definition(csv_name, base)
            if d is None:
                undefined.append('%s:%s' % (csv_name, c))
                d = (C.NA('the driver has no definition of this column, a defect it reports'),) * 3
            m = ARM_RE.match(base)
            g = groups.setdefault(k, {'d': d, 'field': m[2] if m else base, 'cols': [], 'suffix': False})
            g['cols'].append(c)
            g['suffix'] |= c != base
        L += ['', '## Columns of %s' % csv_name, '', '| Columns | Meaning | Source | Rule |', '|---|---|---|---|']
        for g in groups.values():
            meaning, src, rule = g['d']
            if g['suffix']:
                meaning += ('. The _min and _max columns give the smallest and largest value over the counted draws, the'
                            ' _n column the draws with a value as k of n')
            bs = bases[csv_name].get(g['field']) or Counter()
            if bs:
                top = [b for b, _ in bs.most_common(2)]
                rule += '. Module basis: ' + ' / '.join(top) + (
                    ' (and %d more texts, each value carries its own basis in e39_h14_values.json)' % (len(bs) - 2)
                    if len(bs) > 2 else '')
            L.append('| %s | %s | %s | %s |' % tuple(md_cell(x) for x in (', '.join(g['cols']), meaning, src, rule)))
    return '\n'.join(L) + '\n\n' + RULES, undefined


def selfcheck():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pkg = Path(d, 'pkg')
        pkg.mkdir()
        (pkg / 'good.py').write_text(
            "def build(index):\n"
            "    v = dict(key='h14.t.FL.AX.H.1M.standard.Mendset.pause_s', value=1.5, unit='s', draw_id='D1', build='b',\n"
            "             pin_srt='p', hold='14', source='f', basis='r', note='')\n"
            "    na = dict(v, key='h14.t.FL.AX.H.1M.mixed.RB.pause_s', value='NA (reason: x)', draw_id=None, build=None,\n"
            "              pin_srt='', hold=None)\n"
            "    odd = dict(v, key='h14.t.FL.AX.H.1M.mixed.B4.pause_s', hold='bad')\n"
            "    return dict(tables={'e39_h14_t.csv': dict(columns=['cell', 'pause_s', 'n'], doc={'cell': 'the cell'},\n"
            "                rows=[dict(cell='FL.AX.H', pause_s=1.5, n=None), dict(cell='a' + chr(0x3B) + 'b', pause_s=[1, 2])])},\n"
            "                values=[v, na, odd])\n")
        (pkg / 'broken.py').write_text("def build(index):\n    raise RuntimeError('boom')\n")
        (pkg / 'badkeys.py').write_text("def build(index):\n    return dict(tables={}, values=[dict(key='k', value=1)])\n")
        (pkg / 'notamodule.py').write_text("X = 1\n")
        out = Path(d, 'out')
        idx = [{'record': 'draw', 'draw_id': 'D1', 'model': C.MODELS['FL']}]
        s = run(idx, pkg, out, Path(d, 'none.json'), expected=('good', 'cost'))
        assert s['modules']['good']['values'] == 3 and s['modules']['good']['na'] == 1, s
        g = s['modules']['good']
        assert g['blank_cells'] == 2 and g['status'] == 'defects', s
        assert any('2 empty or missing cells' in p and 'n 2' in p for p in g['problems']), g
        assert any('filled by manifest_h14.provenance(): build 1, draw_id 1, hold 1, pin_srt 1' in p for p in g['problems']), g
        assert any('hold other than' in p and 'x1' in p for p in g['problems']), g  # hold 'bad' of the third value
        assert s['modules']['broken']['status'] == 'build failed', s
        assert s['modules']['badkeys']['status'] == 'contract check failed', s
        assert 'notamodule' not in s['modules'] and s['missing'] == ['cost'], s
        assert any('e39_h14_t.csv:pause_s' in p and 'e39_h14_t.csv:n' in p for p in s['problems']), s['problems']
        txt = (out / 'results/e39_h14_t.csv').read_text()
        assert txt.splitlines()[0] == 'cell,pause_s,n' and txt.count(NOVAL) == 2, txt
        assert '"a,b",1 2,' in txt and s['replaced_chars'] >= 1, txt
        vals = json.loads((out / 'values.json').read_text())['values']
        assert [v['model'] for v in vals] == [C.MODELS['FL']] * 3, vals
        na = next(v for v in vals if v['key'].endswith('RB.pause_s'))
        assert (na['draw_id'], na['build'], na['pin_srt'], na['hold'], na['note']) == ('none', 'none', 'none', '14', 'none'), na
        assert 'null' not in (out / 'values.json').read_text()
        assert '| cell | the cell | the module doc | the module doc |' in (out / 'results/README_h14.md').read_text()
        rows = json.loads((out / 'manifest_h14_new_rows.json').read_text())
        assert len(rows) == 3 and all(r['id'].startswith('M39h14-') for r in rows), rows
        assert 'null' not in json.dumps(rows), rows
        for p in out.rglob('*'):
            if p.is_file():
                assert not C.check_text(p.read_text()), p
        # a second run against a manifest that holds the rows adds nothing
        Path(d, 'pub.json').write_text(json.dumps(rows))
        assert run(idx, pkg, out, Path(d, 'pub.json'), expected=())['manifest_new'] == 0
    # coverage: a per-arm table without one key, a per-row table read from model, dataset and load, complete
    keys = [k + (a,) for k in C.TABLE_ROWS for a in C.ARMS]
    sb = [dict(cell=c, context=x, case=k, arm=a) for c, x, k, a in keys[1:]]
    tb = [dict(model=C.MODELS[c.split('.')[0]], dataset=C.DATASETS[c.split('.')[1]], load=C.LOADS[c.split('.')[2]],
               context=x, stop=k) for c, x, k in C.TABLE_ROWS]
    cv = coverage({'e39_h14_standby.csv': ('cost', {'rows': sb}), 'e39_h14_table.csv': ('table', {'rows': tb})})
    assert len(cv) == 1 and cv[0][0] == 'cost' and 'no row for 1 of 160' in cv[0][1] and ' '.join(keys[0]) in cv[0][1], cv
    # README: per-arm copies and _min, _max, _n columns share one row, the module basis is added, all defined
    t = {'columns': ['Mendset_pause_s', 'B4_pause_s', 'detection_s', 'detection_s_min', 'detection_s_n', 'prompt_len_max'],
         'rows': []}
    vb = [{'key': 'h14.pause_breakdown.FL.AX.H.1M.standard.B4.detection_s', 'basis': 'RULE X'}]
    txt, und = readme({'e39_h14_pause_breakdown.csv': ('service', t)}, vb)
    assert und == [] and '| Mendset_pause_s, B4_pause_s |' in txt and '| detection_s, detection_s_min, detection_s_n |' in txt
    assert 'Module basis: RULE X' in txt and '| prompt_len_max | the largest prompt length sent |' in txt, txt
    assert not C.check_text(txt)
    print('driver selfcheck ok')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--repo', default=str(C.R))
    ap.add_argument('--pkg', default=str(HERE), help='the module folder')
    ap.add_argument('--out', default=str(C.W / 'out'))
    ap.add_argument('--index-json', help='read the records of this index.json instead of running index.load')
    ap.add_argument('--manifest', help='the published manifest (default the repo docs/E39/paper_manifest_e39.json)')
    a = ap.parse_args(argv)
    if a.selfcheck:
        selfcheck()
        return 0
    if a.index_json:
        index = json.loads(Path(a.index_json).read_text())['records']
    else:
        sys.path.insert(0, str(HERE))
        import index as I
        index = I.load(a.repo)
    s = run(index, a.pkg, a.out, a.manifest or Path(a.repo) / 'docs/E39/paper_manifest_e39.json')
    print('index records %d' % len(index))
    for name, r in sorted(s['modules'].items()):
        print('module %s: %s, tables %d, values %d, NA values %d, blank or missing cells written as NA %d%s' % (
            name, r['status'], len(r['tables']), r['values'], r['na'], r['blank_cells'],
            ('. ' + ' / '.join(r['problems'])) if r['problems'] else ''))
    for m in s['missing']:
        print('module %s: MISSING' % m)
    for p in s['problems']:
        print('problem: %s' % p)
    print('total values %d, NA values %d, tables %d, replaced characters %d' % (
        s['values'], s['na'], s['tables'], s['replaced_chars']))
    print('manifest rows: %d published, %d new (%d corrections) in %s' % (
        s['manifest_published'], s['manifest_new'], s['manifest_corrections'], Path(a.out) / 'manifest_h14_new_rows.json'))
    bad = s['missing'] or s['problems'] or any(r['status'] != 'ok' for r in s['modules'].values())
    return 3 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
