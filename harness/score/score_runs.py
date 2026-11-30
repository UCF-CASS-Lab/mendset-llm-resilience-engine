#!/usr/bin/env python3
"""Score every draw folder under a runs folder and write the result tables.

Usage: score_runs.py <runs folder> <out folder> [--lineage pkg|pkg14|both] [--jobs N] [--data DIR]
                     [--server-logs TEMPLATE] [--log-tz ZONE] [--twin TWIN_ID=MIXED_ID ...] [--rescore]

1. Finds every draw folder under the runs folder (index_runs.discover: the harness writes <runs>/drills/drill_<id> and
   <runs>/baseline/draw_<id>, any other layout is found by content) and links it into <out>/view, the folder layout the
   scorers read. The no-fault receipt markers of <runs>/nf/gates are linked there too. <out> may sit inside <runs>.
2. Scores each draw once per lineage, at most --jobs at a time: pkg/score_h13pf.py for a Mendset draw whose registration
   names a stop_at (the mixed and prefill stops), else pkg/score_h13.py (lineage pkg), and pkg14/score_h14pf.py or
   pkg14/score_h14.py (lineage pkg14). A no-fault arm is not scored (it has no stop). Rows go to <out>/scores/<id>/
   and <out>/scores14/<id>/, one score JSON per draw.
3. Builds the index from the draw folders (index_runs.records) and runs the package driver of each lineage on it:
   <out>/pkg/results/*.csv (table, pause_breakdown, kept_lost, mixed_requests, correctness, service, stall_spread,
   prefix, cost, standby, setup, setup_workload) and <out>/pkg14/results/*.csv (the same tables with the keep-prefix and
   survivor-keep rows, and the grid).

Time zone: the server log stamps carry no zone. The scorer reads them in MENDSET_LOG_TZ (--log-tz), else in the zone of
this process (TZ). The runner starts the servers and this scorer with the same TZ, so the default is right.
Baseline server logs: the scorer reads a baseline draw's server logs (live and singlestep_archive/<epoch>/) from the
folder of each lane its placement.json names (physical_lane and receiver_wrapper). MENDSET_SERVER_LOGS (--server-logs)
is that folder with {lane} for the lane name; the default is <runs>/lanes/{lane}/logs, where harness/start/lane.sh puts
them.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import index_runs as X  # noqa: E402

LINEAGES = {'pkg': ('score_h13.py', 'score_h13pf.py', 'scores', 'docs/E39/h13/score_h13.json', '13'),
            'pkg14': ('score_h14.py', 'score_h14pf.py', 'scores14', 'docs/E39/h14/score_h14.json', '14')}
PKG14_ONLY = ('v18rc10eh13k1', 'v18rc10eh13s1', 'v19d8ch13k1')


def score_all(draws, view, out, lin, jobs, rescore, env):
    sc, pf, sub, sj, _ = LINEAGES[lin]
    todo = []
    for kind, did, d in draws:
        if kind == 'drill' and not (d / 'h10_registration.json').is_file():
            continue  # a no-fault arm: no stop, no fault score
        dst = out / sub / did
        if (dst / sj).is_file() and not rescore:
            continue
        reg = X.js(d / 'h10_registration.json') or {}
        tool = HERE / lin / (pf if kind == 'drill' and reg.get('stop_at') else sc)
        todo.append((did, dst, tool))
    run, failed = [], []
    while todo or run:
        for x in list(run):
            p, did, dst, fh, t = x
            if p.poll() is None:
                continue
            fh.close()
            run.remove(x)
            if p.returncode != 0 or not (dst / sj).is_file():
                failed.append(did)
            print('%s %s %s rc %s %.0f s' % (lin, 'scored' if did not in failed else 'FAILED', did, p.returncode,
                                             time.time() - t), flush=True)
        while todo and len(run) < jobs:
            did, dst, tool = todo.pop(0)
            dst.mkdir(parents=True, exist_ok=True)
            fh = open(dst / 'run.log', 'w')
            cmd = [sys.executable, '-B', str(tool), '--repo', str(view), '--out', str(dst), '--draw', did]
            fh.write(' '.join(cmd) + '\n')
            fh.flush()
            run.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(dst), env=env), did, dst, fh,
                        time.time()))
        time.sleep(1)
    return failed


def tables(lin, view, out, twins):
    """Run in a child process per lineage (the two packages share module names)."""
    _, _, sub, sj, hold = LINEAGES[lin]
    os.environ['MENDSET_SCORE_VIEW'], os.environ['MENDSET_SCORE_OUT'] = str(view), str(out / lin)
    (out / lin).mkdir(parents=True, exist_ok=True)
    if lin == 'pkg14':  # the lineage pkg tables of this run give the layout and the reused rows, else headers only
        for n in ('e39_h13_table.csv', 'e39_h13_mixed_requests.csv', 'e39_h13_cost.csv'):
            got = out / 'pkg' / 'results' / n
            X.link(view / 'results' / n, got if got.is_file() else HERE / 'pkg' / 'data' / n)
    recs = X.records(view, HERE / lin, out / sub, hold, twins, sj)
    if lin == 'pkg':
        recs = [r for r in recs if (X.js(view / r['draw_dir'] / 'h10_registration.json') or {}).get('build') not in PKG14_ONLY]
    (out / lin / 'index.json').write_text(json.dumps({'records': recs}, indent=1, default=str) + '\n')
    D = X.mod('driver', HERE / lin / 'driver.py')
    s = D.run(recs, HERE / lin, out / lin, out / lin / 'no_manifest.json')
    print(json.dumps({k: s[k] for k in ('missing', 'problems', 'tables', 'values', 'na')}, default=str)[:2000])
    for m, r in s['modules'].items():
        print('%s module %s: %s, tables %s%s' % (lin, m, r['status'], ' '.join(r['tables']),
                                               ('. ' + ' / '.join(r['problems'])[:600]) if r['problems'] else ''))
    failed = [m for m, r in s['modules'].items() if r['status'] in ('build failed', 'contract check failed')]
    return 1 if failed or s['missing'] else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs')
    ap.add_argument('out')
    ap.add_argument('--lineage', choices=('pkg', 'pkg14', 'both'), default='both')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--data', default=os.environ.get('MENDSET_DATA'))
    ap.add_argument('--server-logs', default=os.environ.get('MENDSET_SERVER_LOGS'))
    ap.add_argument('--log-tz', default=os.environ.get('MENDSET_LOG_TZ'))
    ap.add_argument('--twin', nargs='*', default=[], help='TWIN_ID=MIXED_ID: the mixed draw a no-fault twin matches')
    ap.add_argument('--frozen', nargs='*', default=[], help='MODEL=BUILD: the build of record of a model (FL, Q30), for the cost')
    ap.add_argument('--rescore', action='store_true', help='score again a draw that already has a score row')
    ap.add_argument('--tables-only', choices=('pkg', 'pkg14'), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    view = out / 'view'
    twins = dict(t.split('=', 1) for t in a.twin)
    if a.log_tz:
        os.environ['MENDSET_LOG_TZ'] = a.log_tz
    if a.server_logs:
        os.environ['MENDSET_SERVER_LOGS'] = a.server_logs
    if a.tables_only:
        return tables(a.tables_only, view, out, twins)
    if not os.environ.get('MENDSET_SERVER_LOGS'):
        os.environ['MENDSET_SERVER_LOGS'] = str(Path(a.runs).resolve() / 'lanes' / '{lane}' / 'logs')
    draws = X.discover(a.runs, skip=[out])
    print('%d draw folders under %s: %d Mendset or no-fault, %d baseline' % (
        len(draws), a.runs, sum(k == 'drill' for k, _, _ in draws), sum(k == 'b4' for k, _, _ in draws)), flush=True)
    X.make_view(draws, view, a.data, dict(f.split('=', 1) for f in a.frozen), a.runs)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MENDSET_SCORE_VIEW=str(view))
    rc = 0
    for lin in (('pkg', 'pkg14') if a.lineage == 'both' else (a.lineage,)):
        failed = score_all(draws, view, out, lin, a.jobs, a.rescore, env)
        if failed:
            print('%s: %d draws failed to score: %s' % (lin, len(failed), ' '.join(failed)), flush=True)
            rc = 1
        p = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), a.runs, str(out), '--tables-only', lin]
                           + (['--twin'] + a.twin if a.twin else []), env=env)
        rc = rc or p.returncode
        print('%s tables in %s' % (lin, out / lin / 'results'), flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
