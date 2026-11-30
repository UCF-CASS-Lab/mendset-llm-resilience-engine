#!/usr/bin/env python3
"""The two cells and draws of a no-fault pair, read from the cells, so the receipt (harness/nofault/nf_receipt.sh)
holds no per-pair table.

Cells: configs/cells/nofault/<cell>-s1.json (try 01) and <cell>-s1-r<N>.json (try N), schema SCHEMA below. The M cell
(arm M) names its C0 cell in pair_with and the C0 cell names the M cell back.
Pair name: the try-01 M cell name with its arm token NFM<a> and the C0 arm token NFC0<b> read as NF<a><b>, every other
token equal. Q30.AX1MONE.NFM.D13CH15 with Q30.AX1MONE.NFC0.D13CH15 gives Q30.AX1MONE.NF.D13CH15, and
Q30.AX1MONE.NFM2.D13CH15 with Q30.AX1MONE.NFC0AR.D13CH15 gives Q30.AX1MONE.NF2AR.D13CH15.
Draw id: the draw line (id lane cell slot off) in runs/nf/draws/*.q, written by harness/nofault/nf_pair.sh, whose third
field is the cell file. Its form is checked in resolve.

Usage: nf_pair_cells15.py resolve <repo> <pair> <try 01..05>   shell assignments for the receipt (exit 2 refused)
       nf_pair_cells15.py pair-of <repo> <draw id>             "<pair> <try> <arm> <cell file>" (exit 2 not a pair arm)
       nf_pair_cells15.py list <repo>                          every try-01 pair of the cells
"""
import json
import re
import shlex
import sys
from pathlib import Path

CELLS = 'configs/cells/nofault'
QUEUES = 'runs/nf/draws'
SCHEMA = 'e39.h13.nfspare.v1'
SAME = ('build', 'srt', 'case', 'level', 'subset', 'warm_s', 'arrivals_s', 'ranks', 'sessions_per_rank', 'lane')


def cells(repo):
    """{file name: (cell stem, try, cell dict)} of the no-fault cells."""
    out = {}
    for f in sorted((repo / CELLS).glob('*.json')):
        m = re.fullmatch(r'(.+)-s1(?:-r([2-5]))?\.json', f.name)
        if not m:
            continue
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(c, dict) and c.get('schema') == SCHEMA:
            out[f.name] = (m.group(1), int(m.group(2) or 1), c)
    return out


def pair_name(mname, cname):
    a, b = mname.split('.'), cname.split('.')
    k = [i for i, t in enumerate(a) if t.startswith('NFM')]
    if len(a) != len(b) or len(k) != 1 or not b[k[0]].startswith('NFC0'):
        return None
    k = k[0]
    if a[:k] + a[k + 1:] != b[:k] + b[k + 1:]:
        return None
    return '.'.join(a[:k] + ['NF' + a[k][3:] + b[k][4:]] + a[k + 1:])


def pairs(cs):
    """{pair name: (M stem, C0 stem)} from the try-01 M cells."""
    out = {}
    for stem, n, c in cs.values():
        if n == 1 and c.get('arm') == 'M':
            p = pair_name(stem, str(c.get('pair_with')))
            if p:
                out.setdefault(p, []).append((stem, c['pair_with']))
    return out


def draw_lines(repo):
    """[(draw id, cell path, queue file)] of every non-comment queue line."""
    out = []
    for q in sorted((repo / QUEUES).glob('*.q')):
        try:
            lines = q.read_text().splitlines()
        except OSError:
            continue
        for ln in lines:
            f = ln.split()
            if len(f) >= 3 and not f[0].startswith('#'):
                out.append((f[0], f[2], q.name))
    return out


def resolve(repo, pair, tr):
    if not re.fullmatch(r'0[1-5]', tr):
        return None, ['try %s is not 01 to 05' % tr]
    cs, n = cells(repo), int(tr)
    hit = pairs(cs).get(pair) or []
    if len(hit) != 1:
        return None, ['pair %s names %d try-01 M cells in %s (want 1), pairs there: %s' % (
            pair, len(hit), CELLS, ' '.join(sorted(pairs(cs))) or 'none')]
    mstem, cstem = hit[0]
    suf = '-s1.json' if n == 1 else '-s1-r%d.json' % n
    why, v = [], {}
    got = {}
    for arm, stem in (('M', mstem), ('C0', cstem)):
        fn = stem + suf
        if fn not in cs:
            why.append('%s cell %s/%s absent' % (arm, CELLS, fn))
            continue
        c = cs[fn][2]
        if c.get('arm') != arm:
            why.append('%s: arm=%s, want %s' % (fn, c.get('arm'), arm))
        got[arm] = (fn, c)
    if len(got) == 2:
        (mf, mc), (cf, cc) = got['M'], got['C0']
        if mc.get('pair_with') != cc.get('cell') or cc.get('pair_with') != mc.get('cell'):
            why.append('pair_with does not link the two cells (M %s pair_with %s, C0 %s pair_with %s)' % (
                mc.get('cell'), mc.get('pair_with'), cc.get('cell'), cc.get('pair_with')))
        why += ['the cells differ on %s (M %s, C0 %s)' % (k, mc.get(k), cc.get(k)) for k in SAME if mc.get(k) != cc.get(k)]
        lines = draw_lines(repo)
        for arm, fn, c in (('M', mf, mc), ('C0', cf, cc)):
            rel = '%s/%s' % (CELLS, fn)
            ids = sorted({(d, q) for d, cell, q in lines if cell == rel})
            if len(ids) != 1:
                why.append('%s: %d queue draw lines name %s (want 1: %s)' % (arm, len(ids), rel, ids))
                continue
            did, q = ids[0]
            if not re.fullmatch(r'V18_H1[345][A-Z0-9_]+_%s' % tr, did):
                why.append('%s: draw id %s is not V18_H1x<...>_%s' % (arm, did, tr))
            v['M' if arm == 'M' else 'C0'] = did
            v[arm + 'Q'] = q
            v[arm + 'CELL'] = rel
        v.update(BUILD=mc.get('build'), SRT=mc.get('srt'), CASE=mc.get('case'), LEVEL=mc.get('level'),
                 WARM=mc.get('warm_s'), ARR=mc.get('arrivals_s'), RANKS=mc.get('ranks'),
                 MCFG=mc.get('config'), MSHA=mc.get('config_sha256'), CCFG=cc.get('config'), CSHA=cc.get('config_sha256'))
        why += ['%s is empty in the cells' % k for k, x in v.items() if x in (None, '')]
        for k in ('WARM', 'ARR', 'RANKS'):
            if not re.fullmatch(r'[1-9][0-9]*', str(v.get(k))):
                why.append('%s=%s is not a whole number' % (k, v.get(k)))
    return (None if why else v), why


def pair_of(repo, did):
    lines = [(cell, q) for d, cell, q in draw_lines(repo) if d == did]
    if len(lines) != 1 or not lines[0][0].startswith(CELLS + '/'):
        return None
    cs = cells(repo)
    fn = lines[0][0][len(CELLS) + 1:]
    if fn not in cs:
        return None
    stem, n, c = cs[fn]
    for p, hit in pairs(cs).items():
        if len(hit) == 1 and stem in hit[0]:
            return '%s %02d %s %s' % (p, n, c.get('arm'), lines[0][0])
    return None


def main(a):
    if len(a) == 4 and a[0] == 'resolve':
        v, why = resolve(Path(a[1]), a[2], a[3])
        if v is None:
            for w in why:
                print('REFUSED: %s' % w, file=sys.stderr)
            return 2
        for k in sorted(v):
            print('%s=%s' % (k, shlex.quote(str(v[k]))))
        return 0
    if len(a) == 3 and a[0] == 'pair-of':
        p = pair_of(Path(a[1]), a[2])
        if p is None:
            print('%s: no no-fault pair arm (no single queue line naming a cell of %s)' % (a[2], CELLS))
            return 2
        print(p)
        return 0
    if len(a) == 2 and a[0] == 'list':
        for p, hit in sorted(pairs(cells(Path(a[1]))).items()):
            print(p, ' '.join('%s+%s' % h for h in hit))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
