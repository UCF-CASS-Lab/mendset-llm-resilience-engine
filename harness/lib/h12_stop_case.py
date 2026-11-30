#!/usr/bin/env python3
"""one case of stop_tokens.json for a Mendset M-C draw.
Usage:
  h12_stop_case.py <repo> <case> line        prints "<stop_rank> <stop_token> <max_new> <subset path or -> <k or ->"
  h12_stop_case.py <repo> <case> copy <out>  writes {"case": <case>, **row} to out (the draw's stop_case.json)
"""
import json
import os
import re
import sys
from pathlib import Path

CASE_RE = re.compile(r'^(FL|Q30|GR)\.(AX|LB|SY)\.(1M|512K|256K|128K|64K|32K)\.(L|M|H|ONE)$')
LEVEL = {'L': 'low', 'M': 'medium', 'H': 'high', 'ONE': 'low'}  # ONE: the collapsed level, one row for all three
INTS = ('stop_rank', 'stop_token', 'max_new')


def case_row(repo, case):
    m = CASE_RE.match(case)
    if not m:
        raise SystemExit(f'bad case id {case!r}')
    row = json.loads((Path(repo) / 'harness/data/E39/h12/stop_tokens.json').read_text()).get(case)
    if not (isinstance(row, dict) and all(type(row.get(k)) is int and row[k] >= 0 for k in INTS)
            and 0 < row['stop_token'] < row['max_new']):
        raise SystemExit(f'case {case} is not a stop_tokens.json row of the shared schema')
    model, ds, band, level = m.group(1).lower(), m.group(2).lower(), m.group(3), LEVEL[m.group(4)]
    subset = k = '-'
    if ds != 'sy':
        loads = Path(repo) / 'harness/data/E39/h12/loads'
        for tsv in ('levels_stage1.tsv', 'levels_stage2.tsv'):
            lines = (loads / tsv).read_text().splitlines()
            head = lines[0].split('\t')
            for ln in lines[1:]:
                r = dict(zip(head, ln.split('\t')))
                if (r['model'], r['dataset'], r['band'], r['level']) == (model, ds, band, level) and r['subset'] != '-':
                    subset, k = f'harness/data/E39/h12/loads/{r["subset"]}', r['sessions_per_rank']
                    break
            if subset != '-':
                break
        if subset == '-':
            raise SystemExit(f'case {case}: no built level row for {model} {ds} {band} {level}')
    return row, subset, k


def main():
    repo, case, mode = sys.argv[1:4]
    row, subset, k = case_row(repo, case)
    if mode == 'line':
        print(row['stop_rank'], row['stop_token'], row['max_new'], subset, k)
    elif mode == 'copy':
        out = sys.argv[4]
        with open(out + '.tmp', 'w') as f:
            json.dump(dict(row, case=case, subset=subset, sessions_per_rank=k), f, indent=1)
        os.replace(out + '.tmp', out)
    else:
        raise SystemExit('mode must be line or copy')


if __name__ == '__main__':
    main()
