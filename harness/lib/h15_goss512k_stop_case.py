#!/usr/bin/env python3
"""the goss copy of h12_stop_case.py.
Usage:
  h12_stop_case.py <repo> <case> line        prints "<stop_rank> <stop_token> <max_new> <subset path or -> <k or ->"
  h12_stop_case.py <repo> <case> copy <out>  writes {"case": <case>, **row} to out (the draw's stop_case.json)
"""
import json
import os
import re
import sys
from pathlib import Path

CASE_RE = re.compile(r'^(GO)\.(AX|LB)\.(512K)\.(ONE)$')
STOPS = 'harness/data/E39/h15/stop_tokens_goss512k.json'
SUBSET = {'ax': 'harness/data/E39/h15/loads/ax_goss_512k_r1.json', 'lb': 'harness/data/E39/h15/loads/lb_goss_512k_r1.json'}
LEVEL = {'L': 'low', 'M': 'medium', 'H': 'high', 'ONE': 'low'}  # ONE: the collapsed level, one row for all three
INTS = ('stop_rank', 'stop_token', 'max_new')


def case_row(repo, case):
    m = CASE_RE.match(case)
    if not m:
        raise SystemExit(f'bad case id {case!r}')
    row = json.loads((Path(repo) / STOPS).read_text()).get(case)
    if not (isinstance(row, dict) and all(type(row.get(k)) is int and row[k] >= 0 for k in INTS)
            and 0 < row['stop_token'] < row['max_new'] and row['stop_rank'] == 2):
        raise SystemExit(f'case {case} is not a stop_tokens_goss.json row of the shared schema on rank 2')
    ds = m.group(2).lower()
    subset, k = SUBSET[ds], '1'
    if not (Path(repo) / subset).is_file() or row.get('subset') != subset:
        raise SystemExit(f'case {case}: its subset {subset} is absent or not the row\'s subset')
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
