#!/usr/bin/env python3
"""one case of loads/idle_stop_tokens.json, the idle stop
points re-sized so the stop lands after 1.25 x the keep-prefix copy bound at the fastest measured idle decode
Usage:
  h14_idle_stop_case.py <repo> <case> line        prints "<stop_rank> <stop_token> <max_new> <subset> <k>"
  h14_idle_stop_case.py <repo> <case> copy <out>  writes {"case": <case>, **row} to out (the draw's stop_case.json)
"""
import json
import os
import re
import sys
from pathlib import Path

CASE_RE = re.compile(r'^(FL|Q30|GR)\.AX\.(1M|512K|256K)\.(L|M|H|ONE)\.IDLE14$')
TABLE = 'harness/data/E39/h14/loads/idle_stop_tokens.json'


def case_row(repo, case):
    if not CASE_RE.match(case):
        raise SystemExit(f'bad idle case id {case!r}')
    row = json.loads((Path(repo) / TABLE).read_text()).get(case)
    if not (isinstance(row, dict) and all(type(row.get(k)) is int and row[k] >= 0 for k in ('stop_rank', 'stop_token', 'max_new'))
            and 0 < row['stop_token'] < row['max_new'] and str(row.get('sessions_per_rank')).isdigit()
            and re.fullmatch(r'harness/data/E39/h12/loads/ax_[a-z0-9_]+\.json', str(row.get('subset')))):
        raise SystemExit(f'case {case} is not a row of {TABLE}')
    return row


def main():
    repo, case, mode = sys.argv[1:4]
    row = case_row(repo, case)
    if mode == 'line':
        print(row['stop_rank'], row['stop_token'], row['max_new'], row['subset'], row['sessions_per_rank'])
    elif mode == 'copy':
        out = sys.argv[4]
        with open(out + '.tmp', 'w') as f:
            json.dump(dict(row, case=case), f, indent=1)
        os.replace(out + '.tmp', out)
    else:
        raise SystemExit('mode must be line or copy')


if __name__ == '__main__':
    main()
