#!/usr/bin/env python3
"""the idle-session TTFT reading.
"""
import argparse
import json
import sys
from pathlib import Path

SCHEMA = 'e39.h14.agentx_idle_subset.v1'
NA = 'not applicable (no session idle at the stop)'


def _js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def is_idle_kind(d):
    return ((_js(Path(d) / 'draw.json') or {}).get('h11_load') or {}).get('schema') == SCHEMA


def stop_label(d):
    """the stop point is printed with the word, 'idle at <case> token <n>'."""
    if not is_idle_kind(d):
        return None
    s = _js(Path(d) / 'stop_case.json') or {}
    return 'idle at %s token %s, keep-prefix flag %s' % (s.get('case'), s.get('stop_token'), kp_word(d))


def kp_word(d):
    """the keep-prefix flag of the draw's config copy, on, off or unknown. The two arms
    of an idle pair run on the same pin, so the flag is the only part of the CASE line that tells them apart."""
    c = _js(Path(d) / Path(str((_js(Path(d) / 'draw.json') or {}).get('config'))).name) or {}
    cmds = [x.get('launch_cmd', '') for k in ('instances', 'spares') for x in c.get(k) or []]
    if cmds and all('GHOSTSERVE_DSV4_KEEP_PREFIX=1 ' in x for x in cmds):
        return 'on'
    return 'off' if cmds and not any('GHOSTSERVE_DSV4_KEEP_PREFIX' in x for x in cmds) else 'unknown'


def reading(d, kind, repo):
    if kind != 'drill' or not is_idle_kind(d):
        return {'value': NA, 'n': 0}
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'lib'))
    import bg_load
    import h14_idleload
    try:
        res = bg_load.resume_ns(d)
    except (OSError, ValueError, KeyError, TypeError):
        res = None
    out = h14_idleload.idle_ttft(d, res)
    ranks = sorted({s['dp_rank'] for s in out['sessions']})
    rank = ranks[0] if len(ranks) == 1 else (_js(Path(d) / 'target_stop.json') or {}).get('tp_rank')
    v = [s['ttft_s'] for s in out['sessions'] if s['dp_rank'] == rank and s['counted']]
    out.update(stopped_rank=rank, stopped_rank_ttft_s=round(min(v), 3) if len(v) == 1 else
               'NA (reason: no counted idle session on the stopped rank)' if not v else 'NA (reason: more than one session on the stopped rank)')
    return out


def idle(d, kind, repo):
    return reading(d, kind, repo)['value']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--draw', required=True)
    a = ap.parse_args()
    R = Path(a.repo)
    for kind, d in (('b4', R / 'logs/E39/h8/b4' / ('draw_' + a.draw)), ('drill', R / 'logs/E39/h5' / ('drill_' + a.draw))):
        if d.is_dir():
            break
    else:
        sys.exit('REFUSED: no draw folder for ' + a.draw)
    r = reading(d, kind, R)
    print(json.dumps({'draw_id': a.draw, 'stop': stop_label(d), 'idle_ttft_s': r['value'],
                      'stopped_rank_ttft_s': r.get('stopped_rank_ttft_s'), 'reading': r}, sort_keys=True))


if __name__ == '__main__':
    main()
