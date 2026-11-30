#!/usr/bin/env python3
"""copy of score_h13pf.py: the default scorer is score_h14.py next to this file, and the
null-landing fix is carried (pf_landing.json with null committed fields is recomputed from the log, the driver file
fields kept, the recomputed values overlaid).

Usage: score_h14pf.py [--scorer PATH] <score_h13.py arguments>
"""
import hashlib, importlib.util, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / 'score_h14.py'


def _j(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def prefill_fields(repo, did):
    d = repo / 'logs/E39/h5' / ('drill_' + did)
    reg = _j(d / 'h10_registration.json') or {}
    stop_at = reg.get('stop_at')
    if not stop_at:
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
    import h13_prefill_progress as PP
    out = {'stop_at': stop_at, 'rule': 'score_h13pf.py prefill_stop_h13 (module rule)'}
    place, result = _j(d / 'placement.json') or {}, _j(d / 'result.json') or {}
    verdict = (d / 'verdict.txt').read_text() if (d / 'verdict.txt').is_file() else ''
    m = re.search(r'the strict digest gate (passed \d+ of \d+ on \d+ of \d+|has \d+ complete passing parties of 4)', verdict)
    out['digest_gate'] = {'text': 'the strict digest gate ' + m[1] if m else 'no gate sentence in verdict.txt', 'gate_ok': result.get('gate_ok')}
    pf = place.get('prefill_stop')
    if not pf:
        out['outcome'] = 'stop missed the prefill' if 'missed the prefill' in str(place.get('why')) else 'no prefill placement (%s)' % place.get('why')
        return out
    nm = pf['named']
    stop = _j(d / 'target_stop.json') or {}
    send = stop.get('login_t_send_ns')
    prompts = _j(d / 'prompts.json') or {}
    queued = [i for i, r in enumerate(pf['requests'][1:]) if r.get('tokens') == 0]
    wait = sum(len(prompts['ids'][i]) for i in queued) if prompts.get('ids') and stop_at.startswith('prefill') else 0
    land = _j(d / 'pf_landing.json')
    # the driver can write pf_landing.json before the first TP0 Prefill batch line after the resume reaches the
    # log, so null committed fields are recomputed from the whole log by the same module rule, the file kept beside it
    null = [k for k in ('committed_prefix_tokens', 'prefill_recomputed_tokens') if land is not None and land.get(k) is None]
    if land is None or null:
        ls = (d / 'sglang_active_X.log').read_text(errors='replace').splitlines() if (d / 'sglang_active_X.log').is_file() else []
        af = PP.after_stop(ls, nm['prompt_len'], nm['id'], nm['start_ns'] / 1e9, waiting_tokens=wait)
        src = 'recomputed from sglang_active_X.log' + (
            ' (pf_landing.json has %s null)' % ' and '.join(null) if null else '')
        # the driver file's fields stay, the recomputed values of the module rule overlay them (None never overlays)
        land = dict(land or {}, **{k: v for k, v in af.items() if v is not None or land is None}, source=src,
                    **({'driver_null_fields': null} if null else {}))
    out['landing'] = land
    oom = land.get('out_of_memory')
    if oom is None:  # every server log, after its first survivor resume
        for p in sorted(d.glob('sglang_*.log')):
            ls = p.read_text(errors='replace').splitlines()
            k = next((i for i, s in enumerate(ls) if '[E39_RESUME] role=' in s), None)
            hit = next((i for i in range(k, len(ls)) if PP.OOM.search(ls[i])), None) if k is not None else None
            if hit is not None:
                oom = {'file': p.name, 'line': hit + 1, 'text': ls[hit][:200]}
                break
    out['out_of_memory'] = oom
    rows = []
    note = {'pause_note': 'head-of-line wait: pause_s holds the wait behind the pending chunked prefill (no --enable-mixed-chunk, '
                          'scheduler.py:2792), mostly not the recovery'} if stop_at.startswith('mixed') else {}
    bg = [json.loads(x) for x in (d / 'background.jsonl').read_text().splitlines() if x.strip()] if (d / 'background.jsonl').is_file() else []
    ends = {e['id']: e for e in bg if e.get('ev') == 'end'}
    for e in (x for x in bg if x.get('ev') == 'start'):
        end = ends.get(e['id'], {})
        if send is None or e['t_ns'] > send or (end.get('t_ns') or 0) and end['t_ns'] < send:
            continue  # not in flight at the stop
        ch = end.get('chunks') or []
        first = ch[0][0] if ch else None
        row = {'id': e['id'], 'kind': 'named long' if e['id'] == nm['id'] else 'background', 'prompt_len': e['prompt_len'],
               'completion': end.get('completion'), 'tokens': end.get('tokens')}
        if e['id'] == nm['id']:
            row.update(phase_at_stop='prefill', committed_prefix_tokens=land.get('committed_prefix_tokens'),
                       prefill_recomputed_tokens=land.get('prefill_recomputed_tokens'), client_ttft_s=end.get('ttft_s'), pause_s=None)
        elif first is not None and first < send:
            sp = [(a[0], b[0]) for a, b in zip(ch, ch[1:]) if a[0] <= send < b[0]]
            row.update(phase_at_stop='decode', pause_s=(sp[0][1] - sp[0][0]) / 1e9 if sp else None, client_ttft_s=None,
                       last_token_to_stop_s=(send - sp[0][0]) / 1e9 if sp else None,
                       stop_to_next_token_s=(sp[0][1] - send) / 1e9 if sp else None, **note)
        else:
            row.update(phase_at_stop='no token', client_ttft_s=end.get('ttft_s'), pause_s=None)
        rows.append(row)
    sj = _j(d / 'streams.json') or {}
    rw = {x['stream']: x for x in (_j(d / 'resume_watermarks.json') or {}).get('streams', [])}
    for s in sj.get('streams', []):
        a = s.get('arrivals') or []
        before = [x for x in a if send is not None and x[1] * 1e9 <= send]
        row = {'id': 'pinned stream %s' % s.get('stream'), 'kind': 'pinned', 'tokens': s.get('tokens'), 'done': s.get('done')}
        if before:
            nxt = next((x[1] for x in a if x[1] * 1e9 > send), None)
            row.update(phase_at_stop='decode', tokens_at_stop=before[-1][0], pause_s=(rw.get(s['stream'], {}).get('timing') or {}).get('pause_s'), client_ttft_s=None,
                       last_token_to_stop_s=send / 1e9 - before[-1][1], stop_to_next_token_s=None if nxt is None else nxt - send / 1e9, **note)
        else:
            row.update(phase_at_stop='queued, no token', tokens_at_stop=0, pause_s=None,
                       client_ttft_s=a[0][1] - s['t_start'] if a and isinstance(s.get('t_start'), (int, float)) else None)
        rows.append(row)
    out['requests'] = rows
    h7 = (_j(d / 'h7_verdict.json') or {}).get('verdict')
    if land.get('h1') and not land.get('retained'):
        out['outcome'] = 'stop missed the prefill'
    elif oom:
        out['outcome'] = 'out of memory'
    elif h7 != 'SUCCESS' or not land.get('h1'):
        out['outcome'] = 'reader %s (driver %s)%s' % (h7, result.get('status'), '' if land.get('h1') else ', no [E39_H1] line')
    else:
        out['outcome'] = result.get('status') or 'no driver result'
    out['reader_verdict'] = h7
    out['every_request_resumed'] = all(r.get('completion', 'complete') == 'complete' and r.get('done', True) is not False for r in rows) and bool(rows)
    return out


def main():
    a = sys.argv[1:]
    path = DEFAULT
    if a[:1] == ['--scorer']:
        path, a = Path(a[1]), a[2:]
    spec = importlib.util.spec_from_file_location('score_h14', path)
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    abl = T.ablation

    def ablation(repo, did, r):  # the merged scorer calls this on every row: the rule first, then the prefill field
        abl(repo, did, r)
        pf = prefill_fields(repo, did)
        if pf is not None:
            r['prefill_stop_h13'] = pf
            r['arm'] = 'M-C stop in prefill' if pf['stop_at'].startswith('prefill') else 'M-C stop mixed'
    T.ablation = ablation
    return T.main(a)


if __name__ == '__main__':
    sys.exit(main())
