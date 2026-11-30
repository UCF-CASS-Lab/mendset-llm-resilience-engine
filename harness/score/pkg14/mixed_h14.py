#!/usr/bin/env python3
"""the per-draw readings, shared by the table.

Usage: mixed_h14.py --repo R --draw ID [--twin TWIN_DRILL_DIR] [--out DIR]   (prints the readings as JSON, writes
<out>/<draw>/mixed_h14.json when --out is given). Read only on the draw folders.
"""
import argparse
import importlib.util
import json
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

LIVE = Path(__import__('os').environ.get('MENDSET_SCORE_VIEW') or __import__('os').getcwd())
TWIN_B4 = Path(__file__).resolve().parents[1] / 'lib' / 'twin_read_b4.py'
PY = sys.executable
FLAGS = ('GHOSTSERVE_DSV4_SURVIVOR_KEEP', 'GHOSTSERVE_DSV4_KEEP_PREFIX', 'GHOSTSERVE_DSV4_RESUME_PREFILL_V4',
         'GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK')
OWN_TAG = {'GHOSTSERVE_DSV4_SURVIVOR_KEEP': r'\[E39_SK\]',
           'GHOSTSERVE_DSV4_KEEP_PREFIX': r'\[E39_KP\] journal armed |\[E39_KEEP_PREFIX\] (?:trimmed|attached) tp_rank='}
CONTRACT = re.compile(r'\[E37_ARM_CONTRACT\] satisfied')
SK_KEPT = re.compile(r'\[E39_SK\] rid=(\S+) kept mid-prompt on the survivor: committed=(\d+) prompt=(\d+)')
RANK = re.compile(r'^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d DP(\d+) ')
RE_REQUEUED = re.compile(r'\[E39_H1\] rolled back to epoch \d+: extend steps \[[^\]]*\], requeued \[([^\]]*)\] \(mid-prompt ')
NO_TWIN = 'not run: no twin'


def js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(m)
    finally:
        sys.path.pop(0)
    return m


def folder(R, did):
    for kind, d in (('b4', R / 'logs/E39/h8/b4' / ('draw_' + did)), ('drill', R / 'logs/E39/h5' / ('drill_' + did))):
        if d.is_dir():
            return kind, d
    return None, None


def is_tp(did):
    m = re.match(r'V18_H\d+(FL|Q30|Q235|GR|GO)', did)  # Flash is DP attention, the others serve as one TP instance
    return bool(m) and m.group(1) != 'FL'


def survivors(R, kind, d, did):
    if is_tp(did):
        return {'survivors_n': 0, 'survivors': [], 'rule': 'not applicable (TP: no survivor rank, every rank of the instance stops)'}
    stop = (js(d / 'target_stop.json') or {}).get('tp_rank')
    if kind == 'b4':
        mr = js(d / 'mixed_readings.json')
        if not mr:
            return {'survivors_n': None, 'survivors': [], 'rule': 'missing (no mixed_readings.json)'}
        sv = [{'id': 's%s' % q.get('stream'), 'rank': q.get('rank'), 'prompt': q.get('prompt_tokens'),
               'committed_at_stop': q.get('committed_at_stop'), 'kept': q.get('tokens_restored'),
               'recomputed': q.get('tokens_recomputed'), 'source': 'mixed_readings.json'}
              for q in mr.get('requests', []) if q.get('phase_at_stop') == 'prefill' and q.get('rank') != stop]
        return {'survivors_n': len(sv), 'survivors': sv, 'stop_rank': stop,
                'rule': 'mixed_readings.json requests in prefill at the stop on a rank other than the stopped rank %s, '
                        'kept tokens_restored, recomputed tokens_recomputed' % stop}
    log = d / 'sglang_active_X.log'
    if not log.is_file():
        return {'survivors_n': None, 'survivors': [], 'rule': 'missing (no sglang_active_X.log)'}
    T = mod('pkg_table_live', Path(__file__).resolve().parents[1] / 'pkg' / 'table.py')
    lines = log.read_bytes().decode(errors='replace').split('\n')
    named = ((js(d / 'placement.json') or {}).get('prefill_stop') or {}).get('named', {}).get('id')
    kept = {}
    for n, ln in enumerate(lines, 1):
        m = SK_KEPT.search(ln)
        if m and m[1] != named:
            kept.setdefault(m[1], []).append((n, m, RANK.match(ln)))
    sv = []
    for rid, s in sorted(T.survivor_requeues(lines).items()):
        if rid == named:
            continue
        h1 = RE_REQUEUED.search(lines[s['requeue_line'] - 1]) if s.get('requeue_line') else None
        if rid in kept and not (h1 and rid in re.findall(r"'([^']+)'", h1[1])):
            continue  # kept by the survivor keep, its [E39_H1] line reads requeued [] for it
        sv.append({'id': rid, 'rank': s.get('rank'), 'how': 'requeued from token 0 (E39_H1)', 'kept': 0 if not s.get('error') else None,
                   'committed_at_stop': s.get('committed'), 'recomputed': s.get('recomputed'), 'error': s.get('error'),
                   'source': 'sglang_active_X.log:%s (table.py survivor_requeues)' % s.get('requeue_line')})
    for rid, hits in kept.items():
        n, m, r = hits[0]
        cs = sorted({int(h[1][2]) for h in hits})
        sv.append({'id': rid, 'rank': int(r[1]) if r else None, 'how': 'kept at its committed boundary (E39_SK)',
                   'kept': cs[0] if len(cs) == 1 else 'missing (the [E39_SK] kept lines of this request differ: committed %s)' % cs,
                   'committed_at_stop': cs[0] if len(cs) == 1 else None, 'prompt': int(m[3]),
                   'recomputed': 'missing (reason: not by design. The [E39_SK] line shows the request resumes at its committed '
                                 'boundary (next_chunk_start equals committed), so its committed prefix is not computed again, '
                                 'but the in-flight chunk of the rolled-back extend step is, and no reader of this kit counts it)',
                   'source': 'sglang_active_X.log:%s' % ','.join(str(h[0]) for h in hits)})
    return {'survivors_n': len(sv), 'survivors': sv, 'named': named,
            'rule': 'E39_H1 mid-prompt requeues (table.py survivor_requeues) and E39_SK kept lines of sglang_active_X.log, '
                    'the named request excluded'}


def stall(d, kind):
    ms = mod('mixed_stall_live', Path(__file__).resolve().parent / 'mixed_stall.py')
    try:
        rows, meta = (ms.mendset if kind == 'drill' else ms.baseline)(d)
    except Exception as e:  # a folder the tool cannot read prints the reason as a missing value
        why = 'missing (mixed_stall.py failed: %r)' % e
        return {'stop_to_256th_median_over_decoding_s': why, 'stop_to_256th_max_over_decoding_s': why, 'long_ttft_s': why}
    v = [r['stop_to_256th_token_s'] for r in rows if isinstance(r.get('stop_to_256th_token_s'), (int, float))]
    miss = 'missing (no decoding request reached its 256th token after the stop, %d rows)' % len(rows)
    return {'stop_to_256th_median_over_decoding_s': round(statistics.median(v), 3) if v else miss,
            'stop_to_256th_max_over_decoding_s': round(max(v), 3) if v else miss, 'decoding_requests': len(rows),
            'decoding_requests_without_256th': len(rows) - len(v),
            'long_ttft_s': meta.get('long_client_ttft_s') if meta.get('long_client_ttft_s') is not None else
            'missing (mixed_stall.py gave no long client TTFT)', 'long_ttft_source': meta.get('ttft_source')}


def twin_read(a, b, win=None):
    cmd = [PY, '-I', '-B', str(TWIN_B4), str(a), str(b)] + ([str(win)] if win is not None else [])
    p = subprocess.run(['nice', '-n', '19', 'timeout', '600'] + cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode:
        raise RuntimeError('twin_read_b4.py rc %d: %s' % (p.returncode, p.stderr.strip()[-300:]))
    return json.loads(p.stdout)


def minus_twin(d, did, twin):
    if not twin:
        return {k: NO_TWIN for k in ('minus_twin_long_ttft_s', 'minus_twin_stopped_i256_s', 'minus_twin_survivor_i256_s',
                                     'twin_id')}
    t = twin_read(twin, d)
    a = twin_read(d, d, t['window_s'])
    stop = (js(d / 'target_stop.json') or {}).get('tp_rank')
    tw = {s['stream']: s for s in t['streams']}

    def med(role):
        ss = [s for s in a['streams'] if is_tp(did) or (s['rank'] == stop) == (role == 'stopped')]
        if is_tp(did) and role == 'survivor':
            return 'not applicable (TP: no survivor stream)'
        av = [s['stop_to_256th_token_s'] for s in ss]
        tv = [tw[s['stream']]['stop_to_256th_token_s'] for s in ss if s['stream'] in tw]
        if not ss or None in av or None in tv or len(tv) != len(av):
            return 'NA (reason: a %s stream has no 256th token in the window, or no twin stream)' % role
        return round(statistics.median(av) - statistics.median(tv), 3)
    lt = a.get('long_client_ttft_s'), t.get('long_client_ttft_s')
    return {'minus_twin_long_ttft_s': round(lt[0] - lt[1], 3) if None not in lt else 'NA (reason: no long TTFT)',
            'minus_twin_stopped_i256_s': med('stopped'), 'minus_twin_survivor_i256_s': med('survivor'),
            'twin_id': Path(twin).name.replace('drill_', ''), 'twin_window_s': t['window_s'], 'twin_target': t['target_printed']}


def idle(d, kind):
    ir = mod('idle_read_h14', Path(__file__).with_name('idle_read_h14.py'))
    if kind == 'drill' and ir.is_idle_kind(d):
        return ir.idle(d, kind, str(LIVE))
    reg = js(d / ('cell.json' if kind == 'b4' else 'h10_registration.json')) or {}
    if not any('idle' in str(k).lower() or 'idle' in str(v).lower()[:200] for k, v in reg.items()):
        return 'not applicable (no session idle at the stop)'
    return 'missing (the registration names an idle session, the draw is not of the idle kind (draw.json h11_load schema))'


def observed_env(d):
    procs, hosts, bad = [], [], []
    for p in sorted(d.glob('identity_*.json')):
        o = js(p)
        hosts.append(p.name)
        ps = (o or {}).get('processes')
        # an observation that is unreadable, not ended or has a process without its env stays unknown
        if not isinstance(o, dict) or o.get('end') is not True or not ps or not all(isinstance(x.get('env'), dict) for x in ps):
            bad.append(p.name)
            continue
        procs += [(o.get('host'), x.get('pid'), x['env']) for x in ps]
    if bad:
        why = 'missing (an incomplete process observation: %s is unreadable, not ended or has a process with no env)' % ' '.join(bad)
        return {f: why for f in FLAGS}, ' '.join(hosts)
    if not procs:
        return None, None
    out = {}
    for f in FLAGS:
        vals = sorted({e.get(f, 'absent') for _, _, e in procs})
        out[f] = vals[0] if len(vals) == 1 else 'differs across the observed processes (%s)' % ', '.join(
            '%s pid %s %s' % (h, pid, e.get(f, 'absent')) for h, pid, e in procs)
    return out, '%s (the observed environment of %d serving processes)' % (' '.join(hosts), len(procs))


def config_env(d):
    """No observed process (a drill that ended before observe.py ran): the drill's own expected environment, the env
    assignments of the copied topology's launch_cmd (instances and spares, which must agree) with posture.env over them
    (expected = the launch_cmd assignments, then the requested posture)."""
    pv = d / 'provenance.txt'
    topo = re.search(r'topology=\S*?([^/\s]+\.json)', pv.read_text(errors='replace')) if pv.is_file() else None
    cfg = js(d / topo.group(1)) if topo else None
    env, src = {}, []
    if cfg:
        envs = []
        for x in (cfg.get('instances') or []) + (cfg.get('spares') or []):
            try:  # shell words
                pre = shlex.split(str(x.get('launch_cmd') or '').split(' sglang serve ', 1)[0])
            except ValueError as e:
                env.update({f: 'missing (the topology launch_cmd does not parse: %s)' % e for f in FLAGS})
                return env, '%s launch_cmd' % topo.group(1)
            envs.append(dict(w.split('=', 1) for w in pre if re.match(r'[A-Z][A-Z0-9_]*=', w)))
        for f in FLAGS:
            vals = sorted({e.get(f, 'absent') for e in envs})
            if len(vals) > 1:
                env[f] = 'differs across the launch_cmd of the protected processes (%s)' % ' '.join(vals)
            elif vals and vals[0] != 'absent':
                env[f] = vals[0]
        src.append('%s launch_cmd' % topo.group(1))
    pe = d / 'posture.env'
    if pe.is_file():
        for ln in pe.read_text(errors='replace').splitlines():
            k, _, v = ln.partition('=')
            env[k.strip()] = v.strip()
        src.append('posture.env')
    return env, (' with '.join(src) + ' (no identity file, the processes were not observed)') if src else None


def flags(R, kind, d, row):
    env, src = observed_env(d)
    if env is None:
        env, src = config_env(d)
    if src is None:
        env = ((js(d / 'cell.json') or {}).get('launch_env') or {})
        src = 'cell.json launch_env'
    logs = sorted(d.glob('sglang_*.log')) or sorted((d / 'server_logs').glob('*sglang*.log'))
    out = {}
    for f in FLAGS:
        v = env.get(f)
        if v is not None and v.startswith(('differs', 'missing')):  # no one value, or unknown: the flag does not count
            out[f] = {'value': v, 'armed': 'not armed (%s)' % v, 'source': src}
            continue
        if v in (None, '', '0', 'absent'):
            out[f] = {'value': v if v is not None else 'absent', 'armed': 'not applicable (flag off)', 'source': src}
            continue
        pat = re.compile(OWN_TAG.get(f, r'(?!)'))
        line, own = None, False
        for lp in logs:  # the flag's own line first, else the arm contract line
            with open(lp, errors='replace') as fh:
                for i, ln in enumerate(fh, 1):
                    if pat.search(ln) or (line is None and CONTRACT.search(ln)):
                        line = '%s:%d: %s' % (lp.name, i, ln.strip()[:200])
                        if pat.search(ln):
                            own = True
                            break
            if own:  # the own tag line is found, the other logs need no read
                break
        if line and not own:
            line = 'contract only (the posture passed the arm contract, no own tag line shows the flag code ran): ' + line
        out[f] = {'value': v, 'armed': line or 'not armed (no own tag line and no [E37_ARM_CONTRACT] satisfied line)',
                  'source': src}
    ph = sorted(d.glob('pinned_*.hash'))
    srt = ((row or {}).get('pin_srt') or (js(d / 'draw.json') or {}).get('srt') or (js(d / 'cell.json') or {}).get('srt')
           or ((ph[0].read_text().split() or [None])[0] if ph else None))  # the conditional binds the hash file only
    return {'pin_srt': srt or 'missing (no pin_srt in the score row, draw.json, cell.json or pinned_*.hash)', 'flags': out,
            'flags_text': ' '.join('%s=%s' % (k[len('GHOSTSERVE_DSV4_'):], x['value']) for k, x in out.items()),
            'all_set_flags_armed': all(not str(x['armed']).startswith('not armed') for x in out.values())}


def readings(R, did, twin=None, row=None):
    kind, d = folder(R, did)
    if not kind:
        return {'draw_id': did, 'error': 'no draw folder'}
    mixed = kind == 'b4' and (d / 'mixed_readings.json').is_file() or bool(
        str((js(d / 'h10_registration.json') or {}).get('stop_at') or '').startswith('mixed'))
    out = {'draw_id': did, 'kind': kind, 'mixed': mixed}
    if mixed:
        out.update(survivors(R, kind, d, did))
        out.update(minus_twin(d, did, twin))
        out.update(stall(d, kind))
    else:
        why = 'not applicable (a standard-stop draw, items 9 and 10 apply to the mixed draws)'
        out.update(survivors_n=why, survivors=[], minus_twin_long_ttft_s=why, minus_twin_stopped_i256_s=why,
                   minus_twin_survivor_i256_s=why, twin_id=why)
    out['idle_ttft_s'] = idle(d, kind)
    cj = js(d / 'cell.json') or {}
    out['build'] = flags(R, kind, d, row) if kind == 'drill' else {'pin_srt': cj.get('srt') or 'missing (cell.json srt)',
                                                                    'flags': {}, 'flags_text': 'not applicable (baseline arm)',
                                                                    'all_set_flags_armed': True}
    kp = (out['build']['flags'].get('GHOSTSERVE_DSV4_KEEP_PREFIX') or {}).get('value') not in (None, 'absent', '', '0')
    lb = bool(re.match(r'V18_H\d+[A-Z0-9]*?LB', did))
    na_kp = 'not applicable (no keep-prefix flag on this row)'
    miss_kp = 'missing (a keep-prefix row, this kit has no keep-prefix reader)'
    out['next_turn_ttft_s'] = 'not applicable (no session continuation)' if lb else miss_kp if kp else na_kp
    out['prefix_tokens_computed_again'] = miss_kp if kp else na_kp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--draw', required=True)
    ap.add_argument('--twin')
    ap.add_argument('--out')
    a = ap.parse_args()
    r = readings(Path(a.repo), a.draw, a.twin)
    txt = json.dumps(r, indent=1, default=str)
    if a.out:
        p = Path(a.out) / a.draw / 'mixed_h14.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + '\n')
    print(txt)
    return 0


def selfcheck():
    assert not is_tp('V18_H14FLAX512LMIXBR9H14_01') and is_tp('V18_H13Q30LB1MONEMCD13C_02') and is_tp('V18_H14Q30LB512KONEMCD13C_01')
    m = RE_REQUEUED.search("[E39_H1] rolled back to epoch 616: extend steps [617], requeued [] (mid-prompt h11-1-0), merged []")
    assert m and re.findall(r"'([^']+)'", m[1]) == []
    m = RE_REQUEUED.search("[E39_H1] rolled back to epoch 608: extend steps [609], requeued ['h11-1-0'] (mid-prompt h11-1-0)")
    assert m and re.findall(r"'([^']+)'", m[1]) == ['h11-1-0']
    assert re.search(OWN_TAG['GHOSTSERVE_DSV4_KEEP_PREFIX'], '[x] [E39_KEEP_PREFIX] trimmed tp_rank=1') and re.search(
        OWN_TAG['GHOSTSERVE_DSV4_KEEP_PREFIX'], '[x] [E39_KP] journal armed rank=0')
    for fb in ('[x] [E39_KP] no journal: x', '[x] [E39_KP] journal broken: x', '[x] [E39_KP] fallback role=spare: x',
               '[x] [E39_KEEP_PREFIX] FALLBACK to the full radix flush tp_rank=1: x', '[x] [E39_KEEP_PREFIX] spare stays flushed: x',
               "[x] [E39_KEEP_PREFIX] the spare refused rank 0's tree: x", '[x] [E39_KEEP_PREFIX] attach refused: x'):
        assert not re.search(OWN_TAG['GHOSTSERVE_DSV4_KEEP_PREFIX'], fb), fb
    assert re.search(OWN_TAG['GHOSTSERVE_DSV4_KEEP_PREFIX'], '[x] [E39_KEEP_PREFIX] attached tp_rank=2: 2 live request(s)')
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / 'provenance.txt').write_text('pin=x topology=config/e39/t.json\n')
        (d / 't.json').write_text(json.dumps({'instances': [{'launch_cmd': "env 'GHOSTSERVE_DSV4_KEEP_PREFIX=1' A=2 sglang serve --x"}],
                                              'spares': [{'launch_cmd': 'env GHOSTSERVE_DSV4_KEEP_PREFIX=1 sglang serve --x'}]}))
        e, s = config_env(d)
        assert e.get('GHOSTSERVE_DSV4_KEEP_PREFIX') == '1' and 't.json launch_cmd' in s, (e, s)
        (d / 'identity_gh1.json').write_text(json.dumps({'host': 'gh1', 'end': True, 'processes': [{'pid': 1}]}))
        e, s = observed_env(d)
        assert all(str(v).startswith('missing (an incomplete') for v in e.values()), e
        b = flags(None, 'drill', d, None)
        assert all(x['armed'].startswith('not armed') for x in b['flags'].values()) and not b['all_set_flags_armed']
        (d / 'identity_gh1.json').write_text(json.dumps({'host': 'gh1', 'end': True, 'processes': [
            {'pid': 1, 'env': {'GHOSTSERVE_DSV4_SURVIVOR_KEEP': '1'}}, {'pid': 2, 'env': {}}]}))
        e, s = observed_env(d)
        assert e['GHOSTSERVE_DSV4_SURVIVOR_KEEP'].startswith('differs') and e['GHOSTSERVE_DSV4_KEEP_PREFIX'] == 'absent', e
    print('mixed_h14 selfcheck ok')


if __name__ == '__main__':
    sys.exit(selfcheck() if sys.argv[1:] == ['--selfcheck'] else main())
