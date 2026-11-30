"""Extract request-attributed recovery tokens where archived logs provide them.
"""
import hashlib
import json
from pathlib import Path
import re

SCHEMA = 'e39.recompute.runtime.v1'
PREFIX = '[E39_RECOMPUTE] '


def extract(d):
    d = Path(d)
    stop = json.loads((d / 'target_stop.json').read_text())
    send = stop['login_t_send_ns']
    identities = [json.loads(p.read_text()) for p in d.glob('identity_*.json')]
    identities = [x for x in identities if x.get('host') != stop.get('host')]
    if len(identities) != 1 or not identities[0].get('end'):
        raise ValueError('one complete spare clock identity required')
    ident = identities[0]
    lo, hi, remote = (ident[k] for k in ('login_send_ns', 'login_return_ns', 'remote_ns'))
    if not all(type(x) is int for x in (lo, hi, remote, send)) or not 0 < lo <= hi or remote <= 0 or (ident.get('clock') or {}).get('inconsistent'):
        raise ValueError('inconsistent spare clock bracket')
    archive = json.loads((d / 'archive_manifest.json').read_text())
    logs = [d / name for name in archive if re.fullmatch(r'sglang_spare_SX\.log', name)]
    if len(logs) != 1:
        raise ValueError('one archived spare serving log required')
    adopted, closed, events, sources = set(), {}, {}, {}
    censuses = 0
    for path in logs:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != archive[path.name]:
            raise ValueError('spare log differs from the archive manifest')
        for lineno, line in enumerate(raw.decode().splitlines(), 1):
            if PREFIX not in line:
                continue
            r = json.loads(line.split(PREFIX, 1)[1])
            if r.get('schema') != SCHEMA or type(r.get('t_ns')) is not int:
                raise ValueError('unknown or untimed recovery record')
            # Both ends of the observation bracket place this event after dispatch.
            if r['t_ns'] - remote + lo < send:
                raise ValueError('recovery record is before or overlaps the stop clock bracket')
            source = f'{path.name}:{lineno}'
            ev = r.get('ev')
            if ev == 'error':
                raise ValueError('runtime accounting error: ' + str(r.get('why')))
            if ev == 'adopt':
                ids = r.get('request_ids')
                if not isinstance(ids, list) or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
                    raise ValueError('invalid adoption census')
                adopted.update(ids)
                censuses += 1
            elif ev in ('prefill', 'request_complete'):
                rid, eid, n = r.get('request_id'), r.get('event_id'), r.get('tokens')
                if rid not in adopted or rid in closed and ev == 'prefill' and eid not in events or not isinstance(eid, str) or not eid.startswith(str(ident['launch_id']) + ':') or type(n) is not int or n < 0 or r.get('purpose') != 'recovery':
                    raise ValueError('unattributed or invalid recovery event')
                if ev == 'prefill':
                    record = dict(event_id=eid, request_id=rid, tokens=n, t_ns=r['t_ns'] - remote + hi,
                                  t_ns_lower=r['t_ns'] - remote + lo, purpose='recovery', source=source,
                                  source_sha256=archive[path.name])
                    if eid in events and (events[eid]['request_id'], events[eid]['tokens']) != (rid, n):
                        raise ValueError('conflicting TP event copies')
                    events.setdefault(eid, record)
                else:
                    value = (n, r.get('chunks'))
                    if rid in closed and closed[rid] != value:
                        raise ValueError('conflicting request completion copies')
                    closed[rid] = value
                    sources[rid] = source
            else:
                raise ValueError('unknown recovery event kind')
    if not censuses or adopted != set(closed):
        raise ValueError('missing adoption or incomplete recovered request accounting')
    for rid, (total, chunks) in closed.items():
        rows = [v for v in events.values() if v['request_id'] == rid]
        if type(chunks) is not int or chunks != len(rows) or total != sum(v['tokens'] for v in rows):
            raise ValueError('request total or chunk count differs from completed prefills')
    result = sorted(events.values(), key=lambda x: (x['t_ns'], x['event_id']))
    result.append(dict(ev='complete', requests=len(adopted), sources=sorted(sources.values()),
                       tokens=sum(v['tokens'] for v in events.values()), source_sha256=archive[logs[0].name]))
    return result


def produce(d):
    d = Path(d)
    target = d / 'recompute.jsonl'
    try:
        rows = extract(d)
        status = dict(status='measured', tokens=rows[-1]['tokens'], requests=rows[-1]['requests'])
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as exc:
        # An explicit incomplete record also prevents a stale successful extract
        # from surviving the final archive update or an interrupted finalization.
        rows = [dict(ev='incomplete', why=str(exc), limit='X23_MISSING')]
        status = dict(status='missing', tokens=None, why=str(exc), limit='X23_MISSING')
    tmp = target.with_suffix('.jsonl.new')
    tmp.write_text(''.join(json.dumps(x, sort_keys=True) + '\n' for x in rows))
    tmp.replace(target)
    (d / 'recompute_status.json').write_text(json.dumps(status, sort_keys=True) + '\n')
    return status
