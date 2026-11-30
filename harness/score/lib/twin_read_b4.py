#!/usr/bin/env python3
"""twin reader: the instant on a no-fault twin that corresponds to its matched mixed row's stop, and the two
values the twin exists for, read from the same instant.
Read the matched drill with the twin's printed window_s.
Usage: twin_read.py <twin drill dir> <matched mixed drill dir> [window_s]   (the twin dir may be the mixed dir: the self-check)
extension (twin_read_b4.py): the matched side may be a B4 or B4F mixed
draw folder (it holds mixed_readings.json). Then the log is the failed active instance's log
server_logs/<mixed_readings.json failed_log>, the load ledger is the draw's agentx.jsonl (the same start and end schema
as the twin's load.jsonl), the named request is the agentx id of the fire's stream (streams.json prompt_source
'agentx:<id>', its prompt_ids hashed as the load client does must equal the start record's prompt_sha256), the target is
that stream's mixed_readings.json committed_at_stop (prompt minus the pending count of the last line of its unfinished
isolated chunk chain in the failed log, b4mx_print.py chain()), and the streams are the pinned streams (kind anchor,
rank rank_asked). The instant, target and window rules are unchanged. A Mendset drill or a twin reads as before.
"""
import gzip, hashlib, importlib.util, json, struct, sys
from pathlib import Path

LIB = Path(__file__).resolve().parent
sys.path.insert(0, str(LIB))
import h13_prefill_stop as FS  # noqa: E402
import h13_prefill_progress as DP  # noqa: E402
spec = importlib.util.spec_from_file_location('mixed_stall', Path(__file__).resolve().parents[1] / 'pkg14' / 'mixed_stall.py')
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)


def is_b4(d):
    return (Path(d) / 'mixed_readings.json').is_file()


def files(d):
    d = Path(d)
    a = d / 'arm'
    if (a / 'load.jsonl').is_file():  # a twin (the nfspare layout)
        return a / 'load.jsonl', a / 'sglang_active_X.log', a / 'streams' / 'streams.json'
    if is_b4(d):  # a B4 or B4F mixed draw: the failed active instance's log archived at the restart
        return d / 'agentx.jsonl', d / 'server_logs' / json.loads((d / 'mixed_readings.json').read_text())['failed_log'], d / 'streams.json'
    return d / 'background.jsonl', d / 'sglang_active_X.log', d / 'streams.json'


def b4_landing(d):
    """(named, target, target_source) of a B4 or B4F mixed draw, from its own records."""
    d = Path(d)
    mr = json.loads((d / 'mixed_readings.json').read_text())
    sid = mr['named_stream']
    row = next(r for r in mr['requests'] if r['stream'] == sid)
    s = next(s for s in json.loads((d / 'streams.json').read_text())['streams'] if s['stream'] == sid)
    assert row['long'] and row['phase_at_stop'] == 'prefill' and row['committed_at_stop'], 'the fire stream %s is not a long prefill with a committed count' % sid
    assert s['prompt_source'].startswith('agentx:'), s['prompt_source']
    rid = s['prompt_source'][len('agentx:'):]
    start = starts_ends(d / 'agentx.jsonl')[rid]['start']
    ids = s['prompt_ids']
    assert len(ids) == start['prompt_len'] and hashlib.sha256(struct.pack('>%dI' % len(ids), *ids)).hexdigest() == start['prompt_sha256'], \
        'the fire stream %s prompt differs from the agentx start record %s' % (sid, rid)
    return ({'id': rid, 'dp_rank': start['dp_rank'], 'stream': sid}, row['committed_at_stop'],
            'mixed_readings.json committed_at_stop of the fire stream (the last line of its unfinished isolated chain in %s)' % mr['failed_log'])


def starts_ends(p):
    out = {}
    for ln in Path(p).read_text(errors='replace').splitlines():
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if isinstance(e, dict) and 'id' in e:
            out.setdefault(e['id'], {})[e.get('ev')] = e
    return out


def instant(lines, flash, rank, prompt_len, start_s, target):
    """(stamp, 1-based line, printed) of the first chunk line at which the run's printed tokens reach target."""
    if flash:
        bs = [(b['i'], b['t'], b['new_seq'], b['new'], b['cached'], b['pending']) for b in FS.prefill_lines(lines, rank)]
        first = lambda t, seqs, new, cached, pending: (t >= int(start_s) - 1 and seqs == 1 and pending > 0 and
                                                       new >= min(FS.CHUNK, prompt_len - cached) and new + cached + pending >= prompt_len)
    else:
        bs = [(i, t, seqs, new, cached, pending) for i, t, seqs, new, cached, queue, pending in DP.batches(lines)]
        first = lambda t, seqs, new, cached, pending: (t >= int(start_s) and seqs == 1 and new + cached + pending >= prompt_len
                                                       and new >= min(8192, prompt_len - cached))
    printed = prev = None
    for i, t, seqs, new, cached, pending in bs:  # the module rule: the first full chunk, then every later line of the rank
        if printed is None:
            if not first(t, seqs, new, cached, pending):
                prev = t
                continue
            printed = cached + new
        else:
            printed += new
        if printed is not None and printed >= target:
            return t, i + 1, min(printed, prompt_len), (t - prev if prev is not None else None)
        prev = t
    return None


def arrivals_end(p):
    for ln in Path(p).read_text(errors='replace').splitlines():
        if '"arrivals_end"' in ln:
            return json.loads(ln)['t_ns'] / 1e9
    return None


def main(twin, mixed, window_s=None):
    if is_b4(mixed):
        named, target, src = b4_landing(mixed)
    else:
        landing = json.loads((Path(mixed) / 'pf_landing.json').read_text())
        named = landing['named']
        pts = landing.get('printed_tokens_at_stop') or {}
        src = 'printed_tokens_at_stop.lo' if isinstance(pts, dict) and pts.get('lo') else 'at_fire.printed_tokens (the trigger, no stop value)'
        target = pts['lo'] if src.startswith('printed') else landing['at_fire']['printed_tokens']
    b4t = is_b4(twin)  # the arm read of a B4 or B4F draw (the self-check form on the draw)
    mled, mlog, _ = files(mixed)
    tled, tlog, tstreams = files(twin)
    ms, ts = starts_ends(mled), starts_ends(tled)
    a, b = ms[named['id']]['start'], ts.get(named['id'], {}).get('start')
    assert b and all(a.get(k) == b.get(k) for k in ('prompt_len', 'prompt_sha256', 'dp_rank', 'trace_id', 'turn')), \
        'the twin has no start record equal to the matched long request %s' % named['id']
    lines = Path(tlog).read_text(errors='replace').splitlines()
    flash = any(FS.PF_RE.match(l) for l in lines[:200000] if 'Prefill batch' in l)
    hit = instant(lines, flash, int(named.get('dp_rank') or 0), int(b['prompt_len']), b['t_ns'] / 1e9, int(target))
    out = dict(twin=str(twin), matched=str(mixed), named=named['id'], prompt_len=b['prompt_len'], target_printed=target,
               target_source=src, instant=None, window_s=None, long_client_ttft_s=ts[named['id']].get('end', {}).get('ttft_s'), streams=[])
    if hit:
        t, line, printed, chunk = hit
        out['instant'] = dict(t_s=t, log=str(tlog), line=line, printed=printed, since_long_send_s=round(t - b['t_ns'] / 1e9, 3),
                              instant_uncertainty_s=None if chunk is None else 1 + chunk)
        if window_s is None:
            ae = arrivals_end(tled)
            window_s, wsrc = (None, 'no arrivals_end in the load ledger') if ae is None else (round(ae - t, 3), 'the twin arrivals_end minus the instant')
        else:
            window_s, wsrc = float(window_s), 'the argument'
        out['window_s'], out['window_source'] = window_s, wsrc
        assert window_s is not None and window_s > 0, 'no observation window: %s' % wsrc
        sj = json.loads(Path(tstreams).read_text())
        for s in (sj['streams'] if isinstance(sj, dict) else sj):
            if b4t and s.get('kind') != 'anchor':
                continue  # the B4 ledger also holds the long traffic requests, the pinned streams are the anchors
            arr = [x for x in s['arrivals'] if x[1] <= t + window_s]
            out['streams'].append(dict(stream=s['stream'], rank=s.get('rank_asked') if b4t else s.get('dp_rank'), arrivals_after_window=len(s['arrivals']) - len(arr),
                                       **MS.stall(arr, t)))
    stop = Path(mixed) / 'target_stop.json'
    if b4t and Path(twin).resolve() == Path(mixed).resolve():  # the B4 stop: mixed_readings.json stop_login_s (b4mx_print.py)
        out['selfcheck_stop_login_s'] = json.loads((Path(mixed) / 'mixed_readings.json').read_text())['stop_login_s']
    elif Path(twin).resolve() == Path(mixed).resolve() and stop.is_file():  # the self-check: the instant against the real stop
        out['selfcheck_stop_login_send_s'] = json.loads(stop.read_text()).get('login_t_send_ns', 0) / 1e9
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
