#!/usr/bin/env python3
"""3, 4 and 6 of the paper data package (module 'service').

Tables (results/<name>):
- e39_h14_pause_breakdown.csv: Mendset phases with the scorer's names (detection apart), later_max_gap, the graph
  recapture mode. Baselines: detection, restart (RB), tier read GB and GB/s, first token (the receiver re-prefill TTFT).
- e39_h14_service.csv: TTFT and TPOT p50 and p99 and output tokens per second in the before, during and after
  windows, steady_ratio, the time until throughput is back to 95 percent of before, time_lost, and the TTFT p50 of the
  requests that arrive during the recovery.
- e39_h14_stall_spread.csv: pause_all and the share of decoding requests whose worst gap is above 1, 10 and 60 s.
- e39_h14_prefix.csv: prefix_hit before and after for every arm side by side, and the tokens re-prefilled after
  the resume by requests whose prefix was cached before the fault.
One row per table row (cell, context, case) and arm. The first 5 counted draws in time order count, and a
value is the median over the counted draws whose verdict is RECOVERED or MIXED_RESUMED, with min, max and n.
"""
import csv
import datetime
import io
import json
import re
import statistics
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OK_VERDICTS = ('RECOVERED', 'MIXED_RESUMED')
CHI = ZoneInfo(__import__('os').environ['MENDSET_LOG_TZ']) if __import__('os').environ.get('MENDSET_LOG_TZ') else None
PREFILL = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)([^\]]*)\] Prefill batch.*#new-token: (\d+), #cached-token: (\d+)')
BG_LINE = re.compile(r'\[E39_RECAPTURE_BG\] initial ready .*?sizes=(\[[^\]]*\]) pending=(\[[^\]]*\])')
FULL_LINE = re.compile(r'\[E39_GRAPHS_RECOVER\] tag=\S+ recaptured sizes=(\[[^\]]*\])')
WIN95_S = 60
FRAC95 = 0.95
BEFORE_S = 300
STALL_S = (1, 10, 60)
BASIS_FIRST5 = ('first 5 counted draws in time order, median over those with verdict RECOVERED or '
                'MIXED_RESUMED, with min, max and n')
ID_COLS = ['cell_key', 'model', 'dataset', 'load', 'context', 'case', 'arm']
TAIL_COLS = ['hold', 'draw_ids', 'extra_ids', 'n_counted', 'build', 'pin_srt', 'label', 'source', 'basis', 'note']


def clean(s):
    """The package's forbidden characters out of a text read from a file (scorer reasons may hold them)."""
    return str(s).replace(chr(0x3B), ',').replace(chr(0x2014), '-')


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def nested(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def why(v, what):
    """The NA reason of a field value that is not a number."""
    if v is None:
        return 'the score row has no %s' % what
    return 'scorer: %s' % clean(v)


# ---------- per-draw readers (each returns a number, or ('NA', reason)) ----------

def score_root(rec):
    p = (rec.get('score') or {}).get('path')
    return Path(p).parents[3] if p else None


def stop_resume(s):
    """(S0, R, rule): the stop and the resume of the last interrupted stream on the login clock, from the score row.
    R is the largest t_next of the death-spanning gaps (score_h13.h13_fields). S0 is R minus whole_run
    resume_last_from_stop_s, else the median t_next of the stopped cohort minus ttft_resumed_s."""
    g = [p for p in s.get('streams') or [] if p.get('class') == 'gap' and num(p.get('t_next'))]
    if not g:
        return None, None, 'no death-spanning gap in the score row streams'
    R = max(p['t_next'] for p in g)
    rl = num(nested(s, 'h13', 'whole_run', 'resume_last_from_stop_s'))
    if rl is not None:
        return R - rl, R, 'R = max t_next of the death-spanning gaps, S0 = R minus h13.whole_run.resume_last_from_stop_s'
    coh = [p for p in g if p.get('on_stopped') and p.get('cohort') == s.get('pause_cohort')] or [p for p in g if p.get('on_stopped')]
    tr = num(s.get('ttft_resumed_s'))
    if coh and tr is not None:
        return (statistics.median(p['t_next'] for p in coh) - tr, R,
                'R = max t_next of the death-spanning gaps, S0 = median t_next of the stopped cohort minus ttft_resumed_s')
    return None, R, 'no stop time: no whole_run and no ttft_resumed_s in the score row'


def read_rate(path):
    try:
        rows = list(csv.DictReader(io.StringIO(Path(path).read_text())))
        return {int(float(r['t_from_stop_s'])): float(r['all_tok_s']) for r in rows}
    except (OSError, KeyError, ValueError):
        return None


def rate_path(rec, s):
    rp = nested(s, 'h13', 'rate_csv_h13')
    if rp and rp != 'no rows' and score_root(rec):
        return score_root(rec) / rp
    if s.get('rate_csv'):
        return C.R / s['rate_csv']
    return None


def time_to_95(bins):
    """Seconds from the stop to the first bin t >= 0 whose next WIN95_S bins average at least FRAC95 of the mean rate over
    the BEFORE_S bins before the stop, or over the bins from the first one when the draw sent its first request later."""
    before = [bins.get(t, 0.0) for t in range(max(-BEFORE_S, min(bins)), 0)] if bins else []
    if not sum(before):
        return ('NA', 'the rate file holds no token before the stop')
    goal = FRAC95 * statistics.mean(before)
    last = max(bins)
    for t in range(0, last - WIN95_S + 2):
        if statistics.mean(bins.get(t + i, 0.0) for i in range(WIN95_S)) >= goal:
            return t
    return ('NA', 'throughput never reached %s of the before mean in a full %d s window up to the last token' % (FRAC95, WIN95_S))


def client_requests(rec):
    """Start and end records of the draw's client file (agentx.jsonl, else background.jsonl), keyed by i."""
    d = C.R / rec['draw_dir'] if rec.get('draw_dir') else None
    f = next((d / n for n in ('agentx.jsonl', 'background.jsonl') if d and (d / n).is_file()), None)
    if f is None:
        return None, None
    st, en = {}, {}
    with open(f, errors='replace') as fh:
        for ln in fh:
            try:
                o = json.loads(ln)
            except ValueError:
                continue
            if o.get('ev') == 'start':
                st[o['i']] = o
            elif o.get('ev') == 'end':
                ch = o.get('chunks') or []
                en[o['i']] = {'ttft_s': o.get('ttft_s'), 'first_ns': ch[0][0] if ch else None, 'success': o.get('success')}
    return f, {i: dict(o, end=en.get(i)) for i, o in st.items()}


_LOGS = {}


def prefill_lines(path):
    """[(epoch second of the America/Chicago stamp, dp rank or None, new, cached, line no)] of one server log."""
    if path not in _LOGS:
        out = []
        try:
            with open(path, errors='replace') as fh:
                for n, ln in enumerate(fh, 1):
                    if 'Prefill batch' not in ln:
                        continue
                    m = PREFILL.match(ln)
                    if m:
                        t = datetime.datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S').replace(tzinfo=CHI).timestamp()
                        dp = re.search(r'\bDP(\d+)\b', m[2])
                        out.append((t, int(dp[1]) if dp else None, int(m[3]), int(m[4]), n))
        except OSError:
            out = None
        _LOGS[path] = out
    return _LOGS[path]


def server_logs(rec, s, lo=None, hi=None):
    """The score's server logs. A live lane log (not under singlestep_archive) may have been moved there since the score
    ran, so the same-name files of its singlestep_archive/<epoch> folders are added, in epoch order from lo up to and
    including the first folder at or after hi (a log is archived when the next launch rotates it)."""
    fs = nested(s, 'prefix_hit', 'files') or nested(s, 'h13', 'prefix_hit_h13', 'files') or []
    d = C.R / rec['draw_dir'] if rec.get('draw_dir') else None
    out = [f if f.startswith('/') else str(d / f) for f in fs if d or f.startswith('/')]
    for f in list(out):
        p = Path(f)
        if lo is None or 'singlestep_archive' in p.parts or not (p.parent / 'singlestep_archive').is_dir():
            continue
        for a in sorted((a for a in (p.parent / 'singlestep_archive').iterdir() if a.name.isdigit()), key=lambda a: int(a.name)):
            if int(a.name) < lo:
                continue
            if (a / p.name).is_file() and str(a / p.name) not in out:
                out.append(str(a / p.name))
            if int(a.name) >= hi:
                break
    return out


def draw_reads(rec, s):
    """Per-draw readings of the client file and the server logs: arrivals during the recovery and the cached-prefix
    re-prefill. Returns a dict of field: number or ('NA', reason), plus the files read."""
    out = {}
    S0, R, srule = stop_resume(s)
    out['stop_rule'] = srule
    f, reqs = client_requests(rec)
    out['client_file'] = str(f.relative_to(C.R)) if f else None
    if S0 is None or R is None:
        for k in ('arrivals_during', 'ttft_p50_arrivals_during', 'cached_prefix_requests', 'cached_prefix_joined',
                  'reprefill_new_tokens', 'reprefill_prefix_tokens'):
            out[k] = ('NA', srule)
        return out
    if reqs is None:
        for k in ('arrivals_during', 'ttft_p50_arrivals_during', 'cached_prefix_requests', 'cached_prefix_joined',
                  'reprefill_new_tokens', 'reprefill_prefix_tokens'):
            out[k] = ('NA', 'no agentx.jsonl or background.jsonl client file in the draw folder')
        return out
    arr = [o for o in reqs.values() if S0 <= o['t_ns'] / 1e9 < R]
    out['arrivals_during'] = len(arr)
    tt = [o['end']['ttft_s'] for o in arr if o.get('end') and num(o['end'].get('ttft_s'))]
    out['ttft_p50_arrivals_during'] = statistics.median(tt) if tt else (
        'NA', 'no request arrived between the stop and the resume of the last interrupted stream' if not arr
        else 'the %d requests that arrived during the recovery have no ttft_s in %s' % (len(arr), f.name))
    # requests after the resume whose session had a turn with its first token before the stop (its prefill was done, so
    # its prompt was cached before the fault) at least as long as the new request's prefix
    sess = lambda o: (o.get('dp_rank'), o.get('session_index'), o.get('trace_id'))
    done = {}
    for o in reqs.values():
        fn = (o.get('end') or {}).get('first_ns')
        if o.get('trace_id') is not None and fn and fn / 1e9 < S0:
            done[sess(o)] = max(done.get(sess(o), 0), o.get('prompt_len') or 0)
    cand = [o for o in reqs.values() if o['t_ns'] / 1e9 >= R and 0 < (o.get('prefix_tokens') or 0) <= done.get(sess(o), 0)]
    out['cached_prefix_requests'] = len(cand)
    if not cand:
        why0 = ('no request after the resume continues a session whose earlier turn had its first token before the stop '
                '(prefix_tokens 0, no trace_id, or the earlier turn still in prefill, in %s)' % f.name)
        out.update(cached_prefix_joined=0, reprefill_new_tokens=('NA', why0), reprefill_prefix_tokens=('NA', why0))
        return out
    t_end = num(nested(s, 'h13', 'whole_run', 'last_token_from_stop_s'))
    logs = [(p, prefill_lines(p)) for p in server_logs(rec, s, S0 - 3600, S0 + (t_end if t_end else 3600))]
    logs = [(p, ls) for p, ls in logs if ls]
    if not logs:
        why0 = 'no readable server log with Prefill batch lines (score prefix_hit files)'
        out.update(cached_prefix_joined=0, reprefill_new_tokens=('NA', why0), reprefill_prefix_tokens=('NA', why0))
        return out
    win = lambda o: (o['t_ns'] / 1e9, (o['end'] or {}).get('first_ns') and o['end']['first_ns'] / 1e9)
    joined, new_sum, pre_sum, refused = 0, 0, 0, []
    for o in cand:
        a, b = win(o)
        if not b:
            refused.append('%s no first token' % o.get('id'))
            continue
        clash = [x for x in reqs.values() if x is not o and x.get('dp_rank') == o.get('dp_rank') and win(x)[1]
                 and win(x)[0] < b and win(x)[1] > a]
        if clash:
            refused.append('%s overlaps another prefill on its rank' % o.get('id'))
            continue
        lines = [(t, n, c) for p, ls in logs for t, dp, n, c, _ in ls
                 if a - 1 < t <= b and (dp is None or dp == o.get('dp_rank'))]
        tot = sum(n + c for _, n, c in lines)
        if not lines or not 0.9 * o['prompt_len'] <= tot <= 1.1 * o['prompt_len']:
            refused.append('%s Prefill tokens %d against prompt %d' % (o.get('id'), tot, o['prompt_len']))
            continue
        n = sum(x[1] for x in lines)
        joined += 1
        new_sum += n
        pre_sum += max(0, n - (o['prompt_len'] - o['prefix_tokens']))
    out['cached_prefix_joined'] = joined
    out['join_refused'] = refused
    if joined:
        out['reprefill_new_tokens'], out['reprefill_prefix_tokens'] = new_sum, pre_sum
    else:
        why0 = 'no cached-prefix request joined to its Prefill batch lines (%s)' % ', '.join(refused[:4])
        out['reprefill_new_tokens'] = out['reprefill_prefix_tokens'] = ('NA', why0)
    return out


def recapture_mode(rec):
    """The graph recapture mode the stopped rank's server log names, with the posture keys that set it."""
    d = C.R / rec['draw_dir'] if rec.get('draw_dir') else None
    if not d:
        return ('NA', 'no draw folder')
    post = C.read_json(d / 'posture.json') or {}
    flat = {}

    def walk(o):
        for k, v in o.items():
            if isinstance(v, dict):
                walk(v)
            elif 'RECAPTURE' in k.upper():
                flat[k] = v
    walk(post)
    keys = ', '.join('%s=%s' % kv for kv in sorted(flat.items())) or 'no RECAPTURE key in posture.json'
    for name in ('sglang_spare_SX.log', 'sglang_active_X.log'):
        p = d / name
        if not p.is_file():
            continue
        with open(p, errors='replace') as fh:
            for n, ln in enumerate(fh, 1):
                m = BG_LINE.search(ln)
                if m:
                    return 'background: sizes %s captured before the resume, pending %s captured after it (%s, %s:%d)' % (
                        m[1], m[2], keys, name, n)
                m = FULL_LINE.search(ln)
                if m:
                    return 'full: sizes %s recaptured before the resume (%s, %s:%d)' % (m[1], keys, name, n)
    return ('NA', 'no E39_RECAPTURE_BG or E39_GRAPHS_RECOVER recaptured line in the server logs (%s)' % keys)


# ---------- per-draw field getters per table ----------

def lw(s, w, m, q):
    """load_windows_h13 'all' cohort, else the load_windows (long cohort, completed requests)."""
    v = nested(s, 'h13', 'load_windows_h13', 'all', w, m, q) if nested(s, 'h13', 'load_windows_h13') else nested(
        s, 'load_windows', w, m, q)
    return v if num(v) is not None else ('NA', 'no %s %s in the %s window (n %s)' % (m, q, w, nested(
        s, 'h13', 'load_windows_h13', 'all', w, m, 'n') if nested(s, 'h13') else nested(s, 'load_windows', w, m, 'n')))


def tok_s(s, rec, w, cache):
    v = nested(s, 'h13', 'load_windows_h13', 'all', w, 'output_tok_s')
    if num(v) is not None:
        return v
    if nested(s, 'h13', 'load_windows_h13'):
        return ('NA', 'scorer: %s' % clean(v))
    bins, S0, R = cache['bins'], cache['S0'], cache['R']
    if not bins or S0 is None:
        return ('NA', 'no rate file or no stop time for this earlier-campaign row')
    lo, hi = {'before': (-BEFORE_S, 0), 'during': (0, round(R - S0)), 'after': (round(R - S0), max(bins) + 1)}[w]
    return statistics.mean(bins.get(t, 0.0) for t in range(lo, hi)) if hi > lo else ('NA', 'empty %s window' % w)


def time_lost(s):
    v = s.get('time_lost_s')
    if isinstance(v, str) and v.startswith('estimate '):
        try:
            return float(v.split()[1])
        except ValueError:
            pass
    return num(v) if num(v) is not None else ('NA', why(v, 'time_lost_s'))


def tl_label(s):
    rule = s.get('time_lost_rule') or ''
    return 'estimate' if rule.startswith('estimate') else 'twin' if 'twin' in rule else NA_text('no time_lost_rule')


def NA_text(r):
    return C.NA(clean(r))


def stall(s):
    g = [p for p in s.get('streams') or [] if p.get('class') == 'gap']
    worst = [max(x for x in (p.get('gap_s'), p.get('later_max_gap_s')) if num(x) is not None) for p in g
             if num(p.get('gap_s')) is not None]
    out = {'n_decoding': len(worst), 'n_no_token_before_death': sum(
        1 for p in s.get('streams') or [] if p.get('class') == 'no_token_before_death')}
    for t in STALL_S:
        out['share_worst_gap_gt_%ds' % t] = sum(1 for w in worst if w > t) / len(worst) if worst else (
            'NA', 'no decoding request in flight at the death')
    return out


# ---------- grouping and summaries ----------

def groups(index):
    """{(cell, context, case, arm): (head, extra, label, note, source)} for the 24 table rows and 5 arms. source names
    the score files of the counted draws, else the file or queue state of the index gap record that says why."""
    out = {}
    for cell, ctx, case in C.TABLE_ROWS:
        kp = tuple(a for a in C.KP_ARMS if any(r.get('record') == 'draw' and r.get('status') == 'counted' and (
            r.get('cell_key'), r.get('context'), r.get('case'), r.get('arm')) == (cell, ctx, case, a) for r in index))
        for arm in C.ARMS + kp:
            key = (cell, ctx, case, arm)
            rs = [r for r in index if r.get('record') in ('draw', 'reuse') and r.get('status') == 'counted'
                  and (r.get('cell_key'), r.get('context'), r.get('case'), r.get('arm')) == key]
            gap = next((r for r in index if r.get('record') == 'gap' and (
                r.get('cell_key'), r.get('context'), r.get('case'), r.get('arm')) == key), None)
            label, note, src = None, '', None
            if not rs and gap and (gap.get('fallback_standard') or {}).get('draw_ids'):
                fb = gap['fallback_standard']
                rs = [r for r in index if r.get('draw_id') in fb['draw_ids'] and r.get('record') in ('draw', 'reuse')]
                label, note = fb['label'], 'mixed RB not run: ' + clean(gap.get('status_reason') or '')
            elif not rs and gap:
                note = gap.get('reason') or NA_text(gap.get('status_reason') or 'gap')
                src = 'index.py gap record. ' + clean(gap.get('source') or 'the gap record names no source')
            elif not rs:
                note = C.NA('no counted draw and no gap record in the index')
                src = 'index.py (no counted draw record and no gap record for this row)'
            if rs and not label:
                label = ' | '.join(sorted({C.LABELS[r['draw_id']] for r in rs if r['draw_id'] in C.LABELS})) or None
            rs = sorted(rs, key=lambda r: (r.get('order_in_first5') or 0, C.chrono_key(r)))
            src = ' '.join(sorted({str((r.get('score') or {}).get('path') or r.get('source')) for r in rs[:5]})) or src
            out[key] = (rs[:5], rs[5:], label, note, src)
    return out


def summary(head, getter):
    """median, min, max, n of getter over head (verdict ok), or the NA reason."""
    vals, reasons = [], []
    for r in head:
        if r.get('verdict') not in OK_VERDICTS:
            reasons.append('%s verdict %s' % (r['draw_id'], r.get('verdict')))
            continue
        v = getter(r)
        if num(v) is not None:
            vals.append(v)
        else:
            reasons.append(v[1] if isinstance(v, tuple) else clean(v))
    if vals:
        return {'median': statistics.median(vals), 'min': min(vals), 'max': max(vals), 'n': '%d of %d' % (len(vals), len(head))}
    na = C.NA(clean(sorted(set(reasons))[0] if len(set(reasons)) == 1 else ' | '.join(sorted(set(reasons))))) if reasons \
        else C.NA('no counted draw')
    return {'median': na, 'min': na, 'max': na, 'n': '0 of %d' % len(head)}


def rnd(v, nd=4):
    return round(v, nd) if num(v) is not None and isinstance(v, float) else v


class Ctx:
    """Per-draw caches of the score row and the file readings."""

    def __init__(self):
        self.c = {}

    def get(self, r):
        did = r['draw_id']
        if did not in self.c:
            s = C.score_row(r) or {}
            S0, R, _ = stop_resume(s) if s else (None, None, None)
            rp = rate_path(r, s) if s else None
            bins = read_rate(rp) if rp else None
            self.c[did] = {'s': s, 'S0': S0, 'R': R, 'bins': bins, 'rate_file': str(rp) if rp else None, 'reads': None}
        return self.c[did]

    def reads(self, r):
        x = self.get(r)
        if x['reads'] is None:
            x['reads'] = draw_reads(r, x['s']) if x['s'] else {}
        return x['reads']


def score_of(x, r):
    if not x['s']:
        return ('NA', 'no score row of record')
    if x['s'].get('status') != 'computed':
        return ('NA', 'score status %s' % clean(x['s'].get('status')))
    return None


def build_table(index, ctx, fields, name, basis, units):
    """fields: [(column, getter(rec, ctx_entry) -> number or ('NA', reason))]."""
    cols = ID_COLS + [c for f, _ in fields for c in (f, f + '_min', f + '_max', f + '_n')] + TAIL_COLS
    rows, values = [], []
    for (cell, ctxk, case, arm), (head, extra, label, note, src) in groups(index).items():
        mc, dc, lc = cell.split('.')
        row = {'cell_key': cell, 'model': C.MODELS[mc], 'dataset': C.DATASETS[dc], 'load': C.LOADS[lc], 'context': ctxk,
               'case': case, 'arm': arm}
        for f, g in fields:
            def get(r, g=g):
                x = ctx.get(r)
                return score_of(x, r) or g(r, x)
            sm = summary(head, get) if head else {k: note or C.NA('no counted draw') for k in ('median', 'min', 'max')} | {'n': '0 of 0'}
            row.update({f: rnd(sm['median']), f + '_min': rnd(sm['min']), f + '_max': rnd(sm['max']), f + '_n': sm['n']})
            k = 'h14.%s.%s.%s.%s.%s.%s' % (name, cell, ctxk, case, arm, f)
            # a row with no counted draw carries its reason in note (common.value gives draw_id, build, pin_srt 'none')
            values.append(C.value(k, rnd(sm['median']), units.get(f, ''), head, src,
                                  basis.get(f, basis['*']) + '. ' + BASIS_FIRST5, note=clean('min %s, max %s, n %s%s' % (
                                      rnd(sm['min']), rnd(sm['max']), sm['n'], ', label: ' + label if label else ''))
                                  if head else clean(note) or C.NA('no counted draw')))
        pv = C.value('', None, '', head, src, '', note=note or 'none')  # the row provenance follows the value rule
        row.update(hold=pv['hold'], draw_ids=pv['draw_id'],
                   extra_ids=' '.join(r['draw_id'] for r in extra) or 'none', n_counted=len(head),
                   build=pv['build'], pin_srt=pv['pin_srt'],
                   label=label or 'none', source=src,
                   basis=clean(basis['*']) + '. ' + BASIS_FIRST5, note=clean(note) or 'none')
        rows.append({k: clean(v) if isinstance(v, str) else v for k, v in row.items()})
    return {'columns': cols, 'rows': rows}, values


def fnum(v, what):
    return v if num(v) is not None else ('NA', why(v, what))


def tier_read(r, x, what):
    """Tier read GB, s or GB/s of one draw. B4F from its tier_completeness.json tier_read (bytes 0 is a value), B4K from
    the score row tier_read_bytes and tier_read_s."""
    if r['arm'] not in ('B4F', 'B4K'):
        return ('NA', 'no KV tier on this arm')
    if r['arm'] == 'B4F':
        tr = nested(C.read_json(C.R / r['draw_dir'] / 'tier_completeness.json') if r.get('draw_dir') else None, 'tier_read')
        if not isinstance(tr, dict):
            return ('NA', 'no tier_completeness.json tier_read in the draw folder')
        b, s_, src = tr.get('bytes'), tr.get('read_s'), 'tier_completeness.json tier_read'
        miss = '%s %s (%s)' % (src, 'read_s null' if num(b) is not None else 'bytes null', clean(tr.get('why') or 'no why'))
    else:
        b, s_ = x['s'].get('tier_read_bytes'), x['s'].get('tier_read_s')
        h12 = ' (the reused score has no bytes-read field, its tier_bytes is the bytes published)' if r.get(
            'record') == 'reuse' else ''
        miss = why(b, 'tier_read_bytes') + h12 if num(b) is None else why(s_, 'tier_read_s')
        if what == 's':
            return s_ if num(s_) is not None else ('NA', why(s_, 'tier_read_s'))
    if what == 'gb':
        return b / 1e9 if num(b) is not None else ('NA', miss)
    if what == 's':
        return s_ if num(s_) is not None else ('NA', miss)
    return b / 1e9 / s_ if num(b) is not None and num(s_) else ('NA', miss)


def build(index):
    ctx = Ctx()
    tables, values = {}, []
    is_m = lambda r: r.get('arm') in C.MC_ARMS
    phase_names = ('quiesce', 'repair', 'rebuild', 'check', 'recapture', 'resume')
    f2 = [('detection_s', lambda r, x: fnum(x['s'].get('detection_s'), 'detection_s'))]
    f2 += [('phase_%s_s' % p, lambda r, x, p=p: fnum(nested(x['s'], 'phases', p), 'phases.' + p) if is_m(r)
            else ('NA', 'no parity rebuild on this arm')) for p in phase_names]
    f2 += [('later_max_gap_s', lambda r, x: fnum(nested(x['s'], 'later_max_gap', 'median'), 'later_max_gap.median')),
           ('restart_reboot_wait_s', lambda r, x: fnum(nested(x['s'], 'baseline_phases', 'reboot_wait', 's'),
                                                       'baseline_phases.reboot_wait') if r['arm'] == 'RB'
            else ('NA', 'no restart on this arm')),
           ('restart_to_ready_s', lambda r, x: fnum(nested(x['s'], 'baseline_phases', 'restart_to_ready', 's'),
                                                    'baseline_phases.restart_to_ready') if r['arm'] == 'RB'
            else ('NA', 'no restart on this arm')),
           ('reroute_s', lambda r, x: ('NA', 'the scorer of record has no separate reroute phase, the replay is inside '
                                             'first_token_s') if r['arm'] in ('B4F', 'B4', 'B4K')
            else ('NA', 'no reroute on this arm')),
           ('tier_read_gb', lambda r, x: tier_read(r, x, 'gb')),
           ('tier_read_s', lambda r, x: tier_read(r, x, 's')),
           ('tier_read_gb_per_s', lambda r, x: tier_read(r, x, 'gbps')),
           ('recompute_s', lambda r, x: ('NA', 'the scorer of record does not split recompute from the first token, '
                                               'first_token_s covers tier read, recompute and the first token')
            if not is_m(r) else ('NA', 'Mendset rebuilds from parity, the recomputed tokens are in item 5')),
           ('first_token_s', lambda r, x: fnum(nested(x['s'], 'baseline_phases', 're_prefill', 's'),
                                               'baseline_phases.re_prefill') if not is_m(r)
            else ('NA', 'the Mendset first token is phase_resume_s'))]
    b2 = {'*': 'score row phases (scorer names, detect printed as detection_s), later_max_gap median, baseline_phases '
               '(detect, reboot_wait, restart_to_ready, re_prefill = summary.json b_ttft_s median), tier_read_bytes and '
               'tier_read_s (B4F: the draw tier_completeness.json tier_read bytes and read_s, the receiver get.log first '
               'to last get after the stop, the file the scorer reads, unrounded, also for the mixed rows the scorer skips. '
               'B4K: the score row, the file observation b4k_reader, a different measure), GB = 1e9 bytes',
          'tier_read_gb_per_s': 'tier_read bytes / 1e9 / tier_read read_s per draw'}
    t, v = build_table(index, ctx, f2, 'pause_breakdown', b2, {f: 'GB' if f == 'tier_read_gb' else 'GB/s' if f.endswith('per_s')
                                                                else 's' for f, _ in f2})
    # recapture mode per row (text, one per counted draw)
    t['columns'].insert(t['columns'].index('hold'), 'recapture_mode')
    g = groups(index)
    rc_basis = ('the first E39_RECAPTURE_BG initial ready line (background mode) or E39_GRAPHS_RECOVER recaptured line '
                '(full mode) of the draw server logs, spare log first, with the posture.json RECAPTURE keys')
    for row in t['rows']:
        head = g[(row['cell_key'], row['context'], row['case'], row['arm'])][0]
        if row['arm'] not in C.MC_ARMS:
            row['recapture_mode'] = C.NA('no graph recapture on this arm')
        elif not head:
            row['recapture_mode'] = row['note'] if row['note'] != 'none' else C.NA('no counted draw')
            values.append(C.value('h14.pause_breakdown.%s.%s.%s.%s.recapture_mode' % (
                row['cell_key'], row['context'], row['case'], row['arm']), row['recapture_mode'], 'text', [], row['source'], rc_basis,
                note=row['recapture_mode']))
        else:
            ms = [(r['draw_id'], recapture_mode(r)) for r in head]
            txt = ' | '.join('%s: %s' % (d, m if isinstance(m, str) else C.NA(m[1])) for d, m in ms)
            row['recapture_mode'] = clean(txt)
            values.append(C.value('h14.pause_breakdown.%s.%s.%s.%s.recapture_mode' % (
                row['cell_key'], row['context'], row['case'], row['arm']), clean(txt), 'text', head,
                ' '.join(str(C.R / r['draw_dir']) + '/posture.json and sglang_*.log' for r in head), rc_basis,
                note='one text per counted draw, in time order'))
    tables['e39_h14_pause_breakdown.csv'] = t
    values += v
    f3 = []
    for w in ('before', 'during', 'after'):
        for m in ('ttft', 'tpot'):
            for q in ('p50_s', 'p99_s'):
                f3.append(('%s_%s_%s' % (w, m, q), lambda r, x, w=w, m=m, q=q: lw(x['s'], w, m, q)))
        f3.append(('%s_output_tok_s' % w, lambda r, x, w=w: tok_s(x['s'], r, w, x)))
    f3 += [('steady_ratio', lambda r, x: fnum(x['s'].get('steady_ratio'), 'steady_ratio')),
           ('time_to_95pct_s', lambda r, x: time_to_95(x['bins']) if x['bins'] else ('NA', 'no rate file')),
           ('time_lost_s', lambda r, x: time_lost(x['s'])),
           ('arrivals_during_recovery', lambda r, x: ctx.reads(r).get('arrivals_during', ('NA', 'no reading'))),
           ('ttft_p50_arrivals_during_recovery_s', lambda r, x: ctx.reads(r).get('ttft_p50_arrivals_during',
                                                                                 ('NA', 'no reading')))]
    b3 = {'*': 'main-campaign rows: score h13.load_windows_h13 all cohort (before = first send to the stop, during = the stop to '
               'the resume of the last interrupted stream, after = that resume to the last token, TTFT of requests whose '
               'first token falls in the window, TPOT over the inter-token gaps ending in it, the death-spanning gap '
               'excluded, p99 is the max under 100 samples). Earlier-campaign reused rows: the earlier-campaign load_windows (long cohort, '
               'completed requests, before = started in the 300 s before the stop and ended before it) and output tokens '
               'per second from the earlier-campaign rate file over -300 to 0 s, 0 s to the resume, the resume to the last bin',
          'steady_ratio': 'score steady_ratio: mean rate 60 s to 360 s after the resume over the mean rate in the 300 s '
                          'before the stop',
          'time_to_95pct_s': 'seconds from the stop to the first 1 s bin t >= 0 of the rate file (h13 rate_csv_h13, '
                             'earlier-campaign rate_csv) whose next %d bins average at least %s of the mean all_tok_s over the %d s '
                             'before the stop' % (WIN95_S, FRAC95, BEFORE_S),
          'time_lost_s': 'score time_lost_s with its rule time_lost_rule (estimate: finish minus (last token before the '
                         'death + remaining tokens x own pre-death TPOT), or twin when scored with --twin), see '
                         'time_lost_basis',
          'arrivals_during_recovery': 'count of client requests (agentx.jsonl, else background.jsonl) whose start t_ns '
                                      'lies in [stop, resume of the last interrupted stream). Stop and resume from the '
                                      'score row (R = max t_next of the death-spanning gaps, S0 = R minus '
                                      'whole_run.resume_last_from_stop_s, earlier-campaign rows: median t_next of the stopped '
                                      'cohort minus ttft_resumed_s)',
          'ttft_p50_arrivals_during_recovery_s': 'median client ttft_s of the requests that arrived in [stop, resume of '
                                                 'the last interrupted stream), the long-load client file of the draw'}
    t, v = build_table(index, ctx, f3, 'service', b3, {f: 'ratio' if f == 'steady_ratio' else 'count' if f.startswith(
        'arrivals') else 'tok/s' if f.endswith('tok_s') else 's' for f, _ in f3})
    t['columns'].insert(t['columns'].index('hold'), 'time_lost_basis')
    for row in t['rows']:
        head = g[(row['cell_key'], row['context'], row['case'], row['arm'])][0]
        lab = sorted({tl_label(ctx.get(r)['s']) for r in head if ctx.get(r)['s']})
        row['time_lost_basis'] = ' '.join(lab) if lab else C.NA('no counted draw')
    tables['e39_h14_service.csv'] = t
    values += v
    f4 = [('pause_all_s', lambda r, x: fnum(x['s'].get('pause_all_s'), 'pause_all_s')),
          ('n_decoding_requests', lambda r, x: stall(x['s'])['n_decoding']),
          ('n_no_token_before_death', lambda r, x: stall(x['s'])['n_no_token_before_death'])]
    f4 += [('share_worst_gap_gt_%ds' % s_, lambda r, x, s_=s_: stall(x['s'])['share_worst_gap_gt_%ds' % s_]) for s_ in STALL_S]
    b4 = {'*': 'score streams: the request set is every stream of the instance in flight at the death with a token before '
               'it (class gap). Its worst gap is the larger of its death-spanning gap gap_s (which may start before the '
               'stop) and its largest later gap later_max_gap_s. Streams with no token before the death (a long request '
               'mid-prefill) are counted apart. pause_all_s is the score field (median death-spanning gap over every '
               'interrupted request, both cohorts)'}
    t, v = build_table(index, ctx, f4, 'stall', b4, {f: 's' if f.endswith('_s') else 'count' if f.startswith('n_')
                                                      else 'share' for f, _ in f4})
    tables['e39_h14_stall_spread.csv'] = t
    values += v
    # arms side by side
    f6 = [('prefix_hit_before', lambda r, x: fnum(nested(x['s'], 'h13', 'prefix_hit_h13', 'before') if nested(
        x['s'], 'h13', 'prefix_hit_h13') else nested(x['s'], 'prefix_hit', 'before'), 'prefix_hit before')),
          ('prefix_hit_after', lambda r, x: fnum(nested(x['s'], 'h13', 'prefix_hit_h13', 'after') if nested(
              x['s'], 'h13', 'prefix_hit_h13') else nested(x['s'], 'prefix_hit', 'after'), 'prefix_hit after')),
          ('cached_prefix_requests', lambda r, x: ctx.reads(r).get('cached_prefix_requests', ('NA', 'no reading'))),
          ('cached_prefix_joined', lambda r, x: ctx.reads(r).get('cached_prefix_joined', ('NA', 'no reading'))),
          ('reprefill_new_tokens', lambda r, x: ctx.reads(r).get('reprefill_new_tokens', ('NA', 'no reading'))),
          ('reprefill_prefix_tokens', lambda r, x: ctx.reads(r).get('reprefill_prefix_tokens', ('NA', 'no reading')))]
    b6 = {'*': 'prefix_hit: main-campaign score h13.prefix_hit_h13 (before = first send to the stop, after = the resume of the '
               'last interrupted stream to the last token), earlier-campaign reused rows the earlier-campaign prefix_hit (before = the 300 s '
               'before the stop). Both are sum #cached-token over sum (#new-token + #cached-token) of the server Prefill '
               'batch lines. The re-prefill set: client requests started after the resume with prefix_tokens > 0 whose '
               'session (dp_rank, session_index, trace_id) has a turn with its first token before the stop and a prompt '
               'at least as long as that prefix. Each is joined to the Prefill '
               'batch lines of its DP rank stamped from its start (minus 1 s) to its first token (America/Chicago '
               'stamps), only when no other request of that rank overlaps it and the joined new plus cached tokens are '
               'within 10 percent of its prompt. reprefill_new_tokens = sum #new-token of the joined requests. '
               'reprefill_prefix_tokens = sum of max(0, #new-token minus (prompt_len minus prefix_tokens)), the part of '
               'the cached prefix computed again'}
    t, v = build_table(index, ctx, f6, 'prefix', b6, {'prefix_hit_before': 'ratio', 'prefix_hit_after': 'ratio',
                                                      'cached_prefix_requests': 'count', 'cached_prefix_joined': 'count',
                                                      'reprefill_new_tokens': 'tokens', 'reprefill_prefix_tokens': 'tokens'})
    values += v
    wide, cols = {}, ['cell_key', 'model', 'dataset', 'load', 'context', 'case']
    for arm in C.ARMS + tuple(a for a in C.KP_ARMS if any(row['arm'] == a for row in t['rows'])):
        cols += ['%s_%s' % (arm, c) for c in [f for f, _ in f6] + ['n', 'draw_ids', 'hold', 'build', 'pin_srt', 'source',
                                                                 'label', 'note']]
    for row in t['rows']:
        k = (row['cell_key'], row['context'], row['case'])
        w = wide.setdefault(k, {c: row[c] for c in cols[:6]})
        for f, _ in f6:
            w['%s_%s' % (row['arm'], f)] = row[f]
        w.update({'%s_n' % row['arm']: row['prefix_hit_before_n'], '%s_draw_ids' % row['arm']: row['draw_ids'],
                  '%s_hold' % row['arm']: row['hold'], '%s_build' % row['arm']: row['build'],
                  '%s_pin_srt' % row['arm']: row['pin_srt'], '%s_source' % row['arm']: row['source'],
                  '%s_label' % row['arm']: row['label'], '%s_note' % row['arm']: row['note']})
    for w in wide.values():
        for c in cols[6:]:
            w.setdefault(c, C.NA('no counted draw of the %s arm in this row' % c.split('_')[0]))
    cols += ['source', 'basis']
    for w in wide.values():
        w['source'] = ('each arm: <arm>_source (the score rows of record, else the index gap record), plus each draw '
                       'client file and server logs, see the value rows')
        w['basis'] = clean(b6['*']) + '. ' + BASIS_FIRST5
    tables['e39_h14_prefix.csv'] = {'columns': cols, 'rows': list(wide.values())}
    return {'tables': tables, 'values': values}


def to_csv(t):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=t['columns'], lineterminator='\n')
    w.writeheader()
    for r in t['rows']:
        w.writerow({c: r.get(c) for c in t['columns']})
    return s.getvalue()


def selfcheck():
    import tempfile
    # time_to_95: a flat 10 tok/s before, 0 for 20 s, then 10 again
    bins = {t: 10.0 for t in range(-300, 0)} | {t: 0.0 for t in range(0, 20)} | {t: 10.0 for t in range(20, 200)}
    t95 = time_to_95(bins)
    assert statistics.mean(bins.get(t95 + i, 0) for i in range(WIN95_S)) >= FRAC95 * 10
    assert statistics.mean(bins.get(t95 - 1 + i, 0) for i in range(WIN95_S)) < FRAC95 * 10
    assert time_to_95({t: 10.0 for t in range(-300, 0)} | {t: 0.0 for t in range(0, 100)})[0] == 'NA'
    assert time_to_95({t: 10.0 for t in range(-50, 0)} | {t: 10.0 for t in range(0, 100)}) == 0
    # stop_resume on both rules agree
    s = {'streams': [{'class': 'gap', 't_next': 110.0, 'on_stopped': True, 'cohort': 'long', 'gap_s': 9.0,
                      'later_max_gap_s': 0.5},
                     {'class': 'gap', 't_next': 108.0, 'on_stopped': False, 'cohort': 'anchor', 'gap_s': 12.0,
                      'later_max_gap_s': 65.0},
                     {'class': 'no_token_before_death', 't_next': 300.0}],
         'pause_cohort': 'long', 'ttft_resumed_s': 10.0}
    assert stop_resume(s)[:2] == (100.0, 110.0)
    s2 = dict(s, h13={'whole_run': {'resume_last_from_stop_s': 10.0}})
    assert stop_resume(s2)[:2] == (100.0, 110.0)
    st = stall(s)
    assert st['n_decoding'] == 2 and st['n_no_token_before_death'] == 1 and st['share_worst_gap_gt_1s'] == 1.0
    assert st['share_worst_gap_gt_10s'] == 0.5 and st['share_worst_gap_gt_60s'] == 0.5
    assert time_lost({'time_lost_s': 'estimate 21.5', 'time_lost_rule': 'estimate: x'}) == 21.5
    assert tl_label({'time_lost_rule': 'estimate: x'}) == 'estimate'
    assert time_lost({'time_lost_s': 'not in log (x)'})[0] == 'NA'
    # summary: verdict filter, NA reason, median
    hd = [{'draw_id': 'a', 'verdict': 'RECOVERED', 'v': 3}, {'draw_id': 'b', 'verdict': 'RECOVERED', 'v': 1},
          {'draw_id': 'c', 'verdict': 'NOT_RECOVERED', 'v': 100}]
    sm = summary(hd, lambda r: r['v'])
    assert sm['median'] == 2 and sm['n'] == '2 of 3', sm
    sm = summary(hd[:1], lambda r: ('NA', 'x'))
    assert sm['median'] == 'NA (reason: x)' and sm['n'] == '0 of 1'
    # draw_reads on a synthetic draw folder and server log
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / 'drill_X'
        d.mkdir()
        S0, R = 1_000_000.0, 1_000_010.0
        ns = lambda t: int(t * 1e9)
        reqs = [{'ev': 'start', 'i': 0, 't_ns': ns(S0 - 400), 'dp_rank': 0, 'session_index': 0, 'trace_id': 't0',
                 'prefix_tokens': 0, 'prompt_len': 1000, 'id': 'r0'},
                {'ev': 'end', 'i': 0, 'ttft_s': 50.0, 'chunks': [[ns(S0 - 350), 1]]},
                {'ev': 'start', 'i': 1, 't_ns': ns(S0 + 2), 'dp_rank': 1, 'session_index': 0, 'trace_id': 't1',
                 'prefix_tokens': 0, 'prompt_len': 500, 'id': 'r1'},
                {'ev': 'end', 'i': 1, 'ttft_s': 4.0, 'chunks': [[ns(S0 + 6), 1]]},
                {'ev': 'start', 'i': 2, 't_ns': ns(R + 100), 'dp_rank': 0, 'session_index': 0, 'trace_id': 't0',
                 'prefix_tokens': 1000, 'prompt_len': 1200, 'id': 'r2'},
                {'ev': 'end', 'i': 2, 'ttft_s': 3.0, 'chunks': [[ns(R + 103), 1]]},
                # a session whose earlier turn was still in prefill at the stop is not a cached-prefix request
                {'ev': 'start', 'i': 3, 't_ns': ns(S0 - 100), 'dp_rank': 2, 'session_index': 0, 'trace_id': 't3',
                 'prefix_tokens': 0, 'prompt_len': 800, 'id': 'r3'},
                {'ev': 'end', 'i': 3, 'ttft_s': 150.0, 'chunks': [[ns(S0 + 50), 1]]},
                {'ev': 'start', 'i': 4, 't_ns': ns(R + 200), 'dp_rank': 2, 'session_index': 0, 'trace_id': 't3',
                 'prefix_tokens': 800, 'prompt_len': 900, 'id': 'r4'},
                {'ev': 'end', 'i': 4, 'ttft_s': 2.0, 'chunks': [[ns(R + 202), 1]]}]
        (d / 'background.jsonl').write_text(''.join(json.dumps(o) + '\n' for o in reqs))
        stamp = lambda t: datetime.datetime.fromtimestamp(int(t), CHI).strftime('%Y-%m-%d %H:%M:%S')
        log = ['[%s DP0 TP0 EP0] Prefill batch, #new-seq: 1, #new-token: %d, #cached-token: %d, x\n' % (stamp(R + 101), 700, 0),
               '[%s DP0 TP0 EP0] Prefill batch, #new-seq: 1, #new-token: %d, #cached-token: %d, x\n' % (stamp(R + 102), 500, 0),
               '[%s DP1 TP1 EP1] Prefill batch, #new-seq: 1, #new-token: %d, #cached-token: %d, x\n' % (stamp(R + 101), 9999, 0)]
        (d / 'sglang_active_X.log').write_text(''.join(log))
        old = C.R
        C.R = Path(td)
        try:
            rec = {'draw_id': 'X', 'draw_dir': 'drill_X'}
            sc = {'streams': [{'class': 'gap', 't_next': R, 'on_stopped': True, 'cohort': 'long'}],
                  'h13': {'whole_run': {'resume_last_from_stop_s': R - S0}}, 'prefix_hit': {'files': ['sglang_active_X.log']}}
            o = draw_reads(rec, sc)
        finally:
            C.R = old
        assert o['arrivals_during'] == 1 and o['ttft_p50_arrivals_during'] == 4.0, o
        assert o['cached_prefix_requests'] == 1 and o['cached_prefix_joined'] == 1, o
        assert o['reprefill_new_tokens'] == 1200 and o['reprefill_prefix_tokens'] == 1000, o
        # B4F tier read from tier_completeness.json: bytes 0 is a value, read_s null gives its why
        (d / 'tier_completeness.json').write_text(json.dumps({'tier_read': {'bytes': 0, 'read_s': None, 'why': 'no get'}}))
        C.R = Path(td)
        try:
            rb = {'arm': 'B4F', 'draw_dir': 'drill_X', 'record': 'draw'}
            assert tier_read(rb, {'s': {}}, 'gb') == 0.0 and 'no get' in tier_read(rb, {'s': {}}, 's')[1]
            assert tier_read(rb, {'s': {}}, 'gbps')[0] == 'NA'
        finally:
            C.R = old
    k4 = {'arm': 'B4K', 'record': 'reuse'}
    assert tier_read(k4, {'s': {'tier_read_s': 2.0}}, 's') == 2.0
    assert 'reused score has no bytes-read field' in tier_read(k4, {'s': {'tier_read_s': 2.0}}, 'gb')[1]
    # provenance never null: a gap row carries the gap source, an empty row its own reason, hold labels exact
    gap = {'record': 'gap', 'cell_key': 'FL.AX.L', 'context': '1M', 'case': 'mixed', 'arm': 'B4', 'reason': C.NA('gap why'),
           'source': 'queue state: Q pending'}
    res = build([gap])
    assert len(res['tables']['e39_h14_pause_breakdown.csv']['rows']) == len(C.TABLE_ROWS) * len(C.ARMS)
    for v in res['values']:
        assert all(v.get(f) not in (None, '') for f in ('draw_id', 'build', 'pin_srt', 'hold', 'source', 'basis', 'note')), v
        assert v['hold'] in ('14', '12 reused'), v
    gv = [v for v in res['values'] if v['key'] == 'h14.service.FL.AX.L.1M.mixed.B4.steady_ratio'][0]
    assert 'queue state: Q pending' in gv['source'] and 'gap why' in gv['note'] and gv['draw_id'] == 'none', gv
    pw = res['tables']['e39_h14_prefix.csv']
    assert {'B4F_pin_srt', 'B4F_source', 'RB_pin_srt'} <= set(pw['columns']) and len(pw['rows']) == len(C.TABLE_ROWS)
    assert all(r.get(c) not in (None, '') for r in pw['rows'] for c in pw['columns'])
    for r in res['tables']['e39_h14_service.csv']['rows']:
        assert r['hold'] == '14' and r['draw_ids'] == r['build'] == r['pin_srt'] == 'none' and r['note'] != 'none', r
    assert clean('a' + chr(0x3B) + 'b') == 'a,b'
    assert not C.check_text(Path(__file__).read_text())
    print('service selfcheck ok')


def main():
    if '--selfcheck' in sys.argv:
        selfcheck()
        return 0
    if '--build' in sys.argv:
        import index as I
        idx = I.load(C.R, score=False, write=False)
        res = build(idx)
        out = C.W / 'out/service'
        out.mkdir(parents=True, exist_ok=True)
        bad = []
        for name, t in res['tables'].items():
            text = to_csv(t)
            bad += [name] if C.check_text(text) else []
            blanks = sum(1 for r in t['rows'] for c in t['columns'] if r.get(c) in (None, ''))
            (out / name).write_text(text)
            print('%s rows=%d columns=%d blank_cells=%d' % (name, len(t['rows']), len(t['columns']), blanks))
        vt = json.dumps(res['values'], indent=1, default=str)
        bad += ['values'] if C.check_text(vt) else []
        (out / 'service_values.json').write_text(vt + '\n')
        print('values=%d forbidden_char_files=%s written=%s at %s' % (len(res['values']), bad or 'none', out, C.now_et()))
        return 0
    print(__doc__.split('\n')[0])
    return 2


if __name__ == '__main__':
    sys.exit(main())
