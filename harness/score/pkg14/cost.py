#!/usr/bin/env python3
"""paper package, 9 and 10: the cost of protection, the standby resources and the setup.

Tables (results/<name>):
  e39_h14_cost.csv            per family on the frozen builds, one row per quantity (long form)
  e39_h14_standby.csv         one row per counted draw of the 24 table rows
  e39_h14_setup.csv           per family, arm and build: server arguments, pins, hardware, network
  e39_h14_setup_workload.csv  per counted draw: the workload the client sent
W/out/ renders the two setup tables.
"""
import collections
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

PAIRS = C.W / 'pairs'
PAIR_H13 = C.K14.parent / 'lib/pair_h13.py'
GATES = ('logs/E39/h14/gates', 'logs/E39/h13/gates')  # first, then the frozen builds
GPU_DOC = 'docs/E39/dpep_findings.md'
UP_ENV = Path(os.environ.get('MENDSET_ENV') or sys.prefix) / 'lib/python3.11/site-packages'
CACHE = C.W / 'out/cost_cache'
FAMILY = {'FL': 'DeepSeek-V4-Flash', 'Q30': 'Qwen3-30B-A3B-Instruct-2507'}
DEVICE_KEYS = ('accumulator_bytes', 'accumulator_dirty_bytes', 'parity_device_bytes', 'digest_step_plan_bytes',
               'digest_ref_plan_bytes', 'parity_tile_device_bytes', 'parity_tile_bytes')  # nf_pair_h11.DEVICE_KEYS
ARGS = ('chunked_prefill_size', 'disable_radix_cache', 'disable_cuda_graph', 'cuda_graph_max_bs',
        'disable_overlap_schedule', 'enable_mixed_chunk', 'tp_size', 'dp_size', 'ep_size', 'enable_dp_attention',
        'kv_cache_dtype', 'page_size', 'max_total_tokens', 'mem_fraction_static', 'attention_backend',
        'moe_runner_backend', 'enable_hierarchical_cache', 'hicache_storage_backend', 'hicache_write_policy',
        'schedule_policy', 'disable_custom_all_reduce')
RE_KV = re.compile(r'(\w+)=(\S+)')
RE_POOL = re.compile(r'max_total_num_tokens=(\d+)|KV Cache is allocated\..*#tokens: (\d+)')
RE_NCCL_V = re.compile(r'NCCL INFO NCCL version (\S+)')
RE_VIA = re.compile(r'via (NET/[A-Za-z]+|P2P/[A-Za-z]+|SHM/[A-Za-z]+)')
RE_NET = re.compile(r'NCCL INFO Using network (\w+)')
RE_STAMP = re.compile(r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)')
NA = C.NA


# ---------------------------------------------------------------- small helpers

def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def rnd(v, nd=3):
    return round(v, nd) if num(v) else v


def rel(p):
    s = str(p)
    return s[len(str(C.R)) + 1:] if s.startswith(str(C.R) + '/') else s


def wait_pause():
    while C.PAUSE.exists():
        time.sleep(60)


def run_tool(argv, timeout=900):
    """A receipt tool at nice 19 with a timeout, after the PAUSE_HELPERS wait. Returns (rc, stdout and stderr tail)."""
    wait_pause()
    p = subprocess.run(['nice', '-n', '19', 'timeout', str(timeout), str(C.PY), '-B'] + [str(a) for a in argv],
                       cwd=str(PAIRS), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    return p.returncode, (p.stdout + p.stderr)[-2000:]


def srt_hash(pin_python):
    """The srt hash rule (sha256 of the sorted per-file sha256 lines of sglang/srt, first 16 hex)."""
    root = Path(pin_python) / 'sglang/srt'
    if not root.is_dir():
        return None
    files = sorted(('./' + str(p.relative_to(root)) for p in root.rglob('*.py') if p.is_file() and not p.is_symlink()),
                   key=lambda s: s.encode())  # find -type f skips symlinks, LC_ALL=C sorts by bytes
    lines = ''.join('%s  %s\n' % (hashlib.sha256((root / f[2:]).read_bytes()).hexdigest(), f) for f in files)
    return hashlib.sha256(lines.encode()).hexdigest()[:16]


def cached(name, key, fn):
    """fn() once per (name, key): draw folders do not change after their end, so a size and mtime key is enough."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / (re.sub(r'[^A-Za-z0-9_.-]', '_', name) + '.json')
    j = C.read_json(p)
    if j and j.get('key') == key:
        return j['value']
    v = fn()
    p.write_text(json.dumps({'key': key, 'value': v}, sort_keys=True))
    return v


def fkey(paths):
    return [[str(p), os.path.getsize(p), int(os.path.getmtime(p))] for p in paths if Path(p).exists()]


# ---------------------------------------------------------------- server logs

def parse_log(path, full=True, max_lines=400000):
    """server_args fields, pool tokens, NCCL version, transport counts and per-rank [E39_MEM] armed lines of one log.
    full=False stops at the server_args line (used to check that the other draws of a group agree)."""
    out = {'log': str(path), 'args': None, 'pool_tokens': None, 'nccl_version': None, 'via': collections.Counter(),
           'network': collections.Counter(), 'e39_mem': {}, 'first_stamp': None}
    try:
        f = open(path, errors='replace')
    except OSError:
        return None
    with f:
        for i, line in enumerate(f):
            if i >= max_lines and out['args'] is not None:
                break
            if out['first_stamp'] is None:
                m = RE_STAMP.match(line)
                out['first_stamp'] = m[1] if m else None
            if out['args'] is None and 'server_args=ServerArgs(' in line:
                body = line.split('server_args=ServerArgs(', 1)[1]
                out['args'] = {}
                for k in ARGS:
                    m = re.search(r'(?:^|[ ,(])%s=(\'[^\']*\'|"[^"]*"|[^,()]+)' % k, body)
                    out['args'][k] = m[1].strip().strip('\'"') if m else None
                if not full:
                    break
                continue
            if not full:
                continue
            if out['pool_tokens'] is None:
                m = RE_POOL.search(line)
                if m:
                    out['pool_tokens'] = int(m[1] or m[2])
            if out['nccl_version'] is None:
                m = RE_NCCL_V.search(line)
                if m:
                    out['nccl_version'] = m[1]
            m = RE_VIA.search(line)
            if m:
                out['via'][m[1]] += 1
            m = RE_NET.search(line)
            if m:
                out['network'][m[1]] += 1
            if '[E39_MEM] phase=armed ' in line:
                kv = dict(RE_KV.findall(line.split('[E39_MEM]', 1)[1]))
                if 'rank' in kv:
                    out['e39_mem'][kv.get('role', '?') + ':' + kv['rank']] = kv
    out['via'], out['network'] = dict(out['via']), dict(out['network'])
    return out


def draw_logs(rec, row):
    """The server logs of a draw: the copies in the draw folder first, else the per-launch archive copies the score row
    read (singlestep_archive). A live lane log (<lane copy>/logs/sglang_active_X.log) is never used: later launches
    overwrite it, so it may hold another draw's server."""
    d = C.R / (rec.get('draw_dir') or '')
    # server_logs/<wrapper>_<epoch>_*.log is a log archived at <epoch>: it holds the server that ran up to then, so it
    # belongs to this draw only when <epoch> is after the draw start (draw.json t_ns). Unnumbered copies are current.
    t0 = ((C.read_json(d / 'draw.json') or {}).get('t_ns') or 0) / 1e9
    own = [p for p in sorted(d.glob('server_logs/*.log'))
           if not re.match(r'[A-Z]+_(\d+)_', p.name) or int(re.match(r'[A-Z]+_(\d+)_', p.name)[1]) > t0]
    paths = sorted(d.glob('sglang_*.log')) + own + sorted(d.glob('arm/sglang_*.log'))  # arm/: a no-fault arm
    if not paths:
        names = []
        for k in ('prefix_hit', 'h13'):
            x = (row or {}).get(k)
            if k == 'h13':
                x = (x or {}).get('prefix_hit_h13') if isinstance(x, dict) else None
            if isinstance(x, dict):
                names += [n for n in x.get('files') or [] if '/singlestep_archive/' in n]
        paths = [Path(n) if n.startswith('/') else d / n for n in names]
    seen, out = set(), []
    for p in paths:
        if str(p) not in seen and p.exists():
            seen.add(str(p))
            out.append(p)
    return out


# ---------------------------------------------------------------- index helpers

def counted(index, cases=('standard', 'mixed')):
    return [r for r in index if r.get('record') in ('draw', 'reuse') and r.get('status') == 'counted'
            and r.get('arm') in C.ARMS + C.KP_ARMS and r.get('case') in cases and r.get('in_scope', True)
            and C.in_table(r.get('cell_key'), r.get('context'), r.get('case'))]


def rec_build(rec):
    row = C.score_row(rec) or {}
    b = row.get('build') if isinstance(row.get('build'), str) and not row['build'].startswith('not in') else None
    return b or rec.get('build'), row


def frozen_builds(R):
    """{model_code: (build, marker path, marker text)} from the gate markers flash.frozen.<b> and q30.frozen.<b>."""
    out = {}
    for code, stem in (('FL', 'flash.frozen.'), ('Q30', 'q30.frozen.')):
        ms = next((m for m in (sorted((R / g).glob(stem + '*')) for g in GATES) if m), [])  # the first folder with one
        if ms:
            out[code] = (ms[-1].name[len(stem):], ms[-1], ms[-1].read_text(errors='replace'))
    return out


def pair_name(q):
    """'FL.AX1MH.NFM.F13CH13-s1.q' to 'FL.AX1MH.NF.F13CH13', 'FL.AX1MH.P3C0A.H13-s1.q' to 'FL.AX1MH.P3C0. '."""
    stem, _, tail = q.partition('-s')
    f = stem.split('.')
    tok = {'NFM': 'NF', 'NFC0': 'NF', 'P3C0A': 'P3C0', 'P3C0S': 'P3C0'}.get(f[2], f[2])
    r = re.match(r'\d+(-r\d+)', tail)
    return '.'.join(f[:2] + [tok] + f[3:]) + (r.group(1) if r else '')


def nf_pairs(index):
    """The no-fault pairs of the index: {name: dict(M=rec, C0=rec, variant, family)}. NFM against NFC0 is the
    protected pair (variant full), P3C0A against P3C0S the unprotected spread pair (the node-to-node noise floor)."""
    by = collections.defaultdict(dict)
    for r in index:
        if r.get('record') != 'draw' or r.get('case') != 'no-fault' or r.get('status') != 'counted':
            continue
        tok = r.get('arm_token')
        side = {'NFM': 'M', 'NFC0': 'C0', 'P3C0A': 'M', 'P3C0S': 'C0'}.get(tok)
        if side:
            by[pair_name(r['queue'])][side] = r
    out = {}
    for n, s in sorted(by.items()):
        if 'M' in s and 'C0' in s:
            spread = s['M']['arm_token'].startswith('P3')
            out[n] = {'M': s['M'], 'C0': s['C0'], 'variant': 'spread' if spread else 'full',
                      'family': 'dense' if s['M']['model_code'] == 'Q30' else 'flash'}
    return out


def ensure_receipts(name, p, log=None):
    """W/pairs/<name>/{M,C0} linked to the arm folders, then both receipts (written once by their tools)."""
    d = PAIRS / name
    d.mkdir(parents=True, exist_ok=True)
    for s in ('M', 'C0'):
        tgt = C.R / p[s]['draw_dir'] / 'arm'
        if not (d / s).is_symlink():
            (d / s).symlink_to(tgt)
        if os.readlink(d / s) != str(tgt):
            raise RuntimeError('%s/%s links to %s, not %s' % (d, s, os.readlink(d / s), tgt))
    # the window of the runs: warm_s and arrivals_s of the runner's arm.txt, equal on both arms, never typed here
    wm, wc = arm_txt(p['M']), arm_txt(p['C0'])
    win = [wm.get('warm_s'), wm.get('arrivals_s')]
    runs = []
    if None in win or win != [wc.get('warm_s'), wc.get('arrivals_s')]:
        if log is not None:
            log.append('%s: no receipt run, the arm.txt windows are missing or differ (M %s, C0 %s)' % (
                name, win, [wc.get('warm_s'), wc.get('arrivals_s')]))
        return d
    if p['variant'] == 'full' and not (d / 'receipt.json').exists():
        runs.append([C.K14.parent / 'lib/nf_pair_h11.py', 'receipt', d, '--warm-s', win[0], '--arrivals-s', win[1],
                     '--ranks', 4, '--kind', 'm'])  # the form of
    if not (d / 'receipt_h13.json').exists():
        runs.append([PAIR_H13, 'receipt', d, '--variant', p['variant'], '--warm-s', win[0], '--arrivals-s', win[1],
                     '--family', p['family']])
    for a in runs:
        rc, tail = run_tool(a)
        if log is not None:
            log.append('%s rc %d %s' % (name, rc, tail.strip().splitlines()[0] if tail.strip() else ''))
    return d


def off_frozen_label(R, p, build):
    """the frozen_marker NA reason of a pair off the frozen build."""
    if p['variant'] != 'full':
        return 'not the frozen build, the unprotected spread pair of the same family'
    gm = sorted((Path(R) / 'logs/E39/h14/gates').glob('nf.*%s.receipt' % build))
    return ('not a frozen build: the gate P pair of %s, gate receipt marker %s (kept as a cost row)'
            % (build, ' '.join(rel(m) for m in gm) if gm else 'none in logs/E39/h14/gates'))


def gate_receipt(R, name, p):
    stem = re.sub(r'-r\d+$', '', name)
    seen = []
    for m in sorted((Path(R) / 'logs/E39/h14/gates').glob('nf.*.receipt')):
        g = re.search(r' receipt (\S+): pair=(\S+) valid=(\S+)', m.read_text(errors='replace'))
        if not g or g.group(2) != stem:
            continue
        links = {s: os.path.realpath(Path(R) / g.group(1) / s) for s in ('M', 'C0')}
        want = {s: os.path.realpath(Path(R) / p[s]['draw_dir'] / 'arm') for s in ('M', 'C0')}
        if g.group(3) == 'True' and links == want:
            return rel(m), None
        seen.append('%s (valid=%s, its folder links %s)' % (rel(m), g.group(3), ' and '.join(
            Path(links[s]).parent.name for s in ('M', 'C0'))))
    return None, ('no valid gate receipt marker of these draws: ' + ', '.join(seen) if seen else
                  'no gate receipt marker in logs/E39/h14/gates names pair=%s' % stem)


def cell_labels(R, p, build):
    """evidence_class and m_config_of_record of the pair from its two cell files (the index row field),
    relabelled or corrected here with the reason printed, the cell files never edited."""
    cells = {}
    for s in ('M', 'C0'):
        f = (p[s].get('row') or '').split()
        cells[s] = C.read_json(Path(R) / f[2]) if len(f) > 2 else None
    if None in cells.values():
        why = NA('no cell file in the index row of the pair')
        return dict(evidence_class=why, evidence_class_note=why, m_config_of_record=why, m_config_of_record_note=why)
    paths = ' and '.join(p[s]['row'].split()[2] for s in ('M', 'C0'))
    cls = sorted({str(c.get('evidence_class')) for c in cells.values()})
    st = sorted({str(p[s].get('status')) for s in ('M', 'C0')})
    if cls == ['DEV'] and st == ['counted']:
        ec, en = 'counted', ('relabelled from DEV in %s: the main-campaign package counts a no-fault pair receipt '
                             'by its index status counted and never reads the cell label' % paths)
    else:
        ec, en = '/'.join(cls), 'as the cell files %s print it, index status %s' % (paths, '/'.join(st))
    mc = cells['M'].get('m_config_of_record')
    if not mc:
        return dict(evidence_class=ec, evidence_class_note=en, m_config_of_record=NA('no m_config_of_record in %s' % paths),
                    m_config_of_record_note='')
    toks = Path(mc).name.split('_')
    bt = [t for t in toks if re.fullmatch(r'v\d+[a-z0-9]*', t)]
    if build in toks or len(bt) != 1:
        return dict(evidence_class=ec, evidence_class_note=en, m_config_of_record=mc,
                    m_config_of_record_note='as the M cell file prints it (it names the build %s)' % build if build in toks
                    else 'as the M cell file prints it, no single build token in the name')
    right = str(Path(mc).with_name('_'.join(build if t == bt[0] else t for t in toks)))
    wrong = 'the M cell file prints %s, which names build %s, not the pair build %s' % (mc, bt[0], build)
    if not (Path(R) / right).is_file():
        return dict(evidence_class=ec, evidence_class_note=en, m_config_of_record=NA(wrong + ', and %s does not exist' % right),
                    m_config_of_record_note=wrong)
    return dict(evidence_class=ec, evidence_class_note=en, m_config_of_record=right,
                m_config_of_record_note='corrected in the package: ' + wrong + ', the config of record of '
                '%s is %s' % (build, right))



def cost_rows(index, R=C.R, run=True):
    rows, values, notes = [], [], []
    fz = frozen_builds(R)
    pairs = nf_pairs(index)
    for name, p in pairs.items():
        code, build = p['M']['model_code'], p['M'].get('build')
        on_frozen = fz.get(code, (None,))[0] == build
        if p['variant'] == 'full' and not on_frozen:
            notes.append('%s kept: build %s is not the frozen build of %s, labelled the gate P pair of %s' % (
                name, build, code, build))
        d = ensure_receipts(name, p, notes) if run else PAIRS / name
        h11, h13 = C.read_json(d / 'receipt.json'), C.read_json(d / 'receipt_h13.json')
        recs = [p['M'], p['C0']]
        arm_m = arm_txt(p['M'])  # build and srt of the protected arm
        base = dict(family=FAMILY.get(code, code), model_code=code, pair=name, variant=p['variant'],
                    m_draw=p['M']['draw_id'], c0_draw=p['C0']['draw_id'], build=build,
                    frozen_marker=rel(fz[code][1]) if on_frozen else NA(off_frozen_label(R, p, build)),
                    **cell_labels(R, p, build))
        if p['variant'] == 'full' and h13 is not None and not h13.get('valid'):
            ld = {s: ((h11 or {}).get(s) or {}).get('load') or {} for s in ('M', 'C0')}
            base['evidence_class_note'] += (
                '. The pair_h13 rule reads this pair not valid (%s, window overlap %s, requests started in the window M %s and'
                ' C0 %s), so its ratios compare unequal loads and are not a measured cost' % (
                    ', '.join(h13.get('why') or []), rnd(h13.get('window_overlap')),
                    ld['M'].get('requests_started_in_window'), ld['C0'].get('requests_started_in_window')))
        gm, gwhy = gate_receipt(R, name, p) if p['variant'] == 'full' else (None, None)
        if gwhy:
            base['evidence_class'], base['evidence_class_note'] = 'not counted', (
                'not counted: %s. Gate P admits a no-fault pair only with its receipt '
                'marker. Before this rule: %s %s' % (gwhy, base['evidence_class'], base['evidence_class_note']))

        def add(field, val, unit, src, basis, note=''):
            val = NA('the receipt holds no value for this field') if val is None else val
            r = dict(base, quantity=field, value=rnd(val, 6) if num(val) else val, unit=unit, source=rel(src),
                     basis=basis, note=note)
            rows.append(r)
            values.append(C.value('h14.cost.%s.%s' % (name, field), r['value'], unit, recs, rel(src), basis,
                                  ('not counted (gate P): %s. %s' % (gwhy, note)) if gwhy else note, build=arm_m.get('build') or build, pin_srt=arm_m.get('srt'), hold='14'))

        if h13 is None:
            add('receipt_h13', NA('pair_h13.py wrote no receipt_h13.json'), '', d, 'pair_h13.py receipt')
            continue
        v13 = 'valid' if h13['valid'] else 'not valid under the pair_h13 rule: ' + ', '.join(h13['why'])
        ov = h13.get('window_overlap')
        src13 = d / 'receipt_h13.json'
        if p['variant'] == 'spread':
            r = h13['ratios_m_over_c0']
            add('spread_output_tok_per_s_ratio', r.get('output_tok_per_s'), 'ratio', src13,
                'pair_h13.py spread: one unprotected control (P3C0A) over the same control on the other lane node'
                ' (P3C0S), output tokens per s in the measured window', 'the node-to-node noise floor, ' + v13 +
                ', window overlap %s' % rnd(ov))
            add('spread_tpot_p50_ratio', r.get('tpot_p50_s'), 'ratio', src13, 'pair_h13.py spread, TPOT p50', v13)
            continue
        # the armed ranks and their hosts, from the protected arm's own [E39_MEM] phase=armed lines
        mlog = d / 'M' / 'sglang_active_X.log'
        pl = cached('mem_' + name, fkey([mlog]), lambda: parse_log(mlog)) if mlog.exists() else None
        em = {k: v for k, v in ((pl or {}).get('e39_mem') or {}).items() if k.startswith('active:')}
        hosts = sorted({v.get('host', '?').split('.')[0] for v in em.values()})
        where = ('all %d armed ranks on one node (%s), so per node' % (len(em), hosts[0]) if len(hosts) == 1 else
                 'the armed ranks on %d hosts (%s), so not per node' % (len(hosts), ' '.join(hosts)))
        if h11 is None:
            add('receipt_h11', NA('nf_pair_h11.py wrote no receipt.json'), '', d, 'nf_pair_h11.py receipt')
        else:
            src11 = d / 'receipt.json'
            r = h11['ratios_m_over_c0']
            v11 = 'nf_pair_h11 rule: valid %s, target %s (%s)' % (h11['valid'], h11['target'], h11['target_output_ratio'])
            w0, w1 = h11.get('warm_s'), h11.get('arrivals_s')
            window = '[t0 + %g s, t0 + %g s)' % (w0, w0 + w1) if num(w0) and num(w1) else NA('no window in receipt.json')
            if (w0, w1) != tuple(float(arm_m[k]) if arm_m.get(k) else None for k in ('warm_s', 'arrivals_s')):
                v11 += ', the receipt window differs from arm.txt warm_s %s arrivals_s %s' % (
                    arm_m.get('warm_s'), arm_m.get('arrivals_s'))
            for k, lab in (('output_tok_per_s', 'output_tok_per_s_ratio'), ('requests_per_s', 'requests_per_s_ratio'),
                           ('tpot_p50_s', 'tpot_p50_ratio'), ('tpot_p99_s', 'tpot_p99_ratio'),
                           ('ttft_p50_s', 'ttft_p50_ratio'), ('ttft_p99_s', 'ttft_p99_ratio')):
                add(lab, r.get(k), 'ratio', src11, 'nf_pair_h11.py: protected M over unprotected C0, same build, '
                    'tree, load and pool, %s in the window %s' % (k, window),
                    v11 + ', pair_h13 rule: ' + v13 + ', window overlap %s' % rnd(ov))
            for s in ('M', 'C0'):
                ld = h11[s]['load']
                add('output_tok_per_s_' + s, ld.get('output_tok_per_s'), 'tok/s', src11,
                    'nf_pair_h11.py load_metrics output tokens in the window over the window', 'requests started in '
                    'the window %s, ended in the window %s' % (ld.get('requests_started_in_window'), ld.get('ok_in_window')))
                add('tpot_p50_s_' + s, ld.get('tpot_p50_s'), 's', src11, 'nf_pair_h11.py TPOT p50 of the requests '
                    'started in the window')
            mem = h11['memory']
            hs = mem.get('e39_mem_host_sums') or {}
            hb = 'nf_pair_h11.py memory.e39_mem_host_sums: the sum over the armed ranks of the [E39_MEM] phase=armed'\
                 ' line, ' + where
            for k in ('parity_host_bytes', 'host_log_bytes', 'parity_tmpfs_bytes', 'parity_service_rss_bytes',
                      'parity_service_peak_rss_bytes'):
                if k in hs:
                    add('host_' + k + '_per_node', hs[k], 'B', src11, hb,
                        'host_log_bytes is the journal' if k == 'host_log_bytes' else '')
            if num(hs.get('parity_host_bytes')) and num(hs.get('host_log_bytes')):
                add('host_parity_plus_journal_bytes_per_node', hs['parity_host_bytes'] + hs['host_log_bytes'], 'B',
                    src11, 'parity_host_bytes + host_log_bytes of ' + hb)
            for k, lab in (('parity_host_shm_bytes_measured', 'host_shm_delta_bytes_per_node_measured'),
                           ('host_mem_used_delta_bytes', 'host_mem_used_delta_bytes_per_node_measured')):
                add(lab, mem.get(k), 'B', src11, 'nf_pair_h11.py node samples in the window, M node minus C0 node')
            gm = mem.get('protection_gpu_bytes_measured')
            na_, nc_ = h11['M'].get('node_active') or {}, h11['C0'].get('node_active') or {}
            per = [m - c for m, c in zip(na_.get('gpu_used_mib') or [], nc_.get('gpu_used_mib') or [])]
            add('gpu_used_delta_mib_per_gpu_measured', ' '.join(str(x) for x in per) or NA('no node samples'), 'MiB',
                src11, 'nvidia-smi memory.used per GPU in the window, M node minus C0 node, GPU 0 to %d' % (len(per) - 1),
                'a negative value means the C0 GPU held more memory at the sample, so this is not the reservation'
                if any(x < 0 for x in per) else '')
            add('gpu_used_delta_bytes_node_measured', gm, 'B', src11, 'sum of the per-GPU nvidia-smi delta')
        # per GPU protection bytes from the per-rank [E39_MEM] armed lines of the protected arm's server log
        if em:
            per = {k.split(':')[1]: sum(int(v.get(x, 0)) for x in DEVICE_KEYS if str(v.get(x, '0')).isdigit())
                   for k, v in sorted(em.items())}
            add('gpu_protection_bytes_per_gpu_max', max(per.values()), 'B', mlog,
                'max over ranks of the sum of %s on the [E39_MEM] phase=armed line of each rank' % ' + '.join(DEVICE_KEYS),
                'per rank ' + ' '.join('%s:%s' % kv for kv in sorted(per.items())))
            kvp = {k.split(':')[1]: (int(v['kv_protected_bytes']), int(v['kv_tokens'])) for k, v in em.items()
                   if v.get('kv_protected_bytes', '').isdigit() and v.get('kv_tokens', '').isdigit()}
            if kvp:
                bpt = statistics.median(b / t for b, t in kvp.values() if t)
                add('protected_kv_bytes_per_token_per_rank', bpt, 'B', mlog, 'median over ranks of kv_protected_bytes /'
                    ' kv_tokens of the [E39_MEM] phase=armed line')
                run_med = (h13.get('decode_join') or {}).get('running_per_rank_median_m')
                if num(run_med):
                    add('host_bytes_per_decode_step_per_rank_estimate', bpt * run_med, 'B', mlog,
                        'estimate: protected KV bytes per token x the median running requests per rank of the protected'
                        ' arm Decode batch lines (one new token per running request per step)',
                        'not a byte counter, the publication counter [E39_TILE_PARITY] is absent in this build')
            gt = [int(v['cuda_total_bytes']) for v in em.values() if v.get('cuda_total_bytes', '').isdigit()]
            if gt:
                add('gpu_total_bytes', max(gt), 'B', mlog, 'cuda_total_bytes of the [E39_MEM] phase=armed lines')
        else:
            add('gpu_protection_bytes_per_gpu_max', NA('no [E39_MEM] phase=armed line in the protected arm log'), 'B',
                mlog, '[E39_MEM] phase=armed')
        # per-step decode time with and without protection at the live tokens
        jo = h13.get('decode_join') or {}
        for b in jo.get('matched_bins') or []:
            tag = '%sK_%sK_run%s' % (b['live_k_lo'], b['live_k_hi'], b['running'])
            note = 'matched steps %s' % b['n']
            add('decode_step_ms_M_' + tag, b['step_m_ms'], 'ms', src13, 'pair_h13.py decode join: '
                'Decode batch lines of both arms joined on rank, running requests and live tokens, step = running /'
                ' gen throughput, median per 100K live-token bin', note)
            add('decode_step_ms_C0_' + tag, b['step_c0_ms'], 'ms', src13, 'as decode_step_ms_M', note)
            add('decode_step_ratio_' + tag, b['step_ratio'], 'ratio', src13, 'step_m_ms / step_c0_ms', note)
        for band, t in sorted((jo.get('t4') or {}).items()):
            add('decode_step_ratio_band_' + band, t['ratio'] if t['ratio'] is not None else NA(
                'no matched decode step with live tokens in this band'), 'ratio', src13,
                'pair_h13.py T4: median protected step over median unprotected step of every matched step in the band',
                'verdict %s, cap %s, matched steps %s' % (t['verdict'], t['cap'], t['matched_steps']))
        add('tpot_all_gaps_ratio', h13.get('tpot_median_all_gaps_ratio'), 'ratio', src13,
            'pair_h13.py: median of every inter-token gap in the window, M over C0', v13)
        par = h13.get('parity')
        if isinstance(par, dict):
            add('host_bytes_per_publication', par['bytes_per_publication'] if not isinstance(
                par['bytes_per_publication'], str) else NA(par['bytes_per_publication']), 'B', src13,
                'pair_h13.py parity: [E39_TILE_PARITY] copy_bytes')
            add('host_log_bytes_per_epoch_per_rank_estimate', par.get('estimate_log_bytes_per_epoch_per_rank'), 'B',
                src13, 'pair_h13.py parity estimate: ' + par.get('estimate_rule', ''))
            if isinstance(par.get('part_timers_ms'), dict):
                for k, v in sorted(par['part_timers_ms'].items()):
                    add('protected_step_part_ms_' + k, v, 'ms', src13, 'pair_h13.py: ' + par.get('part_timers_rule', '')
                        + ' of the [E39_G5_TIMERS] lines')
        add('cpu_cores_busy_on_parity', NA('the pair has no service_sample.json, the parity service CPU time was not '
                                           'sampled (pair_h13.py metrics_missing)') if not h13.get('service') else
            h13['service'].get('cpu_s') / h13['service'].get('wall_s'), 'cores', src13,
            'pair_h13.py service: cpu_s / wall_s of M/service_sample.json')
    return rows, values, notes



def config_of(rec):
    """The recovery config of a Mendset drill: the copy in the drill folder named by draw.json, else the repo copy."""
    d = C.R / rec['draw_dir']
    dj = C.read_json(d / 'draw.json') or {}
    c = dj.get('config')
    for p in ((d / Path(c).name) if c else None, (C.R / c) if c else None):
        if p and p.exists():
            return p, C.read_json(p)
    return None, None


def span_gpus(inst):
    return sum(len(s.get('gpus') or []) for s in inst.get('span') or [])


SCORER_FIRST = ('the sum of the scorer phases detect to resume, stop: %s, end: the scorer resume_rule (%s). Only a score'
                ' row with a resume_rule ends at a first resumed token')
CLIENT_FIRST = ('summary.json metrics.server_stop_to_first_s (b4_metrics.py): the stop send (login_t_send_ns) to the'
                ' earliest first token after the stop of an interrupted request (restarted for RB, rerouted for the'
                ' others), both on the client host clock. Baseline draws only')


def standby_rows(index):
    rows, values = [], []
    by_case = collections.defaultdict(list)
    for rec in counted(index):
        build, row = rec_build(rec)
        d = C.R / (rec.get('draw_dir') or '')
        r = dict(draw_id=rec['draw_id'], hold=rec.get('hold'), model=rec.get('model'), cell=rec['cell_key'],
                 context=rec['context'], case=rec['case'], arm=rec['arm'], build=build,
                 pin_srt=row.get('pin_srt') or rec.get('pin_srt'))
        if rec['arm'] in C.MC_ARMS:
            cp, cfg = config_of(rec)
            sp = (cfg or {}).get('spares') or []
            r.update(standby_form='weights-resident spare instance (config spares)',
                     standby_gpus=sum(span_gpus(s) for s in sp) if cfg else NA('no recovery config in the draw folder'),
                     standby_gpus_basis='sum of the span GPUs of the config spares entries (%s)' % ', '.join(
                         s.get('name', '?') for s in sp), standby_source=rel(cp) if cp else NA('no config'))
            ph = row.get('phases') if isinstance(row.get('phases'), dict) else {}
            six = ('detect', 'quiesce', 'repair', 'rebuild', 'check', 'recapture')
            if all(num(ph.get(k)) for k in six):
                r['capacity_missing_s'] = rnd(sum(ph[k] for k in six))
                r['capacity_missing_rule'] = ('the sum of the scorer phases detect to recapture: the stop to the grown'
                                              ' instance releasing its graphs (it can step again)')
                r['clock'] = ('stop: %s, end: the end of the pause_split.json recapture interval (the spare'
                              ' t_released_ms minus the clock offset)' % (row.get('stop_clock') or 'scorer stop'))
                if num(ph.get('resume')) and row.get('resume_rule'):
                    r['stop_to_first_resumed_token_scorer_s'] = rnd(sum(ph[k] for k in six) + ph['resume'])
                else:
                    r['stop_to_first_resumed_token_scorer_s'] = NA(
                        'the score row has no resume_rule, so its resume phase is the pause_split.json resume interval'
                        ' (the anchors first arrival after the largest gap), not a first resumed token'
                        if num(ph.get('resume')) else 'no resume phase in the score row')
            else:
                r['capacity_missing_s'] = NA('the score row has no numeric phases detect to recapture')
                r['capacity_missing_rule'] = 'scorer phases'
                r['clock'] = NA('the score row has no numeric phases')
                r['stop_to_first_resumed_token_scorer_s'] = NA('the score row has no numeric phases')
            r['stop_to_first_resumed_token_scorer_basis'] = SCORER_FIRST % (
                row.get('stop_clock') or 'scorer stop', row.get('resume_rule') or NA('no resume_rule in the score row'))
            r['stop_to_first_token_client_s'] = NA('a Mendset drill has no summary.json server_stop_to_first_s, its'
                                                   ' first resumed token is stop_to_first_resumed_token_scorer_s')
            r['stop_to_first_token_client_basis'] = CLIENT_FIRST
            r['capacity_source'] = (rec.get('score') or {}).get('path') or NA('no score of record')
            r['reserved_nodes'], r['serving_nodes'] = NA('not recorded for a Mendset drill'), NA(
                'not recorded for a Mendset drill')
        else:
            pl, tp = C.read_json(d / 'placement.json') or {}, C.read_json(d / 'topology.json') or {}
            x = next((i for i in tp.get('instances') or [] if i.get('name') == 'X'), None)
            rb = pl.get('receiver_form') == 'rb'
            r.update(reserved_nodes=pl.get('reserved_nodes', NA('no placement.json')),
                     serving_nodes=pl.get('serving_nodes', NA('no placement.json')),
                     standby_source=rel(d / 'placement.json'))
            if rb:
                r.update(standby_form='none, restart in place (placement receiver_form rb)', standby_gpus=0,
                         standby_gpus_basis='placement.json receiver_form rb, receiver_host = active_host')
            else:
                r.update(standby_form='receiver instance on %s (placement receiver_form %s, wrapper %s)' % (
                    pl.get('receiver_host'), pl.get('receiver_form'), pl.get('receiver_wrapper')),
                    standby_gpus=span_gpus(x) if x else NA('no instance X in topology.json'),
                    standby_gpus_basis='the receiver runs the draw topology.json instance X on receiver_host: its span'
                                       ' GPUs')
            sm = C.read_json(d / 'summary.json') or {}
            rs = C.read_json(d / 'restart_serving.json') or {}
            mt = (sm.get('metrics') or {})
            if rb:
                v = mt.get('server_stop_to_first_s')
                r.update(capacity_missing_s=rnd(v) if num(v) else NA('summary.json has no server_stop_to_first_s'),
                         capacity_missing_rule='summary.json metrics.server_stop_to_first_s: the stop to the first token'
                                               ' the restarted instance sent', capacity_source=rel(d / 'summary.json'),
                         clock='the B4 summary clock of the client host (metrics.t_resume is on it)')
            else:
                v = rs.get('live_stop_to_first_s')
                r.update(capacity_missing_s=rnd(v) if num(v) else NA('no restart_serving.json live_stop_to_first_s'),
                         capacity_missing_rule='restart_serving.json live_stop_to_first_s: the stop to the first probe '
                                               'token of the restarted failed instance (the receiver serves meanwhile)',
                         capacity_source=rel(d / 'restart_serving.json'),
                         clock='stop_send_ns to t_first, both on the client host %s' % rs.get('client_host', '?'))
            v = mt.get('server_stop_to_first_s')
            r['stop_to_first_rerouted_token_s'] = (NA('restart in place, no reroute') if rb else rnd(v) if num(v)
                                                   else NA('summary.json has no server_stop_to_first_s'))
            r['stop_to_first_resumed_token_scorer_s'] = NA('a baseline draw has no scorer phases, its first token is'
                                                           ' stop_to_first_token_client_s')
            r['stop_to_first_resumed_token_scorer_basis'] = SCORER_FIRST % ('scorer stop', 'Mendset drills only')
            r['stop_to_first_token_client_s'] = rnd(v) if num(v) else NA('summary.json has no server_stop_to_first_s')
            r['stop_to_first_token_client_basis'] = CLIENT_FIRST
        r['label'] = C.LABELS.get(rec['draw_id'], 'none (no label of record)')
        rows.append(r)
        by_case[(rec['cell_key'], rec['context'], rec['case'], rec['arm'])].append((rec, r))
        k = 'h14.standby.%s.%s.%s.%s.%s' % (rec['cell_key'], rec['context'], rec['case'], rec['arm'], rec['draw_id'])
        values.append(C.value(k + '.standby_gpus', r['standby_gpus'], 'GPUs', rec, r['standby_source'],
                              r['standby_gpus_basis'], build=build, pin_srt=r['pin_srt']))
        values.append(C.value(k + '.capacity_missing_s', r['capacity_missing_s'], 's', rec, r['capacity_source'],
                              r['capacity_missing_rule'] + ', ' + r['clock'], r['label'], build=build, pin_srt=r['pin_srt']))
    # every (cell, context, case, arm) of the 24 table rows without a counted draw: one NA row with the index gap reason
    gaps = {(g.get('cell_key'), g.get('context'), g.get('case'), g.get('arm')): g for g in index if g.get('record') == 'gap'}
    cols = table(rows)['columns'] or ['standby_gpus', 'capacity_missing_s']
    for key in ((c, x, k, a) for c, x, k in C.TABLE_ROWS for a in C.ARMS):
        if key in by_case:
            continue
        g = gaps.get(key) or {}
        why = g.get('status_reason') or 'no counted draw of this case in the main campaign and no earlier-campaign draw to reuse'
        src = g.get('source') or 'out/index.json (no gap record for this case)'
        r = {c: NA(why) for c in cols}
        r.update(draw_id='none', hold=g.get('hold') or '14', model=g.get('model') or C.MODELS.get(key[0].split('.')[0]),
                 cell=key[0], context=key[1], case=key[2], arm=key[3], build='none', pin_srt='none', standby_source=src,
                 capacity_source=src, label='none (no label of record)')
        rows.append(r)
        values.append(C.value('h14.standby.%s.%s.%s.%s.capacity_missing_s' % key, NA(why), 's', [], src,
                              'median of the first 5 counted draws in time order, item 9 per-draw rule', why))
    for (cell, ctx, case, arm), lst in sorted(by_case.items()):
        recs = [a for a, _ in lst]
        cap = {a['draw_id']: b['capacity_missing_s'] for a, b in lst}
        f = C.first5(recs, lambda x: cap[x['draw_id']])
        head = [a for a in sorted(recs, key=C.chrono_key)[:5]]
        values.append(C.value('h14.standby.%s.%s.%s.%s.capacity_missing_s' % (cell, ctx, case, arm),
                              rnd(f['median']) if f['median'] is not None else NA(
                                  'no counted draw with a capacity value'), 's', head, 'e39_h14_standby.csv rows',
                              'median of the first 5 counted draws in time order, item 9 per-draw rule',
                              C.fmt5(f) + ('' if not f['extra_ids'] else ', extra ' + ' '.join(f['extra_ids']))))
    return rows, values



def pin_info(tree):
    p = Path(os.environ.get('MENDSET_BUILDS') or '/nonexistent') / tree
    if not p.is_dir():
        p = Path(os.environ.get('MENDSET_BUILDS') or '/nonexistent') / tree
    m = p / 'PIN_MANIFEST'
    chain, b = [], p
    for _ in range(40):
        mf = b / 'PIN_MANIFEST'
        if not mf.exists():
            chain.append('%s (no PIN_MANIFEST)' % b.name)
            break
        kv = dict(x.split('=', 1) for x in mf.read_text(errors='replace').splitlines() if '=' in x and ' ' not in x.split('=', 1)[0])
        chain.append('%s srt %s' % (b.name, kv.get('srt_hash', '?')))
        if not kv.get('base'):
            break
        b = Path(kv['base'])
    kv = dict(x.split('=', 1) for x in m.read_text(errors='replace').splitlines() if '=' in x) if m.exists() else {}
    return {'pin': str(p / 'python'), 'srt_manifest': kv.get('srt_hash', NA('no PIN_MANIFEST')),
            'srt_recomputed': cached('srt_' + tree, fkey([p / 'python/sglang/srt']), lambda: srt_hash(p / 'python'))
            or NA('no sglang/srt in the pin'), 'chain': ' <- '.join(chain), 'manifest': str(m)}


def sglang_base(R=C.R):
    head = (R / 'references/sglang-up/.git/HEAD')
    commit = head.read_text().strip() if head.exists() else NA('no references/sglang-up/.git/HEAD')
    if commit.startswith('ref: '):
        rf = R / 'references/sglang-up/.git' / commit[5:]
        commit = rf.read_text().strip() if rf.exists() else commit
    dist = sorted(x.name for x in UP_ENV.glob('sglang-*.dist-info'))
    return commit, ' '.join(dist) or NA('no sglang dist-info in the serving env')


def gpu_doc_line(R=C.R):
    for line in (R / GPU_DOC).read_text(errors='replace').splitlines():
        if 'GH200:' in line:
            return line[line.index('GH200:'):].strip()  # the line before it on the same row is the checkpoint size
    return NA('no GH200 line in ' + GPU_DOC)


def workload(rec):
    """The client ledger next to the agentx_run metadata of the draw folder: start events only."""
    d = C.R / rec['draw_dir']
    led = None
    for m in sorted(d.glob('*.meta.json')):
        j = C.read_json(m) or {}
        if j.get('schema') == 'e39.agentx_run.v1' and (d / (m.name[:-len('.meta.json')] + '.jsonl')).exists():
            led = d / (m.name[:-len('.meta.json')] + '.jsonl')
            meta = m
            break
    if led is None:
        return None

    def scan():
        st = []
        with open(led, errors='replace') as f:
            for line in f:
                if '"start"' in line[:200]:
                    try:
                        x = json.loads(line)
                    except ValueError:
                        continue
                    if x.get('ev') == 'start':
                        st.append(x)
        pl = [x['prompt_len'] for x in st if num(x.get('prompt_len'))]
        mj = C.read_json(meta) or {}
        return {'ledger': rel(led), 'meta': rel(meta), 'requests': len(st),
                'sessions': len({(x.get('dp_rank'), x.get('session_index'), x.get('trace_id')) for x in st}),
                'busy_ranks': len({x.get('dp_rank') for x in st}),
                'prompt_len_p50': statistics.median(pl) if pl else None, 'prompt_len_max': max(pl) if pl else None,
                'items': len({x.get('item') or x.get('trace_id') for x in st if x.get('item') or x.get('trace_id')}),
                'item_kind': 'LongBench v2 item' if any(x.get('item') for x in st) else 'AgentX trace',
                'duration_s': mj.get('duration_s'), 'subset_sha256': mj.get('subset_sha256'),
                'output_tokens': (mj.get('policy') or {}).get('output_tokens')}
    return cached('wl_' + rec['draw_id'], fkey([led]), scan)


def arm_txt(rec):
    """arm.txt of a no-fault arm folder (the runner's key=value record), else empty."""
    p = C.R / (rec.get('draw_dir') or '') / 'arm/arm.txt'
    return dict(x.split('=', 1) for x in p.read_text().splitlines() if '=' in x) if p.exists() else {}


RE_SRT = re.compile(r'^[0-9a-f]{16}$')


def launch_record(rec):
    return C.read_json(C.R / (rec.get('draw_dir') or '') / 'launch_record.json') or {}


def draw_srt(rec):
    """The srt the draw recorded itself: arm.txt srt (no-fault arms), else launch_record.json srt (baseline draws)."""
    return arm_txt(rec).get('srt') or launch_record(rec).get('srt')


def draw_pin_tree(rec):
    """The pin tree name of the draw's own launch_record.json PYTHONPATH, else None."""
    pp = str((launch_record(rec).get('launch_env') or {}).get('PYTHONPATH') or '')
    pin = next((x for x in pp.split(':') if '/e39-h' in x and x.endswith('/python')), None)
    return Path(pin).parent.name if pin else None


def setup_pin_srt(lst, pi):
    """The pin_srt of a setup value: the score rows' hashes, and for a draw whose score row has none
    the srt recomputed from its pin tree, used only when the draw's own srt (draw_srt) is absent or equal to it."""
    have = {str(row.get('pin_srt')) for _, row in lst if RE_SRT.match(str(row.get('pin_srt')))}
    miss = [rec for rec, row in lst if not RE_SRT.match(str(row.get('pin_srt')))]
    if not miss:
        return ' '.join(sorted(have)), 'pin_srt of the score rows'
    rec_srt = str((pi or {}).get('srt_recomputed'))
    arm = [draw_srt(rec) for rec in miss]
    if not RE_SRT.match(rec_srt) or any(a and a != rec_srt for a in arm):
        old = ' '.join(sorted({str(row.get('pin_srt')) for _, row in lst if row.get('pin_srt')}))
        return old or NA('no pin_srt in the score rows'), 'score rows (srt_recomputed %s, the draws own srt %s, not used)' % (
            rec_srt, ' '.join(sorted({a or 'absent' for a in arm})))
    return ' '.join(sorted(have | {rec_srt})), ('srt_recomputed of the pin tree for %d of %d draws whose score row has no '
                                                'pin_srt, their own arm.txt or launch_record.json srt equal in %d, '
                                                'absent in %d' % (len(miss), len(lst), sum(a == rec_srt for a in arm),
                                                                  sum(not a for a in arm)))


def setup_rows(index, R=C.R):
    commit, dist = sglang_base(R)
    gdoc = gpu_doc_line(R)
    groups = collections.defaultdict(list)
    recs = counted(index) + [r for p in nf_pairs(index).values() for r in (p['M'], p['C0'])]
    for rec in recs:
        build, row = rec_build(rec)
        arm = rec['arm'] if rec.get('case') != 'no-fault' else rec['arm'] + ' no-fault'
        groups[(rec['model_code'], arm, build, rec.get('context') or '', rec.get('hold') or '14')].append((rec, row))
    rows, values = [], []
    for (code, arm, build, ctx, hold), lst in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        lst.sort(key=lambda t: C.chrono_key(t[0]))
        tree = next((row.get('tree') for _, row in lst if isinstance(row.get('tree'), str)
                     and not row['tree'].startswith('not in')), None) or next((
            Path(a['pin']).parent.name for a in (arm_txt(rec) for rec, _ in lst) if a.get('pin')), None) or next((
            t for t in (draw_pin_tree(rec) for rec, _ in lst) if t), None)
        first, logs, parsed = None, [], []
        for rec, row in lst:
            logs = draw_logs(rec, row)
            if logs:
                first = rec
                parsed = [cached('log_' + rec['draw_id'] + '_' + hashlib.sha1(str(p).encode()).hexdigest()[:10], fkey([p]), lambda p=p: parse_log(p))
                          for p in logs]
                break
        parsed = [x for x in parsed if x]
        main = next((x for x in parsed if x['args']), None)
        agree, differ = 0, []
        for rec, row in lst:
            ls = draw_logs(rec, row)
            a = cached('arg_' + rec['draw_id'], fkey(ls[:1]), lambda ls=ls: parse_log(ls[0], full=False)) if ls else None
            if a and a['args'] and main and a['args'] == main['args']:
                agree += 1
            elif a and a['args'] and main:
                differ.append('%s (%s)' % (rec['draw_id'], ', '.join('%s %s' % (k, v) for k, v in sorted(
                    a['args'].items()) if main['args'].get(k) != v)))
            else:
                differ.append('%s (no server_args line in the draw folder logs)' % rec['draw_id'])
        pi = pin_info(tree) if tree else None
        vps = setup_pin_srt(lst, pi)
        arg = (main or {}).get('args') or {}
        g = lambda k: (NA('not in the server_args line') if arg.get(k) is None else  # noqa: E731
                       'None (the server_args value, not a gap)' if arg[k] == 'None' else arg[k])
        via = collections.Counter()
        net = collections.Counter()
        for x in parsed:
            via.update(x['via'])
            net.update(x['network'])
        mem_tot = sorted({int(v['cuda_total_bytes']) for x in parsed for v in x['e39_mem'].values()
                          if v.get('cuda_total_bytes', '').isdigit()})
        r = dict(family=FAMILY.get(code, code), model_code=code, arm=arm, context=ctx, hold=hold, build=build, tree=tree or NA('no tree in the '
                 'score rows'), draws=' '.join(a['draw_id'] for a, _ in lst), first_draw=(first or {}).get('draw_id') or
                 NA('no server log found for any draw of the group'),
                 logs=' '.join(rel(x['log']) for x in parsed) or NA('no server log'),
                 chunked_prefill_size=g('chunked_prefill_size'),
                 radix_cache=('on' if arg.get('disable_radix_cache') == 'False' else 'off') if arg.get(
                     'disable_radix_cache') else NA('not in the server_args line'),
                 cuda_graphs=('on' if arg.get('disable_cuda_graph') == 'False' else 'off') if arg.get(
                     'disable_cuda_graph') else NA('not in the server_args line'),
                 cuda_graph_max_bs=g('cuda_graph_max_bs'),
                 overlap_schedule=('on' if arg.get('disable_overlap_schedule') == 'False' else 'off') if arg.get(
                     'disable_overlap_schedule') else NA('not in the server_args line'),
                 mixed_chunk=g('enable_mixed_chunk'),
                 parallelism=('TP %s DP %s EP %s dp_attention %s' % (g('tp_size'), g('dp_size'), g('ep_size'),
                                                                    g('enable_dp_attention'))) if arg else
                 NA('no server_args line'),
                 kv_cache_dtype=g('kv_cache_dtype'), page_size=g('page_size'), max_total_tokens_arg=g('max_total_tokens'),
                 pool_tokens=next((x['pool_tokens'] for x in parsed if x['pool_tokens']), None) or NA(
                     'no max_total_num_tokens or KV Cache allocated line'),
                 mem_fraction_static=g('mem_fraction_static'), attention_backend=g('attention_backend'),
                 moe_runner_backend=g('moe_runner_backend'), hierarchical_cache=g('enable_hierarchical_cache'),
                 hicache_storage_backend=g('hicache_storage_backend'), hicache_write_policy=g('hicache_write_policy'),
                 schedule_policy=g('schedule_policy'), disable_custom_all_reduce=g('disable_custom_all_reduce'),
                 server_args_agree='%d of %d draws carry the same server_args fields' % (agree, len(lst)) + (
                     ' (differ or unread: %s)' % ' '.join(differ) if differ else ''),
                 sglang_base_commit=commit, sglang_dist=dist,
                 pin=pi['pin'] if pi else NA('no tree'), srt_manifest=pi['srt_manifest'] if pi else NA('no tree'),
                 srt_recomputed=pi['srt_recomputed'] if pi else NA('no tree'), pin_chain=pi['chain'] if pi else NA('no tree'),
                 score_pin_srt=' '.join(sorted({str(row.get('pin_srt')) for _, row in lst if row.get('pin_srt')})) or NA(
                     'no pin_srt in the score rows'),
                 gpu=gdoc, gpu_total_bytes=' '.join(str(x) for x in mem_tot) or NA(
                     'no [E39_MEM] cuda_total_bytes line in these logs (an unprotected server)'),
                 nccl_version=next((x['nccl_version'] for x in parsed if x['nccl_version']), None) or NA(
                     'no NCCL version line'),
                 nccl_transport=' '.join('%s x%d' % kv for kv in sorted(via.items())) or NA('no via line'),
                 nccl_network=' '.join('%s x%d' % kv for kv in sorted(net.items())) or NA('no Using network line'),
                 value_pin_srt=vps[0], value_pin_srt_rule=vps[1])
        rows.append(r)
        k = 'h14.setup.%s.%s.%s.%s.hold%s' % (code, arm.replace(' ', '_'), build, ctx, hold.replace(' ', '_'))
        for f in ('chunked_prefill_size', 'radix_cache', 'cuda_graphs', 'overlap_schedule', 'parallelism',
                  'kv_cache_dtype', 'pool_tokens', 'srt_recomputed', 'nccl_version', 'nccl_transport'):
            values.append(C.value(k + '.' + f, r[f], '', [a for a, _ in lst], r['logs'] if f not in (
                'srt_recomputed',) else (pi or {}).get('manifest') or NA('no pin tree found for the group'), 'server_args line of the first draw with a log'
                if f not in ('srt_recomputed', 'pool_tokens', 'nccl_version', 'nccl_transport') else
                {'srt_recomputed': 'the srt hash rule over <pin>/sglang/srt',
                 'pool_tokens': 'max_total_num_tokens line or KV Cache allocated #tokens',
                 'nccl_version': 'NCCL INFO NCCL version line',
                 'nccl_transport': 'count of the NCCL via lines over the logs of the first draw'}[f],
                r['server_args_agree'], build=build, pin_srt=r['value_pin_srt'], hold=hold))
    wrows = []
    for rec in sorted(counted(index), key=lambda x: (x['cell_key'], x['context'], x['case'], x['arm'], C.chrono_key(x))):
        build, row = rec_build(rec)
        w = workload(rec)
        r = dict(draw_id=rec['draw_id'], hold=rec.get('hold'), model=rec.get('model'), dataset=rec.get('dataset'),
                 load=rec.get('load'), cell=rec['cell_key'], context=rec['context'], case=rec['case'], arm=rec['arm'],
                 build=build)
        if w:
            r.update({k: rnd(v) if num(v) else (v if v is not None else NA('not in the ledger')) for k, v in w.items()})
        else:
            r.update({k: NA('no agentx_run ledger in the draw folder') for k in (
                'ledger', 'requests', 'sessions', 'busy_ranks', 'prompt_len_p50', 'prompt_len_max', 'items')})
        wrows.append(r)
        k = 'h14.workload.%s.%s.%s.%s.%s' % (rec['cell_key'], rec['context'], rec['case'], rec['arm'], rec['draw_id'])
        for f in ('sessions', 'requests', 'prompt_len_p50', 'prompt_len_max', 'busy_ranks', 'items'):
            values.append(C.value(k + '.' + f, r[f], 'tokens' if f.startswith('prompt') else '', rec,
                                  r.get('ledger', ''), 'start events of the agentx_run ledger: ' + {
                                      'sessions': 'distinct (dp_rank, session_index, trace_id)', 'requests': 'count',
                                      'prompt_len_p50': 'median prompt_len', 'prompt_len_max': 'max prompt_len',
                                      'busy_ranks': 'distinct dp_rank (the load level as busy ranks)',
                                      'items': 'distinct item or trace_id (dataset items used)'}[f], build=build))
    return rows, wrows, values


# ---------------------------------------------------------------- module contract

ANNOT = ('note', 'label')  # annotation fields: an empty one reads 'none', never a blank


def fill(r, cols=None):
    """No blank cell: a column the row kind lacks names that, an empty annotation reads 'none', any other empty
    field reads NA with the field name (fill_count counts these, so a build prints them)."""
    for c in cols or list(r):
        v = r.get(c, NA('not a field of this row kind'))
        if v is None or v == '':
            v = 'none' if c in ANNOT else NA('the module computed no value for %s' % c)
            if c not in ANNOT:
                FILLED.append(c)
        r[c] = v
    return r


FILLED = []


def table(rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    return {'columns': cols, 'rows': [fill(r, cols) for r in rows]}


POOL_Q = ('output_tok_per_s_ratio', 'requests_per_s_ratio', 'tpot_p50_ratio', 'tpot_p99_ratio', 'ttft_p50_ratio',
          'ttft_p99_ratio')  # the nf_pair_h11.py ratios of each pair row
H13_COST = C.R / 'results/e39_h13_cost.csv'
H13_IDX = C.W / 'index.json'


def nf_tries(index):
    """{(stem, build): {pair name: {'M': rec, 'C0': rec}}}."""
    by = collections.defaultdict(dict)
    for r in index:
        if r.get('record') != 'draw' or r.get('case') != 'no-fault' or r.get('arm_token') not in ('NFM', 'NFC0'):
            continue
        name = pair_name(r['queue'])
        stem = re.sub(r'-r\d+$', '', name)
        f = stem.split('.')
        if len(f) == 4 and f[1].startswith('AX1M') and f[3].endswith('H14'):
            by[(stem, r.get('build'))].setdefault(name, {})['M' if r['arm_token'] == 'NFM' else 'C0'] = r
    return by


def pooled_rows(index, crow, h13_cost=H13_COST, pairs=PAIRS, h13_idx=H13_IDX):
    by_pair = collections.defaultdict(list)
    for r in crow:
        by_pair[r['pair']].append(r)
    h13 = []
    if Path(h13_cost).is_file():
        with open(h13_cost, newline='') as f:
            h13 = list(csv.DictReader(f))
    h13r = {x['draw_id']: x for x in (C.read_json(h13_idx) or {}).get('records', []) if x.get('draw_id')}
    rows, vals = [], []
    for (stem, build), tries in sorted(nf_tries(index).items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        seq = sorted(tries.items(), key=lambda kv: C.chrono_key(kv[1].get('M') or kv[1].get('C0')))
        counted, told = [], []
        for name, s in seq:
            ids = ' and '.join(str((s.get(a) or {}).get('draw_id', 'no %s draw' % a)) for a in ('M', 'C0'))
            pr = by_pair.get(name) or []
            h11 = C.read_json(Path(pairs) / name / 'receipt.json') if pr else None
            st = [(s.get(a) or {}).get('status', 'absent') for a in ('M', 'C0')]
            if st != ['counted', 'counted'] or not pr:
                why = 'index status M %s, C0 %s' % tuple(st)
            elif pr[0].get('evidence_class') != 'counted':
                why = '%s' % str(pr[0].get('evidence_class_note')).split('. Gate P')[0]
            elif (h11 or {}).get('valid') is not True:
                why = 'receipt.json valid %s' % (h11 or {}).get('valid')
            else:
                why = None
            if why:
                told.append('%s (%s) left out: %s' % (name, ids, why))
            elif len(counted) < 5:
                counted.append((name, s, pr))
                told.append('%s (%s) counted' % (name, ids))
            else:
                told.append('%s (%s) extra, not counted (the five-draw cap)' % (name, ids))
        recs = [s[a] for _, s, _ in counted for a in ('M', 'C0')]
        one = (counted[0][2][0] if counted else (by_pair.get(seq[0][0]) or [{}])[0]) if seq else {}
        rec0 = seq[0][1].get('M') or seq[0][1].get('C0')
        stem13 = stem[:-3] + 'H13'
        x13 = [x for x in h13 if x.get('pair') == stem13 and x.get('variant') == 'full' and x.get('build') == build]
        beside = ('The main-campaign pair %s (%s and %s, %s) is printed beside as %s.hold13 rows, never pooled' % (
            stem13, x13[0]['m_draw'], x13[0]['c0_draw'], rel(h13_cost), stem) if x13 else
            'No main-campaign pair of this cell and build in %s' % rel(h13_cost))
        base = dict(family=FAMILY.get(rec0.get('model_code'), rec0.get('model_code')), model_code=rec0.get('model_code'),
                    pair=stem + '.pooled', variant='pooled',
                    m_draw=' '.join(s['M']['draw_id'] for _, s, _ in counted) or NA('no counted try'),
                    c0_draw=' '.join(s['C0']['draw_id'] for _, s, _ in counted) or NA('no counted try'), build=build,
                    frozen_marker=one.get('frozen_marker', NA('no pair row')),
                    evidence_class='counted' if counted else 'not counted',
                    evidence_class_note='the median and the range (min to max) of the counted follow-up tries '
                    'of build %s, each try also its own pair rows. Tries in time order: %s. Of these %d counted. %s' % (
                        build, ', '.join(told), len(counted), beside),
                    m_config_of_record=one.get('m_config_of_record', NA('no pair row')),
                    m_config_of_record_note=one.get('m_config_of_record_note', ''))
        src = ' '.join(rel(Path(pairs) / n / 'receipt.json') for n, _, _ in counted) or NA('no counted try')
        for q in POOL_Q:
            pts = [(n, r['value']) for n, _, pr in counted for r in pr if r.get('quantity') == q and num(r.get('value'))]
            miss = [n for n, _, pr in counted if not any(r.get('quantity') == q and num(r.get('value')) for r in pr)]
            v = [p[1] for p in pts]
            note = 'n %d of %d counted tries%s, values in time order %s' % (
                len(v), len(counted), (', no value in ' + ' and '.join(miss)) if miss else '',
                ' '.join('%s=%s' % p for p in pts) or 'none')
            basis = ('over the counted follow-up tries of build %s, each the %s of its own pair row (nf_pair_h11.py '
                     'receipt), the first five valid tries in time order' % (build, q))
            na = NA('no counted follow-up try of build %s holds %s' % (build, q))
            for suf, val, unit, how in (('median', statistics.median(v) if v else na, 'ratio', 'the median'),
                                        ('min', min(v) if v else na, 'ratio', 'the minimum'),
                                        ('max', max(v) if v else na, 'ratio', 'the maximum'),
                                        ('n', len(v), 'tries', 'the count of tries with a value')):
                r = dict(base, quantity='%s_%s' % (q, suf), value=rnd(val, 6) if num(val) else val, unit=unit, source=src,
                         basis=how + ' ' + basis, note=note)
                rows.append(r)
                vals.append(C.value('h14.cost.%s.pooled.%s_%s' % (stem, q, suf), r['value'], unit, recs, src, r['basis'],
                                    note, build=build, hold='14'))
            for x in x13:
                if x.get('quantity') != q:
                    continue
                try:
                    v13 = float(x['value'])
                except ValueError:
                    v13 = x['value']
                r13 = [h13r.get(x['m_draw']) or {'draw_id': x['m_draw']}, h13r.get(x['c0_draw']) or {'draw_id': x['c0_draw']}]
                r = dict(base, pair=stem + '.hold13', variant='main-campaign pair beside, not pooled',
                         m_draw=x['m_draw'], c0_draw=x['c0_draw'], frozen_marker=x.get('frozen_marker', NA('not in the main-campaign table')),
                         evidence_class='main campaign, printed beside, not pooled',
                         evidence_class_note='one main-campaign draw of the same cell and build, the main-campaign package cost table %s pair %s, '
                         'never pooled with the follow-up tries' % (rel(h13_cost), stem13),
                         m_config_of_record=NA('not in the main-campaign table'), m_config_of_record_note='',
                         quantity='%s_hold13' % q, value=v13, unit=x.get('unit', 'ratio'), source=x.get('source'),
                         basis='the main-campaign package cost table row %s %s: %s' % (stem13, q, x.get('basis')), note=x.get('note', ''))
                rows.append(r)
                vals.append(C.value('h14.cost.%s.hold13.%s' % (stem, q), r['value'], r['unit'], r13, r['source'], r['basis'],
                                    r['note'], build=build, hold='13 reused'))
    return rows, vals


def build(index, run=True):
    crow, cval, cnotes = cost_rows(index, run=run)
    prow, pval = pooled_rows(index, crow)
    crow, cval = crow + prow, cval + pval
    srow, sval = standby_rows(index)
    urow, wrow, uval = setup_rows(index)
    vals = [fill(v, [c for c in v if c != 'unit']) for v in cval + sval + uval]  # an empty unit is a plain count
    keys = collections.Counter(v['key'] for v in vals)
    tabs = {'e39_h14_cost.csv': table(crow), 'e39_h14_standby.csv': table(srow), 'e39_h14_setup.csv': table(urow),
            'e39_h14_setup_workload.csv': table(wrow)}
    cnotes += ['repeated value key %s x%d' % kv for kv in keys.items() if kv[1] > 1]
    cnotes += ['%d fields had no value and read NA (fields: %s)' % (len(FILLED), ' '.join(sorted(set(FILLED))))] if FILLED else []
    return {'tables': tabs, 'values': vals, 'notes': cnotes}


def write_csv(path, t):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=t['columns'], extrasaction='ignore')
        w.writeheader()
        for r in t['rows']:
            w.writerow({k: r.get(k, NA('not a field of this row kind')) for k in t['columns']})


def setup_md(out):
    lines = ['# Main-campaign evaluation setup (item 10)', '',
             'Generated %s by PKG/pkg/cost.py from the server logs, pins, cell ledgers and score rows named in each row.'
             % C.now_et(), '']
    for name in ('e39_h14_setup.csv', 'e39_h14_setup_workload.csv'):
        t = out['tables'][name]
        cols = t['columns']
        lines += ['## ' + name, '', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        for r in t['rows']:
            lines.append('| ' + ' | '.join(str(r.get(c, '')).replace('|', '/') for c in cols) + ' |')
        lines.append('')
    return '\n'.join(lines) + '\n'


def selfcheck():
    import tempfile
    tmp = Path(tempfile.mkdtemp(dir=str(C.W / 'out')))
    log = tmp / 'x.log'
    log.write_text(
        "[2026-10-25 14:58:00] server_args=ServerArgs(model_path='m', kv_cache_dtype='fp8_e4m3', max_total_tokens=1048576,"
        " chunked_prefill_size=2048, page_size=256, disable_radix_cache=False, disable_overlap_schedule=False, tp_size=4,"
        " dp_size=4, x=Inner(dp_size=1), enable_dp_attention=True, disable_cuda_graph=False, ep_size=4)\n"
        "[2026-10-25 14:59:00 DP0 TP0 EP0] max_total_num_tokens=1048576, chunked_prefill_size=2048\n"
        "node01:1:1 [0] NCCL INFO NCCL version 2.30.4+cuda12.9\n"
        "node01:1:1 [0] NCCL INFO Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM\n"
        "node01:1:1 [0] NCCL INFO Channel 01/0 : 0[0] -> 4[0] [send] via NET/Libfabric/0\n"
        "node01:1:1 [0] NCCL INFO Using network Libfabric\n"
        "[2026-10-25 15:01:13 DP1 TP1 EP1] [E39_MEM] phase=armed role=active rank=1 kv_tokens=1048576 "
        "kv_protected_bytes=7786101056 digest_step_plan_bytes=20 digest_ref_plan_bytes=5 cuda_total_bytes=102087458816\n")
    p = parse_log(log)
    assert p['args']['dp_size'] == '4' and p['args']['kv_cache_dtype'] == 'fp8_e4m3', p['args']
    assert p['args']['disable_radix_cache'] == 'False' and p['args']['cuda_graph_max_bs'] is None
    assert p['pool_tokens'] == 1048576 and p['nccl_version'] == '2.30.4+cuda12.9'
    assert p['via'] == {'P2P/CUMEM': 1, 'NET/Libfabric': 1} and p['network'] == {'Libfabric': 1}, p
    assert p['e39_mem']['active:1']['digest_step_plan_bytes'] == '20'
    assert parse_log(log, full=False)['pool_tokens'] is None
    assert pair_name('FL.AX1MH.NFM.F13CH13-s1.q') == pair_name('FL.AX1MH.NFC0.F13CH13-s1.q') == 'FL.AX1MH.NF.F13CH13'
    assert pair_name('Q30.AX1MONE.P3C0A.H13-s1.q') == 'Q30.AX1MONE.P3C0.H13'
    idx = [{'record': 'draw', 'case': 'no-fault', 'status': 'counted', 'arm_token': t, 'queue': q, 'model_code': 'Q30',
            'draw_id': t} for t, q in (('NFM', 'Q30.AX1MONE.NFM.D13CH13-s1.q'), ('NFC0', 'Q30.AX1MONE.NFC0.D13CH13-s1.q'),
                                       ('P3C0A', 'Q30.AX1MONE.P3C0A.H13-s1.q'))]
    pr = nf_pairs(idx)
    assert list(pr) == ['Q30.AX1MONE.NF.D13CH13'] and pr['Q30.AX1MONE.NF.D13CH13']['family'] == 'dense', pr
    assert pair_name('FL.AX1MH.NFC0.F13KH14-s1-r2.q') == 'FL.AX1MH.NF.F13KH14-r2' != pair_name('FL.AX1MH.NFM.F13KH14-s1.q')
    idx = [{'record': 'draw', 'case': 'no-fault', 'status': 'counted', 'arm_token': t, 'queue': q, 'model_code': 'FL',
            'draw_id': d} for t, q, d in (('NFM', 'FL.AX1MH.NFM.F13KH14-s1.q', 'M_01'),
                                          ('NFC0', 'FL.AX1MH.NFC0.F13KH14-s1.q', 'C0_01'),
                                          ('NFC0', 'FL.AX1MH.NFC0.F13KH14-s1-r2.q', 'C0_02'))]
    for order in (idx, idx[::-1]):
        pr = {n: (p['M']['draw_id'], p['C0']['draw_id']) for n, p in nf_pairs(order).items()}
        assert pr == {'FL.AX1MH.NF.F13KH14': ('M_01', 'C0_01')}, pr
    pr = nf_pairs(idx + [dict(idx[0], queue='FL.AX1MH.NFM.F13KH14-s1-r2.q', draw_id='M_02')])
    assert {n: (p['M']['draw_id'], p['C0']['draw_id']) for n, p in pr.items()} == {
        'FL.AX1MH.NF.F13KH14': ('M_01', 'C0_01'), 'FL.AX1MH.NF.F13KH14-r2': ('M_02', 'C0_02')}, pr
    rp = tmp / 'r5'
    (rp / 'logs/E39/h14/gates').mkdir(parents=True)
    (rp / 'logs/E39/h14/gates/nf.v9c2.receipt').write_text('x\n')
    (rp / 'config').mkdir()
    (rp / 'config/a_v9c1_dram.json').write_text('{}')
    pc = {}
    for s in ('M', 'C0'):
        (rp / ('c%s.json' % s)).write_text(json.dumps({'evidence_class': 'DEV', 'm_config_of_record': 'config/a_v9r15_dram.json'}))
        pc[s] = {'row': 'D Q c%s.json 1 off' % s, 'status': 'counted'}
    lab = cell_labels(rp, pc, 'v9c1')
    assert lab['evidence_class'] == 'counted' and 'relabelled from DEV' in lab['evidence_class_note'], lab
    assert lab['m_config_of_record'] == 'config/a_v9c1_dram.json' and 'config/a_v9r15_dram.json' in lab['m_config_of_record_note'], lab
    assert cell_labels(rp, pc, 'v9c3')['m_config_of_record'].startswith('NA ('), cell_labels(rp, pc, 'v9c3')
    assert cell_labels(rp, pc, 'v9r15')['m_config_of_record'] == 'config/a_v9r15_dram.json'
    pc['C0']['status'] = 'invalid'
    assert cell_labels(rp, pc, 'v9c1')['evidence_class'] == 'DEV'  # only a counted pair is relabelled
    lb = off_frozen_label(rp, {'variant': 'full'}, 'v9c2')
    assert 'gate P pair of v9c2' in lb and 'nf.v9c2.receipt' in lb, lb
    assert 'spread' in off_frozen_label(rp, {'variant': 'spread'}, 'v9c2')
    # srt rule against its shell form on a two-file tree
    t = tmp / 'pin/python/sglang/srt'
    (t / 'b').mkdir(parents=True)
    (t / 'a.py').write_text('x = 1\n')
    (t / 'b/c.py').write_text('y = 2\n')
    sh = subprocess.run("cd %s && find . -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16"
                        % t, shell=True, capture_output=True, text=True).stdout.strip()
    assert srt_hash(tmp / 'pin/python') == sh, (srt_hash(tmp / 'pin/python'), sh)
    # standby of a synthetic RB and B4F draw
    dd = tmp / 'repo'
    for n, pl, files in (('rb', {'receiver_form': 'rb', 'reserved_nodes': 1, 'serving_nodes': 1}, {}),
                         ('b4f', {'receiver_form': 'own', 'receiver_host': 'h2', 'reserved_nodes': 2, 'serving_nodes': 2},
                          {'restart_serving.json': {'live_stop_to_first_s': 368.4, 'client_host': 'login'}})):
        d = dd / ('draw_' + n)
        d.mkdir(parents=True)
        (d / 'placement.json').write_text(json.dumps(pl))
        (d / 'topology.json').write_text(json.dumps({'instances': [{'name': 'X', 'span': [{'gpus': [0, 1, 2, 3]}]}]}))
        (d / 'summary.json').write_text(json.dumps({'metrics': {'server_stop_to_first_s': 370.8 if n == 'rb' else 10.2}}))
        for k, v in files.items():
            (d / k).write_text(json.dumps(v))
    # a Mendset mixed drill whose score row has no resume_rule (the anchors' resume interval, not a first token)
    (dd / 'drill_mx').mkdir()
    ph = {'detect': 1.0, 'quiesce': 1.0, 'repair': 1.0, 'rebuild': 1.0, 'check': 0.5, 'recapture': 2.0, 'resume': 300.0}
    (tmp / 'score.json').write_text(json.dumps({'rows': [{'draw_id': 'Dmx', 'phases': ph, 'resume_rule': None,
                                                          'stop_clock': 'death clock'}]}))
    old = C.R
    C.R = dd
    try:
        idx = [{'record': 'draw', 'status': 'counted', 'arm': a, 'case': 'standard', 'cell_key': 'FL.AX.H',
                'context': '1M', 'draw_id': 'D' + n, 'draw_dir': 'draw_' + n, 'hold': '14', 'model_code': 'FL',
                'start_et': '2026-10-25 1%d:00:00 EDT' % i} for i, (a, n) in enumerate((('RB', 'rb'), ('B4F', 'b4f')))]
        idx.append(dict(idx[0], arm='Mendset', case='mixed', draw_id='Dmx', draw_dir='drill_mx',
                        score={'path': str(tmp / 'score.json')}))
        idx.append({'record': 'gap', 'cell_key': 'Q30.LB.ONE', 'context': '1M', 'case': 'mixed', 'arm': 'RB',
                    'hold': '14', 'status_reason': 'why gap', 'source': 'queue state: q pending'})
        rows, vals = standby_rows(idx)
        # setup pin_srt: srt_recomputed fills a score row without one, the draw's own srt blocks it on disagreement
        (dd / 'draw_rb/arm').mkdir()
        (dd / 'draw_rb/arm/arm.txt').write_text('srt=aaaaaaaaaaaaaaaa\n')
        miss = {'pin_srt': 'not in log (draw.json srt)'}
        lst = [(idx[0], miss), (idx[1], {'pin_srt': 'bbbbbbbbbbbbbbbb'})]
        assert setup_pin_srt(lst[1:], None) == ('bbbbbbbbbbbbbbbb', 'pin_srt of the score rows')
        ps, rule = setup_pin_srt(lst, {'srt_recomputed': 'aaaaaaaaaaaaaaaa'})
        assert ps == 'aaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbb' and 'equal in 1, absent in 0' in rule, (ps, rule)
        assert setup_pin_srt(lst[:1], {'srt_recomputed': 'cccccccccccccccc'})[0] == miss['pin_srt']
        assert setup_pin_srt([(idx[1], miss)], {'srt_recomputed': 'cccccccccccccccc'})[0] == 'cccccccccccccccc'
        assert setup_pin_srt([(idx[1], miss)], {'srt_recomputed': NA('x')})[0] == miss['pin_srt']
        (dd / 'draw_b4f/launch_record.json').write_text(json.dumps({'srt': 'dddddddddddddddd', 'launch_env': {
            'PYTHONPATH': '/builds/sglang-up-vX-fs1/python', 'NCCL_DEBUG': 'INFO'}}))
        assert draw_pin_tree(idx[1]) == 'sglang-up-vX-fs1' and draw_pin_tree(idx[0]) is None
        assert setup_pin_srt([(idx[1], miss)], {'srt_recomputed': 'dddddddddddddddd'})[0] == 'dddddddddddddddd'
        assert setup_pin_srt([(idx[1], miss)], {'srt_recomputed': 'cccccccccccccccc'})[0] == miss['pin_srt']
    finally:
        C.R = old
    rb, bf, mx = rows[:3]
    assert rb['standby_gpus'] == 0 and rb['capacity_missing_s'] == 370.8, rb
    assert bf['standby_gpus'] == 4 and bf['capacity_missing_s'] == 368.4 and bf['stop_to_first_rerouted_token_s'] == 10.2
    assert bf['stop_to_first_token_client_s'] == 10.2 and bf['stop_to_first_resumed_token_scorer_s'].startswith('NA (')
    assert mx['capacity_missing_s'] == 6.5 and 'no resume_rule' in mx['stop_to_first_resumed_token_scorer_s'], mx
    assert mx['stop_to_first_token_client_s'].startswith('NA (') and mx['standby_gpus'].startswith('NA ('), mx
    assert 'stop_to_first_resumed_token_s' not in mx and 'resume_rule' not in mx['clock'], mx
    # 32 table rows x 5 arms: every case is a row, the 3 drawn ones as draws, the rest as NA with the index reason
    assert len(rows) == len(C.TABLE_ROWS) * len(C.ARMS) == 160, len(rows)
    assert len({(r['cell'], r['context'], r['case'], r['arm']) for r in rows}) == 160
    gp = next(r for r in rows if (r['cell'], r['context'], r['case'], r['arm']) == ('Q30.LB.ONE', '1M', 'mixed', 'RB'))
    assert gp['capacity_missing_s'] == NA('why gap') and gp['standby_source'] == 'queue state: q pending', gp
    assert gp['draw_id'] == 'none' and gp['hold'] == '14' and gp['clock'] == NA('why gap'), gp
    gv = next(v for v in vals if v['key'] == 'h14.standby.Q30.LB.ONE.1M.mixed.RB.capacity_missing_s')
    assert (gv['draw_id'], gv['build'], gv['hold'], gv['note']) == ('none', 'none', '14', 'why gap'), gv
    assert any(v['key'] == 'h14.standby.FL.AX.H.1M.standard.RB.capacity_missing_s' and v['value'] == 370.8 for v in vals)
    assert len([v for v in vals if v['key'].count('.') == 8]) == 160  # one per-case capacity value per case
    for v in vals:
        assert v['draw_id'] and not C.check_text(json.dumps(v)), v
    t = table([{'a': 1, 'note': ''}, {'b': None, 'label': ''}])
    assert t['rows'] == [{'a': 1, 'note': 'none', 'b': NA('not a field of this row kind'), 'label': NA(
        'not a field of this row kind')}, {'b': NA('the module computed no value for b'), 'label': 'none',
                                           'a': NA('not a field of this row kind'), 'note': NA('not a field of this row kind')}], t
    FILLED.clear()
    import tempfile as _tf
    import shutil
    td = Path(_tf.mkdtemp(dir=str(C.W / 'out')))
    ix, cr = [], []
    for k in range(1, 8):
        nm = 'Q30.AX1MONE.NF.D13KH14' + ('-r%d' % k if k > 1 else '')
        for t, a in (('NFM', 'M'), ('NFC0', 'C0')):
            ix.append({'record': 'draw', 'case': 'no-fault', 'arm_token': t, 'model_code': 'Q30', 'build': 'b1',
                       'status': 'invalid' if (k, a) == (2, 'M') else 'counted', 'start_et': '2026-10-27 0%d:00' % k,
                       'queue': 'Q30.AX1MONE.%s.D13KH14-s1%s.q' % (t, '-r%d' % k if k > 1 else ''), 'draw_id': '%s_%02d' % (a, k)})
        if k == 2:
            continue
        (td / nm).mkdir()
        (td / nm / 'receipt.json').write_text(json.dumps({'valid': k != 4}))
        for q, v in (('output_tok_per_s_ratio', 0.8 + k / 100), ('tpot_p50_ratio', 1.2)):
            cr.append({'pair': nm, 'quantity': q, 'value': v, 'evidence_class': 'not counted' if k == 3 else 'counted',
                       'evidence_class_note': 'not counted: no valid gate receipt marker x. Gate P y', 'frozen_marker': 'fm'})
    ix.append(dict(ix[0], queue='Q30.LB1MONE.NFM.D13CH14-s1.q', draw_id='LB'))  # LongBench: not an AgentX 1M cell
    h13c = td / 'h13.csv'
    with open(h13c, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['pair', 'variant', 'build', 'm_draw', 'c0_draw', 'quantity', 'value', 'unit', 'source', 'basis'])
        w.writeheader()
        w.writerow(dict(pair='Q30.AX1MONE.NF.D13KH13', variant='full', build='b1', m_draw='H13M', c0_draw='H13C',
                        quantity='output_tok_per_s_ratio', value='0.889', unit='ratio', source='s13', basis='b13'))
        w.writerow(dict(pair='Q30.AX1MONE.NF.D13KH13', variant='full', build='b2', m_draw='X', c0_draw='Y',
                        quantity='output_tok_per_s_ratio', value='0.5', unit='ratio', source='s', basis='b'))
    pr, pv = pooled_rows(ix, cr, h13_cost=h13c, pairs=td, h13_idx=td / 'none.json')
    g = {r['quantity']: r for r in pr if r['pair'] == 'Q30.AX1MONE.NF.D13KH14.pooled'}
    # tries 1, 5, 6, 7 count (2 invalid M, 3 not counted, 4 receipt not valid), then the cap has room for all four
    assert g['output_tok_per_s_ratio_n']['value'] == 4 and g['output_tok_per_s_ratio_median']['value'] == 0.855, g
    assert g['output_tok_per_s_ratio_min']['value'] == 0.81 and g['output_tok_per_s_ratio_max']['value'] == 0.87, g
    assert g['output_tok_per_s_ratio_n']['m_draw'] == 'M_01 M_05 M_06 M_07', g
    en = g['tpot_p50_ratio_median']['evidence_class_note']
    assert 'Q30.AX1MONE.NF.D13KH14-r2 (M_02 and C0_02) left out: index status M invalid, C0 counted' in en, en
    assert 'D13KH14-r3 (M_03 and C0_03) left out: not counted: no valid gate receipt marker x,' in en, en
    assert 'D13KH14-r4 (M_04 and C0_04) left out: receipt.json valid False' in en and 'Of these 4 counted' in en, en
    h = [r for r in pr if r['pair'] == 'Q30.AX1MONE.NF.D13KH14.hold13']
    assert len(h) == 1 and h[0]['value'] == 0.889 and h[0]['m_draw'] == 'H13M' and h[0]['evidence_class'].startswith('main campaign'), h
    assert not any('LB1MONE' in r['pair'] for r in pr) and len(pr) == 4 * len(POOL_Q) + 1, len(pr)
    assert len({v['key'] for v in pv}) == len(pv) and all(not C.check_text(json.dumps(v)) for v in pv)
    assert [v['hold'] for v in pv if '.hold13.' in v['key']] == ['13 reused'] and not C.check_text(json.dumps(pr))
    # the five-draw cap: three more valid tries, the first five valid in time order count, the rest are extra
    for k in (8, 9, 10):
        nm = 'Q30.AX1MONE.NF.D13KH14-r%d' % k
        for t, a in (('NFM', 'M'), ('NFC0', 'C0')):
            ix.append(dict(ix[0], arm_token=t, status='counted', start_et='2026-10-27 %02d:00' % k,
                           queue='Q30.AX1MONE.%s.D13KH14-s1-r%d.q' % (t, k), draw_id='%s_%02d' % (a, k)))
        (td / nm).mkdir()
        (td / nm / 'receipt.json').write_text(json.dumps({'valid': True}))
        cr.append(dict(cr[0], pair=nm, value=0.9 + k / 100))
    pr, pv = pooled_rows(ix, cr, h13_cost=h13c, pairs=td, h13_idx=td / 'none.json')
    g = {r['quantity']: r for r in pr if r['pair'] == 'Q30.AX1MONE.NF.D13KH14.pooled'}
    assert g['output_tok_per_s_ratio_n']['value'] == 5 and g['output_tok_per_s_ratio_max']['value'] == 0.98, g
    assert g['output_tok_per_s_ratio_n']['m_draw'] == 'M_01 M_05 M_06 M_07 M_08', g
    en = g['output_tok_per_s_ratio_n']['evidence_class_note']
    assert 'D13KH14-r9 (M_09 and C0_09) extra, not counted (the five-draw cap)' in en and 'r10 (M_10 and C0_10) extra' in en, en
    shutil.rmtree(td)
    assert gpu_doc_line().startswith('GH200:'), gpu_doc_line()
    assert not C.check_text(Path(__file__).read_text())
    import shutil
    shutil.rmtree(tmp)
    print('cost selfcheck ok')


def main(argv):
    if '--selfcheck' in argv:
        selfcheck()
        return 0
    if '--build' in argv:
        import index as I
        idx = I.load(C.R, score=False, write=False)
        out = build(idx)
        res = C.W / 'out/results'
        res.mkdir(parents=True, exist_ok=True)
        text = []
        for name, t in out['tables'].items():
            write_csv(res / name, t)
            text.append((res / name).read_text())
            print('%s: %d rows, %d columns' % (name, len(t['rows']), len(t['columns'])))
        md = setup_md(out)
        (C.W / 'out/setup.md').write_text(md)
        (C.W / 'out/cost_values.json').write_text(json.dumps(out['values'], indent=1, sort_keys=True))
        bad = [n for n, x in (('csv', ''.join(text)), ('setup.md', md), ('values', json.dumps(out['values'])))
               if C.check_text(x)]
        print('values: %d, forbidden characters in: %s' % (len(out['values']), ' '.join(bad) or 'none'))
        for n in out['notes']:
            print('note:', n)
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
