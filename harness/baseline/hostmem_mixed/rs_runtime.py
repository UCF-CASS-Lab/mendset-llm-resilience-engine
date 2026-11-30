#!/usr/bin/env python3
"""RS-only warm reads, receiver readiness and measured resend evidence.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import time

POLICY = 'warm_restart_on_spare'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def same_node(c):
    """RB: reboot and restart, the RS path with the receiver on the active node after a reboot wait."""
    return c.get('rs', {}).get('restart') == 'same_node'


def detect(draw, cell=None, *, observed_ns=None, stop=None):
    d = Path(draw)
    s = read(d / 'target_stop.json') if stop is None else stop
    if s.get('delivered') is not True or s.get('state_observed') is not True:
        raise ValueError('RS detection requires a delivered and state_observed stop')
    if s['login_host'] != socket.gethostname().split('.')[0]:
        raise ValueError('RS detection must share the stop and client clock')
    if type(observed_ns) is not int or not s['login_t_return_ns'] <= observed_ns <= time.time_ns():
        raise ValueError('RS detection requires a same-clock observation stamp after stop return')
    record = {'stop_send_ns': s['login_t_send_ns'], 'detected_ns': observed_ns,
              'login_host': s['login_host'], 'accepted': False,
              'rule': 'resident client observed delivered and state_observed target_stop.json'}
    if cell is not None:
        registered = (cell if isinstance(cell, dict) else read(cell)).get('rs', {})
        if 'client_capacity_file' in registered:
            bound = registered.get('detection_max_s')
            if type(bound) not in (int, float) or not 0 < bound <= 5:
                raise ValueError('RS3 requires a registered detection bound at most five seconds')
            lag = (record['detected_ns'] - s['login_t_return_ns']) / 1e9
            record.update(visibility_lag_s=lag, detection_max_s=bound,
                          within_bound=0 <= lag <= bound)
            if not record['within_bound']:
                write(d / 'rs_detected.json', record)
                raise ValueError('RS3 stop visibility exceeded its registered bound')
    record['accepted'] = True
    write(d / 'rs_detected.json', record)
    return record


def receiver_form(c):
    return 'rb' if same_node(c) else 'own'


def validate_cell(c):
    r = c.get('rs', {})
    if r.get('restart', 'spare') not in ('spare', 'same_node'):
        raise ValueError('RS restart must be spare or same_node')
    wait = r.get('reboot_wait_s')
    if same_node(c):
        if type(wait) is not int or not 0 <= wait <= 600:
            raise ValueError('RB requires an integer reboot_wait_s from 0 to 600')
    elif wait is not None:
        raise ValueError('a reboot wait requires restart same_node')
    if r.get('cache_root') != os.environ['HF_HUB_CACHE']:
        raise ValueError('RS must use the same offline HF cache as the B4 launch')
    for key in ('warm_timeout_s', 'ready_timeout_s'):
        n = r.get(key)
        if type(n) is not int or not 1 <= n <= 3600:
            raise ValueError('RS requires a bounded ' + key)
    # Resolve the exact revision before the draw, never download or pick an
    # arbitrary cached snapshot. The launch still uses the unchanged topology.
    model = c['resolved'].get('model_path', c['resolved']['model'])
    repo = Path(r['cache_root']) / ('models--' + model.replace('/', '--'))
    rev = (repo / 'refs/main').read_text().strip() if not Path(model).is_dir() else None
    expected = Path(model).resolve() if rev is None else (repo / 'snapshots' / rev).resolve()
    if Path(r.get('weight_dir', '')).resolve() != expected or not expected.is_dir():
        raise ValueError('RS weight snapshot differs from the model current offline revision')


def weight_files(directory):
    directory = Path(directory)
    files = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix in ('.safetensors', '.bin', '.pt', '.pth'))
    if not files:
        raise ValueError('no model weight files')
    for index in directory.glob('*.index.json'):
        mapping = read(index).get('weight_map')
        if mapping and any(not (directory / name).is_file() for name in set(mapping.values())):
            raise ValueError('missing indexed weight shard')
    # Symlinked HF snapshots can name the same physical shard more than once.
    return list(dict.fromkeys(p.resolve() for p in files))


def warm(cell, out):
    import b4_cell
    c = b4_cell.load(cell)
    if c['method'] != 'RS':
        raise ValueError('warm reads require method RS')
    begin, mono = time.time_ns(), time.monotonic()
    def expired(*_):
        raise TimeoutError('RS weight read deadline expired')
    old = signal.signal(signal.SIGALRM, expired)
    signal.alarm(c['rs']['warm_timeout_s'])
    records = []
    try:
        for p in weight_files(c['rs']['weight_dir']):
            before = p.stat()
            n = 0
            with p.open('rb') as f:
                while True:
                    block = f.read(8 * 1024 * 1024)
                    if not block:
                        break
                    n += len(block)
            after = p.stat()
            if n != before.st_size or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('weight file changed or short read: ' + str(p))
            records.append({'path': str(p), 'bytes': n, 'mtime_ns': after.st_mtime_ns})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    value = {'schema': 'e39.rs_warm.v1', 'cell_sha256': c['cell_sha256'], 'model': c['resolved']['model'],
             'host': socket.gethostname().split('.')[0], 'weight_dir': c['rs']['weight_dir'],
             'begin_ns': begin, 'end_ns': time.time_ns(), 'elapsed_s': time.monotonic() - mono,
             'files': records, 'bytes': sum(r['bytes'] for r in records), 'complete': True,
             'policy': 'read_every_weight_file_once', 'residency_guaranteed': False}
    write(out, value)
    return value


def process(pidfile):
    pid = int(Path(pidfile).read_text().strip())
    p = Path('/proc') / str(pid)
    ticks = int((p / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    cmd = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
    if 'sglang' not in cmd:
        raise ValueError('receiver pid is not an sglang process')
    boot = int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
    return {'pid': pid, 'starttime_ticks': ticks, 'start_epoch_s': boot + ticks / os.sysconf('SC_CLK_TCK'),
            'host': socket.gethostname().split('.')[0], 'cmdline': cmd, 'observed_ns': time.time_ns(),
            'clock': 'receiver CLOCK_REALTIME via btime and proc start ticks'}


def phases(log):
    patterns = {'weights_loaded': r'Load weight end\.',
                'graphs_captured': r'Capture (?:target decode CUDA|cuda) graph end\.',
                'server_ready': r'The server is fired up and ready to roll!'}
    found = {k: [] for k in patterns}
    for n, line in enumerate(Path(log).read_text(errors='replace').splitlines(), 1):
        for key, pattern in patterns.items():
            if re.search(pattern, line):
                stamp = re.search(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)([^\]]*)\]', line)
                if stamp:
                    found[key].append({'server_local_time': stamp[1], 'rank': stamp[2].strip(),
                                       'source': Path(log).name + ':' + str(n), 'line': line[-500:]})
    if any(not rows for rows in found.values()):
        raise ValueError('receiver log lacks weight, graph or ready phase')
    return found


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def retained_launch(draw, stop_tag, start_tag, lanes):
    """Copy dispatch evidence while it still belongs to this launch."""
    from restart_clock import marker, tag_time
    d, lanes = Path(draw), Path(lanes)
    c, s, p = read(d / 'cell.json'), read(d / 'target_stop.json'), read(d / 'placement.json')
    down = (d / 'rs_active_down.txt').read_text().splitlines()
    detected = read(d / 'rs_detected.json')
    sk, sd, sp = marker(lanes, stop_tag)
    clean = f"lane {p['physical_lane']} host {p['active_host']}: step 0 controllers 0 sglang_or_python 0 shm 0 gpu_apps 0"
    if (not stop_tag.startswith('stop_' + p['physical_lane'] + '_')
            or not start_tag.startswith('start_' + p['receiver_wrapper'] + '_')
            or sk != 'DONE' or len(down) < 2 or down[0] != stop_tag or down[-1] != clean
            or s.get('delivered') is not True or s.get('state_observed') is not True
            or detected['stop_send_ns'] != s['login_t_send_ns']
            or detected['detected_ns'] < s['login_t_return_ns']
            or tag_time(stop_tag) + 1 < detected['detected_ns'] / 1e9
            or tag_time(start_tag) + 1 < sd):
        raise ValueError('RS launch is not ordered after this stop and active down proof')
    script = (lanes / ('.' + start_tag + '.sh')).read_bytes()
    (d / 'rs_launch.sh').write_bytes(script)
    (d / 'rs_stop.DONE').write_bytes(Path(sp).read_bytes())
    value = {'cell_sha256': c['cell_sha256'], 'stop_send_ns': s['login_t_send_ns'],
             'stop_tag': stop_tag, 'start_tag': start_tag, 'stop_done_epoch': sd,
             'launch_epoch': tag_time(start_tag), 'observed_ns': time.time_ns(),
             'placement': p, 'detected': detected, 'active_down_evidence': down}
    write(d / 'rs_launch.json', value)
    return value


def retain_start_marker(draw, start_tag, lanes):
    from restart_clock import marker
    kind, epoch, path = marker(lanes, start_tag)
    if kind:
        (Path(draw) / ('rs_start.' + kind)).write_bytes(Path(path).read_bytes())
    return {'kind': kind, 'epoch': epoch}


def artifacts(draw):
    d = Path(draw)
    names = ('rs_warm.json', 'rs_detected.json', 'rs_active_down.txt', 'rs_launch.json',
             'rs_launch.sh', 'rs_stop.DONE', 'rs_start.DONE', 'rs_start.FAIL',
             'rs_process.json', 'rs_receiver.log', 'rb_reboot.json', 'rs_admission.json', 'rs_client_process.json')
    return {n: digest(d / n) for n in names if (d / n).is_file()}


def failure(draw, stop_tag, start_tag, lanes, reason):
    """A terminal failed recovery after a valid stop. Never invent readiness."""
    d = Path(draw)
    c, s = read(d / 'cell.json'), read(d / 'target_stop.json')
    launch = read(d / 'rs_launch.json')
    if (reason not in ('launch_failed', 'readiness_timeout', 'validation_failed')
            or s.get('delivered') is not True or s.get('state_observed') is not True
            or launch['stop_tag'] != stop_tag or launch['start_tag'] != start_tag
            or launch['stop_send_ns'] != s['login_t_send_ns']
            or launch['cell_sha256'] != c['cell_sha256'] or (d / 'rs_ready.json').exists()):
        raise ValueError('RS terminal failure is unbound or contradicts readiness')
    start = retain_start_marker(d, start_tag, lanes)
    value = {'schema': 'e39.rs_failure.v1', 'terminal': True, 'recovered': False,
             'cell_sha256': c['cell_sha256'], 'stop_send_ns': s['login_t_send_ns'],
             'client_host': s['login_host'], 'recorded_ns': time.time_ns(),
             'reason': reason, 'launch': launch, 'start_marker': start,
             'artifacts': artifacts(d)}
    validate_saved(d, c, s, None, value)
    write(d / 'rs_failure.json', value)
    return value


def validate_saved(d, c, stop, ready_record, failed):
    """Pure saved-file validation. No remote probes and no current cache lookup."""
    from restart_clock import tag_time
    record = failed or ready_record
    if not record:
        raise ValueError('RS has neither readiness nor a terminal failure')
    expected = record.get('artifacts', {})
    required = {'rs_warm.json', 'rs_detected.json', 'rs_active_down.txt', 'rs_launch.json',
                'rs_launch.sh', 'rs_stop.DONE'}
    if not failed:
        required.update(('rs_start.DONE', 'rs_process.json', 'rs_receiver.log'))
    if same_node(c):
        required.add('rb_reboot.json')
    if not required <= set(expected) or expected != artifacts(d):
        raise ValueError('RS persisted causal artifacts are missing or differ')
    launch, p = read(d / 'rs_launch.json'), read(d / 'placement.json')
    detected = read(d / 'rs_detected.json')
    if 'client_capacity_file' in c.get('rs', {}):
        bound = c['rs'].get('detection_max_s')
        lag = (detected['detected_ns'] - stop['login_t_return_ns']) / 1e9
        if (type(bound) not in (int, float) or not 0 < bound <= 5
                or not 0 <= lag <= bound or detected.get('within_bound') is not True
                or detected.get('detection_max_s') != bound):
            raise ValueError('RS3 saved detection exceeds the registered visibility bound')

    down = (d / 'rs_active_down.txt').read_text().splitlines()
    stamp = (d / 'rs_stop.DONE').read_text().split()
    script = (d / 'rs_launch.sh').read_text()
    topo = next((x.split('=', 1)[1] for x in shlex.split(script) if x.startswith('GHOSTSERVE_TOPOLOGY=')), None)
    clean = f"lane {p['physical_lane']} host {p['active_host']}: step 0 controllers 0 sglang_or_python 0 shm 0 gpu_apps 0"
    if (launch.get('cell_sha256') != c['cell_sha256'] or launch.get('stop_send_ns') != stop['login_t_send_ns']
            or launch.get('placement') != p or p.get('receiver_form') != receiver_form(c)
            or (p.get('active_host') == p.get('receiver_host')) != same_node(c)
            or not launch['stop_tag'].startswith('stop_' + p['physical_lane'] + '_')
            or not launch['start_tag'].startswith('start_' + p['receiver_wrapper'] + '_')
            or launch.get('detected') != detected or launch.get('active_down_evidence') != down
            or len(down) < 2 or down[0] != launch['stop_tag'] or down[-1] != clean
            or len(stamp) != 2 or stamp[0] != 'rc=0' or float(stamp[1]) != launch['stop_done_epoch']
            or topo != c['topology'] or detected['stop_send_ns'] != stop['login_t_send_ns']
            or detected['detected_ns'] < stop['login_t_return_ns']
            or tag_time(launch['stop_tag']) + 1 < detected['detected_ns'] / 1e9
            or launch['stop_done_epoch'] + 1 < tag_time(launch['stop_tag'])
            or launch['launch_epoch'] != tag_time(launch['start_tag'])
            or launch['launch_epoch'] + 1 < launch['stop_done_epoch']
            or launch['observed_ns'] / 1e9 < launch['launch_epoch']):
        raise ValueError('RS retained stop, teardown or launch differs')
    if same_node(c):
        rb = read(d / 'rb_reboot.json')
        if (rb.get('schema') != 'e39.rb_reboot.v1' or rb.get('stop_tag') != launch['stop_tag']
                or rb.get('registered_wait_s') != c['rs']['reboot_wait_s']
                or not 0 < rb['begin_ns'] <= rb['end_ns']
                or (rb['end_ns'] - rb['begin_ns']) / 1e9 < c['rs']['reboot_wait_s']
                or rb['begin_ns'] / 1e9 + 1 < launch['stop_done_epoch']
                or launch['launch_epoch'] + 1 < rb['end_ns'] / 1e9):
            raise ValueError('RB reboot wait is missing, short or not between the down proof and the restart')
    kinds = [k for k in ('DONE', 'FAIL') if (d / ('rs_start.' + k)).exists()]
    if len(kinds) > 1:
        raise ValueError('RS start has contradictory receipts')
    start = {'kind': None, 'epoch': None}
    if kinds:
        words = (d / ('rs_start.' + kinds[0])).read_text().split()
        if len(words) != 2 or (kinds[0] == 'DONE' and words[0] != 'rc=0'):
            raise ValueError('RS start receipt is malformed')
        start = {'kind': kinds[0], 'epoch': float(words[1])}
        if start['epoch'] + 1 < launch['launch_epoch']:
            raise ValueError('RS start receipt predates launch')
    if failed:
        if (failed.get('launch') != launch or failed.get('start_marker') != start
                or failed.get('recorded_ns', 0) < launch['observed_ns']
                or failed.get('reason') == 'launch_failed' and start['kind'] != 'FAIL'
                or failed.get('reason') == 'readiness_timeout' and start['kind'] is not None
                or failed.get('reason') == 'validation_failed' and start['kind'] != 'DONE'):
            raise ValueError('RS failure cause or launch evidence differs')
        return
    r, proc = ready_record, read(d / 'rs_process.json')
    w = read(d / 'rs_warm.json')
    if (r.get('launch') != launch or r.get('start_marker') != start or start['kind'] != 'DONE'
            or r.get('stop_tag') != launch['stop_tag'] or r.get('start_tag') != launch['start_tag']
            or r.get('active_down_evidence') != down or r.get('detected') != detected
            or r.get('process_start') != proc or r.get('phases') != phases(d / 'rs_receiver.log')
            or proc['host'] != p['receiver_host'] or proc['start_epoch_s'] < w['end_ns'] / 1e9
            or proc['start_epoch_s'] + 1 < launch['stop_done_epoch']
            or proc['start_epoch_s'] + 1 < launch['launch_epoch']
            or proc['start_epoch_s'] > r['ready_ns'] / 1e9
            or r['ready_ns'] < launch['observed_ns'] or r['ready_ns'] / 1e9 + 1 < start['epoch']
            or r['launch_to_ready_s'] != start['epoch'] - launch['launch_epoch']):
        raise ValueError('RS saved readiness, process or startup phases differ')
    phases_record = r['phases']
    lines = {k: [int(x['source'].rsplit(':', 1)[1]) for x in v] for k, v in phases_record.items()}
    if max(lines['graphs_captured']) >= min(lines['server_ready']):
        raise ValueError('RS startup phases are not ordered')
    for graph in phases_record['graphs_captured']:
        prior = [w for w in phases_record['weights_loaded'] if w['rank'] == graph['rank']]
        if not prior or max(int(w['source'].rsplit(':', 1)[1]) for w in prior) >= int(graph['source'].rsplit(':', 1)[1]):
            raise ValueError('RS graph capture precedes its rank weight load')


def ready(draw, url, stop_tag, start_tag, lanes):
    import migrate_client as mc
    from restart_clock import marker, tag_time
    d = Path(draw)
    c, s, placement = read(d / 'cell.json'), read(d / 'target_stop.json'), read(d / 'placement.json')
    warm_record = read(d / 'rs_warm.json')
    expected_host = placement['receiver_host']
    if (c['method'] != 'RS' or placement['receiver_form'] != receiver_form(c)
            or url != f"http://{expected_host}:{c['resolved']['port']}"
            or s.get('delivered') is not True or s.get('state_observed') is not True
            or s.get('login_host') != socket.gethostname().split('.')[0]):
        raise ValueError('RS readiness does not match this stop and spare')
    if not stop_tag.startswith('stop_' + placement['physical_lane'] + '_') or not start_tag.startswith('start_' + placement['receiver_wrapper'] + '_'):
        raise ValueError('RS stop or start tag differs from placement')
    sk, sd, _ = marker(lanes, stop_tag)
    ak, ad, _ = marker(lanes, start_tag)
    if sk != 'DONE' or ak != 'DONE' or tag_time(stop_tag) + 1 < s['login_t_send_ns'] / 1e9 or tag_time(start_tag) + 1 < sd:
        raise ValueError('RS needs ordered teardown and new receiver DONE records')
    script = (Path(lanes) / ('.' + start_tag + '.sh')).read_text()
    topo = next((x.split('=', 1)[1] for x in shlex.split(script) if x.startswith('GHOSTSERVE_TOPOLOGY=')), None)
    if topo != c['topology']:
        raise ValueError('RS receiver topology differs')
    down = (d / 'rs_active_down.txt').read_text().splitlines()
    detected = read(d / 'rs_detected.json')
    if (len(down) < 2 or down[0] != stop_tag
            or down[-1] != (
                f"lane {placement['physical_lane']} host {placement['active_host']}: "
                "step 0 controllers 0 sglang_or_python 0 shm 0 gpu_apps 0")
            or detected['stop_send_ns'] != s['login_t_send_ns']
            or detected['detected_ns'] < s['login_t_return_ns']):
        raise ValueError('RS active down proof or detection record differs')
    proc = read(d / 'rs_process.json')
    if proc['host'] != expected_host or proc['start_epoch_s'] < warm_record['end_ns'] / 1e9:
        raise ValueError('receiver process predates warm read or runs on another host')
    model, bad = mc.model_identity([url])
    before = read(d / 'model_identity.json')
    if bad or model[url] != next(iter(before.values())):
        raise ValueError('RS receiver model or tokenizer differs')
    info = mc.post_json(url, '/get_server_info', None, 30)
    if info.get('server_args', info).get('disable_cuda_graph') is not False:
        raise ValueError('RS receiver must have decode graphs enabled')
    inputs = read(d / 'rs_capacity_inputs.json')
    cap = mc.receiver_capacity(url, [], inputs, True)
    if not cap['ok']:
        raise ValueError('RS receiver capacity refused')
    if (d / 'rs_admission.json').exists():
        admission = read(d / 'rs_admission.json')
        if cap['max_running_per_dp'] != admission['sizing']['per_dp_floor']:
            raise ValueError('RS restarted receiver differs from the admitted per-DP floor')
    cap['scope'] = 'anchors_plus_largest_request_per_rank'
    cap['checked_inputs'] = [{'rank': x['rank_asked'], 'input_len': len(x['prompt_ids']), 'max_new': x['max_new']} for x in inputs]
    # Match B4's receiver cache state. This is a cache flush, never a generation probe.
    import urllib.request
    with urllib.request.urlopen(urllib.request.Request(url + '/flush_cache', data=b'', method='POST'), timeout=30) as response:
        if response.status != 200:
            raise ValueError('RS receiver cache flush failed')
    record = {'schema': 'e39.rs_ready.v1', 'stop_send_ns': s['login_t_send_ns'], 'cell_sha256': c['cell_sha256'],
              'url': url, 'client_host': s['login_host'], 'ready_ns': time.time_ns(), 'stop_tag': stop_tag,
              'start_tag': start_tag, 'launch_to_ready_s': ad - tag_time(start_tag),
              'model_info': model[url], 'receiver_capacity': cap, 'process_start': proc,
              'phases': phases(d / 'rs_receiver.log'), 'active_down_proven': True,
              'active_down_evidence': down, 'detected': detected}
    record['launch'] = read(d / 'rs_launch.json')
    record['start_marker'] = retain_start_marker(d, start_tag, lanes)
    record['artifacts'] = artifacts(d)
    validate_saved(d, c, s, record, None)
    write(d / 'rs_ready.json', record)
    return record


def make_router(base, active, receiver, out, c, mc):
    class RestartRouter(base):
        def __init__(self):
            super().__init__(active, receiver, out)
            self.ready_record = None
            self.detection_attempted = False

        def refresh(self):
            if (self.out / 'restart_serving.json').exists():
                self.error = 'RS refuses an A restart proof'
                return
            # The already running client shares target_stop's login clock.
            # Hold its lock so concurrent arrivals cannot replace the first stamp.
            with self.lock:
                if not self.detection_attempted and (self.out / 'target_stop.json').exists():
                    try:
                        stop = read(self.out / 'target_stop.json')
                    except (OSError, ValueError):
                        return
                    if stop.get('delivered') is True and stop.get('state_observed') is True:
                        observed_ns = time.time_ns()
                        self.detection_attempted = True
                        try:
                            detect(self.out, c, observed_ns=observed_ns, stop=stop)
                        except (OSError, ValueError) as error:
                            self.error = str(error)
                            return
                if self.error:
                    return
            super().refresh()

        def wait_receiver(self, request_deadline):
            # This is outside the transport's global ledger lock. Arrivals keep
            # their original schedule and accumulate while the server starts.
            deadline = min(request_deadline, time.monotonic() + c['rs']['ready_timeout_s'])
            while not mc.cut_now():
                if time.monotonic() >= deadline:
                    raise TimeoutError('RS receiver wait exhausted the dispatch TTFT budget')
                if (self.out / 'rs_failure.json').exists():
                    raise TimeoutError('RS receiver relaunch failed')
                self.refresh()
                if self.error:
                    raise ValueError(self.error)
                if self.ready_record is not None:
                    return True
                path = self.out / 'rs_ready.json'
                if path.exists():
                    r = read(path)
                    if (not self.stopped or r.get('stop_send_ns') != self.stop['login_t_send_ns']
                            or r.get('cell_sha256') != c['cell_sha256'] or r.get('url') != receiver
                            or r.get('client_host') != socket.gethostname().split('.')[0]
                            or r.get('active_down_proven') is not True
                            or r.get('ready_ns', 0) < self.stop['login_t_return_ns']):
                        self.error = 'RS receiver readiness is not bound to this draw'
                        raise ValueError(self.error)
                    with self.lock:
                        self.ready_record = r
                    return True
                if (self.out / 'restart.FAIL').exists():
                    raise ValueError('RS failure lacks a bound terminal record')
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
            return False
    return RestartRouter()


def resend_result(led, stop):
    ready_ns = ((led.get('rs') or {}).get('ready') or {}).get('ready_ns', math.inf)
    interrupted, required = [], []
    for stream in led['streams']:
        segs = stream.get('segments', [])
        migrated = [g for g in segs if g.get('role') == 'B']
        if migrated:
            first = min((g['t_first'] for g in migrated if g.get('t_first') is not None), default=None)
            interrupted.append({'stream': stream['stream'], 'rank': stream['rank_asked'], 't_first': first,
                                'stop_to_first_resent_token_s': first - stop['login_t_send_ns'] / 1e9 if first is not None else None})
        if migrated or any(g.get('role') == 'A' and g.get('outcome') != 'complete' or
                           g.get('role') == 'B_new' and g['t_send'] * 1e9 < ready_ns for g in segs):
            required.append(stream)
    firsts = [r['t_first'] for r in interrupted if r['t_first'] is not None]
    served = not (led.get('rs') or {}).get('failure') and not led.get('cut_signal') and bool(interrupted) and all(s.get('completed') is True and s.get('positions_ok') is True
                and s.get('tokens') == s.get('max_new') and not s.get('error') for s in required)
    return {'first_resent_token': min(firsts) if firsts else None,
            'stop_to_first_resent_token_s': min(firsts) - stop['login_t_send_ns'] / 1e9 if firsts else None,
            'all_interrupted_served': served, 'per_interrupted_stream': interrupted,
            'interrupted_and_queued_requests': len(required)}


def ledger_evidence(out, led, router):
    d = Path(out)
    ready_record = router.ready_record or (read(d / 'rs_ready.json') if (d / 'rs_ready.json').exists() else None)
    failed = read(d / 'rs_failure.json') if (d / 'rs_failure.json').exists() else None
    if ready_record:
        led['model_info'][led['migrate_url']] = ready_record['model_info']
        led['receiver_capacity'] = [ready_record['receiver_capacity']]
    led['rs'] = {'warm': read(d / 'rs_warm.json'), 'ready': ready_record, 'failure': failed}
    errors = validate(led, read(d / 'target_stop.json'))
    stop = read(d / 'target_stop.json')
    value = {'schema': 'e39.rs_recovery.v1', 'end_to_end_arm': True, 'errors': errors,
             'stop_send_ns': stop['login_t_send_ns'], 'cell_sha256': led['cell']['cell_sha256'],
             'ready': ready_record, 'warm': led['rs']['warm'], 'failure': failed,
             **resend_result(led, stop)}
    write(d / 'rs_recovery.json', value)
    return value


def validate(led, stop):
    """Independent read of the stamps. No claimed readiness can hide early sends."""
    errors = []
    c, evidence = led.get('cell', {}), led.get('rs', {})
    w, r = evidence.get('warm') or {}, evidence.get('ready') or {}
    f = evidence.get('failure') or {}
    recv = led.get('migrate_url')
    if (c.get('method') != 'RS' or led.get('router_policy') != POLICY
            or w.get('cell_sha256') != c.get('cell_sha256') or not w.get('complete')
            or not w.get('files') or w.get('bytes', 0) <= 0
            or w.get('host') != (recv or '').split('//')[-1].split(':')[0]
            or w.get('client_observed_ns', math.inf) > led.get('t_start', 0) * 1e9
            or w.get('client_observed_ns', math.inf) >= stop['login_t_send_ns']
            or w.get('weight_dir') != c.get('rs', {}).get('weight_dir')
            or w.get('model') != c.get('resolved', {}).get('model')
            or not 0 < w.get('begin_ns', 0) <= w.get('end_ns', 0) <= w.get('client_observed_ns', 0)
            or w.get('residency_guaranteed') is not False
            or not w.get('receiver_down_proven')):
        errors.append('RS warm read or pre-stop receiver absence is unproven')
    if not f and (r.get('stop_send_ns') != stop['login_t_send_ns'] or r.get('cell_sha256') != c.get('cell_sha256')
            or r.get('url') != recv or r.get('client_host') != stop.get('login_host')
            or r.get('ready_ns', 0) < stop['login_t_return_ns'] or not r.get('active_down_proven')
            or not r.get('process_start') or not r.get('phases')):
        errors.append('RS relaunch readiness is missing or unbound')
    if f and (r or f.get('schema') != 'e39.rs_failure.v1' or f.get('terminal') is not True
              or f.get('recovered') is not False or f.get('cell_sha256') != c.get('cell_sha256')
              or f.get('stop_send_ns') != stop['login_t_send_ns']
              or f.get('client_host') != stop.get('login_host')
              or f.get('recorded_ns', 0) < stop['login_t_return_ns']
              or f.get('reason') not in ('launch_failed', 'readiness_timeout', 'validation_failed')
              or stop.get('delivered') is not True or stop.get('state_observed') is not True):
        errors.append('RS terminal relaunch failure is missing or unbound')
    for s in led.get('streams', []):
        for g in s.get('segments', []):
            if g.get('role') == 'A_restart':
                errors.append('RS cannot use restarted A')
            if g.get('role') in ('B', 'B_new') and g.get('t_first') is not None:
                if (g.get('t_request_sent') is None or g['t_first'] < g['t_request_sent']
                        or g['t_first'] * 1e9 < r.get('ready_ns', math.inf)):
                    errors.append('RS first token predates readiness or request send')
            if g.get('role') in ('B', 'B_new') and g.get('t_request_sent') is not None:
                if g['t_request_sent'] * 1e9 < r.get('ready_ns', math.inf) or g.get('url') != recv:
                    errors.append('RS request reached the receiver before readiness')
    return errors


def check(draw):
    d = Path(draw)
    led, stop, proof = read(d / 'streams.json'), read(d / 'target_stop.json'), read(d / 'rs_recovery.json')
    errors = validate(led, stop)
    if (errors or proof.get('errors') or proof.get('end_to_end_arm') is not True
            or proof.get('failure') != led['rs'].get('failure')
            or proof.get('ready') != led['rs']['ready'] or proof.get('warm') != led['rs']['warm']
            or proof.get('stop_send_ns') != stop['login_t_send_ns']
            or proof.get('cell_sha256') != led['cell']['cell_sha256']
            or any(proof.get(k) != v for k, v in resend_result(led, stop).items())):
        raise ValueError('invalid RS evidence: ' + str(errors))
    if read(d / 'cell.json') != led['cell'] or read(d / 'rs_warm.json') != led['rs']['warm']:
        raise ValueError('RS persisted cell or warm receipt differs')
    ready_record, failed = led['rs']['ready'], led['rs'].get('failure')
    if ready_record != (read(d / 'rs_ready.json') if (d / 'rs_ready.json').exists() else None):
        raise ValueError('RS persisted readiness differs')
    if failed != (read(d / 'rs_failure.json') if (d / 'rs_failure.json').exists() else None):
        raise ValueError('RS persisted terminal failure differs')
    validate_saved(d, led['cell'], stop, ready_record, failed)
    return proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='command', required=True)
    detector = sp.add_parser('detect')
    detector.add_argument('draw')
    detector.add_argument('--cell')
    detector.add_argument('--observed-ns', type=int, required=True)
    w = sp.add_parser('warm')
    w.add_argument('cell')
    w.add_argument('out')
    q = sp.add_parser('process')
    q.add_argument('pidfile')
    r = sp.add_parser('ready')
    for key in ('draw', 'url', 'stop-tag', 'start-tag', 'lanes'):
        r.add_argument('--' + key, required=True)
    for command in ('retain-launch', 'failure'):
        q = sp.add_parser(command)
        for key in ('draw', 'stop-tag', 'start-tag', 'lanes'):
            q.add_argument('--' + key, required=True)
        if command == 'failure':
            q.add_argument('--reason', required=True)
    k = sp.add_parser('check')
    k.add_argument('draw')
    a = p.parse_args()
    if a.command == 'detect':
        value = detect(a.draw, a.cell, observed_ns=a.observed_ns)
    elif a.command == 'warm':
        value = warm(a.cell, a.out)
    elif a.command == 'process':
        value = process(a.pidfile)
    elif a.command == 'ready':
        value = ready(a.draw, a.url, a.stop_tag, a.start_tag, a.lanes)
    elif a.command == 'retain-launch':
        value = retained_launch(a.draw, a.stop_tag, a.start_tag, a.lanes)
    elif a.command == 'failure':
        value = failure(a.draw, a.stop_tag, a.start_tag, a.lanes, a.reason)
    else:
        value = check(a.draw)
    print(json.dumps(value))


if __name__ == '__main__':
    main()
