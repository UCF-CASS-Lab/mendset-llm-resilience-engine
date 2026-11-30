"""draw contracts shared by the driver and its independent reader.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import select
import time

SCHEMA = 'e39.h8.kill.v1'
WARMUP_S, TAIL_S = 300, 600
AGENTX_POLICY = 'serial-one-session-per-dp-rank-think-1s-v1'
AGENTX_LIMITS = [
    'guard present and enabled by ADMIT_AT_C, not yet exercised on a shared live page',
    'Post-resume AgentX latency includes a whole radix-tree cache flush on all four ranks',
    'Sequential sessions reuse cached prefixes but do not exercise simultaneous live shared pages',
    'DP cohorts name requested routes, not observed serving ranks after H2 rerouting',
    'Serial session arrivals are not a Poisson AgentX workload or an official AgentX score',
]


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def arrival_policy(load):
    # k resident sessions (ax11) or streams (lb11) per rank of h11_longload.py, one policy name per load word
    if isinstance(load, str) and load.split(':')[0] in ('ax11', 'lb11'):
        return 'h11-longload-' + load
    return AGENTX_POLICY if load == 'agentx' else 'poisson-sharegpt-v1' if load else 'closed-loop'


def protocol(load, client, driver):
    return {'schema': SCHEMA, 'warmup_s': WARMUP_S if load else 0,
            'post_stop_arrivals_s': TAIL_S if load else 0,
            'arrival_policy': arrival_policy(load),
            'client_sha256': hashlib.sha256(Path(client).read_bytes()).hexdigest() if load else None,
            'driver_sha256': hashlib.sha256(Path(driver).read_bytes()).hexdigest()}


def protocol_id(draw):
    p = draw.get('protocol')
    if draw.get('hold') != 8:
        return None
    if not isinstance(p, dict) or p.get('schema') != SCHEMA:
        raise ValueError('draw has no recognized protocol')
    load = draw.get('load')
    if p.get('warmup_s') != (WARMUP_S if load else 0) or p.get('post_stop_arrivals_s') != (TAIL_S if load else 0):
        raise ValueError('traffic window is not the registered 300/600 second protocol')
    if 'background_warmup_s' in draw and draw['background_warmup_s'] != p['warmup_s']:
        raise ValueError('draw and protocol warm-up disagree')
    for key in ('driver_sha256',) + (('client_sha256',) if load else ()):
        if not isinstance(p.get(key), str) or re.fullmatch('[0-9a-f]{64}', p[key]) is None:
            raise ValueError('protocol has no bound ' + key)
    policy = arrival_policy(load)
    if p.get('arrival_policy') != policy:
        raise ValueError('load and arrival policy disagree')
    return digest(p)[:16]


def evidence_class(draw):
    if draw.get('build') in ('sglang-up-v18rc6e5a-fs1', 'sglang-up-v18rc9e5a-fs1', 'sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v18rc10eh12f36-fs1', 'sglang-up-v18rc10eh13s1-fs1', 'sglang-up-v19d-fs1'):
        return 'DEV'
    if draw.get('hold') == 8 and draw.get('case') in DEVELOPMENT_CASES:
        return 'DEV'
    if draw.get('hold') == 8 and draw.get('load') == 'agentx':
        return 'REGISTERED' if draw.get('case') in ('AGX_FL', 'AGX_FLB3') else 'DEV_SERIAL_AGENTX'
    return 'REGISTERED' if draw.get('hold') == 8 else 'LEGACY'


DEVELOPMENT_CASES = {
    'DEV_RC5_W1', 'DEV_RC5_W2', 'DEV_RC5_W1B3', 'DTP_L8B_T1',
    'DEV_L70B_T1', 'DEV_L70B_T1B3',
    'DEV_Q3MOE_T1', 'DEV_Q3MOE_T1B3',
}


def plan_registry(root, build, plan):
    root = Path(root).resolve()
    campaign = root / 'harness/data/E39/h8/plans/REGISTERED.sha256'
    if build not in ('v19d', 'v18rc5', 'v18rc6e5a', 'v18rc9e5a', 'v18rc10c', 'v18rc10d', 'v18rc10e', 'v18rc10eh12f36', 'v18rc10eh13s1') and 'h8' not in Path(plan).parts and not (build == 'v18d' and campaign.is_file()):
        return root / 'harness/data/E39/prep/plans/REGISTERED.sha256'
    directory = root / 'harness/data/E39/h8/plans'
    if Path(plan).is_symlink():
        raise ValueError('plan is a symlink')
    path = Path(plan).resolve()
    if path.parent != directory:
        raise ValueError('plans must come from harness/data/E39/h8/plans')
    registry = directory / 'REGISTERED.sha256'
    cases = set()
    names = set()
    for line in registry.read_text().splitlines():
        digest, name = line.split('  ', 1)
        if Path(name).name != name or name in names:
            raise ValueError('duplicate or unsafe plan registration')
        names.add(name)
        target = directory / name
        if target.is_symlink():
            raise ValueError('registry input is a link: ' + name)
        if name == 'agentx_subset.json':
            continue
        obj = read_json(target)
        identity = (obj['case'], obj.get('flags'), obj.get('control'), obj.get('schema'))  # an h9_context plan keeps its h8 label
        if identity in cases or obj['seed'] != '3366532':
            raise ValueError('duplicate label or wrong plan seed')
        cases.add(identity)
        if obj['case'].startswith(('DTP_Q7B_', 'DTP_Q14B_', 'DTP_Q32B_')):
            raise ValueError('dropped model in the plan registry')
        if obj['case'].startswith('DTP_L8B_') and obj['case'] != 'DTP_L8B_T1':
            raise ValueError('L8B is registered only as case DTP_L8B_T1')
    if path.name not in names:
        raise ValueError('plan is not in the plan registry')
    return registry


def recovery_rails(env, tp, arm):
    errors = []
    dense = 'GHOSTSERVE_DENSE_TP_RECOVER_KV'
    flash = 'GHOSTSERVE_DSV4_RECOVER_KV'
    if dense in env and (not tp or arm != 'b3'):
        errors.append('dense recovery key is forbidden outside TP B3')
    if tp and flash in env:
        errors.append('Flash recovery key is forbidden on TP')
    if tp and arm == 'b3' and env.get(dense) != 'reprefill':
        errors.append('TP B3 requires dense recovery key equal to reprefill')
    if tp and arm == 'b3' and 'GHOSTSERVE_DSV4_DIGEST_CTRL' in env:
        if not re.fullmatch(r'omit:[0-9]{1,9}', env['GHOSTSERVE_DSV4_DIGEST_CTRL']):
            errors.append('TP B3 permits only the audited omission control')
    return errors


def tp_b3_evidence(events, stopped_rank):
    """Check the final dense contract on every grown member, preserving timings."""
    expected = {('survivor', r) for r in range(4) if r != stopped_rank} | {('spare', stopped_rank)}
    errors, members, signatures, epochs, censuses = [], {}, set(), set(), []
    for role, rank in sorted(expected):
        key = f'{role}:{rank}'
        lines = [s for ro, r, s, *_ in events if (ro, r) == (role, rank)]
        try:
            def one(pattern):
                found = [(i, re.search(pattern, line)) for i, line in enumerate(lines) if re.search(pattern, line)]
                if len(found) != 1:
                    raise ValueError('expected one ' + pattern)
                return found[0]

            def fields(line):
                return dict(re.findall(r'(\w+)=([^\s,]+)', line))

            phase = {}
            for name in ('rebuild_start', 'b3_gate_done', 'b3_skip_rebuild', 'resume_go', 'recapture_start', 'fence_released', 'resume_loop'):
                index, match = one(r'\[E39_PHASE\] phase=' + name + r'\b.*')
                phase[name] = dict(index=index, **fields(match[0]))
                if phase[name].get('role') != ('active' if role == 'survivor' else 'spare') or phase[name].get('tp_rank') != str(rank):
                    raise ValueError('phase identity differs')
            gen = phase['rebuild_start']['gen']
            ordered = list(phase.values())
            if any(x['gen'] != gen or int(x['t_ns']) <= 0 for x in ordered):
                raise ValueError('phase generation or timestamp differs')
            if any(a['index'] >= b['index'] or int(a['t_ns']) > int(b['t_ns']) for a, b in zip(ordered, ordered[1:])):
                raise ValueError('B3 phase order differs')
            epoch = phase['rebuild_start']['target_epoch']
            epochs.add(epoch)
            gate_i, gate_m = one(r'\[E39_B3_GATE\] PASS .*')
            gate = fields(gate_m[0])
            want = dict(role=role, tag=str(rank), epoch=epoch, survivors='3', votes_read='2' if rank == 0 else '0')
            if any(gate.get(k) != v for k, v in want.items()) or phase['b3_gate_done'].get('ok') != 'True':
                raise ValueError('gate identity, vote coverage or phase verdict differs')
            timings = {}
            for name in ('gate_ms', 'own_hash_ms'):
                value = float(gate[name])
                if not math.isfinite(value) or value < 0 or float(phase['b3_gate_done'][name]) != value:
                    raise ValueError('invalid or inconsistent gate timing')
                timings[name] = value
            if timings['own_hash_ms'] > timings['gate_ms'] + .11 or role == 'spare' and timings['own_hash_ms'] != 0:
                raise ValueError('spare hash time or hash interval differs')
            source_i, source_m = one(r'\[E39_B3\] kv_source=reprefill .*')
            source = fields(source_m[0])
            if any(source.get(k) != v for k, v in dict(role=role, tag=str(rank), stopped_rank=str(stopped_rank), epoch=epoch).items()):
                raise ValueError('recovery source identity differs')
            records = [(i, fields(line)) for i, line in enumerate(lines) if '[E39_B3] requeue rid=' in line]
            count_i, count_m = one(r'\[E39_B3\] requeued (\d+) request\(s\).*')
            count = int(count_m[1])
            summary = fields(count_m[0])
            if count != len(records) or summary.get('waiting') != str(count) or summary.get('role') != role or summary.get('tag') != str(rank):
                raise ValueError('requeue coverage or waiting count differs')
            ids = []
            canonical = []
            for index, record in records:
                if not source_i < index < count_i or record.get('role') != role or record.get('tag') != str(rank):
                    raise ValueError('request requeue identity or order differs')
                rid = record['rid']
                if rid in ids:
                    raise ValueError('duplicate request requeue')
                ids.append(rid)
                prompt, output, replay, remaining, offset = [int(record[k]) for k in ('prompt', 'output', 'replay_input_tokens', 'remaining', 'send_token_offset')]
                if not (prompt > 0 and output >= 0 and replay == prompt + output and remaining > 0 and 0 <= offset <= output):
                    raise ValueError('request replay budget or offset differs')
                canonical.append((rid, prompt, output, replay, remaining))
            censuses.append(sorted(canonical))
            group_i, _ = one(r'\[E39_DENSE_TP\] tag=' + str(rank) + r' request broadcast now on the grown gloo group \(gen ' + gen + r', size 4,')
            ready_i, ready_m = one(r'\[E39_TP_B3\] replay_ready .*')
            ready = fields(ready_m[0])
            if any(ready.get(k) != v for k, v in dict(role=role, tag=str(rank), epoch=epoch, requests=str(count), all_tp='1').items()) or not re.fullmatch('[0-9a-f]{64}', ready.get('signature', '')):
                raise ValueError('replay readiness identity differs')
            signatures.add((epoch, count, ready['signature']))
            chain = [phase['rebuild_start']['index'], phase['b3_gate_done']['index'], gate_i, phase['b3_skip_rebuild']['index'], source_i, count_i, group_i, ready_i]
            if role == 'spare':
                adopt_i, _ = one(r'\[E39_ADOPT\] dense spare adopted ' + str(count) + r' request\(s\) of rank ' + str(rank) + r' at epoch ' + epoch + r'\b')
                chain.append(adopt_i)
            pool_i, _ = one(r'tag=' + str(rank) + r' pool check PASS records=')
            capture_i, _ = one(r'tag=' + str(rank) + r' recaptured sizes=')
            release_i, _ = one(r'tag=' + str(rank) + r' graphs installed and released gen=' + gen + r'\b')
            resume_i, resume_m = one(r'\[E39_RESUME\] role=' + role + r' tag=' + str(rank) + r' gen=' + gen + r' all 4 members ready.*')
            if not re.search(r'\brunning=0\b', resume_m[0]) or not re.search(r'\bwaiting=' + str(count) + r'\b', resume_m[0]):
                raise ValueError('replay did not start with an empty running batch and complete waiting census')
            chain += [phase['resume_go']['index'], phase['recapture_start']['index'], pool_i, capture_i, release_i, phase['fence_released']['index'], resume_i, phase['resume_loop']['index']]
            if any(a >= b for a, b in zip(chain, chain[1:])):
                raise ValueError('B3 recovery evidence order differs')
            forward = [i for i, line in enumerate(lines) if re.search(r'first decode step of graphs_gen=[1-9]|\[E39_TP_B3\] replay_forward', line)]
            if not forward or any(i <= chain[-1] for i in forward):
                raise ValueError('replay forward is absent or precedes readiness')
            if any(re.search(r'phase=(?:catchup_done|exchange_start|exchange_done|ref_wait)|\[E39_REBUILD\] exchange done|\[E39_(?:DIGEST|KV)_GATE\] PASS|\[E37_PARK\]|\[E39_DIGEST_BAD\]|XCHECK MISMATCH|\[E39_B3(?:_GATE)?\] PARK', line) for line in lines):
                raise ValueError('parity transfer or terminal integrity evidence on successful B3')
            members[key] = dict(epoch=int(epoch), requests=count, signature=ready['signature'], **timings)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(key + ': ' + str(exc))
    if len(epochs) != 1 or len(signatures) != 1 or len(censuses) != 4 or any(x != censuses[0] for x in censuses[1:]):
        errors.append('TP B3 members disagree on epoch, request census or replay signature')
    return dict(errors=errors, members=members)


def audit_omission_evidence(events, posture):
    errors = []
    control = posture.get('GHOSTSERVE_DSV4_DIGEST_CTRL', '')
    if not re.fullmatch(r'omit:[0-9]{1,9}', control):
        return ['not an audited omission control']
    epoch = int(control.split(':')[1])
    target = posture.get('GHOSTSERVE_DSV4_PARITY_TARGET')
    if target not in ('1', '2', '3'):
        errors.append('omission target must be a nonzero rank')
    target_rank = int(target) if target in ('1', '2', '3') else -1
    if posture.get('GHOSTSERVE_DENSE_TP_DIGEST_INCR') != '1' or posture.get('GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE') != '1':
        errors.append('audit control requires INCR and AUDIT_NONDECODE')
    injected = [(role, rank, line) for role, rank, line, *_ in events if '[E39_DIGEST_CTRL] omit: flipped one byte' in line]
    if len(injected) != 1 or injected[0][:2] != ('survivor', target_rank) or not re.search(r'at epoch ' + str(epoch) + r'\b.*without a tape', injected[0][2]):
        errors.append('omission injection is absent, repeated or names another target or epoch')
    target_lines = [line for role, rank, line, *_ in events if (role, rank) == ('survivor', target_rank)]
    mismatch = [line for line in target_lines if '[E39_DIGEST] XCHECK MISMATCH' in line and re.search(r'epoch[= ]' + str(epoch) + r'\b', line)]
    audits = []
    for line in target_lines:
        if '[E39_DENSE_AUDIT] ' in line:
            try:
                audits.append(json.loads(line.split('[E39_DENSE_AUDIT] ', 1)[1]))
            except ValueError:
                errors.append('malformed dense audit record')
    if not mismatch or not any(isinstance(a, dict) and a.get('rank') == target_rank and a.get('epoch') == epoch and a.get('outcome') == 'mismatch' for a in audits):
        errors.append('same-epoch cross-check and dense audit mismatch are required')
    if not any('[E39_DIGEST_BAD] published' in line and 'XCHECK MISMATCH' in line and re.search(r'\brank=' + str(target_rank) + r'\b', line) and re.search(r'\bepoch=' + str(epoch) + r'\b', line) for line in target_lines):
        errors.append('sticky failure publication is absent')
    members = {('survivor', rank) for rank in range(4)}
    members.update((role, rank) for role, rank, line, *_ in events if role == 'spare' and re.search(r'phase=(?:spare_directive|rebuild_start)|spare grew in|\[E37_PARK\]', line))
    for member in sorted(members):
        lines = [line for role, rank, line, *_ in events if (role, rank) == member]
        if sum('[E37_PARK] engine parked fail-closed:' in line for line in lines) != 1:
            errors.append(f'{member}: terminal park missing or repeated')
    if any(re.search(r'\[E39_RESUME\]|first decode step of graphs_gen=[1-9]|\[E39_(?:DIGEST|KV)_GATE\] PASS|\[E39_TP_B3\] replay_forward', line) for _, _, line, *_ in events):
        errors.append('a member resumed or used a recovery gate after an audited omission')
    return errors


def stop_local_children(driver_pid, roots, grace_s=2.0):
    """Bound wall cleanup of this driver's client trees using identity-bound pidfds."""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    def syscall(number, *args):
        result = libc.syscall(ctypes.c_long(number), *args)
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result
    def send(fd, sig):
        return syscall(424, ctypes.c_int(fd), ctypes.c_int(sig), ctypes.c_void_p(None), ctypes.c_uint(0))
    parents, starts = {}, {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid == os.getuid():
                stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
                parents[int(path.name)] = int(stat[1])
                starts[int(path.name)] = stat[19]
        except FileNotFoundError:
            continue
    owned = set()
    for root in roots:
        if parents.get(root) != driver_pid:
            if root in parents:
                raise ValueError('client no longer belongs to this driver')
            continue
        owned.add(root)
    while True:
        children = {pid for pid, parent in parents.items() if parent in owned}
        if children <= owned:
            break
        owned.update(children)
    handles = []
    try:
        for pid in sorted(owned, reverse=True):
            fd = None
            try:
                fd = syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))
                stat = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
                if stat[19] != starts[pid]:
                    os.close(fd)
                    fd = None
                    raise ValueError('client identity changed before wall stop')
                handles.append(fd)
            except (ProcessLookupError, FileNotFoundError):
                if fd is not None:
                    os.close(fd)
        for fd in handles:
            try:
                send(fd, signal.SIGTERM)
            except ProcessLookupError:
                pass
        if handles:
            time.sleep(min(max(grace_s, 0), 2.0))
        for fd in handles:
            try:
                send(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
        poll = select.poll()
        pending = set(handles)
        for fd in handles:
            poll.register(fd, select.POLLIN)
        deadline = time.monotonic() + 2
        while pending and time.monotonic() < deadline:
            for fd, _ in poll.poll(max(1, int((deadline - time.monotonic()) * 1000))):
                pending.discard(fd)
                poll.unregister(fd)
        if pending:
            raise ValueError('client or controller did not exit within the wall-stop bound')
    finally:
        for fd in handles:
            os.close(fd)
    return sorted(owned)


def build_rails(d):
    """Independently check requested and observed environments for the new pins."""
    d = Path(d)
    draw = read_json(d / 'draw.json')
    match = re.fullmatch(r'sglang-up-(v19d|v18rc5|v18rc6e5a|v18rc9e5a|v18rc10c|v18rc10d|v18rc10e|v18rc10eh12f36|v18rc10eh13s1)-[A-Za-z0-9][A-Za-z0-9_-]{0,63}', str(draw.get('build')))
    if not match:
        errors = []
        sources = [('posture.json', read_json(d / 'posture.json'))] if (d / 'posture.json').is_file() else []
        sources += [(p.name, item.get('env', {})) for p in sorted(d.glob('identity_*.json')) for item in read_json(p).get('processes', [])]
        for source, env in sources:
            errors.extend(source + ': ' + why for why in recovery_rails(env, draw.get('mode') == 'tp', draw.get('arm')))
            errors.extend(source + ': ' + why for why in __import__('h10_mc_campaign_h13s1').rails(draw, env))
        return errors
    build = match[1]
    errors = []
    record = d / ('pinned_' + build + '.hash')
    if not record.is_file() or not re.fullmatch(r'[0-9a-f]{16}\n?', record.read_text()) or record.read_text().strip() != draw.get('srt'):
        errors.append(build + ' has no matching archived pin hash record')
    posture = read_json(d / 'posture.json')
    processes = [(p.name, x) for p in sorted(d.glob('identity_*.json')) for x in read_json(p).get('processes', [])]
    if not processes:
        errors.append(build + ' has no observed process environments')
    for source, env in [('posture.json', posture)] + [(p, x.get('env', {})) for p, x in processes]:
        errors.extend(source + ': ' + why for why in recovery_rails(env, draw.get('mode') == 'tp', draw.get('arm')))
        errors.extend(source + ': ' + why for why in __import__('h10_mc_campaign_h13s1').rails(draw, env))
        for key in ('GHOSTSERVE_DSV4_DIGEST_CTRL', 'GHOSTSERVE_DSV4_PARITY_TARGET'):
            if env.get(key) != posture.get(key) or (key in env) != (key in posture):
                errors.append(source + ': requested and observed control differ: ' + key)
        if 'GHOSTSERVE_DENSE_TP_ALLOW_INCR_NOAUDIT' in env:
            errors.append(source + ': forbidden incremental audit bypass')
        if build in ('v18rc5', 'v18rc6e5a', 'v18rc9e5a', 'v18rc10c', 'v18rc10d', 'v18rc10e', 'v18rc10eh12f36', 'v18rc10eh13s1') and env.get('GHOSTSERVE_DSV4_DIGEST_STICKY') != '1':
            errors.append(source + ': v18rc5 requires DIGEST_STICKY=1')
        if build in ('v18rc9e5a', 'v18rc10c', 'v18rc10d', 'v18rc10e', 'v18rc10eh12f36', 'v18rc10eh13s1') and 'GHOSTSERVE_DSV4_SEQTRACE' in env:
            errors.append(source + ': v18rc9e5a refuses GHOSTSERVE_DSV4_SEQTRACE')
        if build in ('v18rc9e5a', 'v18rc10c', 'v18rc10d', 'v18rc10e', 'v18rc10eh12f36', 'v18rc10eh13s1'):  # the three exact flags, the pool check on, DP parity on every process
            for k, v in (('GHOSTSERVE_RECAPTURE_BG', '1'), ('GHOSTSERVE_DSV4_RECAPTURE_BS', '1,8,16,32,64'), ('GHOSTSERVE_DSV4_QUIESCE_FAST', '1')):
                if env.get(k) != v:
                    errors.append(source + ': v18rc9e5a requires ' + k + '=' + v)
            if env.get('GHOSTSERVE_DSV4_GRAPHS_POOLCHECK', '1') != '1':
                errors.append(source + ': v18rc9e5a requires the graph pool check on')
            if source != 'posture.json' and env.get('GHOSTSERVE_DSV4_DP_PARITY') != '1':
                errors.append(source + ': v18rc9e5a requires GHOSTSERVE_DSV4_DP_PARITY=1')
        if build == 'v19d':
            incr = env.get('GHOSTSERVE_DENSE_TP_DIGEST_INCR') == '1'
            audit = env.get('GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE') == '1'
            if incr != audit:
                errors.append(source + ': v19d INCR and AUDIT_NONDECODE must be enabled together')
            if incr and env.get('GHOSTSERVE_DENSE_TP_GATHER') == '1' and env.get('GHOSTSERVE_DENSE_TP_DIGEST_FUSED') != '1':
                errors.append(source + ': v19d INCR plus GATHER requires FUSED')
    return errors


def cell_identity(draw, plan, posture):
    from h10_mc_e5_reader_h13s1 import posture_id
    load = draw.get('h11_load') if isinstance(draw.get('h11_load'), dict) else {}
    return [draw.get('case'), plan.get('flags'), plan.get('control'), draw.get('model'), draw.get('srt'),
            draw.get('config_sha256'), posture_id(posture), draw.get('mode'), protocol_id(draw), load.get('subset_sha256')]


def admission(root, draw_dir):
    from h10_mc_e5_reader_h13s1 import verdict, VALID_VERDICTS
    root, d = Path(root), Path(draw_dir)
    dj = read_json(d / 'draw.json')
    wanted = cell_identity(dj, read_json(d / 'plan.json'), read_json(d / 'posture.json'))
    attempted, counted = [], []
    for prior in sorted((root / 'runs/drills').glob('drill_*')):
        if prior.resolve() == d.resolve() or not (prior / 'draw.json').is_file():
            continue
        old = read_json(prior / 'draw.json')
        if old.get('hold') != 8 or old.get('case') != dj.get('case'):
            continue
        identity = cell_identity(old, read_json(prior / 'plan.json'), read_json(prior / 'posture.json'))
        if identity != wanted:
            continue
        attempted.append(prior.name)
        v = verdict(prior)
        if v.get('global_stop'):
            raise ValueError('a prior draw has a safety stop: ' + prior.name)
        if v['verdict'] in VALID_VERDICTS:
            counted.append(prior.name)
    if len(counted) >= 3 or len(attempted) >= 5:
        raise ValueError(f'cell cap: {len(counted)} valid draws, {len(attempted)} attempts')
    return {'max_valid': 3, 'max_attempts': 5, 'prior_counted': counted, 'prior_attempts': attempted,
            'pass_order': 'one seed in every matrix cell first, then seeds 2 and 3'}


def death_precheck(d, coordinator):
    """Snapshot the current coordinator immediately before dispatch. Its untimed verdict must be absent."""
    d = Path(d)
    raw = Path(coordinator).read_bytes()
    if b'DEATH VERDICT' in raw:
        raise ValueError('a death verdict predates the injected stop')
    record = {'checked_login_ns': time.time_ns(), 'coordinator_bytes': len(raw),
              'coordinator_sha256': hashlib.sha256(raw).hexdigest(), 'death_verdicts': 0}
    (d / 'death_precheck.json').write_text(json.dumps(record, sort_keys=True) + '\n')
    return record


def death_binding(d, events, strict=False, parked=()):
    """Bind coordinator victim, role and generation to member reform and stamped death.

    Legacy logs have no pre-dispatch snapshot. Full legacy verdicts still get identity checks.
    New draws require the snapshot and all three active survivors' timed reform entries.
    """
    d = Path(d)
    stop = read_json(d / 'target_stop.json')
    rank = stop.get('tp_rank')
    raw = (d / 'coordinator.log').read_bytes()
    lines = [s for s in raw.decode(errors='replace').splitlines() if 'DEATH VERDICT' in s]
    pattern = r'DEATH VERDICT gen=(\d+) dead_cp_rank=(\d+) dead_tp_rank=(\d+) role=(\w+) phase=(\d+)'
    matches = [re.search(pattern, s) for s in lines]
    tail_seen = set()
    for m in list(matches) if parked else []:
        if (m and int(m[1]) > 1 and m[4] == 'active' and m[5] == '2' and m[2] == m[3] and int(m[3]) in parked
                and int(m[3]) not in tail_seen):
            tail_seen.add(int(m[3]))
            matches.remove(m)
    if not strict and not any(matches):
        return []
    why = []
    if len(matches) != 1 or not all(matches):
        return ['death evidence requires exactly one complete coordinator verdict']
    gen, cp, victim, role, phase = matches[0].groups()
    if (int(victim), role, phase) != (rank, 'active', '1'):
        why.append('coordinator death victim or role differs from the injected active stop')
    if strict and int(gen) != 1:
        why.append('first injected death must be generation 1')
    if strict:
        before = read_json(d / 'death_precheck.json')
        n = before.get('coordinator_bytes')
        if not (type(n) is int and n >= 0 and len(raw) >= n
                and hashlib.sha256(raw[:n]).hexdigest() == before.get('coordinator_sha256')
                and b'DEATH VERDICT' not in raw[:n] and before.get('death_verdicts') == 0
                and 0 < before['checked_login_ns'] <= stop['login_t_send_ns']):
            why.append('coordinator verdict is not bound to the pre-dispatch snapshot')
        world = read_json(d / 'world_map.before.json')
        members = world.get('members', {})
        victim_member = members.get(str(cp))
        if not (isinstance(victim_member, dict) and victim_member.get('tp_rank') == rank
                and victim_member.get('role') == 'active' and victim_member.get('instance') == 'X'):
            why.append('coordinator CP victim differs from the pre-stop world map')
    entries = {}
    for ro, r, s, *_ in events:
        if '[E37_VERDICT]' in s:
            m = re.search(r'\[E37_VERDICT\] gen=(\d+) dead_tp_rank=(\d+)', s)
            if m and (m[1] != gen or int(m[2]) != rank):
                why.append('member death verdict differs from the injected stop')
        if '[E39_PHASE] phase=reform_entry ' not in s or ro != 'survivor' or r == rank:
            continue
        m = re.search(r'phase=reform_entry role=active tp_rank=(\d+) gen=(\d+) t_ns=(\d+) dead_tp=(\d+)', s)
        if not m or (int(m[1]), m[2], int(m[4])) != (r, gen, rank):
            why.append('reform entry victim, role or generation differs from the injected stop')
            continue
        entries.setdefault(r, []).append(int(m[3]))
        if not stop['death_interval_ns'][0] < int(m[3]):
            why.append('reform entry predates the injected death')
    if strict and (set(entries) != set(range(4)) - {rank} or any(len(v) != 1 for v in entries.values())):
        why.append('not every active survivor has one bound reform entry')
    return list(dict.fromkeys(why))


def agentx_evidence(d, reqs, rank, send_ns, events=()):
    """The post-hoc placement and request phase use the stamped send, never the precheck instant."""
    phases = []
    for i, (s, e) in reqs.items():
        e = e or {}
        start = e.get('start_ns', s['t_ns'])
        end = (e['start_ns'] + round(e['latency_s'] * 1e9)) if e.get('success') else e.get('t_ns', float('inf'))
        if s.get('dp_rank', e.get('dp_rank')) != rank or not start <= send_ns < end:
            continue
        chunks = [(t, n) for t, n in e.get('chunks', []) if t < send_ns]
        tokens = max((n for _, n in chunks), default=0)
        phase = 'decode' if tokens else 'prefill' if e else 'unknown'
        phases.append({'request': i, 'rank_requested': rank, 'phase_at_stop': phase,
                       'tokens_before_stop': tokens if e else None,
                       'request_outcome': ('lost' if e and not e.get('success') else
                                           'resume_candidate' if tokens else 'recomputed' if e else 'unknown')})
    guards, cached = [], []
    for role, r, line, source in events:
        if '[E39_K7]' in line:
            m = re.search(r'protected=(\d+) pages=(\d+)', line)
            if m:
                guards.append({'role': role, 'rank': r, 'protected': int(m[1]), 'pages': int(m[2]), 'source': source})
        m = re.search(r'#cached-token:\s*(\d+)', line)
        if m:
            cached.append({'role': role, 'rank': r, 'tokens': int(m[1]), 'source': source})
    members = {('survivor', r) for r in range(4) if r != rank} | {('spare', rank)}
    d = Path(d)
    place = read_json(d / 'placement.json') if (d / 'placement.json').is_file() else {}
    streams = read_json(d / 'streams.json') if (d / 'streams.json').is_file() else {}
    actual = {str(s['stream']): max((n for n, t in s.get('arrivals', []) if t * 1e9 <= send_ns), default=0)
              for s in streams.get('streams', [])}
    return {'phase_at_stop': phases, 'placement_valid': bool(phases), 'rank_semantics': 'requested route',
            'planned_stop_token': place.get('stop_token'), 'observed_tokens_at_dispatch': actual,
            'k7_guard': guards, 'k7_guard_missing': [f'{ro}:{r}' for ro, r in sorted(members - {
                (x['role'], x['rank']) for x in guards})], 'cached_prefill_tokens': cached,
            'cached_prefill_note': 'server batch totals, not request attribution',
            'limits': AGENTX_LIMITS}


def traffic_coverage(d, reqs, arrivals, send_ns):
    if not (Path(d) / 'draw.json').is_file():
        return []
    draw = read_json(Path(d) / 'draw.json')
    if draw.get('hold') != 8 or not draw.get('load'):
        return []
    protocol_id(draw)
    why = reference_coverage(reqs, arrivals, send_ns)
    if (draw.get('h11_load') or {}).get('schema') == 'e39.h12.longbench_subset.v1':
        # LongBench never repeats an item, so arrivals may end before stop plus 600 s. That is a
        # recorded limit (the scorer prints the arrival end from background.jsonl), not a missing item
        why = [w for w in why if w != 'traffic arrivals end before stop plus 600 seconds']
    return why


def reference_coverage(reqs, arrivals, send_ns):
    if not reqs:
        return ['traffic ledger has no request starts']
    first = min(s['t_ns'] for s, _ in reqs.values())
    why = []
    if send_ns - first < WARMUP_S * 10**9:
        why.append('traffic warm-up is shorter than the registered 300 seconds')
    if arrivals.get('t_ns', 0) < send_ns + TAIL_S * 10**9:
        why.append('traffic arrivals end before stop plus 600 seconds')
    return why


def reference_record(out, topo, client, rate, inputs=None, launch_dir=None, server_log=None):
    """Retain reference identity and existing launch evidence without inferring observed features."""
    d, cfg = Path(out), Path(topo)
    info = read_json(inputs) if inputs else {}
    cfg_sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
    if info and (info.get('config_sha256') != cfg_sha or info.get('model') != client['model']):
        raise ValueError('reference launch input and client config disagree')
    shutil.copyfile(cfg, d / cfg.name)
    meta = dict(model=client['model'], active_node=client['host'], load='sharegpt:' + str(rate),
                dataset='sharegpt', config=str(cfg), config_sha256=cfg_sha, hold=8,
                layout=client['mode'], build=info.get('build'), srt=info.get('srt'),
                features_requested=info.get('features_requested'), feature_limits=info.get('feature_limits'),
                warmup_s=WARMUP_S, post_stop_arrivals_s=TAIL_S, evidence_sources={})
    sources = []
    if inputs:
        sources.append((Path(inputs), 'input_record.json'))
    if launch_dir:
        sources += [(Path(launch_dir) / name, name) for name in ('check_ready.json', 'observed.json')]
    if server_log:
        root = Path(server_log).parent
        sources += [(root / name, name) for name in ('sglang_active_X.log', 'singlestep_env.sh')]
    for path, name in sources:
        if path.is_file():
            shutil.copyfile(path, d / name)
            meta['evidence_sources'][name] = dict(path=str(path), sha256=hashlib.sha256((d / name).read_bytes()).hexdigest())
    (d / 'launch_record.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


H9_ENTRIES = 'harness/data/E39/h9/e5_campaign_entries_h9.json'
H9_POINT = {'low': 'SGL', 'medium': 'SGM', 'high': 'SGH'}
from h10_builds import record as h10_record

FLASH_E5 = {'v18rc10c': (h10_record('v18rc10c')['srt'], 'R10C'), 'v18rc10d': (h10_record('v18rc10d')['srt'], 'R10D'), 'v18rc10e': (h10_record('v18rc10e')['srt'], 'R10E'), 'v18rc10eh12f36': (h10_record('v18rc10eh12f36')['srt'], 'F36'), 'v18rc10eh13s1': (h10_record('v18rc10eh13s1')['srt'], 'F13S'), 'v18rc6e5a': ('bbcb5cf33a704693', 'H9'), 'v18rc9e5a': ('24e827689fd775b4', 'H9R9')}


def registered_entries(root):
    root = Path(root)
    entries = read_json(root / 'harness/data/E39/h8/e5/campaign_entries.json')
    h9 = root / H9_ENTRIES
    if not h9.is_file():
        return entries
    extra = read_json(h9)
    for e in extra:
        parts = e['cell'].split('.') + ['', '', '', '']
        level = e.get('rate_level')
        point_ok = parts[1] == H9_POINT[level] if level in H9_POINT else level == 'none' and not parts[1].startswith('SG')
        if (e.get('hold') != 9 or 'one_node' in e or e.get('seed') != 1 or len(parts) != 8
                or parts[3] != FLASH_E5.get(e.get('build'), ('', 'H9'))[1]
                or parts[2] not in ('M', 'B3') or not point_ok):
            raise ValueError('E5 registration entry is malformed: ' + str(e.get('cell')))
    from h10_mc_campaign_h13s1 import entries as h10_entries
    return entries + extra + h10_entries(root, 'flash')


def rate_binding(root, load, plan_path, ident, build):
    """Bind a DEV comparison rate without changing the baseline random stop."""
    from h8_workloads import validate_rates
    root, plan_path = Path(root), Path(plan_path)
    entries = registered_entries(root)
    matches = [(e, r) for e in entries if 'one_node' not in e for r in (e['rows'] if e.get('hold') == 9 else e['rows'][:1])
               if r[0] == ident]
    if len(matches) != 1:
        raise ValueError('E5 draw must be one registered seed-1 kill cell')
    entry, row = matches[0]
    if entry.get('build') in ('v18rc10c', 'v18rc10d', 'v18rc10e', 'v18rc10eh12f36', 'v18rc10eh13s1'):
        from h10_mc_gate import pending
        reason = pending(root, {'cell': entry['cell']}, entry['rows'])
        if reason:
            raise ValueError(reason)
    nominal = root / row[2]
    if entry['build'] != build or plan_path.resolve() != nominal.resolve() or entry['seed'] != 1:
        raise ValueError('E5 build or original stop plan differs')
    source = root / ('harness/data/E39/h8/rates/' + entry['model'] + '.json')
    raw = source.read_bytes()
    rates = validate_rates(json.loads(raw))
    baseline = root / ('harness/data/E39/prep/pinned_' + entry['capacity_reference_build'] + '.hash')
    from h8_workloads import capacity_pin_matches
    if rates.get('model_key') != entry['model'] or not capacity_pin_matches(rates, entry['model'], entry['capacity_reference_build'], baseline.read_text().strip()):
        raise ValueError('E5 capacity must name this model and its baseline pin')
    level = entry['rate_level'] if entry.get('hold') == 9 else 'medium'
    h11 = entry.get('campaign_hold') in (11, 12, 13, 14, 15) and 'load' in entry
    if h11:
        if load != entry['load'] or load.split(':')[0] not in ('ax11', 'lb11'):
            raise ValueError('E5 load differs from its registered load ' + str(entry['load']))
    elif load != ('' if level == 'none' else 'sharegpt:' + rates['rates'][level]):
        raise ValueError('E5 must use the measured medium rate' if entry.get('hold') != 9
                         else 'E5 load differs from its registered level ' + level)
    plan = read_json(nominal)
    binding = dict(schema='e39.h8.e5.rate.v1', source=str(source), source_sha256=hashlib.sha256(raw).hexdigest(),
        capacity=rates, capacity_reference_build=entry['capacity_reference_build'], baseline_srt=rates['case_key'].split('|')[2],
        level=level, load=load, case=plan['case'], plan_sha256=hashlib.sha256(nominal.read_bytes()).hexdigest(),
        cell=entry['cell'], draw=ident, build=build, model=entry['model'], evidence_class='DEV',
        candidate_srt=(root / ('harness/data/E39/prep/pinned_' + build + '.hash')).read_text().strip())
    if entry.get('hold') == 9:
        binding['hold'] = 9
    if h11:
        binding['h11_load'] = load
    return binding


def archived_rate_ok(d, draw, plan):
    from h8_workloads import validate_rates
    try:
        d = Path(d)
        raw = (d / 'e5_rate_binding.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != draw.get('e5_rate_binding_sha256'):
            return False
        obj = json.loads(raw)
        if not __import__('h10_mc_campaign_h13s1').archived_entry(d, draw, obj):
            return False
        rates = validate_rates(obj['capacity'])
        build = {'flash': 'v18rc6e5a', 'q3moe': 'v19d', 'l70b': 'v19d'}[obj['model']]
        if obj['model'] == 'flash' and obj.get('hold') == 9 and obj.get('build') in FLASH_E5:
            build = obj['build']  # or, each with its own srt and cell suffix
        expected_srt = '2dcbde9cd38e842d' if obj['model'] == 'flash' else 'c1952b23ddf667e0'
        candidate_srt = FLASH_E5[build][0] if obj['model'] == 'flash' else 'c23cc7726b8448fd'
        model_prefix = {'flash': 'FL', 'q3moe': 'Q3M', 'l70b': 'L70'}[obj['model']]
        method = __import__('h10_mc_campaign_h13s1').method(draw)
        suffix = 'E5A' if obj['model'] == 'flash' else 'E5D'
        if obj.get('h11_load') is not None:
            return (obj['schema'] == 'e39.h8.e5.rate.v1' and obj.get('hold') == 9 and obj['level'] == 'none'
                and obj['evidence_class'] == 'DEV' and obj['build'] == build
                and draw['build'] == 'sglang-up-' + build + '-fs1'
                and obj['candidate_srt'] == draw['srt'] == candidate_srt
                and obj['draw'] == d.name.removeprefix('drill_')
                and obj['load'] == draw['load'] == obj['h11_load'] and obj['load'].split(':')[0] in ('ax11', 'lb11')
                and obj['case'] == plan['case'] == 'CORE0_W4'
                and hashlib.sha256((d / 'plan.json').read_bytes()).hexdigest() == obj['plan_sha256']
                and rates.get('model_key') == obj['model'])
        if obj.get('hold') == 9:
            level = obj['level']
            tag = '_SG' + rates['rates'][level].replace('.', 'p')
            case = ('OLK_W1' + ('B3' if method == 'B3' else '') + tag + '_H2' if obj['model'] == 'flash' else
                    'DTP_' + obj['model'].upper() + '_T1' + ('B3' if method == 'B3' else '') + tag)
            return (obj['schema'] == 'e39.h8.e5.rate.v1' and level in H9_POINT
                and obj['evidence_class'] == 'DEV' and obj['build'] == build
                and draw['build'] == 'sglang-up-' + build + '-fs1'
                and obj['candidate_srt'] == draw['srt'] == candidate_srt
                and obj['draw'] == d.name.removeprefix('drill_')
                and obj['cell'] == model_prefix + '.' + H9_POINT[level] + '.' + method + '.' + (FLASH_E5[build][1] if obj['model'] == 'flash' else 'H9')
                and obj['load'] == draw['load'] == 'sharegpt:' + rates['rates'][level]
                and obj['case'] == plan['case'] == case
                and hashlib.sha256((d / 'plan.json').read_bytes()).hexdigest() == obj['plan_sha256']
                and rates.get('model_key') == obj['model']
                and obj['baseline_srt'] == rates['case_key'].split('|')[2] in ({'2dcbde9cd38e842d', 'bbcb5cf33a704693'} if obj['model'] == 'flash' else {expected_srt}))
        case = ('OLK_W1' + ('B3' if method == 'B3' else '') + '_SG2_H2' if obj['model'] == 'flash' else
                'DTP_' + obj['model'].upper() + '_T1' + ('B3' if method == 'B3' else '') + '_SG2')
        return (obj['schema'] == 'e39.h8.e5.rate.v1' and obj['level'] == 'medium'
            and obj['evidence_class'] == 'DEV' and obj['build'] == build
            and draw['build'] == 'sglang-up-' + build + '-fs1'
            and obj['candidate_srt'] == draw['srt'] == candidate_srt
            and obj['draw'] == d.name.removeprefix('drill_')
            and obj['cell'] == model_prefix + '.SGM.' + method + '.' + suffix
            and obj['load'] == draw['load'] == 'sharegpt:' + rates['rates']['medium']
            and obj['case'] == plan['case'] == case
            and hashlib.sha256((d / 'plan.json').read_bytes()).hexdigest() == obj['plan_sha256']
            and rates.get('model_key') == obj['model']
            and obj['baseline_srt'] == rates['case_key'].split('|')[2] in ({'2dcbde9cd38e842d', 'bbcb5cf33a704693'} if obj['model'] == 'flash' else {expected_srt}))
    except (OSError, ValueError, KeyError, TypeError):
        return False
