#!/usr/bin/env python3
"""Prepare an owned DRAM group and prove complete cleanup after its owners exit."""
import argparse
import ctypes
import contextlib
import fcntl
import math
import stat
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

from size_defaults import GEOMETRY, sizes

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'ghostserve_e39_dram_'


def site_env():
    """The node checks run this file over ssh without the site env: add each MENDSET_ and HF_ value of harness/site.env
    that the environment lacks (a value already set wins)."""
    if os.environ.get('MENDSET_RUNS') and os.environ.get('MENDSET_BUILDS'):
        return
    out = subprocess.run(['bash', '-c', 'source "$1" > /dev/null 2>&1 && env -0', '_', str(ROOT / 'harness/site.env')],
                         capture_output=True, timeout=30)
    if out.returncode:
        raise SystemExit('dram_config.py: the site variables are unset and harness/site.env did not load')
    for item in out.stdout.split(b'\0'):
        key, sep, value = item.decode().partition('=')
        if sep and key.startswith(('MENDSET_', 'HF_')):
            os.environ.setdefault(key, value)


site_env()
RECEIPT_ROOT = Path(os.environ['MENDSET_RUNS'], 'dram/receipts')


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def atomic(path, value, exclusive=False):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    try:
        with temp.open('xb') as output:
            output.write(encoded(value))
            output.flush()
            os.fsync(output.fileno())
        if exclusive:
            os.link(temp, path)
            temp.unlink()
        else:
            os.replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def component(value):
    if not isinstance(value, str) or value in ('', '.', '..') or not re.fullmatch(r'[A-Za-z0-9_.-]+', value):
        raise ValueError('invalid launch identity component')
    return value


def cpulist(value):
    result = []
    for part in value.strip().split(','):
        bounds = [int(x) for x in part.split('-')]
        if len(bounds) == 1:
            result.append(bounds[0])
        elif len(bounds) == 2 and bounds[0] <= bounds[1]:
            result.extend(range(bounds[0], bounds[1] + 1))
        else:
            raise ValueError('invalid CPU range')
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise ValueError('invalid CPU allocation')
    return sorted(result)


def cgroup_headroom(leaf, mount):
    leaf, mount = Path(leaf).resolve(), Path(mount).resolve()
    if not leaf.is_relative_to(mount):
        raise ValueError('cgroup leaf escapes its mount')
    rows = []
    path = leaf
    while True:
        maximum_path, current_path = path / 'memory.max', path / 'memory.current'
        # The unified root can lack memory controller counters. Every child must have them.
        if not maximum_path.exists() and path == mount and not current_path.exists():
            break
        maximum = maximum_path.read_text().strip()
        current = int(current_path.read_text())
        if current < 0 or (maximum != 'max' and int(maximum) < 0):
            raise ValueError('invalid cgroup memory counters')
        rows.append(dict(path=str(path), maximum=maximum, current=current,
                         headroom=None if maximum == 'max' else int(maximum) - current))
        if path == mount:
            break
        path = path.parent
    finite = [row for row in rows if row['headroom'] is not None]
    if not rows:
        raise ValueError('no cgroup memory accounting')
    limiting = min(finite, key=lambda row: row['headroom']) if finite else rows[0]
    return limiting, rows


def local_facts(proc_root, sys_root, tmpfs_root):
    proc_root, sys_root, tmpfs_root = map(Path, (proc_root, sys_root, tmpfs_root))
    cards = []
    for device in sorted((sys_root / 'bus/pci/devices').iterdir()):
        if (device / 'vendor').read_text().strip() == '0x10de' and (device / 'class').read_text().strip().startswith('0x03'):
            cards.append(int((device / 'numa_node').read_text()))
    selected = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    indices = [int(x) for x in selected.split(',')] if selected else list(range(len(cards)))
    if len(indices) != 4 or len(set(indices)) != 4 or any(i < 0 or i >= len(cards) for i in indices):
        raise ValueError('complete four-GPU group in PCI order required')
    if os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('CUDA_DEVICE_ORDER=PCI_BUS_ID required')
    members = [cards[i] for i in indices]
    if min(members) < 0:
        raise ValueError('GPU NUMA placement unavailable')
    nodes = {}
    for node in sorted(set(members)):
        base = sys_root / 'devices/system/node' / ('node' + str(node))
        meminfo = base / 'meminfo'
        text = meminfo.read_text()
        free = re.search(r'MemFree:\s+(\d+)\s+kB', text)
        if free is None:
            raise ValueError('missing NUMA free bytes')
        # clean file cache is reclaimable (Active(file) + Inactive(file) - Mapped - Dirty - Writeback, the
        # NUMA_RECLAIM rule). A previous load's weight page cache no longer refuses the placement. The
        # runtime's own check at arm is unchanged.
        kb = {k: int(v) for k, v in re.findall(r'Node \d+ (\S+):\s+(\d+) kB', text)}  # full field names, as the pin parses
        reclaim = max(0, kb.get('Active(file)', 0) + kb.get('Inactive(file)', 0) - kb.get('Mapped', 0) - kb.get('Dirty', 0)
                      - kb.get('Writeback', 0)) * 1024
        nodes[str(node)] = dict(cpus=cpulist((base / 'cpulist').read_text()), free_bytes=int(free[1]) * 1024 + reclaim,
                               memfree_bytes=int(free[1]) * 1024, reclaimable_bytes=reclaim, meminfo_path=str(meminfo))
    relative = [line.split(':', 2)[2] for line in (proc_root / 'self/cgroup').read_text().splitlines() if line.startswith('0::')]
    if len(relative) != 1 or '..' in Path(relative[0]).parts:
        raise ValueError('unified cgroup memory accounting required')
    mount = sys_root / 'fs/cgroup'
    leaf = mount / relative[0].lstrip('/')
    limiting, chain = cgroup_headroom(leaf, mount)
    stats = os.statvfs(tmpfs_root)
    return dict(node=socket.gethostname(), gpu_numa_nodes=members, numa=nodes,
                allocation_cpus=sorted(os.sched_getaffinity(0)), cgroup_root=limiting['path'],
                cgroup_leaf=str(leaf), cgroup_mount=str(mount), cgroup_chain=chain,
                proc_root=str(proc_root), tmpfs_root=str(tmpfs_root),
                tmpfs_total_bytes=stats.f_blocks * stats.f_frsize, tmpfs_free_bytes=stats.f_bavail * stats.f_frsize)


def require_tmpfs(path):
    buffer = ctypes.create_string_buffer(256)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.statfs(os.fsencode(path), ctypes.byref(buffer)) != 0:
        raise OSError(ctypes.get_errno(), 'statfs failed')
    if ctypes.c_long.from_buffer(buffer).value != 0x01021994:
        raise ValueError('DRAM roots must be tmpfs')


def owned_process(process):
    """Use live credentials, since proc directory ownership can change."""
    try:
        status = (process / 'status').read_text()
    except PermissionError:
        # A hidden foreign status must not require access to its fd table.
        if process.stat().st_uid != os.getuid():
            return False
        raise
    uids = re.search(r'^Uid:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$', status, re.M)
    if uids is None:
        raise ValueError('cannot prove live process credentials')
    return os.getuid() in map(int, uids.groups())


def users_of(root, proc_root):
    """Commit each positive match before inspecting another racing proc entry."""
    found = set()
    needle = str(root)
    # the cleanup's own ancestors (the ssh session's privilege-separated sshd has an unreadable fd table)
    # cannot hold the group, so they never veto it. Every other owned process is still inspected.
    ancestors, pid = set(), os.getppid()
    while pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        try:
            pid = int((Path(proc_root) / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    for process in Path(proc_root).iterdir():
        if not process.name.isdecimal() or int(process.name) == os.getpid() or int(process.name) in ancestors:
            continue
        pid = int(process.name)
        try:
            if not owned_process(process):
                continue
            for name in ('cmdline', 'maps', 'environ'):
                try:
                    content = (process / name).read_bytes().replace(b'\0', b' ').decode(errors='replace')
                    if needle in content:
                        found.add(pid)
                except (FileNotFoundError, ProcessLookupError):
                    if process.exists():
                        raise ValueError('cannot prove ownership after a missing proc field')
            try:
                descriptors = list((process / 'fd').iterdir())
            except (FileNotFoundError, ProcessLookupError):
                if process.exists():
                    raise ValueError('cannot inspect live process descriptors')
                continue
            for descriptor in descriptors:
                try:
                    if needle in os.readlink(descriptor):
                        found.add(pid)
                except (FileNotFoundError, ProcessLookupError):
                    # A closed descriptor says nothing about earlier map evidence.
                    continue
            try:
                if needle in os.readlink(process / 'cwd'):
                    found.add(pid)
            except FileNotFoundError:
                pass
        except (FileNotFoundError, ProcessLookupError):
            if process.exists():
                raise ValueError('cannot prove live process identity')
        except PermissionError as exc:
            # A PID can exit or change credentials between the uid check and
            # a protected read. Never turn a foreign process into a veto.
            try:
                if not owned_process(process):
                    continue
            except (FileNotFoundError, ProcessLookupError):
                if not process.exists():
                    continue
            except PermissionError:
                pass
            raise ValueError('cannot prove group files are unused') from exc
    return sorted(found)


def empty_twice(owned, proc, timeout_s=30, poll_s=0.1):
    end = time.monotonic() + timeout_s
    empty = 0
    while True:
        owners = users_of(owned, proc)
        empty = 0 if owners else empty + 1
        if empty == 2:
            return
        if time.monotonic() >= end:
            raise ValueError('group still has live file owners or lacks two empty scans: ' + str(owners))
        time.sleep(min(poll_s, max(0, end - time.monotonic())))


def generate(model, facts, launch_id, draw_dir, log_bytes, tokens, base_tokens, lifetime_s, root=ROOT, batch=None):
    component(launch_id)
    component(facts['node'])
    if base_tokens != GEOMETRY[model]['base_tokens']:
        raise ValueError('command and registered base token capacity differ')
    if type(lifetime_s) is not int or lifetime_s <= 60:
        raise ValueError('lifetime must exceed the full service deadline')
    value = sizes(model, tokens, batch, root)
    if log_bytes != value['log_bytes']:
        raise ValueError('launch log capacity differs from runtime size_defaults')
    members = facts['gpu_numa_nodes']
    if len(members) != 4 or any(type(n) is not int or n < 0 for n in members) or len(set(members)) != 4:
        raise ValueError('registered GH200 placement requires four distinct local GPU NUMA nodes')
    allocated = set(facts['allocation_cpus'])
    if model == 'flash':
        service = sorted(allocated & set(facts['numa'][str(members[0])]['cpus']))[:value['service_cores']]
    else:
        nodes = sorted(set(members))
        if value['service_cores'] % len(nodes):
            raise ValueError('service cores must divide across bank NUMA nodes')
        per_node = value['service_cores'] // len(nodes)
        service = []
        for node in nodes:
            local = sorted(allocated & set(facts['numa'][str(node)]['cpus']))[:per_node]
            if len(local) != per_node:
                raise ValueError('allocation lacks bank-local service CPUs')
            service.extend(local)
    if len(service) != value['service_cores'] or not allocated - set(service):
        raise ValueError('allocation lacks service and scheduler CPUs')
    reserve = (facts['tmpfs_total_bytes'] + 4) // 5
    budget = value['host_bytes']
    if facts['tmpfs_free_bytes'] < budget + reserve:
        raise ValueError('live tmpfs cannot retain runtime budget and reserve')
    limiting, chain = cgroup_headroom(facts.get('cgroup_leaf', facts['cgroup_root']),
                                       facts.get('cgroup_mount', facts['cgroup_root']))
    if limiting['headroom'] is not None and limiting['headroom'] < budget + reserve:
        raise ValueError('ancestor cgroup lacks protection budget and reserve')
    cgroup = Path(limiting['path'])
    by_node = {str(node): value['numa_bytes'][rank] for rank, node in enumerate(members)}
    if model == 'flash':
        key = str(members[0])
        by_node[key] += value['numa_reserve_bytes']
    if any(need > facts['numa'][node]['free_bytes'] for node, need in by_node.items()):
        raise ValueError('live NUMA placement lacks runtime budget and reserve')
    tmpfs, draw = Path(facts['tmpfs_root']).resolve(), Path(draw_dir).resolve()
    draw.mkdir(parents=True, exist_ok=True)
    config_path, receipt_path = draw / (facts['node'] + '.config.json'), draw / (facts['node'] + '.launch.json')
    if config_path.exists() or receipt_path.exists():
        raise ValueError('launch artifacts already exist')
    owned = tmpfs / (PREFIX + launch_id)
    if owned.exists() or owned.is_symlink():
        raise ValueError('owned root already exists')
    group = 'parity_' + launch_id
    prefix = PREFIX + launch_id + '_' + group + '_g0'
    lifetime = owned / 'control' / (prefix + '_lifetime.json')
    common = dict(launch_id=launch_id, generation=0, group_lifetime_path=str(lifetime))
    if model == 'flash':
        cfg = dict(common, root=str(owned / 'banks'), log_root=str(owned / 'logs'), cgroup_root=str(cgroup),
                   proc_root=facts['proc_root'], group=group, node=facts['node'], members=list(range(4)),
                   cpus=service, numa_node=members[0], budget_bytes=budget, reserve_bytes=reserve,
                   numa_reserve_bytes=value['numa_reserve_bytes'], log_numa_nodes=members,
                   workspace_bytes=value['workspace_bytes'], log_bytes=log_bytes, lag_bytes=value['retained_bytes'],
                   metadata_bytes=value['metadata_bytes'], journal_bytes=value['journal_bytes'],
                   tile_bytes=value['tile_bytes'], verify_bytes=0, admission_only=os.environ.get('GHOSTSERVE_DSV4_DP_RESUME') == '1',
                   chunk=32, lag_epochs=128, fold_epochs=8, min_publish_cpus=16,
                   deadline_s=60, poll_s=0.01, lifetime_s=lifetime_s)
    else:
        cfg = dict(common, group_uuid=group, bank_root=str(owned / 'banks'), control_root=str(owned / 'control'),
                   service_log=str(owned / 'control' / (prefix + '_service.log')),
                   cgroup_limit_path=str(cgroup / 'memory.max'), cgroup_current_path=str(cgroup / 'memory.current'),
                   bank_mode='clone', transport='staged', chunk_epochs=128, tile_count=3, tile_bytes=64 << 20,
                   advance_max_epochs=128, advance_max_bytes=value['max_step_log_bytes'],
                   cpu_set=service, bank_numa_nodes=sorted(set(members)), numa_budget_bytes=by_node,
                   numa_meminfo_paths={n: facts['numa'][n]['meminfo_path'] for n in by_node},
                   host_budget_bytes=budget, workspace_budget_bytes=value['workspace_bytes'],
                   tmpfs_reserve_bytes=reserve, clone_bytes=min(64 << 20, value['workspace_bytes'] // 8),
                   prefault_bytes=value['image'], memlock_budget_bytes=log_bytes + 3 * (64 << 20),
                   verify_budget_bytes=0, shadow_budget_bytes=0, max_step_log_bytes=value['max_step_log_bytes'],
                   retention_step_hz=value['retention_step_hz'], advance_budget_s=value['advance_budget_s'],
                   publish_timeout_s=value['publish_timeout_s'], fold_budget_s=value['fold_budget_s'],
                   max_unpublished_bytes=value['max_unpublished_bytes'], max_unpublished_s=value['max_unpublished_s'],
                   publish_trigger_bytes=value['publish_trigger_bytes'], arm_timeout_s=600, fault_timeout_s=180,
                   poll_s=0.01, exit_timeout_s=30,
                   members=[dict(rank=r, host=facts['node'], numa_node=n, gpu_numa_node=n,
                       log_prefix=str(owned / 'control' / (prefix + '_rank' + str(r))),
                       log_bytes=log_bytes, log_slots=value['log_slots']) for r, n in enumerate(members)])
    receipt = dict(schema='e39.h10.dram.launch.v2', phase='intent', launch_id=launch_id, node=facts['node'],
                   model=model, build=value['build'], owned_root=str(owned), config=str(config_path),
                   config_value=cfg, config_sha256=hashlib.sha256(encoded(cfg)).hexdigest(),
                   tmpfs_device=tmpfs.stat().st_dev, owner_uid=os.getuid(), facts=dict(facts, cgroup_chain=chain),
                   budget_bytes=budget, evidence_root=str(draw.parent / 'evidence' if draw.is_relative_to(RECEIPT_ROOT.parent) else RECEIPT_ROOT.parent / 'evidence'), service_cpus=service, scheduler_cpus=sorted(allocated - set(service)))
    # This durable receipt is the first mutation before any tmpfs mkdir.
    atomic(receipt_path, receipt, exclusive=True)
    created = False
    try:
        owned.mkdir(mode=0o700)
        created = True
        atomic(owned / 'launch-intent.json', receipt, exclusive=True)
        for name in ('banks', 'logs', 'control'):
            (owned / name).mkdir(mode=0o700)
        atomic(config_path, cfg, exclusive=True)
        atomic(lifetime, dict(launch_id=launch_id, active=True), exclusive=True)
        receipt['phase'] = 'prepared'
        atomic(receipt_path, receipt)
        return cfg, receipt_path
    except BaseException:
        if created:
            # No command has been executed. A partial preparation owns only this new group.
            empty_twice(owned, facts['proc_root'], timeout_s=1, poll_s=0.01)
            shutil.rmtree(owned)
        raise


def checked_group(receipt):
    owned = Path(receipt['owned_root'])
    tmpfs = Path(receipt['facts']['tmpfs_root']).resolve()
    if (owned.is_symlink() or owned.parent != tmpfs or owned.name != PREFIX + component(receipt['launch_id'])
            or receipt['owner_uid'] != os.getuid()):
        raise ValueError('unsafe owned group identity')
    if owned.exists():
        for path in [owned, *owned.rglob('*')]:
            stat = path.lstat()
            if path.is_symlink() or stat.st_uid != os.getuid() or stat.st_dev != receipt['tmpfs_device']:
                raise ValueError('unsafe file in owned cleanup set')
    return owned


def evidence_directory(receipt_path, receipt):
    requested = Path(receipt.get('evidence_root', RECEIPT_ROOT.parent / 'evidence'))
    resolved = requested.resolve()
    if not resolved.is_relative_to(RECEIPT_ROOT.parent.resolve()):
        raise ValueError('cleanup evidence must be under the site run folder')
    return resolved / component(receipt['launch_id']) / component(receipt['node'])


def cleanup_bound(group_bytes=None, outer=False, root=ROOT):
    profile = json.loads((Path(root) / 'harness/start/cleanup_profile.json').read_text())
    group_bytes = profile['largest_group_bytes'] if group_bytes is None else group_bytes
    if type(group_bytes) is not int or group_bytes < 0:
        raise ValueError('invalid cleanup group bytes')
    # Two owner waits, three runtime invocations and measured byte-scaled removal.
    measured = profile['fixed_seconds'] + group_bytes / profile['group_bytes_per_second']
    single = math.ceil(3 * measured)
    return 2 * single + 60 if outer else single


@contextlib.contextmanager
def cleanup_lock(receipt):
    tmpfs = Path(receipt['facts']['tmpfs_root'])
    path = tmpfs / ('.' + PREFIX + component(receipt['launch_id']) + '.cleanup.lock')
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_uid != os.getuid() or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('unsafe cleanup lock')
        end = time.monotonic() + cleanup_bound(receipt['budget_bytes'])
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise TimeoutError('cleanup lock deadline expired')
                time.sleep(0.1)
        yield
    finally:
        os.close(fd)


def metadata_snapshot(owned, evidence):
    evidence.mkdir(parents=True, exist_ok=True)
    inventory = []
    for source in sorted(owned.rglob('*')):
        info = source.lstat()
        if source.is_symlink() or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise ValueError('unsafe cleanup evidence artifact')
        relative = source.relative_to(owned)
        metadata = source.suffix in ('.json', '.idx', '.log') and info.st_size < (64 << 20)
        inventory.append(dict(path=str(relative), bytes=info.st_size, metadata=metadata))
        if source.is_file() and metadata:
            target = evidence / 'metadata' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    atomic(evidence / 'inventory.json', inventory)


RUNTIME_MODULE = {
    'v18rc10c': ('flash-mendset', '62015cd02db1769c03f085723de97e9da6add72b3d37a2d0d71a1363d6e11896'),
    'v19d8c': ('dense-mendset', '01518755c396c20ac342d7fcb964f7b77a3bcf47fabdaae16ade0bcd7bd970c8'),
}


def runtime_call(receipt, config_path, action, evidence=None):
    sys.path.insert(0, str(ROOT / 'harness/lib'))
    from h10_builds import pin_path
    tree = pin_path(receipt['build'], ROOT)
    module = 'dsv4_parity_lifecycle.py' if receipt['model'] == 'flash' else 'dsv4_parity_service.py'
    if receipt['build'] in RUNTIME_MODULE:
        shipped, want = RUNTIME_MODULE[receipt['build']]
        tree = tree.parent / shipped
        if hashlib.sha256((tree / 'python/sglang/srt/managers' / module).read_bytes()).hexdigest() != want:
            raise ValueError('the DRAM runtime module in ' + str(tree) + ' is not the one of record')
    command = [sys.executable, '-B', '-S', str(tree / 'python/sglang/srt/managers' / module), '--config', str(config_path)]
    if action == 'count':
        command += ['--count']
    else:
        command += ['--evidence' if receipt['model'] == 'flash' else '--cleanup', str(evidence)]
    limit = 30 if action == 'count' else cleanup_bound(receipt['budget_bytes']) - 121
    result = subprocess.run(command, capture_output=True, text=True, timeout=max(1, limit),
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if result.returncode:
        raise ValueError('runtime ' + action + ' refused: ' + result.stderr[-2000:])
    if action == 'count':
        return int(result.stdout.strip())
    return result.stdout


def cleanup(receipt_path, runtime=runtime_call):
    path = Path(receipt_path)
    if path.is_symlink():
        raise ValueError('receipt must not be a link')
    receipt = json.loads(path.read_text())
    with cleanup_lock(receipt):
        _cleanup_locked(path, receipt, runtime)


def _cleanup_locked(path, receipt, runtime):
    started = time.monotonic()
    owned = checked_group(receipt)
    proc = receipt['facts']['proc_root']
    cfg = receipt['config_value']
    if hashlib.sha256(encoded(cfg)).hexdigest() != receipt['config_sha256']:
        raise ValueError('cleanup configuration differs from intent')
    config_path = Path(receipt['config'])
    if config_path.is_symlink():
        raise ValueError('config must not be a link')
    if config_path.exists() and hashlib.sha256(config_path.read_bytes()).hexdigest() != receipt['config_sha256']:
        raise ValueError('cleanup config changed')
    empty_twice(owned, proc)
    lifetime = Path(cfg['group_lifetime_path'])
    if not lifetime.is_relative_to(owned):
        raise ValueError('lifetime escapes group')
    if lifetime.parent.exists():
        atomic(lifetime, dict(launch_id=receipt['launch_id'], active=False))
    if not config_path.exists():
        atomic(config_path, cfg, exclusive=True)
    evidence = evidence_directory(path, receipt)
    evidence.mkdir(parents=True, exist_ok=True)
    atomic(evidence / 'launch.json', receipt)
    # Stable destinations let the runtime finish its own interrupted inventory and deletion.
    count_before = runtime(receipt, config_path, 'count')
    runtime(receipt, config_path, 'cleanup', evidence / 'runtime')
    if runtime(receipt, config_path, 'count') != 0:
        raise ValueError('runtime group count is not zero')
    # The dense API can copy sub-64-MiB payloads. Keep only metadata in final evidence.
    for item in (evidence / 'runtime').rglob('*'):
        if item.is_file() and item.suffix not in ('.json', '.idx', '.log'):
            item.unlink()
    empty_twice(owned, proc)
    checked_group(receipt)
    if owned.exists():
        metadata_snapshot(owned, evidence)
        shutil.rmtree(owned)
    if owned.exists() or users_of(owned, proc):
        raise ValueError('group down proof failed')
    proof = dict(schema='e39.h10.dram.down.v3', launch_id=receipt['launch_id'],
        node=receipt['node'], config_sha256=receipt['config_sha256'], owned_root=str(owned),
        runtime_count_before=count_before, runtime_count_after=0, remaining=[], owners=[],
        evidence=str(evidence), elapsed_s=time.monotonic()-started,
        cleanup_bound_s=cleanup_bound(receipt['budget_bytes']), group_bytes=receipt['budget_bytes'])
    atomic(path.with_suffix('.down.json'), proof)
    atomic(evidence / 'down.json', proof)


def receipt_candidates(draw_dir, launch_id):
    draw_dir = Path(draw_dir)
    roots = [draw_dir, RECEIPT_ROOT]
    # Old interrupted preparations placed durable intent in an owning lane checkout.
    if draw_dir.name == 'dram' and draw_dir.parent.name == 'logs':
        roots.extend(p / 'logs/dram' for p in Path(os.environ['MENDSET_RUNS'], 'lanes').glob('*') if p.is_dir())
    return sorted({p for root in roots for p in (root / launch_id).glob('*.launch.json')})


def cleanup_launch(draw_dir, launch_id, archive=None, tmpfs_root='/dev/shm', proc_root='/proc', runtime=runtime_call):
    launch_id = component(launch_id)
    directory, node = Path(draw_dir) / launch_id, socket.gethostname()
    receipts = []
    for path in receipt_candidates(draw_dir, launch_id):
        if path.is_symlink():
            raise ValueError('cleanup receipt is a link')
        value = json.loads(path.read_text())
        if value['node'] == node:
            if value['launch_id'] != launch_id or value['facts']['tmpfs_root'] != str(Path(tmpfs_root).resolve()):
                raise ValueError('cross-launch cleanup receipt')
            cleanup(path, runtime)
            receipts.append(path)
    owned = Path(tmpfs_root) / (PREFIX + launch_id)
    if owned.exists():
        backup = owned / 'launch-intent.json'
        if backup.is_file() and not backup.is_symlink():
            value = json.loads(backup.read_text())
            if value['launch_id'] != launch_id or value['node'] != node or value['owned_root'] != str(owned):
                raise ValueError('local intent belongs to another launch')
            # Recovery receipt and evidence stay on work storage, never in the main checkout.
            directory = evidence_directory(backup, value) / 'receipt'
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (node + '.launch.json')
            if path.exists() and json.loads(path.read_text()) != value:
                raise ValueError('conflicting recovery receipt')
            if not path.exists():
                atomic(path, value, exclusive=True)
            cleanup(path, runtime)
            receipts.append(path)
        else:
            lifetime = owned / 'lifetime.json'
            if owned.is_symlink() or not lifetime.is_file() or lifetime.is_symlink():
                raise ValueError('receiptless group has no trustworthy lifetime or common receipt')
            value = json.loads(lifetime.read_text())
            if value.get('launch_id') != launch_id:
                raise ValueError('receiptless lifetime names another launch')
            receipt = dict(owned_root=str(owned), launch_id=launch_id, node=node,
                           owner_uid=os.getuid(), tmpfs_device=Path(tmpfs_root).stat().st_dev,
                           budget_bytes=sum(p.stat().st_size for p in owned.rglob('*') if p.is_file()),
                           facts=dict(tmpfs_root=str(tmpfs_root)))
            if archive is not None and Path(archive).resolve().is_relative_to(RECEIPT_ROOT.parent.resolve()):
                receipt['evidence_root'] = str(Path(archive).resolve())
            with cleanup_lock(receipt):
                empty_twice(owned, proc_root)
                checked_group(receipt)
                metadata_snapshot(owned, evidence_directory(lifetime, receipt))
                shutil.rmtree(owned)
    if owned.exists():
        raise ValueError('group remains after cleanup-launch')
    return len(receipts)


def count_groups(tmpfs_root='/dev/shm'):
    return sum(1 + sum(1 for _ in p.rglob('*')) if p.is_dir() and not p.is_symlink() else 1
               for p in Path(tmpfs_root).glob(PREFIX + '*') if p.lstat().st_uid == os.getuid())


def cleanup_dead(draw_dir, archive, tmpfs_root='/dev/shm', proc_root='/proc', runtime=runtime_call):
    for owned in sorted(Path(tmpfs_root).glob(PREFIX + '*')):
        if owned.is_symlink() or not owned.is_dir() or owned.stat().st_uid != os.getuid():
            raise ValueError('unexpected DRAM group path')
        launch = component(owned.name[len(PREFIX):])
        # Require no process referring to this launch ID or the group, twice, before deactivation.
        empty_twice(launch, proc_root, timeout_s=1)
        empty_twice(owned, proc_root, timeout_s=1)
        cleanup_launch(draw_dir, launch, archive, tmpfs_root, proc_root, runtime)
    if count_groups(tmpfs_root):
        raise ValueError('node DRAM clean count is not zero')
    return 0


def cleanup_lane(lane_root, archive=None):
    lane_root = Path(lane_root)
    text = (lane_root / 'logs/singlestep_env.sh').read_text()
    identities = re.findall(r"^export GHOSTSERVE_LAUNCH_ID=['\"]?([A-Za-z0-9_.-]+)['\"]?$", text, re.M)
    if len(identities) != 1:
        raise ValueError('lane cleanup requires one launch identity')
    cleanup_launch(lane_root / 'logs/dram', identities[0], archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    single = sub.add_parser('cleanup')
    single.add_argument('--receipt', type=Path, required=True)
    for action in ('cleanup-launch', 'cleanup-dead'):
        clean = sub.add_parser(action)
        clean.add_argument('--draw-dir', type=Path, required=True)
        clean.add_argument('--archive', type=Path)
        if action == 'cleanup-launch':
            clean.add_argument('--launch-id', required=True)
    lane = sub.add_parser('cleanup-lane')
    lane.add_argument('--lane-root', type=Path, required=True)
    lane.add_argument('--archive', type=Path)
    bound = sub.add_parser('bound')
    bound.add_argument('--outer', action='store_true')
    sub.add_parser('count')
    args = parser.parse_args()
    if args.action == 'bound':
        print(cleanup_bound(outer=args.outer))
    elif args.action == 'cleanup':
        cleanup(args.receipt)
    elif args.action == 'cleanup-launch':
        cleanup_launch(args.draw_dir, args.launch_id, args.archive)
    elif args.action == 'cleanup-lane':
        cleanup_lane(args.lane_root, args.archive)
    elif args.action == 'cleanup-dead':
        cleanup_dead(args.draw_dir, args.archive or args.draw_dir / 'orphan-evidence')
    else:
        print(count_groups())


if __name__ == '__main__':
    main()
