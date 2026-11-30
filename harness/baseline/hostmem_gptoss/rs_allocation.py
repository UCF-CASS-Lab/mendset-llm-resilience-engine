"""RS allocation admission, draw transport, and exact client process ownership."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

from rs_client_pool import registered_capacity, size_pool
from rs_runtime import read, write

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'harness/lib'))
from kill_stamp import _pidfd_open, _pidfd_send_signal  # noqa: E402


def local_host():
    return socket.gethostname().split('.')[0]


def allocation(placement, job):
    host = placement['active_host']
    if local_host() != host or host not in placement['reserved_hosts']:
        raise ValueError('RS must execute on its reserved active allocation node')
    result = subprocess.run(['scontrol', 'show', 'job', '--oneliner', str(job)],
                            text=True, capture_output=True, check=True, timeout=15)
    fields = dict(word.split('=', 1) for word in result.stdout.split() if '=' in word)
    uid = re.search(r'\((\d+)\)$', fields.get('UserId', ''))
    if (fields.get('JobId') != str(job) or fields.get('JobState') != 'RUNNING'
            or not uid or int(uid[1]) != os.getuid()):
        raise ValueError('RS allocation is not running or is not owned by this uid')
    nodes = subprocess.run(['scontrol', 'show', 'hostnames', fields['NodeList']],
                           text=True, capture_output=True, check=True, timeout=15).stdout.split()
    if host not in nodes:
        raise ValueError('RS client node is outside the running allocation')
    return {'job': str(job), 'host': host, 'nodes': nodes, 'uid': os.getuid()}


def admit(cell_path, placement_path, job, receipt):
    import b4_cell
    from h8_workload import RestartDispatcher
    try:
        c = b4_cell.load(cell_path)
        if c['method'] != 'RS':
            raise ValueError('RS admission requires an RS cell')
        location = allocation(read(placement_path), job)
        capacity = registered_capacity(c)
        reserved = 2
        if c['workload'] == 'agentx':
            raise ValueError('RS AgentX needs a registered session task reservation')
        sizing = size_pool(c, capacity, reserved_tasks=reserved)
        pool = RestartDispatcher(None, None, sizing)
        pool.close()
        for worker in pool.workers:
            worker.join(timeout=5)
        if any(worker.is_alive() for worker in pool.workers):
            raise ValueError('RS admission workers did not exit')
        record = {'schema': 'e39.rs_admission.v1', 'admitted': True,
                  'cell_sha256': c['cell_sha256'], 'cell_path': c['cell_path'],
                  'placement': read(placement_path), 'allocation': location,
                  'sizing': sizing, 'sampled_ns': time.time_ns()}
        write(receipt, record)
        return record
    except Exception as error:
        write(receipt, {'schema': 'e39.rs_admission.v1', 'admitted': False,
                        'reason': str(error), 'sampled_ns': time.time_ns()})
        raise


def check_admission(receipt, placement_path, cell_path):
    record = read(receipt)
    if (record.get('admitted') is not True or record['placement'] != read(placement_path)
            or record['allocation']['host'] != local_host()
            or record['cell_path'] != str(Path(cell_path).resolve())
            or record['cell_sha256'] != hashlib.sha256(Path(cell_path).read_bytes()).hexdigest()):
        raise ValueError('RS allocation admission is missing or differs')
    allocation(record['placement'], record['allocation']['job'])
    return record


def proc_root():
    return Path(os.sep) / 'proc'


def identity(pid):
    proc = proc_root()
    p = proc / str(pid)
    stat = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    if stat[0] == 'Z':
        raise ProcessLookupError('process is a zombie')
    return {'pid': int(pid), 'start_ticks': int(stat[19]), 'ppid': int(stat[1]),
            'uid': p.stat().st_uid, 'host': local_host(),
            'boot_id': (proc / 'sys/kernel/random/boot_id').read_text().strip(),
            'command': (p / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')}


def owned(record):
    try:
        now = identity(record['pid'])
    except (FileNotFoundError, ProcessLookupError):
        return False
    keys = ('pid', 'start_ticks', 'uid', 'host', 'boot_id')
    if any(now[k] != record[k] for k in keys):
        return False
    if now['uid'] != os.getuid() or now['command'] not in record.get('commands', [record['command']]):
        raise ValueError('RS process identity has changed')
    return True


def register_client(out, cell):
    record = check_admission(os.environ['RS_ADMISSION'], os.environ['H8_B4_PLACEMENT'], cell['cell_path'])
    driver = read(os.environ['RS_DRIVER_LEASE'])
    if not owned(driver) or driver['pid'] != os.getppid():
        raise ValueError('RS client is not a child of its admitted driver')
    client = identity(os.getpid())
    client.update(cell_sha256=cell['cell_sha256'], draw=str(Path(out).resolve()))
    write(Path(out) / 'rs_client_process.json', client)
    write(Path(out) / 'rs_admission.json', record)
    return record


def client_refusal(draw):
    """A refused start must have no admitted requests or progress."""
    draw = Path(draw)
    marker = read(draw / 'rs_client_refused.json')
    if marker.get('admissions') != 0 or not marker.get('reason'):
        raise ValueError('client refusal has no zero-admission proof')
    if any((draw / name).exists() for name in ('progress.json', 'streams.json', 'background.jsonl')):
        raise ValueError('client refusal contradicts admitted workload evidence')
    return marker['reason']


def count_python(draw=None):
    """Count every serving/Python process except this probe and the owned client."""
    excluded = {os.getpid()}
    if draw and (Path(draw) / 'rs_client_process.json').exists():
        record = read(Path(draw) / 'rs_client_process.json')
        command = record['command']
        script = str(Path(__file__).with_name('migrate_client.py'))
        if (len(command) < 2 or command[1] != script or '--out' not in command
                or command[command.index('--out') + 1] != str(draw)
                or record['draw'] != str(Path(draw).resolve())):
            raise ValueError('RS process exclusion is not bound to this client and draw')
        if owned(record):
            excluded.add(record['pid'])
    count = 0
    for p in proc_root().iterdir():
        if not p.name.isdecimal() or int(p.name) in excluded:
            continue
        try:
            if p.stat().st_uid == os.getuid() and re.search('sglang|python', (p / 'comm').read_text(), re.I):
                count += 1
        except FileNotFoundError:
            continue
    return count


def signal_owned(record, sig):
    if not owned(record):
        return
    fd = _pidfd_open(record['pid'])
    try:
        if owned(record):
            _pidfd_send_signal(fd, sig)
    finally:
        os.close(fd)


def stop_driver(lease, draw):
    records = []
    for path in (Path(lease), Path(draw) / 'rs_client_process.json'):
        if path.exists():
            records.append(read(path))
    for record in records:
        signal_owned(record, signal.SIGTERM)
    end = time.monotonic() + 35
    while any(owned(r) for r in records) and time.monotonic() < end:
        time.sleep(.1)
    for record in records:
        signal_owned(record, signal.SIGKILL)
    end = time.monotonic() + 5
    while any(owned(r) for r in records) and time.monotonic() < end:
        time.sleep(.1)
    if any(owned(r) for r in records):
        raise ValueError('RS remote process cleanup is unproven')


def ssh_command(host, command):
    return [os.environ.get('E38_SSH', 'ssh'), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
            host, shlex.join(command)]


def rpc(host, command, timeout=130):
    return subprocess.run(ssh_command(host, command), timeout=timeout).returncode


def client_environment():
    """Forward the lane client environment, including offline cache and tokenizer settings."""
    internal = {'RS_ALLOCATION_DRIVER', 'RS_DRIVER_LEASE'}
    return [key + '=' + value for key, value in sorted(os.environ.items()) if key not in internal]


def launch(command):
    """Keep transport ownership until the remote driver and client are gone."""
    admission = read(os.environ['RS_ADMISSION'])
    if admission.get('admitted') is not True:
        raise ValueError('RS launch lacks admission')
    host = admission['allocation']['host']
    lease = str(Path(os.environ['RS_ADMISSION']).with_suffix('.driver.json'))
    draw = str(Path(os.environ['OUT_ROOT']) / ('draw_' + command[2]))
    env = client_environment()
    bound = int(os.environ['READY_S']) + int(os.environ['CLIENT_WAIT_S']) + 600
    remote = ['env', *env, 'timeout', '--kill-after=45', str(bound), sys.executable, __file__,
              'driver', '--lease', lease, '--', *command]
    interrupted = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, _: interrupted.append(number))
    process = subprocess.Popen(ssh_command(host, remote))
    rc = 3
    end = time.monotonic() + bound
    try:
        while not interrupted and time.monotonic() < end:
            try:
                rc = process.wait(timeout=.2)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        Path(os.environ['RS_ADMISSION'] + '.cancel').touch()
        try:
            cleanup = rpc(host, [sys.executable, __file__, 'stop', '--lease', lease, '--draw', draw], timeout=55)
        except (OSError, subprocess.SubprocessError):
            cleanup = 3
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if cleanup:
            rc = 3
    return 130 if interrupted else rc


def driver(lease, command):
    cancel = Path(os.environ['RS_ADMISSION'] + '.cancel')
    if cancel.exists():
        raise ValueError('RS launch was cancelled')
    check_admission(os.environ['RS_ADMISSION'], os.environ['H8_B4_PLACEMENT'], os.environ['B4_CELL'])
    record = identity(os.getpid())
    command = ['bash', *command]
    record['commands'] = [record['command'], command]
    with Path(lease).open('x') as stream:
        json.dump(record, stream)
    if cancel.exists():
        raise ValueError('RS launch was cancelled during admission validation')
    os.environ['RS_DRIVER_LEASE'] = lease
    os.environ['RS_ALLOCATION_DRIVER'] = '1'
    os.execvp('bash', command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('admit')
    for name in ('cell', 'placement', 'job', 'receipt'):
        p.add_argument('--' + name, required=True)
    for action in ('launch', 'driver', 'rpc'):
        p = sub.add_parser(action)
        if action == 'driver':
            p.add_argument('--lease', required=True)
        if action == 'rpc':
            p.add_argument('--host', required=True)
        p.add_argument('command', nargs=argparse.REMAINDER)
    p = sub.add_parser('stop')
    p.add_argument('--lease', required=True)
    p.add_argument('--draw', required=True)
    p = sub.add_parser('count')
    p.add_argument('--draw')
    p = sub.add_parser('refusal')
    p.add_argument('draw')
    a = parser.parse_args()
    try:
        command = getattr(a, 'command', [])
        if command[:1] == ['--']:
            command = command[1:]
        if a.action == 'admit':
            admit(a.cell, a.placement, a.job, a.receipt)
        elif a.action == 'launch':
            return launch(command)
        elif a.action == 'driver':
            driver(a.lease, command)
        elif a.action == 'rpc':
            return rpc(a.host, command)
        elif a.action == 'stop':
            stop_driver(a.lease, a.draw)
        elif a.action == 'count':
            print(count_python(a.draw))
        elif a.action == 'refusal':
            print(client_refusal(a.draw))
    except Exception as error:
        if a.action == 'driver' and len(command) >= 3:
            draw = Path(os.environ['OUT_ROOT']) / ('draw_' + command[2])
            if not draw.exists():
                draw.mkdir(parents=True)
                write(draw / 'no_stop.json', {'schema': 'e39_b4_no_stop_v3', 'id': command[2],
                      'refused': True, 'reason': str(error), 'admissions': 0, 't_ns': time.time_ns()})
                (draw / 'draw.DONE').touch()
        print('RS refused: ' + str(error), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
