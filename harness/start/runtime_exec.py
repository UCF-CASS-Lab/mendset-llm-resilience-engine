#!/usr/bin/env python3
"""Candidate-only preparation after the unchanged node renderer expands its placeholders."""
import argparse
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from size_defaults import sizes
from dram_config import PREFIX, RECEIPT_ROOT, generate, local_facts, require_tmpfs

# the wait for a DRAM group of another launch, 3 x the worst measured wall from a lane
# stop request to SHM_CLEAN of an 88485 MB c2 group (14 s).
WAIT_S = 42
ARM_S = 3600  # the largest readiness_timeout_s of a DRAM-protected config: the post-arm read never outlives the bring-up
SHM = '/dev/shm'
PROC, SYSFS = '/proc', '/sys'
# the kernel counters of compaction, migration, NUMA and huge pages (thp_ holds thp_migration_)
KERNEL_RE = r'^(compact|pgmigrate|thp|numa)_'
WATCH = r'''read -r dir || dir=
(
p=$1 h=$2 end=$((SECONDS + $3)) vm=$4 why=bound admit=0 log=$(readlink /proc/$BASHPID/fd/2)
out=${dir:+$dir/numawait_${h}_${log##*/}}
put() { printf '%s\n' "$1" >&2; [ -n "$out" ] && printf '%s\n' "$1" 2>/dev/null >> "$out"; }
kern() { put "$(grep -E '^(compact|pgmigrate|thp|numa)_' "$vm" 2>&1 | sed "s/^/[E39_NUMAWAIT] $h kernel at=$1 | /")"; }
while (( SECONDS < end )); do
  kill -0 "$p" 2>/dev/null || { why=exit; break; }
  if [ -f "$log" ]; then
    [ $admit = 0 ] && grep -q '\[E39_ADMIT_AT_C\]' "$log" && { admit=1; kern admit_at_c; }
    [ "$(grep -c '\[E39_PARITY\] armed rank=' "$log")" -ge 4 ] && { why=arm; break; }
    [ "$(grep -c 'PARKED, awaiting reform directive' "$log")" -ge 4 ] && { why=park; break; }
    grep -qiE 'CUDA out of memory|NCCL error|Traceback \(most recent|scheduler died during initialization|Scheduler hit an exception' "$log" && { why=crash; break; }
  fi
  sleep 0.5
done
pool=none
[ -f "$log" ] && pool=$(grep 'mode=device_pinned prepared' "$log" | grep -o 'numa_node=[0-9]*' | cut -d= -f2 | tr '\n' ,)
kern "post_arm trigger=$why"
m=$(timeout 30 numastat -m 2>&1) || m="numastat unavailable rc=$? $m"
put "$(printf '%s\n' "$m" | sed "s/^/[E39_NUMAWAIT] $h post_arm trigger=$why pool_numa=${pool:-none} | /")"
) &'''


def say(text):
    sys.stderr.write(text + '\n')
    sys.stderr.flush()


def numastat(host, phase, launch, facts=None):
    """numastat -m of this node and the placement read into the server log. Never raises."""
    try:
        p = subprocess.run(['numastat', '-m'], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        text = p.stdout if p.returncode == 0 else 'numastat rc %d %s' % (p.returncode, p.stderr.strip()[-200:])
    except Exception as e:
        text = 'numastat unavailable (%s), the start continues' % type(e).__name__
    lines = text.splitlines() or ['numastat printed nothing']
    try:
        if facts is not None:
            lines.append('placement rank_numa=%s free_mb=%s memfree_mb=%s reclaim_mb=%s tmpfs_free_mb=%d' % (
                facts['gpu_numa_nodes'], *({n: v[k] >> 20 for n, v in facts['numa'].items()}
                                           for k in ('free_bytes', 'memfree_bytes', 'reclaimable_bytes')),
                facts['tmpfs_free_bytes'] >> 20))
    except Exception as e:
        lines.append('placement unreadable (%s)' % type(e).__name__)
    say('\n'.join('[E39_NUMAWAIT] %s %s launch=%s | %s' % (host, phase, launch, x) for x in lines))


def kernel(host, launch):
    """the kernel counters (KERNEL_RE of /proc/vmstat) and the NUMA, compaction and huge-page
    settings into the server log. procfs and sysfs reads only, so it never blocks. Never raises."""
    lines = []
    for path in ([PROC + '/vmstat'] + [PROC + '/sys/' + k for k in ('kernel/numa_balancing', 'vm/compaction_proactiveness',
                 'vm/compact_unevictable_allowed')] + [SYSFS + '/kernel/mm/transparent_hugepage/' + k for k in ('enabled', 'shmem_enabled')]):
        try:
            with open(path) as f:
                text = f.read()
            lines += [x for x in text.splitlines() if re.match(KERNEL_RE, x)] if path.endswith('/vmstat') else [path + ' ' + text.strip()]
        except Exception as e:
            lines.append('%s unreadable (%s)' % (path, type(e).__name__))
    say('\n'.join('[E39_NUMAWAIT] %s kernel launch=%s | %s' % (host, launch, x) for x in lines))


def no_foreign_group(host, launch, bound=None, poll_s=2.0):
    """a DRAM group of another launch on this node makes the start wait, bounded, then refuse fail-closed.
    Nothing is deleted here: only cleanup_h10.sh cleanup-launch removes a group, after it proves the group unused."""
    bound = WAIT_S if bound is None else bound
    own, t0, first = PREFIX + launch, time.monotonic(), True
    while True:
        try:
            left = sorted(p.name for p in Path(SHM).glob(PREFIX + '*') if p.name != own and not p.name.startswith(own + '_'))
        except OSError as e:
            left = ['unreadable(%s)' % type(e).__name__]
        waited = time.monotonic() - t0
        if not left:
            say('[E39_NUMAWAIT] %s groups launch=%s foreign=0 waited_s=%.0f bound_s=%d PASS' % (host, launch, waited, bound))
            return
        if waited >= bound:
            why = ('[E39_NUMAWAIT] REFUSED %s launch=%s: a DRAM group of another launch remains after the %d s wait '
                   'and is refused: %s' % (host, launch, bound, ' '.join(left)))
            say(why)
            raise ValueError(why)
        if first:
            first = False
            say('[E39_NUMAWAIT] %s groups launch=%s foreign=%d waited_s=%.0f bound_s=%d WAIT %s'
                % (host, launch, len(left), waited, bound, ' '.join(left)))
        time.sleep(max(0.0, min(poll_s, bound - waited)))


def watch_arm(host, folder=''):
    """start the post-arm read and return. The folder goes on stdin, never in argv or env. Never raises."""
    try:
        subprocess.run(['bash', '-c', WATCH, 'numawait', str(os.getpid()), host, str(ARM_S), PROC + '/vmstat'],
                       input=str(folder) + '\n', text=True,
                       env={'PATH': os.environ.get('PATH') or '/usr/bin:/bin'}, cwd='/', timeout=10, check=True)
    except Exception as e:
        say('[E39_NUMAWAIT] %s post_arm read not started (%s), the start continues' % (host, type(e).__name__))


def drop_model_cache(command):
    """h11_numa: the dense pin admits each NUMA budget against MemFree only, so drop the clean page cache of
    the served model's files on this host before the start. File cache only, dirty or mapped pages stay. Never raises."""
    host = socket.gethostname().split('.')[0]

    def meminfo(when):
        for path in sorted(os.listdir('/sys/devices/system/node')):
            if re.fullmatch(r'node[0-9]+', path):
                text = open('/sys/devices/system/node/' + path + '/meminfo').read()
                kb = dict(re.findall(r'Node \d+ (MemFree|FilePages):\s+(\d+) kB', text))
                print('[h11_numa] %s %s %s MemFree %s kB FilePages %s kB' % (host, when, path, kb.get('MemFree'),
                      kb.get('FilePages')), file=sys.stderr, flush=True)
    try:
        meminfo('before')
        model = command[command.index('--model-path') + 1]
        hub = os.environ.get('HF_HUB_CACHE') or os.path.join(os.environ.get('HF_HOME') or os.path.expanduser(
            '~/.cache/huggingface'), 'hub')
        root = model if os.path.isdir(model) else os.path.join(hub, 'models--' + model.replace('/', '--'))
        # every cached model, not only the served one: an earlier model's cache (Flash, 149 GB) fills a NUMA node too
        roots = [root] + [os.path.join(hub, n) for n in sorted(os.listdir(hub)) if n.startswith('models--')]
        files = {os.path.realpath(os.path.join(d, n)) for r in roots for d, _, names in os.walk(r) for n in names}
        done = skipped = 0
        for path in sorted(files):
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                done += 1
            except OSError:
                skipped += 1
        print('[h11_numa] %s page cache dropped for %d files (%d skipped) under %s' % (host, done, skipped, root),
              file=sys.stderr, flush=True)
        meminfo('after')
    except Exception as e:
        print('[h11_numa] %s cache drop skipped (%s), the start continues' % (host, type(e).__name__), file=sys.stderr,
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('flash', 'q3moe', 'l70b', 'g45a', 'q235'), required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if command[:2] != ['sglang', 'serve']:
        raise ValueError('registered serving command required')
    if os.environ.get('GHOSTSERVE_DSV4_PARITY_DRAM') != '1':
        raise ValueError('DRAM wrapper requires explicit DRAM arm')
    if os.environ.get('GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG') != '{dram_config}':
        raise ValueError('per-launch config placeholder required')
    launch = os.environ['GHOSTSERVE_LAUNCH_ID']
    host = socket.gethostname().split('.')[0]
    no_foreign_group(host, launch)
    if args.model != 'flash':
        drop_model_cache(command)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    batch = int(os.environ['E39_DRAM_BATCH_CEILING'])
    size = sizes(args.model, args.tokens, batch)
    os.environ['GHOSTSERVE_DSV4_PARITY_LOG_MB'] = str(size['log_bytes'] >> 20)
    if args.model != 'flash':
        for flag, want in (('--chunked-prefill-size', 8192), ('--max-prefill-tokens', 8192), ('--max-running-requests', batch)):
            if command.count(flag) != 1 or int(command[command.index(flag) + 1]) != want:
                raise ValueError(flag + ' differs from the byte-retention step bound')
    facts = local_facts('/proc', '/sys', '/dev/shm')
    require_tmpfs(facts['tmpfs_root'])
    numastat(host, 'pre_start', launch, facts)
    kernel(host, launch)
    _, receipt = generate(args.model, facts, launch, RECEIPT_ROOT / launch,
        int(os.environ['GHOSTSERVE_DSV4_PARITY_LOG_MB']) << 20, args.tokens,
        int(os.environ['E39_DRAM_BASE_TOKENS']), int(os.environ.get('E39_DRILL_LIFE_S', '8700')),
        batch=int(os.environ['E39_DRAM_BATCH_CEILING']))
    import json
    value = json.loads(receipt.read_text())
    os.environ['GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG'] = value['config']
    if args.model == 'flash':
        os.sched_setaffinity(0, value['scheduler_cpus'])
    watch_arm(host, receipt.parent)
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
