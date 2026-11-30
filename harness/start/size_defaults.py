"""Capacity arithmetic shared by offline admission and node preparation."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
GEOMETRY = {
    'flash': dict(image=2214486080, raw=228224, base_tokens=131072, batch=64, prefill=512),
    'q3moe': dict(image=8053088256, raw=25376, base_tokens=327680, batch=64, prefill=8192),
    'g45a': dict(image=27783135232, raw=48416, base_tokens=589824, batch=64, prefill=8192),
    'l70b': dict(image=10737500160, raw=83232, base_tokens=131072, batch=64, prefill=8192),
    'q235': dict(image=6308281344, raw=49664, base_tokens=131072, batch=64, prefill=8192),  # scaled from q3moe
}


def rounded(value):
    return MIB * math.ceil(value / MIB)


def flash_sizes(model, tokens, batch=None, root=ROOT):
    if model != 'flash':
        raise ValueError('Flash sizing called for another model')
    geometry = GEOMETRY[model]
    if type(tokens) is not int or tokens <= 0:
        raise ValueError('positive registered token capacity required')
    batch = geometry['batch'] if batch is None else batch
    if type(batch) is not int or not 1 <= batch <= geometry['batch']:
        raise ValueError('invalid registered batch ceiling')
    records = json.loads((Path(root) / 'harness/start/runtime_builds.json').read_text())
    build = 'v18rc10c' if model == 'flash' else 'v19d8c'
    raw = geometry['raw']
    # Scaling the whole observed image is conservative because fixed state does not grow.
    image = math.ceil(geometry['image'] * max(1, tokens / geometry['base_tokens']))
    step = raw * geometry['prefill']
    if model == 'flash':
        d = records[build]['size_defaults']
        retained = raw * batch * d['lag_epochs'] + step
        if tokens > geometry['base_tokens']:
            # A long prompt can fill the entire retained interval with prefill chunks.
            # A smaller byte bound would assume an unmeasured service publication cadence.
            retained = max(retained, step * d['lag_epochs'])
        log = rounded(max(4 * step, retained))
        # One bounded batch of complete four-rank epochs. The scratch bank is
        # carried across batches, so a larger retained interval needs no more workspace.
        workspace = d['workspace_bytes']
        numa_reserve = d['numa_reserve_bytes']
        if workspace < 8 * 4 * step or numa_reserve <= 0:
            raise ValueError('Flash workspace cannot hold one maximum epoch or NUMA reserve is invalid')
        slots = 4 * d['chunk'] + 16
        metadata, journal = d['metadata_bytes'], d['journal_bytes']
        extra = 4 * (3 * (metadata + 128) + 2 * (journal + 128))
        tiles = d['tile_count'] * d['tile_bytes']
        tmpfs = 2 * image + 4 * (log + 32 * slots) + tiles + extra
        host = tmpfs + workspace
        by_node = [log + 32 * slots + extra // 4 for _ in range(4)]
        by_node[0] += 2 * image + workspace + tiles
        return dict(build=build, image=image, log_bytes=log, log_slots=slots, max_step_log_bytes=step,
                    workspace_bytes=workspace, numa_reserve_bytes=numa_reserve,
                    tmpfs_bytes=tmpfs, host_bytes=host,
                    numa_bytes=by_node, service_cores=d['min_publish_cpus'], retained_bytes=retained,
                    batch=batch, tokens=tokens, **{k: d[k] for k in (
                        'chunk', 'lag_epochs', 'fold_epochs', 'tile_bytes', 'tile_count',
                        'metadata_bytes', 'journal_bytes', 'deadline_s', 'poll_s')})

DENSE_GEOMETRY = {
    'g45a': dict(image=27783135232, raw=48416, base_tokens=589824, family='GLM'),
    'q3moe': dict(image=8053088256, raw=25376, base_tokens=327680, family='Qwen'),
    'l70b': dict(image=10737500160, raw=83232, base_tokens=131072, family='Llama'),
    'q235': dict(image=6308281344, raw=49664, base_tokens=131072, family='Qwen'),
}
CONTROL_SIZE = 65536
def dense_sizes(model, tokens, step_tokens, running, root=ROOT):
    geometry = DENSE_GEOMETRY[model]
    if type(tokens) is not int or tokens <= 0:
        raise ValueError('positive registered token capacity required')
    if type(step_tokens) is not int or type(running) is not int or not 1 <= running <= step_tokens:
        raise ValueError('the step token bound must cover the decode batch')
    d = json.loads((Path(root) / 'harness/start/runtime_builds.json').read_text())['v19d8c']['size_defaults']
    if geometry['family'] not in d:
        raise ValueError('GLM M-C byte-retention sizing requires a capacity-bound registration')
    d = d[geometry['family']]
    image = math.ceil(geometry['image'] * max(1, tokens / geometry['base_tokens']))
    step = geometry['raw'] * step_tokens
    log = d['log_mib'] * MIB
    unpublished = log - step
    trigger = step // 2
    retained_steps = d['chunk_epochs'] + math.ceil(d['max_unpublished_s'] * d['retention_step_hz']) + 2
    slots = d['log_slots']
    workspace = 8 * max(d['clone_bytes'], step)
    tiles = d['tile_count'] * d['tile_bytes']
    slack = (slots - d['chunk_epochs']) / d['retention_step_hz']
    if not d['advance_budget_s'] < d['publish_timeout_s'] < slack or not d['fold_budget_s'] < d['advance_budget_s']:
        raise ValueError('registered timings break the service ordering')
    if (unpublished <= 0 or step > unpublished or trigger > unpublished or step > workspace // 8
            or d['max_unpublished_s'] <= d['publish_timeout_s']
            or slots < max(528, 4 * d['chunk_epochs'] + 16, retained_steps)
            or log < max(unpublished + step, 4 * step)):
        raise ValueError('registered byte or slot bound does not admit')
    host = 4 * (log + 32 * slots) + 2 * image + workspace + tiles + CONTROL_SIZE
    share = -(-(2 * image + workspace) // 4)
    by_rank = [log + 32 * slots + share for _ in range(4)]
    by_rank[0] += tiles + CONTROL_SIZE
    return dict(build='v19d8c', image=image, log_bytes=log, log_slots=slots, max_step_log_bytes=step,
                retained_steps=retained_steps, workspace_bytes=workspace, host_bytes=host, numa_bytes=by_rank,
                service_cores=len(d['cpu_set']), step_tokens=step_tokens, running=running, tokens=tokens,
                max_unpublished_bytes=unpublished, publish_trigger_bytes=trigger,
                **{k: d[k] for k in ('chunk_epochs', 'clone_bytes', 'tile_count', 'tile_bytes', 'retention_step_hz',
                                    'advance_budget_s', 'publish_timeout_s', 'fold_budget_s', 'max_unpublished_s')})


def sizes(model, tokens, batch=None, root=ROOT):
    if model == 'flash':
        return flash_sizes(model, tokens, batch, root)
    value = dense_sizes(model, tokens, 8192, 64 if batch is None else batch, root)
    value['tmpfs_bytes'] = value['host_bytes'] - value['workspace_bytes']
    value['retained_bytes'] = value['max_unpublished_bytes']
    value['batch'] = 64 if batch is None else batch
    return value


def admission(model, tokens, batch, node, root=ROOT, backend='dram'):
    value = sizes(model, tokens, batch, root)
    reserve = math.ceil(node['tmpfs_total_bytes'] / 5)
    serving = node['serving_reserve_bytes'][model]
    if backend == 'c0':
        value.update(tmpfs_bytes=0, host_bytes=0, workspace_bytes=0,
                     numa_bytes=[0] * 4, log_bytes=0, log_slots=0, retained_bytes=0)
        reserve = 0
    elif backend == 'gpu':
        # The legacy GPU path retains one keeper mirror and the same rank logs.
        value['host_bytes'] -= value['image'] + value['workspace_bytes']
        value['tmpfs_bytes'] -= value['image']
        value['workspace_bytes'] = 0
        local = math.ceil((value['host_bytes'] - value['image']) / 4)
        value['numa_bytes'] = [local + value['image'], local, local, local]
    elif backend != 'dram':
        raise ValueError('unregistered parity backend')
    # The runtime's live tmpfs check includes its workspace even though scratch is anonymous.
    tmpfs_need = value['host_bytes'] + reserve
    numa_need = list(value['numa_bytes'])
    if model == 'flash' and backend == 'dram':
        # Rank 0's own log and metadata are already on this node. Retain them
        # while reserving both banks, bounded workspace and the NUMA-only margin.
        numa_need[0] += value['numa_reserve_bytes']
    numa_need = [need + math.ceil(serving / 4) for need in numa_need]
    host_need = value['host_bytes'] + reserve + serving
    reasons = []
    if tmpfs_need > node['tmpfs_total_bytes']:
        reasons.append('tmpfs reserve and runtime budget exceed measured total')
    if host_need > node['real_memory_bytes']:
        reasons.append('host budget and serving reserve exceed Slurm RealMemory')
    if max(numa_need) > min(node['numa_total_bytes']):
        reasons.append('bank NUMA requirement exceeds the conservative measured-node ceiling')
    return dict(value, tmpfs_reserve_bytes=reserve, tmpfs_need=tmpfs_need, host_need=host_need,
                numa_need=max(numa_need), capacity_fit=not reasons, reason=' | '.join(reasons))
