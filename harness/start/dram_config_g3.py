#!/usr/bin/env python3
"""the DRAM launch admission plus the pinned pool image of GHOSTSERVE_E39_POOLCHECK_DEV=1."""
import os
from pathlib import Path
import resource
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dram_config as base  # noqa: E402
from size_defaults import sizes  # noqa: E402

FLAG = 'GHOSTSERVE_E39_POOLCHECK_DEV'
ADMIT_ENV = 'GHOSTSERVE_E39_POOLCHECK_DEV_ADMIT_BYTES'


def admit(model, facts, tokens, batch=None, root=base.ROOT, memlock=None):
    """The snapshot admission, raising ValueError like base.generate. Returns the evidence record."""
    value = sizes(model, tokens, batch, root)
    snap = value['image']
    members = facts['gpu_numa_nodes']
    if len(members) != 4 or len(set(members)) != 4:
        raise ValueError('pool image admission requires four distinct local GPU NUMA nodes')
    reserve = (facts['tmpfs_total_bytes'] + 4) // 5
    limiting, _ = base.cgroup_headroom(facts.get('cgroup_leaf', facts['cgroup_root']),
                                       facts.get('cgroup_mount', facts['cgroup_root']))
    cgroup_need = value['host_bytes'] + reserve + 4 * snap
    if limiting['headroom'] is not None and limiting['headroom'] < cgroup_need:
        raise ValueError('ancestor cgroup lacks protection budget, reserve and the four pinned pool images')
    by_node = {str(node): value['numa_bytes'][rank] + snap for rank, node in enumerate(members)}
    if model == 'flash':
        by_node[str(members[0])] += value['numa_reserve_bytes']
    short = {n: need - facts['numa'][n]['free_bytes'] for n, need in by_node.items() if need > facts['numa'][n]['free_bytes']}
    if short:
        raise ValueError('live NUMA placement lacks runtime budget, reserve and the pinned pool image: ' + str(short))
    memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] if memlock is None else memlock
    # one process can hold its image, its locked rank log and the keeper tiles at once (the runtime checks the last two)
    memlock_need = snap + value['log_bytes'] + value['tile_count'] * value['tile_bytes']
    if memlock != resource.RLIM_INFINITY and memlock < memlock_need:
        raise ValueError('memlock limit is below one pinned pool image plus the locked rank log and tiles')
    return dict(schema='e39.h13.g3.poolcheck_admission.v1', model=model, tokens=tokens, image_bytes_per_rank=snap,
                ranks=4, cgroup_need=cgroup_need, cgroup_headroom=limiting['headroom'], numa_need=by_node,
                numa_free={n: facts['numa'][n]['free_bytes'] for n in by_node},
                memlock='unlimited' if memlock == resource.RLIM_INFINITY else memlock, memlock_need=memlock_need)


def generate(model, facts, launch_id, draw_dir, log_bytes, tokens, base_tokens, lifetime_s, root=base.ROOT,
             batch=None):
    if os.environ.get(FLAG) != '1':
        return base.generate(model, facts, launch_id, draw_dir, log_bytes, tokens, base_tokens, lifetime_s, root,
                             batch)
    evidence = admit(model, facts, tokens, batch, root)
    cfg, receipt = base.generate(model, facts, launch_id, draw_dir, log_bytes, tokens, base_tokens, lifetime_s, root,
                                 batch)
    base.atomic(Path(receipt).with_name(facts['node'] + '.poolcheck_g3.json'), dict(evidence, launch_id=launch_id),
                exclusive=True)
    os.environ[ADMIT_ENV] = str(evidence['image_bytes_per_rank'])
    print('[E39_POOLCHECK_ADMIT] %s model=%s tokens=%d image_bytes_per_rank=%d cgroup_need=%d numa_need=%s memlock=%s'
          % (facts['node'], model, tokens, evidence['image_bytes_per_rank'], evidence['cgroup_need'],
             evidence['numa_need'], evidence['memlock']), file=sys.stderr, flush=True)
    return cfg, receipt
