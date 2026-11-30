#!/usr/bin/env python3
"""Render one baseline cell template for this site.

usage: render_cell.py <cell template json> <out dir>

The template names its files relative to the clone and marks site values as @NAME@ (MENDSET_ROOT, MENDSET_BUILDS,
MENDSET_MODELS, HF_HUB_CACHE). This fills the marks from the environment (harness/site.env), renders the cell's config
the way harness/start/lane.sh does (each ${NAME} of a site variable becomes its value, any other ${...} stays) into
<out dir>/configs/, points the cell at that file, makes its file paths absolute and fills the two hashes the cell loader checks (the rendered config
and the AgentX client). It writes <out dir>/cells/<cell file name> and prints its path.
"""
import hashlib
import json
import os
import re
import sys

SITE_VARS = ('MENDSET_ROOT MENDSET_ENV MENDSET_PY MENDSET_BUILDS HF_HUB_CACHE MENDSET_MODELS MENDSET_DATA MENDSET_RUNS '
             'MENDSET_TIER MENDSET_JIT NODE_A NODE_B SLURM_JOB_ID MENDSET_NET_IF MENDSET_NCCL_NET_PLUGIN '
             'MENDSET_FI_PROVIDER MENDSET_LD_EXTRA MENDSET_MODULES MENDSET_CUDA_LIB').split()
MAY_BE_EMPTY = {'MENDSET_LD_EXTRA', 'MENDSET_MODULES', 'MENDSET_CUDA_LIB', 'NODE_B'}
MARKS = ('MENDSET_ROOT', 'MENDSET_BUILDS', 'MENDSET_MODELS', 'HF_HUB_CACHE')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def env(name):
    v = os.environ.get(name, '')
    if not v and name not in MAY_BE_EMPTY:
        raise SystemExit('render_cell: %s is not set (source harness/site.env)' % name)
    return v


def site(text):
    return re.sub(r'\$\{(\w+)\}', lambda m: env(m.group(1)) if m.group(1) in SITE_VARS else m.group(0), text)


def marks(x):
    if isinstance(x, str):
        return re.sub(r'@(%s)@' % '|'.join(MARKS), lambda m: env(m.group(1)), x)
    if isinstance(x, list):
        return [marks(i) for i in x]
    if isinstance(x, dict):
        return {k: marks(v) for k, v in x.items()}
    return x


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = sys.argv[1], os.path.abspath(sys.argv[2])
    root = env('MENDSET_ROOT')
    cell = marks(json.load(open(src)))
    cfg_src = os.path.join(root, cell['topology'])
    os.makedirs(os.path.join(out, 'configs'), exist_ok=True)
    os.makedirs(os.path.join(out, 'cells'), exist_ok=True)
    cfg = os.path.join(out, 'configs', os.path.basename(cfg_src))
    doc = json.loads(open(cfg_src).read())

    def walk(x):
        if isinstance(x, str):
            return site(x)
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x
    with open(cfg, 'w') as f:
        json.dump(walk(doc), f, indent=1)
        f.write('\n')
    for key in ('agentx_client', 'subset', 'registered'):
        if key in cell and not os.path.isabs(cell[key]):
            cell[key] = os.path.join(root, cell[key])
    cell['topology'] = cfg
    cell['topology_sha256'] = sha(cfg)
    cell['agentx_client_sha256'] = sha(cell['agentx_client'])
    dst = os.path.join(out, 'cells', os.path.basename(src))
    with open(dst, 'w') as f:
        json.dump(cell, f, indent=2)
        f.write('\n')
    print(dst)


if __name__ == '__main__':
    main()
