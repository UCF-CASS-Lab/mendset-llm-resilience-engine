"""Bind a rendered DRAM config path to its launch receipt and node identity."""
import hashlib
import json
from pathlib import Path


def resolved(expected, observed, launch_id, node):
    key = 'GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG'
    if expected.get('GHOSTSERVE_DSV4_PARITY_DRAM') != '1':
        return expected
    if expected.get(key) not in ('{dram_config}', observed.get(key)):
        raise ValueError('DRAM posture requires a per-launch config placeholder')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'start'))
    from dram_config import RECEIPT_ROOT
    path = Path(observed.get(key, ''))
    f = path.name.removesuffix('.config.json')
    if (not path.is_absolute() or path.is_symlink() or path.name != f + '.config.json'
            or not (f == node or f.startswith(node + '.'))
            or path.parent.name != launch_id or path.parent.parent.resolve() != RECEIPT_ROOT.resolve()):
        raise ValueError('observed DRAM config is outside this launch')
    raw = path.read_bytes()
    config = json.loads(raw)
    receipt_path = path.with_name(f + '.launch.json')
    if receipt_path.is_symlink():
        raise ValueError('DRAM launch receipt is a link')
    receipt = json.loads(receipt_path.read_text())
    if (receipt['launch_id'] != launch_id or receipt['node'] != f or receipt['config'] != str(path)
            or receipt['config_sha256'] != hashlib.sha256(raw).hexdigest() or config['launch_id'] != launch_id):
        raise ValueError('DRAM config differs from the node launch receipt')
    nodes = {config['node']} if 'node' in config else {member['host'] for member in config['members']}
    if nodes != {f}:
        raise ValueError('DRAM group is not local to its launcher')
    return dict(expected, **{key: str(path)})
