"""GLM host sizing and cleanup qualification, called before tier allocation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
MODEL = 'zai-org/GLM-4.5-Air'


def host_available(host):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', host):
        raise ValueError('invalid serving host')
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', host,
                             'timeout 10 cat /proc/meminfo'], capture_output=True, text=True,
                            check=True, timeout=20)
    rows = re.findall(r'^MemAvailable:\s+([0-9]+) kB$', result.stdout, re.M)
    if len(rows) != 1:
        raise ValueError('unreadable host memory availability')
    return int(rows[0]) * 1024


def sizing(cell):
    import b4k_tier
    cfg = b4k_tier.validate_topology(cell['topology'])
    facts = json.loads((ROOT / 'harness/data/E39/h10/g45a_model_facts.json').read_text())['b4k_host']
    tokens = 2 * 589824
    if (cfg['instances'][0]['max_total_tokens'] != 589824 or facts['hicache_ratio'] != 2.0
            or facts['rounded_bytes_per_rank'] != tokens * 47104
            or facts['rounded_bytes_per_node'] != 4 * tokens * 47104
            or facts['minimum_available_bytes'] < 4 * tokens * 47104 + 32_000_000_000):
        raise ValueError('GLM host tier sizing differs from the full pool recipe')
    return facts


def cleanup_qualification(cell):
    if cell['point'] == 'C128':
        return {'bound_s': 1560, 'status': 'C128 qualification smoke'}
    gate = json.loads((ROOT / 'harness/baseline/drivers/ready/G45.B4K.smoke.json').read_text())
    draw = Path(gate['draw'])
    path = draw / 'tier_cleanup.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != gate['evidence_sha256']['tier_cleanup.json']:
        raise ValueError('GLM cleanup evidence changed')
    cleanup = json.loads(raw)
    files = cleanup.get('published_files', 0) + cleanup.get('incomplete_files', 0)
    elapsed = (cleanup.get('completed_ns', 0) - cleanup.get('observed_ns', 0)) / 1e9
    if (type(files) is not int or files <= 0 or type(elapsed) not in (int, float)
            or not math.isfinite(elapsed) or elapsed <= 0 or cleanup.get('wiped') is not True
            or cleanup.get('both_copies_down') is not True):
        raise ValueError('GLM smoke lacks measured file cleanup evidence')
    # Four rank files per full 64-token page. The quota allowance is conservative.
    from b4k_tier import projected_tib
    page_bytes = 64 * 47104
    projected_files = math.ceil(float(projected_tib(MODEL, cell['point'])) * 1024**4 / page_bytes)
    bound = math.ceil(3 * projected_files / (files / elapsed))
    if bound > 1560:
        raise ValueError('measured GLM cleanup needs a larger lane stop window')
    return {'bound_s': bound, 'measured_files_per_s': files / elapsed,
            'projected_files': projected_files, 'evidence_sha256': hashlib.sha256(raw).hexdigest()}


def prepare_check(cell, placement):
    facts = sizing(cell)
    hosts = [placement.get('active_host'), placement.get('receiver_host')]
    if len(set(hosts)) != 2:
        raise ValueError('GLM B4K requires two distinct serving hosts')
    memory = {host: host_available(host) for host in hosts}
    if min(memory.values()) < facts['minimum_available_bytes']:
        raise ValueError('GLM B4K needs its rounded four-rank host pool plus 32 GB reserve on each node')
    return {'available_bytes': memory, 'required_bytes': facts['minimum_available_bytes'],
            'cleanup': cleanup_qualification(cell)}


def prelaunch_clean(root, draw_id, receipt):
    from b4k_tier import _safe_root, _draw_id
    root = _safe_root(root)
    return not any(p.exists() or p.is_symlink() for p in (root / _draw_id(draw_id), Path(receipt)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--draw-id', required=True)
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    raise SystemExit(0 if prelaunch_clean(args.root, args.draw_id, args.receipt) else 3)
