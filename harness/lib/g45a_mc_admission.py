"""Pin-specific GLM measurement gates and the explicit cost of protection."""
import hashlib
import json
import math
from pathlib import Path

POOL = 'harness/data/E39/h10/g45a_mc_pool_measurement.json'
COST = 'harness/data/E39/h10/g45a_mc_protection_cost.json'
NAME = 'GLM protection KV capacity cost'
BASELINE = 589824
BYTES_PER_TOKEN_PER_GPU = 47104


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reviewed(path):
    path = Path(path)
    stamp = Path(str(path) + '.review.OK')
    if (not stamp.is_file() or stamp.is_symlink() or stamp.stat().st_mode & 0o222
            or stamp.read_text().strip() != sha(path)):
        raise ValueError('GLM measurement review is missing or stale: ' + str(path))
    return json.loads(path.read_text())


def sources(root, value):
    refs = value.get('sources', {})
    if not refs:
        raise ValueError('GLM measurement requires saved raw evidence')
    for name, expected in refs.items():
        path = Path(name)
        path = path if path.is_absolute() else Path(root) / path
        if not path.is_file() or path.is_symlink() or sha(path) != expected:
            raise ValueError('GLM measurement evidence differs: ' + name)


def validate_pool(root, value):
    from h10_builds import record
    if (value.get('schema') != 'e39.g45a.pool.measurement.v1'
            or value.get('model_key') != 'g45a' or value.get('build') != 'v19d8c'
            or value.get('srt') != record('v19d8c', root)['srt']
            or value.get('measured') is not True or value.get('baseline_pool_tokens') != BASELINE):
        raise ValueError('GLM pool must be measured on this v19d8c pin with the full control pool')
    pool = value.get('protected_pool_tokens')
    ranks = value.get('ranks', [])
    if (type(pool) is not int or not 0 < pool <= BASELINE or len(ranks) != 4
            or sorted(r.get('rank', -1) for r in ranks) != list(range(4))
            or any(r.get('pool_tokens') != pool or type(r.get('parity_dram_bytes')) is not int
                   or r['parity_dram_bytes'] < 0 for r in ranks)):
        raise ValueError('GLM pool and parity footprint require all four observed ranks')
    if type(value.get('parity_log_mb')) is not int or value['parity_log_mb'] <= 0:
        raise ValueError('GLM parity log allocation must be measured')
    start = value.get('worst_start_s')
    if type(start) not in (int, float) or not math.isfinite(start) or not 0 < start <= 2400:
        raise ValueError('GLM measured startup exceeds the 2400 second bound')
    sources(root, value)
    return value


def protection_cost(value):
    lost = BASELINE - value['protected_pool_tokens']
    return dict(schema='e39.g45a.protection_cost.v1', name=NAME, model_key='g45a', build='v19d8c',
                srt=value['srt'], baseline_pool_tokens=BASELINE,
                protected_pool_tokens=value['protected_pool_tokens'], lost_tokens=lost,
                lost_fraction=lost / BASELINE, lost_kv_bytes_per_dram=lost * BYTES_PER_TOKEN_PER_GPU,
                parity_dram_bytes_by_rank=[r['parity_dram_bytes'] for r in sorted(value['ranks'], key=lambda r:r['rank'])],
                comparison='Full control pool versus measured protected pool. Capacity loss is a protection cost.')


def pool_record(root):
    root = Path(root)
    value = validate_pool(root, reviewed(root / POOL))
    cost = reviewed(root / COST)
    expected = dict(protection_cost(value), measurement_sha256=sha(root / POOL))
    if cost != expected:
        raise ValueError('GLM named protection cost differs from the measured pool')
    return value


def capacity_record(root):
    from h8_workloads import validate_rates
    root = Path(root)
    value = validate_rates(json.loads((root / 'harness/data/E39/h8/rates/g45a.json').read_text()))
    if (value.get('model_key') != 'g45a' or value.get('model') != 'zai-org/GLM-4.5-Air'
            or value.get('arm') != 'C0'
            or value['case_key'].split('|')[2] != (root / 'harness/data/E39/prep/pinned_v19d3.hash').read_text().strip()
            or value.get('serving_recipe_sha256') != sha(root / 'harness/data/E39/h10/g45a_serving_recipe.json')
            or value.get('config_sha256') != sha(root / 'configs/g45a_c0_full_v19d3.json')):
        raise ValueError('GLM capacity does not match the full control serving recipe')
    return value


def validate_nf_input(root, value):
    rates = capacity_record(root)
    if value.get('rates') != rates or value.get('capacity_pending') or not value.get('traffic_references'):
        raise ValueError('GLM NF input has no current capacity binding')
    from h10_nf_policy import validate_input
    validate_input(value, 'g45a')


def plan_registry(root, plan):
    root, plan = Path(root).resolve(), Path(plan)
    plan = plan.resolve() if plan.is_absolute() else (root / plan).resolve()
    registry = root / 'harness/data/E39/h10/g45a_plans/REGISTERED.sha256'
    if plan.parent != registry.parent:
        raise ValueError('GLM plan is outside its private registry')
    return registry


def require_runtime(root, entry):
    if entry.get('build') != 'v19d8c' or any(entry.get(k) for k in ('runtime_pending','capacity_pending','decode_pending')):
        raise ValueError('GLM v19d8c runtime, capacity or decode qualification is pending')
    value = pool_record(root)
    capacity_record(root)
    if '.C128.' in entry.get('cell', '') and 122880 + 6400 > 0.95 * value['protected_pool_tokens']:
        raise ValueError('GLM measured protected pool cannot hold the C128 request and headroom')
    root = Path(root)
    for relative, pool in (
        ('configs/dense_tp4_g45a_armed_graphs_recover_v19d8c_dram.json', value['protected_pool_tokens']),
        ('configs/dense_tp4_g45a_armed_graphs_recover_v19d8c_dram_prot_1node.json', value['protected_pool_tokens']),
        ('configs/dense_tp4_g45a_armed_graphs_recover_v19d8c_dram_c0_1node.json', BASELINE),
        ('configs/g45a_c0_full_v19d3.json', BASELINE),
        ('configs/h8_b4_g45a_c0.json', BASELINE),
        ('configs/h8_b4k_g45a_c0.json', BASELINE)):
        cfg = json.loads((root / relative).read_text())
        if cfg.get('runtime_pending'):
            raise ValueError('GLM config runtime qualification is pending: ' + relative)
        if any(i['max_total_tokens'] != pool for i in cfg['instances'] + cfg.get('spares', [])):
            raise ValueError('GLM measured pool or full control pool changed: ' + relative)
    from h10_builds import verify, pin_path
    verify('v19d8c', pin_path('v19d8c', root), root)
    return value
