"""Require the measured GLM control and its serving recipe for every baseline row."""
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(cell, root):
    root = Path(root)
    source = cell.get('capacity_source')
    if not source or cell.get('capacity_pending'):
        raise ValueError('GLM measured capacity is missing or pending')
    path = root / source
    if not path.is_file() or sha(path) != cell.get('capacity_sha256'):
        raise ValueError('GLM capacity evidence is missing or its hash differs')
    evidence = json.loads(path.read_text())
    if (evidence.get('model') != 'zai-org/GLM-4.5-Air' or evidence.get('model_key') != 'g45a'
            or evidence.get('arm') != 'C0' or evidence.get('measured') is not True):
        raise ValueError('GLM requires its measured C0 capacity')
    sys.path.insert(0, str(root / 'harness/lib'))
    from h8_workloads import validate_rates
    validate_rates(evidence)
    recipe_path = root / 'harness/data/E39/h10/g45a_serving_recipe.json'
    recipe = json.loads(recipe_path.read_text())
    config_path = root / 'configs/g45a_c0_full_v19d3.json'
    pin = (root / 'harness/data/E39/prep/pinned_v19d3.hash').read_text().strip()
    if (cell.get('serving_recipe_sha256') != sha(recipe_path)
            or evidence.get('serving_recipe_sha256') != sha(recipe_path)
            or evidence.get('config_sha256') != sha(config_path)
            or evidence['case_key'].split('|')[2] != pin
            or cell.get('srt') != pin or cell.get('build') != 'v19d3'
            or cell.get('c0_capacity_rps') != evidence['capacity_req_s']
            or cell.get('launch_env') != recipe['launch_env']):
        raise ValueError('GLM capacity and cell serving recipe differ')
    expected = json.loads(config_path.read_text())
    expected['name'] = 'h8_b4_g45a_c0'
    if cell['method'] == 'B4K':
        from b4k_tier import tier_topology
        expected = tier_topology(expected)
    if json.loads(Path(cell['topology']).read_text()) != expected:
        raise ValueError('GLM topology differs from measured control recipe')
    return evidence
