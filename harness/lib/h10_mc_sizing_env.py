"""M-C uses the same sizing rules in driver and runtime wrapper."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'start'))
from size_defaults import GEOMETRY, sizes


def apply(env, model, backend):
    if model not in GEOMETRY or backend != 'dram':
        raise ValueError('unregistered M-C model or backend')
    base = GEOMETRY[model]['base_tokens']
    value = sizes(model, base, 64)
    env.update(GHOSTSERVE_DSV4_PARITY_LOG_MB=str(value['log_bytes'] >> 20),
               E39_DRAM_BASE_TOKENS=str(base), E39_DRAM_BATCH_CEILING='64')
    return env
