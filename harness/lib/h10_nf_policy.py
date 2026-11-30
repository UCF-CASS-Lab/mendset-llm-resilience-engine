"""saturated no-fault offered rate and reproducible traffic policy."""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
from pathlib import Path
import re

POLICY = dict(dataset='sharegpt', arrivals='poisson', seed=1, capacity_multiplier=1.2)


def offered_rate(capacity):
    if (capacity.get('measured') is not True or capacity.get('arm') != 'C0'
            or capacity.get('workload') != 'sharegpt'):
        raise ValueError('NF needs measured C0 ShareGPT capacity')
    raw = capacity.get('capacity_req_s')
    if type(raw) not in (int, float):
        raise ValueError('NF capacity must be a number')
    cap = Decimal(str(raw))
    if not cap.is_finite() or cap <= 0:
        raise ValueError('NF capacity must be finite and positive')
    rate = (cap * Decimal('1.2')).quantize(Decimal('.000001'), rounding=ROUND_HALF_UP)
    if not 0 < rate <= 64:
        raise ValueError('NF offered rate is outside the client range')
    return format(rate.normalize(), 'f')


def canonical_rate(value):
    """Return the exact decimal, without rounding."""
    try:
        rate = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('invalid reference rate') from exc
    if not rate.is_finite() or not 0 < rate <= 64:
        raise ValueError('reference rate must be finite in (0, 64]')
    # Avoid normalize() rounding arbitrary input at the decimal context precision.
    text = format(rate, 'f')
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    if re.fullmatch(r'(0|[1-9][0-9]?)(\.[0-9]{0,5}[1-9])?', text) is None:
        raise ValueError('reference rate must have at most six decimal places')
    return text


def validate_probe_rates(value):
    """Validate all future client rates before a start or any probe work."""
    references = value.get('traffic_references', [])
    for ref in references:
        if 'rate' in ref:
            canonical_rate(ref['rate'])
    source = value.get('rates')
    if any('rate' not in ref for ref in references) or (not references and source):
        rates = source if isinstance(source, dict) else json.loads(Path(source).read_text())
        for ref in references:
            if 'rate' not in ref:
                canonical_rate(rates['rates'][ref['name']])
        if not references:
            for rate in rates['rates'].values():
                canonical_rate(rate)
    if value.get('sgm_rate') is not None:
        canonical_rate(value['sgm_rate'])


def validate_input(value, model):
    capacity = value.get('rate_binding', {}).get('capacity', value.get('rates'))
    if not isinstance(capacity, dict) or capacity.get('model_key') != model:
        raise ValueError('NF capacity is not bound to this model')
    rate = offered_rate(capacity)
    refs = value.get('traffic_references', [])
    if value.get('nf_traffic_policy') != POLICY or len(refs) != 1:
        raise ValueError('NF requires the registered Poisson ShareGPT stream')
    if (float(refs[0]['rate']) != float(rate)
            or refs[0]['shape'] != ('W1' if model == 'flash' else 'T1')):
        raise ValueError('NF offered rate must be 1.2 times measured C0 capacity')
    return capacity
