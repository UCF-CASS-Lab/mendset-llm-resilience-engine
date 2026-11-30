#!/usr/bin/env python3
"""CPU workload contracts, measured rates and plans. Never launches a server."""
import argparse
import hashlib
import json
import math
import re
import statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

MODELS = ('flash', 'l70b', 'q3moe')
MODEL_INDEX = {'l70b': 1, 'q3moe': 5}
RECORDS = {'flash': 167, 'l70b': 160, 'q3moe': 96}
INPUT_TOKENS = dict(W2=1024, W3=1024, W4=131072, K32=1024, C8=8192, C32=32768, C32L=32768, C30=30720, C128=122880, T1=8192, T2=8192)
WARMUP_S, BACKGROUND_S, STEADY_END_S = 300, 1440, 600
CLIENT_SHA = '6092985e79fb86bc77ea6b58fdfcae185a5e1024cd41e6e39c4a6d8ffc0adf61'


def rate_text(value):
    r = Decimal(str(value))
    if not r.is_finite() or not 0 < r <= 64:
        raise ValueError('request rate must be finite in (0, 64]')
    return format(r, 'f').rstrip('0').rstrip('.') if '.' in format(r, 'f') else format(r, 'f')


def ranks(shape, mode='dp'):
    if mode not in ('tp', 'dp'):
        raise ValueError('mode must be tp or dp')
    if mode == 'tp':
        if shape not in ('T1', 'T2', 'C8', 'C32', 'C30', 'C128'):
            raise ValueError('TP shape must be T1/T2/C8/C32/C30/C128')
        return [0] * (32 if shape == 'T2' else 4 if shape == 'T1' else 1)
    return {'W1': [0, 1, 2, 3, 3], 'W2': [r for r in range(4) for _ in range(8)],
            'W3': [r for r in range(4) for _ in range(16)], 'W4': list(range(4)),
            'C8': list(range(4)), 'C32': list(range(4)), 'C32L': list(range(4)),
            'K32': [r for r in range(4) for _ in range(32)]}[shape]


def prompt_rows(plan, slot, shape, mode):
    n_in = INPUT_TOKENS[shape]
    seed = hashlib.sha256(f"{plan['params_sha256']}|{slot}|prompt".encode()).hexdigest()[:16]
    ids = [[1000 + int.from_bytes(h[j:j + 4], 'big') % 99000 for b in range(n_in // 8)
            for h in [hashlib.sha256(f'{seed}|{i}|{b}'.encode()).digest()] for j in range(0, 32, 4)]
           for i in range(len(ranks(shape, mode)))]
    return dict(schema='e39.draw_prompts.v1', shape=shape, seed=seed, tokens_in=n_in, ids=ids)


def reference_client(source, out, shape, mode, plan=None, slot=1):
    b = Path(source).read_bytes()
    if hashlib.sha256(b).hexdigest() != CLIENT_SHA:
        raise ValueError('v18 stream client differs from its pinned bytes')
    s = b.decode()
    if shape != 'W1':
        if plan is None:
            raise ValueError('a non-W1 reference needs the kill plan and slot for identical prompts')
        p = Path(out).with_name('prompts.json')
        p.write_text(json.dumps(prompt_rows(plan, slot, shape, mode)) + '\n')
        old = 'payload = {"text": PROMPT.format(i=i), "routed_dp_rank": rank,'
        if s.count(old) != 1:
            raise ValueError('client payload changed')
        s = s.replace(old, 'payload = {"input_ids": PROMPT_IDS[i], "routed_dp_rank": rank,')
        s = s.replace('FINISH_OK = ("length", "stop")\n',
                      'FINISH_OK = ("length", "stop")\nPROMPT_IDS = json.load(open(%r))["ids"]\n' % str(p))
    if mode == 'tp':
        s = s.replace(', "routed_dp_rank": rank', '')
    Path(out).write_text(s)


def virtual_stop(streams, token, mode='dp', target=None):
    selected = [s for s in streams if mode == 'tp' or target is None or s.get('rank_asked') == target]
    if not selected:
        raise ValueError('no interrupted stream in the reference')
    return max(next(t for n, t in s['arrivals'] if n >= token) for s in selected)


def measured_rates(paths, model):
    # Use the same per-request completeness judgement as CR-CAP. Never infer a capacity from an offered rate.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cap_read
    rows = []
    for path in paths:
        d = Path(path)
        start, done = cap_read.kv(d / 'cap.START'), cap_read.kv(d / 'cap.DONE')
        safety, bad = cap_read.safety(str(d))
        if safety or bad or not start or not done or (d / 'READ_NEEDED').exists():
            raise ValueError(f'{d}: incomplete or unsafe capacity evidence')
        rc = done.get('rc', '').split()[0]
        if rc != '0' or re.search(r'starter got|STARTER_EXIT_UNEXPECTED', done['rc']):
            raise ValueError(f'{d}: capacity client did not finish normally')
        cell = start.get('cell')
        if cell not in ('sharegpt', 'sharegpt_tp') or int(start['expected']) != (1000 if cell == 'sharegpt_tp' else 200):
            raise ValueError(f'{d}: capacity must use Flash 200-prompt or TP 1000-prompt ShareGPT')
        key = start.get('case_key', '').split('|')
        if len(key) < 4 or key[0] != cell or key[1] != model or key[3] != 'C0':
            raise ValueError(f'{d}: expected this model and the ShareGPT C0 arm')
        outcome, value, why = cap_read.judge(str(d), cell, start, rc)
        if outcome != 'OK' or value is None or not value > 0:
            raise ValueError(f'{d}: no complete positive capacity measurement: {why}')
        files = [d / f for f in ('cap.START', 'cap.DONE', start['label'] + '.jsonl', start['label'] + '.expected.json')]
        rows.append(dict(path=str(d.resolve()), rate=value, case_key=start['case_key'], host=start['host'],
                         start_epoch=float(start['start_epoch']),
                         sha256={str(f.resolve()): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    if not 1 <= len(rows) <= 5 or len({r['path'] for r in rows}) != len(rows):
        raise ValueError('capacity needs one to five distinct complete measured runs')
    if len({(r['case_key'], r['host']) for r in rows}) != 1:
        raise ValueError('capacity runs must have one case key and one node')
    rows.sort(key=lambda r: (r['start_epoch'], r['path']))
    cap = statistics.median(r['rate'] for r in rows)
    rates = {name: rate_text((Decimal(str(cap)) * frac).quantize(Decimal('.000001'), rounding=ROUND_HALF_UP))
             for name, frac in (('low', Decimal('.25')), ('medium', Decimal('.5')), ('high', Decimal('.75')))}
    return dict(schema='e39.h8.capacity_rates.v1', model=model, arm='C0', workload='sharegpt',
                capacity_req_s=cap, n=len(rows), host=rows[0]['host'], case_key=rows[0]['case_key'],
                rates=rates, source=rows, measured=True)



def validate_rates(obj):
    if obj.get('schema') != 'e39.h8.capacity_rates.v1' or obj.get('measured') is not True:
        raise ValueError('traffic rates need a measured C0 artifact')
    return obj

def plans(out, measured=None):
    import random_stop
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cells = []
    for shape, index in (('W1', 3), ('W4', 2), ('C8', 31), ('C32', 32), ('K32', 33), ('C32L', 35)):
        for arm in ('', 'B3'):
            cells.append((f'CORE0_{shape}{arm}', index, 'admit'))
    for model, i in MODEL_INDEX.items():
        shapes = [('T1', 11 + 2*i), ('C8', 100 + 2*i), ('C32', 101 + 2*i), ('C128', 120 + 2*i)]
        for shape, index in shapes:
            for arm in ('', 'B3'):
                cells.append((f'DTP_{model.upper()}_{shape}{arm}', index, 'off'))
        for arm in ('', 'B3'):
            cells.append((f'DEV_{model.upper()}_T1{arm}', 11 + 2*i, 'off'))
            for rate in ('1', '2', '3'):
                cells.append((f'DTP_{model.upper()}_T1{arm}_SG{rate}', 11 + 2*i, 'off'))
    cells += [('DEV_RC5_W1', 3, 'admit'), ('DEV_RC5_W2', 1, 'admit'), ('DEV_RC5_W1B3', 3, 'admit'),
              ('DTP_L8B_T1', 11, 'off')]
    for arm in ('', 'B3'):
        for rate, index in (('1', 7), ('2', 4), ('3', 8)):
            cells.append((f'OLK_W1{arm}_SG{rate}_H2', index, 'admit'))
    if measured:
        rates = json.loads(Path(measured).read_text())
        validate_rates(rates)
        key = rates.get('model_key')
        if key not in MODELS:
            raise ValueError('set model_key to a model roster key')
        for value in rates['rates'].values():
            tag = rate_text(value).replace('.', 'p')
            if key == 'flash':
                for arm in ('', 'B3'):
                    for suffix in ('', '_H2'):
                        cells.append((f'OLK_W1{arm}_SG{tag}{suffix}', {'1':7, '2':4, '3':8, '4':5, '8':6}.get(tag, 40), 'admit'))
            else:
                i = MODEL_INDEX[key]
                load_shapes = [('T1', 11+2*i)]
                for shape, index in load_shapes:
                    for arm in ('', 'B3'):
                        cells.append((f'DTP_{key.upper()}_{shape}{arm}_SG{tag}', index, 'off'))
    checks = []
    for name, index, flags in sorted(set(cells)):
        derive = random_stop.derive_context if re.fullmatch(r'DTP_[A-Z0-9]+_C(?:8|30|32|128)(?:B3)?(?:_SG[0-9]+(?:p[0-9]+)?)?', name) else random_stop.derive2
        p = out / (name + ('_h8_context.json' if derive == random_stop.derive_context else '_h8r4.json'))
        raw = (json.dumps(derive(name, '3366532', index, flags, 'none'), indent=1, sort_keys=True) + '\n').encode()
        if p.exists() and p.read_bytes() != raw:
            raise ValueError('refusing to replace a different plan: ' + str(p))
        p.write_bytes(raw)
        checks.append(f'{hashlib.sha256(raw).hexdigest()}  {p.name}\n')
    for name in ('AGX_FL_h8r2.json', 'AGX_FLB3_h8r2.json', 'agentx_subset.json'):
        if (out / name).is_file():
            checks.append(hashlib.sha256((out / name).read_bytes()).hexdigest() + '  ' + name + '\n')
    (out / 'REGISTERED.sha256').write_text(''.join(sorted(set(checks))))
    return len(checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('rates')
    p.add_argument('--model', required=True)
    p.add_argument('--model-key', choices=MODELS, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('runs', nargs='+')
    p = sub.add_parser('plans')
    p.add_argument('--out', required=True)
    p.add_argument('--capacity')
    a = ap.parse_args()
    if a.command == 'plans':
        print(plans(a.out, a.capacity))
    else:
        obj = measured_rates(a.runs, a.model)
        obj['model_key'] = a.model_key
        with open(a.out, 'x') as f:
            json.dump(obj, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()


def capacity_pin_matches(value, model, build, srt):
    """Retain the measured C0 origin across the default-off Flash successor.

    This is rate selection equivalence, never a new capacity measurement.
    The successor changes protected adoption ancestry and default-off hooks.
    """
    observed = value['case_key'].split('|')[2]
    return observed == srt or (model == 'flash' and build == 'v18rc6'
        and srt == 'bbcb5cf33a704693' and observed == '2dcbde9cd38e842d')
