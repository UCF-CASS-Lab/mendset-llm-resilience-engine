"""the PC1 copy of harness/lib/h15_goss_campaign.py."""
import hashlib
import json
from pathlib import Path

from h10_builds import record

REGISTRY = 'harness/data/E39/h10/mc_campaign.json'


def one_node_entry(root, ident):
    path = Path(root) / 'harness/data/E39/h10/mc_one_node.json'
    if not path.exists():
        return None
    matches = [entry for entry in json.loads(path.read_text()) if entry['rows'][0][0] == ident]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError('ambiguous candidate one-node registration')
    entry = matches[0]
    record(entry['build'], root)
    if entry['seed'] != 1 or entry['evidence_class'] != 'DEV' or 'one_node' not in entry:
        raise ValueError('invalid candidate one-node registration')
    return entry



def _launch_review_retry(root, entry, ids):
    """Bind a fresh Flash launch to its exact predecessor queue."""
    import re
    model, point, arm, tag = entry['cell'].split('.')
    row = entry['rows'][0]
    retry = entry['launch_review_retry']
    prefix = 'V18_H10' + model + point + arm + tag + '_'
    suffix = row[0][len(prefix):] if row[0].startswith(prefix) else ''
    if (model != 'FL' or point not in ('W4X', 'W4K', 'W4', 'C32', 'C8')
            or arm != 'MC' or tag != 'R10C' or len(entry['rows']) != 1
            or not re.fullmatch('[0-9]{2}', suffix) or not 2 <= int(suffix) <= 99
            or row[0] in ids or retry.get('draw') != row[0]):
        raise ValueError('launch retry identity differs')
    previous, queue = retry.get('previous_draw', ''), retry.get('previous_queue', '')
    new_queue = retry.get('queue', '')
    stem = 'FL.' + point + '.MC.R10CH10-s1'
    old_suffix = previous[len(prefix):] if previous.startswith(prefix) else ''
    if (not re.fullmatch('[0-9]{2}', old_suffix) or not 1 <= int(old_suffix) < int(suffix)
            or not re.fullmatch(re.escape(stem) + r'(?:-r[0-9]+)?[.]q', queue)
            or new_queue != stem + '-r' + str(int(suffix)) + '.q'):
        raise ValueError('launch retry predecessor differs')

def _context_retry(root, entry, ids):
    """Validate the new context attempt, then return its unchanged prior registration."""
    import copy
    import re
    retry = entry['context_retry']
    prior = retry['previous_entry']
    model, point, arm, tag = entry['cell'].split('.')
    prefix = 'V18_H10' + model + point + arm + tag + '_'
    row = entry['rows'][0]
    suffix = row[0][len(prefix):] if row[0].startswith(prefix) else ''
    previous = retry.get('previous_draw')
    previous_queue = retry.get('previous_queue')
    queue = retry.get('queue')
    stem = entry['cell'] + 'H10-s1'
    wanted_previous = prefix + ('02' if point == 'C128' else '01')
    wanted_queue = stem + ('-r2.q' if point == 'C128' else '.q')
    wanted_new = stem + ('-r3.q' if point == 'C128' else '-r2.q')
    if (model != 'L70' or point not in ('C128', 'C32', 'C8') or arm != 'MC' or tag != 'D8C'
            or entry.get('build') != 'v19d8c' or entry.get('parity_backend') != 'dram'
            or len(entry['rows']) != 1 or not re.fullmatch('[0-9]{2}', suffix)
            or not (3 <= int(suffix) <= 99 if point == 'C128' else suffix == '02')
            or row[0] in ids or retry.get('draw') != row[0] or previous != wanted_previous
            or previous_queue != wanted_queue or queue != wanted_new or 'context_retry' in prior):
        raise ValueError('context retry identity differs')
    projected = copy.deepcopy(entry)
    projected.pop('context_retry')
    projected['rows'] = prior['rows']
    projected['expected_s'] = prior['expected_s']
    if projected != prior or prior['rows'] != [[previous, *row[1:]]]:
        raise ValueError('context retry changes prior safety registration')
    return prior


def entries(root, family):
    path = Path(root) / REGISTRY
    if not path.exists():
        return []
    rows = json.loads(path.read_text())
    result = []
    ids = set()
    for registered_entry in rows:
        entry = (_context_retry(root, registered_entry, ids)
                 if 'context_retry' in registered_entry else registered_entry)
        build = entry['build']
        candidate = record(build, root)
        model, point, arm, tag = entry['cell'].split('.')
        if tag != candidate['tag'] or arm != 'MC' or entry.get('hold') != 9 or entry['seed'] != 1:
            raise ValueError('malformed DRAM campaign cell')
        if entry['parity_backend'] != 'dram':
            raise ValueError('cell and parity backend differ')
        row = entry['rows'][0]
        if 'pypath_retry' in entry:
            pass
        elif 'launch_review_retry' in entry:
            _launch_review_retry(root, entry, ids)
        else:
            prefix = ('V18_H' + str(entry['campaign_hold']) if entry.get('campaign_hold') in (11, 12, 13, 14, 15) else 'V18_H10') + model + point + arm + tag + '_'
            suffix = row[0][len(prefix):] if row[0].startswith(prefix) else ''
            if len(entry['rows']) != 1 or len(suffix) != 2 or not suffix.isdigit() or int(suffix) < 1 or row[0] in ids:
                raise ValueError('candidate draw identity differs or repeats')
            if suffix != '01' and 'time_cutoff_retry' in entry:
                retry = entry['time_cutoff_retry']
                previous = retry.get('previous_draw', '')
                queue = retry.get('previous_queue', '')
                if (retry.get('draw') != row[0] or not previous.startswith(prefix)
                        or len(previous[len(prefix):]) != 2 or not previous[len(prefix):].isdigit()
                        or not 1 <= int(previous[len(prefix):]) < int(suffix)
                        or Path(queue).name != queue or not queue.endswith('.q')):
                    raise ValueError('candidate retry lacks time-cutoff provenance')
        # exactly the registered second context attempt.
        posture_identity = None
        if 'posture_retry' in entry:
            retry = entry['posture_retry']
            base_id = 'V18_H10' + model + point + arm + tag + '_01'
            previous_queue = entry['cell'] + 'H10-s1.q'
            if (model != 'L70' or point not in ('C128', 'C32', 'C8') or arm != 'MC' or tag != 'D8C'
                    or retry.get('previous_draw') != base_id or retry.get('previous_queue') != previous_queue
                    or retry.get('draw') != base_id[:-2] + '02' or row[0] != retry.get('draw')):
                raise ValueError('candidate posture retry identity differs')
            posture_identity = retry['draw']
        ids.add(row[0])
        ids.add(registered_entry['rows'][0][0])
        if 'build=' + build not in row or 'parity=' + entry['parity_backend'] not in row:
            raise ValueError('candidate selectors omit build or backend')
        if (entry['model'] == 'flash') == (family == 'flash'):
            result.append(registered_entry)
    return result


def method(draw):
    if draw.get('build') in ('sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v19d8c-fs1', 'sglang-up-v19d8ch13c1-fs1', 'sglang-up-v19d8cgo1pc1-fs1'):
        if draw.get('parity_backend') not in ('dram', 'gpu'):
            raise ValueError('candidate draw omits parity backend')
        return 'MC'
    return 'B3' if draw.get('arm') == 'b3' else 'M'


def rails(draw, env):
    if draw.get('build') not in ('sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v19d8c-fs1', 'sglang-up-v19d8ch13c1-fs1', 'sglang-up-v19d8cgo1pc1-fs1'):
        return []
    backend = draw.get('parity_backend')
    errors = []
    required = dict(GHOSTSERVE_DSV4_PARITY_DRAM='1', GHOSTSERVE_DSV4_PARITY_GPU_FOLD='1',
        GHOSTSERVE_DSV4_PARITY_KEEPERS='0', GHOSTSERVE_DSV4_PARITY_TORCH_FOLD='0',
        GHOSTSERVE_DSV4_DIGEST='strict', GHOSTSERVE_DSV4_PARITY_FAST='1', GHOSTSERVE_DSV4_MEMLOG='1')
    if backend != 'dram':
        errors.append('unregistered parity backend')
    for key, value in required.items():
        if env.get(key) != value:
            errors.append('M-C requires ' + key + '=' + value)
    for key in ('HOST_STORE', 'HOST_ACC', 'HOST_ASYNC'):
        if env.get('GHOSTSERVE_DSV4_PARITY_' + key, '0') != '0':
            errors.append('M-C cannot enable host-store GPU encoding')
    if not env.get('GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG'):
        errors.append('M-C requires a bound DRAM configuration')
    chunk = '32' if 'v18rc10c' in draw['build'] or 'v18rc10d' in draw['build'] or 'v18rc10e' in draw['build'] else '128'
    if env.get('GHOSTSERVE_DSV4_PARITY_CHUNK') != chunk:
        errors.append('M-C chunk differs from the registered recipe')
    if env.get('GHOSTSERVE_DSV4_PARITY_VERIFY_EVERY', '0') != '0':
        errors.append('record draws require disabled periodic verification')
    for key in ('GHOSTSERVE_DSV4_PARITY_DRAM_ADMISSION', 'GHOSTSERVE_DSV4_PARITY_DRAM_SHADOW',
                'GHOSTSERVE_DSV4_PARITY_DRAM_CORPUS', 'GHOSTSERVE_DSV4_PARITY_REF'):
        if env.get(key, '0') != '0':
            errors.append('record draw cannot enable admission capture: ' + key)
    if draw['build'] in ('sglang-up-v19d8c-fs1', 'sglang-up-v19d8ch13c1-fs1', 'sglang-up-v19d8cgo1pc1-fs1'):
        for key in ('GHOSTSERVE_DENSE_TP_DFIX', 'GHOSTSERVE_DENSE_TP_QUIESCE_FAST',
                    'GHOSTSERVE_DENSE_TP_RECAPTURE_PEAK', 'GHOSTSERVE_DENSE_TP_POOLCHECK_DEVICE',
                    'GHOSTSERVE_DSV4_RESUME_PREFILL', 'GHOSTSERVE_DSV4_RECV_TERMINAL_GUARD', 'GHOSTSERVE_DSV4_INGRESS_CUSTODY',
                    'GHOSTSERVE_DSV4_DEFER_FINISH', 'GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK',
                    'GHOSTSERVE_DSV4_RECAPTURE_PARALLEL_SHA'):
            if env.get(key) != '1':
                errors.append('dense candidate requires ' + key)
        if (env.get('GHOSTSERVE_DSV4_GRAPHS_PEAK_BS') != '64'
                or env.get('GHOSTSERVE_DSV4_RECAPTURE_BS') != '1,8,16,32,64'
                or env.get('NCCL_GRAPH_REGISTER') != '0'
                or env.get('GHOSTSERVE_DSV4_GRAPHS_POOLCHECK', '1') != '1'):
            errors.append('dense cut graph bounds or pool checks differ')
    if draw['build'] == 'sglang-up-v19d8cgo1pc1-fs1' and env.get('GHOSTSERVE_E39_POOLCHECK_DEV') != '1':
        errors.append('the PC1 build requires GHOSTSERVE_E39_POOLCHECK_DEV=1')
    return errors


def archived_entry(directory, draw, binding):
    if draw.get('build') not in ('sglang-up-v18rc10c-fs1', 'sglang-up-v18rc10d-fs1', 'sglang-up-v18rc10e-fs1', 'sglang-up-v19d8c-fs1', 'sglang-up-v19d8ch13c1-fs1', 'sglang-up-v19d8cgo1pc1-fs1'):
        return True
    path = Path(directory) / 'h10_registration.json'
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
        return (hashlib.sha256(raw).hexdigest() == draw.get('h10_registration_sha256')
                and value['cell'] == binding['cell'] and value['build'] == binding['build']
                and value['parity_backend'] == draw['parity_backend']
                and value['rows'][0][0] == binding['draw'])
    except (OSError, ValueError, KeyError, TypeError):
        return False
