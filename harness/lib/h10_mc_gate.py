"""Admission and the separately reported M-C over C0 no-fault comparison."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def nf_ratio(c0, protected, enforce_target=True):
    # bg_load rates are integer token counts divided by one fixed POST_S window.
    # Recover and round-trip those counts, then compare 10 * protected >= 9 * C0.
    # This preserves the exact 0.90 boundary without a floating-point tolerance.
    from bg_load import POST_S
    counts = []
    for rate in (c0, protected):
        if type(rate) not in (int, float) or not 0 < rate <= 2**52 / POST_S:
            raise ValueError('invalid no-fault throughput')
        tokens = round(rate * POST_S)
        if not 0 < tokens <= 2**52 or tokens / POST_S != rate:
            raise ValueError('no-fault throughput is not a bounded raw-window token count')
        counts.append(tokens)
    if enforce_target and 10 * counts[1] < 9 * counts[0]:
        raise ValueError('protected over C0 is below the blocking 0.90 target')
    return counts[1] / counts[0]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def entries(root):
    root=Path(root)
    return sum((json.loads((root/('harness/data/E39/h10/mc_'+kind+'.json')).read_text())
                for kind in ('campaign','one_node')),[])


def registered(root, cell, rows):
    matches=[entry for entry in entries(root) if entry['cell']==cell]
    if not matches:
        return None
    if len(matches)>1:  # a repeat draw of a cell is its own entry, told apart by its row
        matches=[entry for entry in matches if entry['rows']==rows]
    if len(matches)!=1 or matches[0]['rows']!=rows:
        raise ValueError('M-C queue differs from its registered draw')
    return matches[0]


def receipt(root, model):
    root=Path(root)
    value=json.loads((root/('harness/data/E39/h10/mc_nf_'+model+'.json')).read_text())
    from h10_builds import record
    build='v18rc10c' if model=='flash' else 'v19d8c'
    if (value.get('schema')!='e39.h10.mc_nf.v1' or value.get('model')!=model
            or value.get('build')!=build or value.get('srt')!=record(build,root)['srt']
            or value.get('minimum_ratio')!=0.90 or not value.get('comparisons')):
        raise ValueError('M-C no-fault qualification identity differs')
    for comparison in value['comparisons']:
        c0,mg=comparison['c0_tok_s'],comparison['mc_tok_s']
        if (type(comparison['ratio']) not in (int, float)
                or comparison['ratio'] != nf_ratio(c0, mg, enforce_target=False)):
            raise ValueError('M-C over C0 is below the blocking 0.90 target')
    if not value.get('sources'):
        raise ValueError('M-C no-fault qualification omits raw evidence')
    for name,expected in value['sources'].items():
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink() or sha(path)!=expected:
            raise ValueError('M-C no-fault qualification evidence changed')
    if value != qualify(root, model):
        raise ValueError('no-fault receipt differs from registered raw evidence')
    return value


def pending(root, meta, rows):
    entry=registered(root,meta['cell'],rows)
    if entry is None:
        return None
    for key in ('capacity_pending','runtime_pending','decode_pending'):
        if entry.get(key) or entry.get('one_node',{}).get(key):
            return key+' for '+entry['cell']
    try:
        pass
        # NF is reported separately and does not gate fault admission.
    except (OSError,ValueError,KeyError) as exc:
        return 'M-C qualification pending: '+str(exc)
    return None


def qualify(root, model):
    import bg_load
    from h10_builds import record
    root=Path(root).resolve()
    selected=[e for e in entries(root) if e['model']==model and 'one_node' in e]
    if len(selected)!=2 or {e['cell'].split('.')[2] for e in selected}!={'C0','MC'}:
        raise ValueError('M-C requires exactly one registered no-fault pair')
    measurements={}
    latencies={}
    capacities={}
    hosts=[]
    sources={}
    def local(name):
        path = Path(name)
        if path.is_absolute():
            path = path.relative_to(__import__('os').environ['MENDSET_ROOT'])
        if '..' in path.parts:
            raise ValueError('unsafe registered no-fault path')
        return root / path
    def bind(path, parse=True):
        if (not path.is_file() or not path.resolve().is_relative_to(root)
                or any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents)):
            raise ValueError('no-fault evidence must be regular and local')
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw) if parse else raw.decode()
    for entry in selected:
        arm=entry['cell'].split('.')[2]
        d=root/'runs/drills'/('drill_'+entry['rows'][0][0])
        verdict=bind(d/'h7_verdict.json')
        if verdict.get('verdict')!='SUCCESS' or verdict.get('global_stop'):
            raise ValueError('no-fault pair must have successful reader verdicts')
        cleanup=d/'cleanup.txt'
        if not re.search(r'(^|\s)cleanup=confirmed(\s|$)', bind(cleanup, parse=False)):
            raise ValueError('no-fault pair cleanup is unconfirmed')
        placement=bind(d/'one_node.json')
        if placement['plan']['build']!=entry['build'] or placement['plan']['inputs']!=entry['one_node']['inputs']:
            raise ValueError('no-fault runtime or input registration differs')
        if placement['plan'] != entry['one_node']:
            raise ValueError('no-fault dependency bindings differ')
        hosts.append(placement['placement']['host'])
        bind(root/entry['rows'][0][2])
        bind(root/'harness/start/runtime_builds.json')
        expected = set()
        for name, digest in entry['one_node']['sha256'].items():
            dependency = local(name)
            bind(dependency, parse=False)
            if sources[str(dependency.relative_to(root))] != digest:
                raise ValueError('registered no-fault dependency changed')
        for name in entry['one_node']['inputs'].values():
            inputs = bind(local(name))
            from h10_nf_policy import validate_input
            capacities[arm] = validate_input(inputs, model)
            for reference in inputs['traffic_references']:
                plan = local(reference['plan'])
                bind(plan)
                key = (sources[str(plan.relative_to(root))], int(entry['one_node']['slot']),
                       float(reference['rate']), reference['shape'])
                if key in expected:
                    raise ValueError('duplicate registered no-fault reference')
                expected.add(key)
        refs={}
        latency={}
        for path in sorted((d/'backend').rglob('reference.json')):
            saved=bind(path)
            if 'reference' not in saved:continue
            if (not saved['reference'].get('pinned_complete') or saved.get('coverage_errors')
                    or saved['reference'].get('pause_s')!=0):
                raise ValueError('incomplete no-fault reference')
            client=bind(path.with_name('client.json'))
            ledger=path.with_name('background.jsonl')
            bind(ledger, parse=False)
            fresh=bg_load.read(str(ledger),saved['t_stop_ns'],saved['t_stop_ns'])
            if fresh['lost_count'] or not fresh['drained'] or fresh['throughput']!='complete':
                raise ValueError('no-fault requests are incomplete')
            key=(client['plan_sha256'],client['plan_slot'],client['rate'],client['shape'])
            if key in refs:raise ValueError('duplicate no-fault reference')
            value=fresh['throughput_tok_s']['after']
            if not math.isfinite(value) or value<=0:raise ValueError('invalid no-fault throughput')
            refs[key]=value
            latency[key]={metric: fresh['cohorts']['after'][metric]
                          for metric in ('tpot_s', 'ttft_s')}
        if not refs:raise ValueError('no-fault raw references are missing')
        if set(refs) != expected:
            raise ValueError('no-fault raw references differ from registered workloads')
        measurements[arm]=refs
        latencies[arm]=latency
    if capacities['C0'] != capacities['MC']:
        raise ValueError('no-fault pair capacity measurements differ')
    if len(set(hosts))!=1:
        raise ValueError('no-fault pair must use the same active host')
    if set(measurements['C0'])!=set(measurements['MC']):
        raise ValueError('no-fault workloads or stop slots differ')
    comparisons=[dict(reference=list(k),c0_tok_s=v,mc_tok_s=measurements['MC'][k],ratio=nf_ratio(v, measurements['MC'][k], enforce_target=False),
                      c0_latency=latencies['C0'][k],mc_latency=latencies['MC'][k])
                 for k,v in measurements['C0'].items()]
    build=selected[0]['build']
    return dict(schema='e39.h10.mc_nf.v1',model=model,build=build,srt=record(build,root)['srt'],
                minimum_ratio=0.90,meets_target=all(c['ratio'] >= 0.90 for c in comparisons),comparisons=comparisons,sources=sources,
                traffic_policy=__import__('h10_nf_policy').POLICY,
                c0_capacity_req_s=capacities['C0']['capacity_req_s'])


def report(root, model):
    """Report a completed NF pair without making fault rows depend on its receipt."""
    try:
        value = qualify(root, model)
        output = Path(root) / ('harness/data/E39/h10/mc_nf_' + model + '.json')
        from h8_queue import atomic
        atomic(output, json.dumps(value, indent=2) + '\n')
        receipt(root, model)
        print('NF_RECEIPT ' + str(output) + ' ratios=' +
              json.dumps([c['ratio'] for c in value['comparisons']]), flush=True)
    except (OSError, ValueError, KeyError) as exc:
        print('NF_RECEIPT_PENDING ' + model + ': ' + str(exc), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=('flash','l70b','g45a'))
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args()
    value=qualify(args.root,args.model)
    output=args.root/('harness/data/E39/h10/mc_nf_'+args.model+'.json')
    from h8_queue import atomic
    atomic(output,json.dumps(value,indent=2)+'\n')
    receipt(args.root,args.model)
    print(output)


if __name__=='__main__':main()
