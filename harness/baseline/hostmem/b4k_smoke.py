#!/usr/bin/env python3
"""HiCache live probe phases for the later one-node smoke, never a server launcher."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

import b4k_reader as reader
import b4k_tier as tier

# The context draw that admits each model's ShareGPT B4K cells (L70 needs none).
GATES = {"Qwen/Qwen3-30B-A3B-Instruct-2507": "C128", tier.FLASH: "W4", "zai-org/GLM-4.5-Air": "C128"}


def request(url, path, data=None):
    req=urllib.request.Request(url+path, data=None if data is None else json.dumps(data).encode(),
                               headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=300) as response:
        return json.load(response)


def tier_files(directory):
    """Published and in-progress tier files with their bytes, one directory scan."""
    counts={'published_files':0,'published_bytes':0,'incomplete_files':0}
    for entry in Path(directory).iterdir():
        if entry.name.endswith('.bin'):
            counts['published_files']+=1
            counts['published_bytes']+=entry.stat().st_size
        elif '.bin.tmp.' in entry.name:
            counts['incomplete_files']+=1
    return counts


def run_v4(url, receipt, phase, out, info, publication_wait_s, settle_s):
    """Flash: a 128K prefix written through to the file tier, then read by a fresh process after a flush."""
    ids=[0]+[1000+i%90000 for i in range(131071)]
    page=tier.page_size(receipt['served_model_name'])
    # A later request of the same ids matches at most len-1 tokens in whole pages: 511 pages, 130816 tokens.
    pages=(len(ids)-1)//page
    rid='b4k-smoke-'+receipt['nonce']+'-'+phase
    result=dict(phase=phase,receipt_nonce=receipt['nonce'],url=url,server_info=info,input_tokens=len(ids))
    if phase=='populate':
        if tier_files(receipt['directory'])['published_files']:
            raise ValueError('smoke population requires an empty tier')
    else:
        # The process is new, so device and host are cold. The flush makes the read come from the file tier only.
        with urllib.request.urlopen(urllib.request.Request(url+'/flush_cache',data=b'',method='POST'),timeout=300) as r:
            result['flush']=r.read().decode(errors='replace')  # a refused flush is an HTTP 400 and ends the smoke
    started=time.time()
    response=request(url,'/generate',{'rid':rid,'input_ids':ids,'stream':False,
                     'sampling_params':{'temperature':0,'max_new_tokens':1,'ignore_eos':True}})
    meta=response['meta_info']
    segment=dict(role='B',request_id=rid,input_len=len(ids),t_request_sent=started,t_first=time.time(),
                 prompt_tokens_server=meta.get('prompt_tokens'),cached_tokens=meta.get('cached_tokens'),
                 hicache_files=reader.observe_files(receipt['directory'],ids,rid,model=receipt['served_model_name']))
    reader.capture_metadata(segment,meta)
    result['reading']=reader.read({'cell':{'resolved':{'model':receipt['served_model_name']}},
        'streams':[dict(stream=0,request_id=rid,instance='A',prompt_ids=ids,ids=[],segments=[segment])]})
    result['response']=response
    if phase=='populate':
        # Write-through publishes page files one at a time after the reply. Pass only with at least one file
        # per matchable page, no temporary file, and no change for settle_s, inside the bounded wait.
        end=time.monotonic()+publication_wait_s
        last,since=None,time.monotonic()
        while True:
            files=tier_files(receipt['directory'])
            now=time.monotonic()
            if files!=last:last,since=files,now
            settled=files['published_files']>=pages and not files['incomplete_files'] and now-since>=settle_s
            if settled or now>=end:break
            time.sleep(1)
        result.update(publication=files,expected_min_files=pages,settle_s=settle_s,settled=settled,passed=settled)
        if not settled:
            result['refusal']=('the tier did not hold %d page files with no temporary file, unchanged for %s s, '
                               'within %s s' % (pages,settle_s,publication_wait_s))
    else:
        r=result['reading']
        result['publication']=tier_files(receipt['directory'])
        result['expected_tokens_restored']=pages*page
        result['passed']=(r['complete'] and r['tokens_restored']==pages*page
                          and r['tokens_cached_device']==0 and r['tokens_cached_host']==0)
    Path(out).write_text(json.dumps(result,indent=2)+'\n')
    return result['passed']


def run(url, receipt_path, phase, out, publication_wait_s=None, settle_s=10):
    receipt=json.loads(Path(receipt_path).read_text())
    tier.verify_receipt(receipt)
    info=request(url,'/get_server_info')
    tier.validate_live(info.get('server_args',info), receipt['served_model_name'])
    if receipt['served_model_name'] in tier.PAGES:
        return run_v4(url, receipt, phase, out, info, publication_wait_s or 600, settle_s)
    # Same exact prefix for the two fresh processes, with a fixed final token.
    ids=[128000]+[1000+i%90000 for i in range(8191)]
    rid='b4k-smoke-'+receipt['nonce']+'-'+phase
    before=reader.observe_files(receipt['directory'],ids,rid, model=receipt['served_model_name'])
    if phase=='populate' and any(p['published_ranks'] or p['incomplete_ranks'] for p in before['pages'] or []):
        raise ValueError('smoke population requires an empty tier for this prefix')
    started=time.time()
    response=request(url,'/generate',{'rid':rid,'input_ids':ids,'stream':False,
                     'sampling_params':{'temperature':0,'max_new_tokens':1,'ignore_eos':True}})
    meta=response['meta_info']
    segment=dict(role='B',request_id=rid,input_len=len(ids),t_request_sent=started,t_first=time.time(),
                 prompt_tokens_server=meta.get('prompt_tokens'),cached_tokens=meta.get('cached_tokens'),
                 hicache_files=before)
    reader.capture_metadata(segment,meta)
    result=reader.read({'streams':[dict(stream=0,request_id=rid,instance='A',prompt_ids=ids,
                                     ids=[],segments=[segment])]})
    result.update(phase=phase,receipt_nonce=receipt['nonce'],url=url,server_info=info,response=response)
    if phase=='populate':
        end=time.monotonic()+(publication_wait_s or 120)
        while True:
            observed=reader.observe_files(receipt['directory'],ids,rid, model=receipt['served_model_name'])
            if observed['pages'] and all(len(p['published_ranks'])==4 for p in observed['pages']):break
            if time.monotonic()>=end:break
            time.sleep(.25)
        result['publication']=observed
        result['passed']=bool(observed['pages']) and all(len(p['published_ranks'])==4 for p in observed['pages'])
    else:
        result['passed']=(result['complete'] and result['tokens_restored']>0
                          and result['tokens_cached_device']==0 and result['tokens_cached_host']==0)
    Path(out).write_text(json.dumps(result,indent=2)+'\n')
    return result['passed']


def check_draw(draw, cell_path):
    """Explicit Q3M C128 or Flash W4 acceptance gate using retained request and cleanup evidence."""
    import b4_cell
    import b4_saved
    from urllib.parse import urlsplit

    d = Path(draw).resolve()
    cell = b4_cell.load(cell_path)
    model = cell["resolved"]["model"]
    if cell.get("method") != "B4K" or GATES.get(model) is None or cell.get("point") != GATES[model]:
        raise ValueError("the B4K smoke needs the registered Q3M C128 or Flash W4 draw, or GLM C128")
    names = ("streams.json", "summary.json", "draw.json", "identity.json", "placement.json",
             "tier_receipt.json", "tier_cleanup.json", "target_stop.json", "restart_serving.json",
             "restart_component.json", "b4_cleanup.json", "model_identity.json", "draw.DONE")
    files = {name: tier.sha(d / name) for name in names}
    ledger = json.loads((d / "streams.json").read_text())
    placement = json.loads((d / "placement.json").read_text())
    receipt = json.loads((d / "tier_receipt.json").read_text())
    cleanup = json.loads((d / "b4_cleanup.json").read_text())
    stop = json.loads((d / "target_stop.json").read_text())
    restart = json.loads((d / "restart_component.json").read_text())
    identities = json.loads((d / "model_identity.json").read_text())
    active, receiver = ledger["url"], ledger["migrate_url"]
    if b4_saved.check(d, cell_path, cell["matched_lane"], urlsplit(active).hostname,
                      active, receiver, cell["stop_rank"]) != (1, 0):
        raise ValueError("smoke requires a valid saved context draw")
    if (placement.get("receiver_form") != "own" or placement.get("reserved_nodes") != 2
            or placement.get("physical_lane") != cell["matched_lane"]
            or placement.get("active_host") != urlsplit(active).hostname
            or placement.get("receiver_host") != urlsplit(receiver).hostname
            or placement["active_host"] == placement["receiver_host"]
            or receipt.get("placement") != placement or receipt.get("served_model_name") != model
            or cleanup.get("confirmed") is not True or cleanup.get("claims_released") is not True
            or cleanup.get("placement_sha256") != files["placement.json"]
            or stop.get("delivered") is not True or stop.get("state_observed") is not True
            or restart.get("all_replays_served") is not True or restart.get("one_replay_per_stream") is not True
            or restart.get("replay_errors") != 0):
        raise ValueError("smoke lacks matched placement, stop, restart or cleanup proof")
    for url in (active, receiver):
        if identities.get(url) != {"model_path": cell["resolved"].get("model_path", model), "tokenizer_path": cell["resolved"]["tokenizer"]}:
            raise ValueError("smoke live model identity differs")
    result = reader.read(ledger)
    names_modeled = model not in tier.PAGES  # V4 file names are not modeled, its gate rests on the native counters
    if (not result["complete"] or result["tokens_restored"] <= 0
            or result["tokens_cached_device"] != 0 or result["tokens_cached_host"] != 0
            or names_modeled and any(q.get("file_observation_error") or q["published_pages"] is None for q in result["requests"])):
        raise ValueError("smoke needs complete cold storage restoration and file observations")
    for stream in ledger["streams"] if names_modeled else ():
        if stream.get("instance", "A") != "A":
            continue
        prompt_pages = len(reader.page_hashes(stream["prompt_ids"][:-1]))
        for seg in stream["segments"]:
            if seg.get("role") != "B":
                continue
            snap = seg["hicache_files"]
            # Decode-tail pages may be absent. Publication must cover the original
            # prompt prefix on every TP rank, not the tail that B4K recomputes.
            pages = snap["pages"][:prompt_pages]
            if (snap.get("served_model_name") != model or snap.get("directory") != receipt["directory"]
                    or not prompt_pages or len(pages) != prompt_pages
                    or any(page["published_ranks"] != [0, 1, 2, 3] for page in pages)):
                raise ValueError("smoke prompt publication does not cover the Qwen namespace and all TP ranks")
    return {"schema": "e39.b4k.smoke_gate.v1", "draw": str(d), "cell": str(Path(cell_path).resolve()),
            "cell_sha256": cell["cell_sha256"], "model": model, "build": cell["build"],
            "launch_env": cell["launch_env"], "topology_sha256": cell["topology_sha256"],
            "receipt_nonce": receipt["nonce"], "evidence_sha256": files,
            "tokens_restored": result["tokens_restored"], "passed": True}


def require_gate(path, cell):
    gate = json.loads(Path(path).read_text())
    if gate != check_draw(gate["draw"], gate["cell"]):
        raise ValueError("B4K smoke evidence changed since acceptance")
    if (gate["model"] != cell["resolved"]["model"] or gate["build"] != cell["build"]
            or gate["launch_env"] != cell["launch_env"] or gate["topology_sha256"] != cell["topology_sha256"]):
        raise ValueError("B4K smoke model, pin or topology differs from this ShareGPT cell")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('populate','restore','accept-draw'))
    p.add_argument('--out',required=True)
    for key in ('url','receipt','draw','cell'):
        p.add_argument('--'+key)
    a=p.parse_args()
    if a.phase == 'accept-draw':
        if not a.draw or not a.cell:
            p.error('accept-draw requires --draw and --cell')
        Path(a.out).write_text(json.dumps(check_draw(a.draw, a.cell), indent=2) + '\n')
    else:
        if not a.url or not a.receipt:
            p.error('populate and restore require --url and --receipt')
        raise SystemExit(0 if run(a.url,a.receipt,a.phase,a.out) else 1)
