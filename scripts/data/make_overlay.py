"""Build a YaRN overlay model folder: edited JSON files plus a symlink for every other file of a snapshot.

Usage: make_overlay.py <snapshot dir> <edits.json> <out dir (must not exist)>
edits.json maps a file name of the snapshot to a merge patch. A patch value that is an object merges into an existing
object (key order kept, new keys appended), any other value replaces. Each edited file is written as
json.dumps(obj, indent=2) plus a newline. With "_expect": {file: {dotted.key: value}}, the build stops unless the
snapshot holds those values first, so a different snapshot never yields a silent overlay. "_skip": [names] leaves
those snapshot files out of the overlay.
"""
import json, sys
from pathlib import Path


def merge(base, patch):
    if not isinstance(base, dict) or not isinstance(patch, dict):
        return patch
    out = dict(base)
    for k, v in patch.items():
        out[k] = merge(base.get(k), v)
    return out


def get(obj, dotted):
    for k in dotted.split('.'):
        obj = obj[k]
    return obj


def main():
    snap, edits, out = Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    expect, skip = edits.pop('_expect', {}), set(edits.pop('_skip', []))
    cfgs = {name: json.loads((snap / name).read_text()) for name in edits}
    for name, cfg in cfgs.items():  # every check before anything is written, so a refusal leaves no folder
        for key, want in expect.get(name, {}).items():
            if get(cfg, key) != want:
                sys.exit('REFUSED: %s %s is %r, expected %r' % (name, key, get(cfg, key), want))
    out.mkdir(parents=True)
    for name, patch in edits.items():
        (out / name).open('x').write(json.dumps(merge(cfgs[name], patch), indent=2) + '\n')
    links = sorted(p.name for p in snap.iterdir() if not p.name.startswith('.') and p.name not in edits and p.name not in skip)
    for name in links:
        (out / name).symlink_to(snap / name)
    print('overlay %s: edited %s, %d links' % (out, sorted(edits), len(links)))


if __name__ == '__main__':
    main()
