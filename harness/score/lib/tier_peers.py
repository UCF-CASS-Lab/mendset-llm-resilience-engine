#!/usr/bin/env python3
"""every peer in a B4F tier's put.log and get.log is an allowed address.
Usage: tier_peers.py <tier dir> <allowed ip> [...]. Prints the peer counts, exit 0 when every peer is allowed, 1 otherwise."""
import collections, json, os, sys

d, allowed = sys.argv[1], set(sys.argv[2:])
seen = collections.Counter()
for name in ('put.log', 'get.log'):
    for line in open(os.path.join(d, name)):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if 'peer' in r:
            seen[(name, r['peer'])] += 1
for (name, peer), n in sorted(seen.items()):
    print(name, peer, n, 'allowed' if peer in allowed else 'OUTSIDE')
bad = {p for _, p in seen} - allowed
print('peers', len({p for _, p in seen}), 'outside', sorted(bad) or 'none')
sys.exit(1 if bad else 0)
