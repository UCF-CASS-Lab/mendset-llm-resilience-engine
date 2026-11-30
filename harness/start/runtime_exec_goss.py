#!/usr/bin/env python3
"""harness/start/runtime_exec.py for the model key 'goss'.
"""
import argparse
import os
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import goss_geometry_h15  # noqa: E402,F401  (registers 'goss' before any sizing call)
import runtime_exec as rx  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('goss',), required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if command[:2] != ['sglang', 'serve']:
        raise ValueError('registered serving command required')
    if os.environ.get('GHOSTSERVE_DSV4_PARITY_DRAM') != '1':
        raise ValueError('DRAM wrapper requires explicit DRAM arm')
    if os.environ.get('GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG') != '{dram_config}':
        raise ValueError('per-launch config placeholder required')
    launch = os.environ['GHOSTSERVE_LAUNCH_ID']
    host = socket.gethostname().split('.')[0]
    rx.no_foreign_group(host, launch)
    rx.drop_model_cache(command)
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    batch = int(os.environ['E39_DRAM_BATCH_CEILING'])
    size = rx.sizes(args.model, args.tokens, batch)
    os.environ['GHOSTSERVE_DSV4_PARITY_LOG_MB'] = str(size['log_bytes'] >> 20)
    for flag, want in (('--chunked-prefill-size', 8192), ('--max-prefill-tokens', 8192), ('--max-running-requests', batch)):
        if command.count(flag) != 1 or int(command[command.index(flag) + 1]) != want:
            raise ValueError(flag + ' differs from the byte-retention step bound')
    facts = rx.local_facts('/proc', '/sys', '/dev/shm')
    rx.require_tmpfs(facts['tmpfs_root'])
    rx.numastat(host, 'pre_start', launch, facts)
    rx.kernel(host, launch)
    _, receipt = rx.generate(args.model, facts, launch, rx.RECEIPT_ROOT / launch,
        int(os.environ['GHOSTSERVE_DSV4_PARITY_LOG_MB']) << 20, args.tokens,
        int(os.environ['E39_DRAM_BASE_TOKENS']), int(os.environ.get('E39_DRILL_LIFE_S', '8700')),
        batch=int(os.environ['E39_DRAM_BATCH_CEILING']))
    import json
    value = json.loads(receipt.read_text())
    os.environ['GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG'] = value['config']
    rx.watch_arm(host, receipt.parent)
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
