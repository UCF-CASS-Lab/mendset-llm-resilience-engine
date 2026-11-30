"""Rebuild one data-parallel rank's KV cache from XOR parity, on CPU.
"""
import argparse
import importlib.util
import os
import queue
import threading
import time

import torch


def load_parity_module():
    """Load mem_cache/dsv4_parity.py of the installed sglang by path, without importing the whole package."""
    root = os.path.dirname(importlib.util.find_spec("sglang").origin)
    spec = importlib.util.spec_from_file_location("dsv4_parity", os.path.join(root, "srt/mem_cache/dsv4_parity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = load_parity_module()

# (family, layers, rows, row bytes) of one rank's Flash pool at data-parallel size 4, 1,287,243,584 bytes in all
FLASH_POOL = [
    ("swa", 43, 52, 149760),
    ("c4", 21, 513, 37440),
    ("c4_indexer", 21, 513, 8448),
    ("c128", 20, 513, 1728),
    ("c4_state", 21, 828, 4096),
    ("c4_indexer_state", 21, 828, 1024),
    ("c128_state", 20, 8576, 2048),
]
RING = 128  # c128 ring rows, the first ring block of c128_state belongs to the reserved request slot


def layout(row_div):
    fams, shapes = [], []
    for fam, layers, rows, width in FLASH_POOL:
        skip = dp.dummy_row_count(fam, RING)
        n = max(skip + 2, rows // row_div)
        fams += [fam] * layers
        shapes += [(n, width)] * layers
    return fams, shapes


class QueueComm:
    """In-process point-to-point transport with the send(tensor, dst) and recv(tensor, src) surface."""

    def __init__(self, me, boxes):
        self.me, self.boxes = me, boxes

    def send(self, t, dst):
        self.boxes[(self.me, dst)].put(t.clone())

    def recv(self, t, src):
        t.copy_(self.boxes[(src, self.me)].get())


def decode_step(tape, recs, epoch, gen, writes):
    """Write a few random rows of every record through the tape, like the store kernels of one decode step."""
    tape.begin(epoch)
    for j, rec in enumerate(recs):
        rows = torch.randint(0, rec.shape[0], (writes,), generator=gen)
        tape.before(j, rows)
        rec[rows] = torch.randint(0, 256, (writes, rec.shape[1]), dtype=torch.uint8, generator=gen)
        tape.after()
    blob = dp.pack_deltas(tape.deltas)
    tape.clear()
    return blob


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--target", type=int, default=3, help="the lost rank, never the keeper")
    ap.add_argument("--keeper", type=int, default=0, help="the rank that holds the parity")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--writes", type=int, default=4, help="rows written per record per step")
    ap.add_argument("--row-div", type=int, default=8, help="divide the real row counts by this (1 = full pool)")
    args = ap.parse_args()
    assert args.target != args.keeper and 0 <= args.target < args.ranks and 0 <= args.keeper < args.ranks
    torch.set_num_threads(1)  # many small ops, one thread each is faster than a shared pool
    print(f"parity module: {dp.__file__}")

    fams, shapes = layout(args.row_div)
    gens = [torch.Generator().manual_seed(1000 + r) for r in range(args.ranks)]
    ranks = [[torch.randint(0, 256, s, dtype=torch.uint8, generator=gens[r]) for s in shapes]
             for r in range(args.ranks)]
    pool_bytes = sum(r * w for r, w in shapes)
    print(f"ranks={args.ranks} records={len(shapes)} bytes_per_rank={pool_bytes}")

    t0 = time.time()
    store = dp.ParityStore(shapes)
    store.images = dp.parity_of(ranks, fams, c128_ring=RING)
    tapes = [dp.StepTape(recs, fams, c128_ring=RING) for recs in ranks]
    t_arm = time.time() - t0

    t0 = time.time()
    for epoch in range(1, args.steps + 1):
        blobs = [decode_step(tapes[r], ranks[r], epoch, gens[r], args.writes) for r in range(args.ranks)]
        store.stage(epoch, blobs)
        store.commit(epoch)
    t_steps = time.time() - t0
    diff = dp.first_difference(store.images, dp.parity_of(ranks, fams, c128_ring=RING))
    assert diff is None, f"maintained parity differs from recomputed parity at (record, row) {diff}"

    # The target's process is lost. A spare takes its place with empty buffers of the same shapes.
    original = [rec.clone() for rec in ranks[args.target]]
    spare = [torch.zeros_like(rec) for rec in original]
    members = [spare if r == args.target else ranks[r] for r in range(args.ranks)]

    boxes = {(a, b): queue.Queue() for a in range(args.ranks) for b in range(args.ranks) if a != b}
    stats, errors = {}, []

    def run(r):
        try:
            stats[r] = dp.rebuild_exchange(members[r], QueueComm(r, boxes), r, args.target, args.keeper,
                                           args.ranks, parity_images=store.images if r == args.keeper else None)
        except Exception as e:  # report every thread's failure, not only the first
            errors.append((r, e))

    t0 = time.time()
    threads = [threading.Thread(target=run, args=(r,)) for r in range(args.ranks)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_rebuild = time.time() - t0
    assert not errors, errors

    # Parity covers every row except the reserved dummy rows at the head of each record.
    exact = all(torch.equal(a[dp.dummy_row_count(f, RING):], b[dp.dummy_row_count(f, RING):])
                for a, b, f in zip(spare, original, fams))
    digests_equal = dp.record_digests(spare, fams, RING) == dp.record_digests(original, fams, RING)
    print(f"arm_s={t_arm:.3f} steps={args.steps} encode_s_per_step={t_steps / args.steps:.4f}")
    print(f"rebuild_s={t_rebuild:.3f} received_bytes={int(stats[args.target]['bytes'])}")
    print(f"byte-exact: {exact and digests_equal}")
    assert exact and digests_equal, "the rebuilt rank differs from the lost rank"


if __name__ == "__main__":
    main()
