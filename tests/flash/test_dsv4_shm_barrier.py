"""lever L-SHM: the node-local shared-memory commit barrier (mem_cache/dsv4_shm_barrier.py). Real
processes (fork), a file prefix under pytest's tmp dir. Every rank must get the same MAX for every call even when fast
peers race ahead (the two-slot rule), and a rank that never arrives must make the others time out."""
import importlib.util
import multiprocessing as mp
import os
import random
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.environ["E39_RT"], "sglang/srt/mem_cache/dsv4_shm_barrier.py")


def _mod():
    spec = importlib.util.spec_from_file_location("dsv4_shm_barrier_t", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _worker(prefix, rank, world, calls, seed, q, go, skip_after):
    m = _mod()
    rnd = random.Random(seed * 100 + rank)
    time.sleep(rnd.random() * 0.5)  # staggered arm: the first call attaches lazily, as in the server (no collective)
    b = m.ShmBarrier(prefix=prefix, rank=rank, world=world, timeout_s=3.0)
    out = []
    try:
        for i in range(calls):
            if skip_after is not None and i >= skip_after:
                time.sleep(5)
                break
            if rnd.random() < 0.3:
                time.sleep(rnd.random() * 0.003)  # uneven arrival, so fast ranks race ahead
            v = rnd.randrange(0, 4) if i % 2 == 0 else 0  # odd calls are the plain barrier 2
            out.append((v, b.all_max(v)))
        q.put((rank, "ok", out))
    except Exception as e:  # noqa: BLE001
        q.put((rank, type(e).__name__, out))
    finally:
        b.close()


def _run(tmp_path, world=4, calls=400, seed=1, skip=None):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    prefix = str(tmp_path / f"bar{seed}")
    # constructing the files happens in the workers; a barrier object stands in for the one-time gloo barrier
    go = ctx.Barrier(world)
    ps = [ctx.Process(target=_worker, args=(prefix, r, world, calls, seed, q, go, skip.get(r) if skip else None))
          for r in range(world)]
    for p in ps:
        p.start()
    res = {}
    for _ in range(world):
        rank, st, out = q.get(timeout=120)
        res[rank] = (st, out)
    for p in ps:
        p.join(30)
    return res


def test_every_rank_gets_the_same_max_on_every_call(tmp_path):
    for seed in (1, 2, 3):
        res = _run(tmp_path, seed=seed)
        assert all(st == "ok" for st, _ in res.values()), res
        n = len(res[0][1])
        for i in range(n):
            vals = [res[r][1][i][0] for r in res]
            got = {res[r][1][i][1] for r in res}
            assert got == {max(vals)}, (seed, i, vals, got)


def test_a_rank_that_never_arrives_times_out_the_others(tmp_path):
    res = _run(tmp_path, calls=50, seed=7, skip={2: 10})
    for r, (st, out) in res.items():
        if r == 2:
            continue
        assert st == "TimeoutError" and len(out) == 10, (r, st, len(out))


def test_value_range_and_rank_checks(tmp_path):
    m = _mod()
    with pytest.raises(ValueError):
        m.ShmBarrier(prefix=str(tmp_path / "x"), rank=4, world=4, timeout_s=1)
    b = m.ShmBarrier(prefix=str(tmp_path / "y"), rank=0, world=1, timeout_s=1)
    b.attach()
    assert b.all_max(3) == 3 and b.all_max(0) == 0
    with pytest.raises(ValueError):
        b.all_max(256)
    b.close()
    assert not os.path.exists(str(tmp_path / "y") + "_0")
