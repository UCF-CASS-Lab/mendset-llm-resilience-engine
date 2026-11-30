"""The prefault placement re-read of dsv4_parity_dram.prefault against a fake libnuma, CPU only.

A page that the kernel is migrating reads as not present for a moment. prefault re-reads such pages and moves pages
found on another node, and still refuses unless every page ends on the configured node.
"""
import ctypes
import ctypes.util
import importlib.util
import logging
import mmap
import os
import sys
import types

import pytest

RT = os.environ["E39_RT"]
DRAM = RT + "/sglang/srt/mem_cache/dsv4_parity_dram.py"
LIFECYCLE = RT + "/sglang/srt/managers/dsv4_parity_lifecycle.py"
MESSAGE = "prefaulted mapping placement differs from the configured NUMA node"
NODE = 0
ENOENT, EBUSY = -2, -16


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Stub parents so the sglang package __init__ never runs. Only the lifecycle module is real.
for _name in ("sglang", "sglang.srt", "sglang.srt.managers", "sglang.srt.mem_cache"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_load("sglang.srt.managers.dsv4_parity_lifecycle", LIFECYCLE)
dram = _load("sglang.srt.mem_cache.dsv4_parity_dram", DRAM)


class FakeNuma:
    """libnuma by plain functions (ctypes sets argtypes on them). Page state by index from the mapping start."""

    def __init__(self, base, page, plan=None, movable=(), fail_queries=0, node=NODE, liar=(), query_rc=-1,
                 partial=False):
        self.base, self.page, self.node = base, page, node
        self.liar, self.query_rc, self.partial = set(liar), query_rc, partial  # liar: move reports success, page stays
        self.targets = []
        self.plan = {k: list(v) for k, v in (plan or {}).items()}  # index -> statuses for successive queries
        self.movable, self.fail_queries = set(movable), fail_queries
        self.calls, self.moved, self.queried = [], set(), []
        for name in ("numa_available", "numa_max_node", "set_mempolicy", "get_mempolicy", "mbind", "numa_move_pages"):
            method = getattr(self, "_" + name)
            setattr(self, name, lambda *a, _m=method: _m(*a))  # a plain function takes argtypes, a bound method not

    def _numa_available(self):
        return 0

    def _numa_max_node(self):
        return 3

    def _set_mempolicy(self, mode, mask, maxnode):
        return 0

    def _get_mempolicy(self, mode, mask, maxnode, addr, flags):
        return 0

    def _mbind(self, addr, length, mode, mask, maxnode, flags):
        return 0

    def _status(self, index):
        if index in self.moved:
            return self.node
        seq = self.plan.get(index)
        if not seq:
            return self.node
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def _numa_move_pages(self, pid, count, pages, nodes, status, flags):
        indexes = [(pages[i] - self.base) // self.page for i in range(count)]
        self.calls.append(("numa_move_pages", count, nodes is not None, flags, indexes[0]))
        if nodes is not None:
            self.targets.append([nodes[i] for i in range(count)])
            for i, index in enumerate(indexes):
                if index in self.liar:
                    status[i] = self.node
                elif index in self.movable and nodes[i] == self.node:
                    self.moved.add(index)
                    status[i] = self.node
                else:
                    status[i] = EBUSY
            return sum(index not in self.movable | self.liar for index in indexes)
        if self.fail_queries:
            self.fail_queries -= 1
            if self.partial:  # a failed call that wrote the configured node into every entry
                for i in range(count):
                    status[i] = self.node
            return self.query_rc
        self.queried.append(indexes)
        for i, index in enumerate(indexes):
            status[i] = self._status(index)
        return 0


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "fake-numa")
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    def go(pages=16, page=None, **kw):
        del sleeps[:]
        if page:
            monkeypatch.setattr(mmap, "PAGESIZE", page)
        mapping = mmap.mmap(-1, pages * mmap.PAGESIZE)
        base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        fake = FakeNuma(base, mmap.PAGESIZE, **kw)
        fake.sleeps = sleeps
        monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: fake)
        try:
            dram.prefault(mapping, fake.node, restore_policy=True)
            return fake, None
        except dram.Refused as error:
            return fake, str(error)
        finally:
            del base
            import gc
            gc.collect()
            mapping.close()

    return go


def test_all_on_node_no_reread(run, caplog):
    fake, out = run()
    assert out is None
    assert len(fake.queried) == 1 and not fake.moved and fake.sleeps == []
    assert "[E39_PREFAULT_REREAD]" not in caplog.text


def test_transient_enoent_clears(run):
    fake, out = run(plan={3: [ENOENT, ENOENT, NODE]})
    assert out is None
    assert fake.queried[1:] == [[3], [3]]  # only the bad page is re-read
    assert not any(c[2] for c in fake.calls)  # no move for a negative status


def test_remote_page_moves(run):
    fake, out = run(plan={5: [2]}, movable={5})
    assert out is None
    assert [c for c in fake.calls if c[2]] == [("numa_move_pages", 1, True, 2, 5)]
    assert fake.queried[-1] == [5]


def test_remote_page_will_not_move_refuses(run):
    fake, out = run(plan={5: [1]})
    assert out == MESSAGE
    assert len(fake.queried) == 1 + 5 and len([c for c in fake.calls if c[2]]) == 5


def test_persistent_negative_refuses(run):
    fake, out = run(plan={7: [ENOENT]})
    assert out == MESSAGE
    assert fake.queried[1:] == [[7]] * 5


def test_failed_query_rereads_whole_batch(run):
    fake, out = run(fail_queries=1)
    assert out is None and fake.queried == [list(range(16))]


def test_failed_query_always_refuses(run):
    _, out = run(fail_queries=100)
    assert out == MESSAGE


def test_mixed_one_bad_left_refuses(run):
    """A transient and a movable page settle, one stuck page still refuses: every page must be on the node."""
    _, out = run(plan={2: [ENOENT, NODE], 4: [3], 9: [ENOENT]}, movable={4})
    assert out == MESSAGE


def test_histogram_line(run, caplog):
    caplog.set_level(logging.WARNING)
    _, out = run(page=4096, pages=600, plan={520: [ENOENT, NODE], 530: [ENOENT, NODE], 540: [1]}, movable={540})
    assert out is None
    lines = [r.getMessage() for r in caplog.records if "[E39_PREFAULT_REREAD]" in r.getMessage()]
    # Batch two starts at page 512 (4096 / 8 pages per batch). The first bad offset is page 520 of the mapping.
    assert ("attempt=0 node=0 batch_offset=%d bad=3 first_bad_offset=%d statuses={-2: 2, 1: 1}"
            % (512 * 4096, 520 * 4096)) in lines[0]
    assert "attempt=1" in lines[-1] and "bad=0" in lines[-1]


def test_nonzero_node_transient_and_move(run):
    """Node 2: zero-filled arrays read as node 0 and must never pass. The move targets node 2."""
    fake, out = run(node=2, plan={1: [ENOENT, 2], 6: [0]}, movable={6})
    assert out is None and fake.targets == [[2]]
    _, out = run(node=2, fail_queries=100)
    assert out == MESSAGE


def test_move_reports_success_but_page_stays_remote(run):
    fake, out = run(plan={5: [1]}, liar={5})
    assert out == MESSAGE and len(fake.targets) == 5


@pytest.mark.parametrize("query_rc", [-1, 3])
def test_failed_query_with_written_statuses_refuses(run, query_rc):
    """A nonzero query return refuses even when the call wrote the configured node into every entry."""
    _, out = run(fail_queries=100, partial=True, query_rc=query_rc)
    assert out == MESSAGE
    fake, out = run(fail_queries=1, partial=True, query_rc=query_rc)
    assert out is None and fake.queried == [list(range(16))]


def test_sleep_schedule(run):
    fake, out = run(plan={7: [ENOENT]})
    assert out == MESSAGE and fake.sleeps == pytest.approx([0.05, 0.0625, 0.075, 0.0875, 0.1])
