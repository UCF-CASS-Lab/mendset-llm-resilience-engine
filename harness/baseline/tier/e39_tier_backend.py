"""B4F tier backend: HiCacheFile's keys, pages kept by e39_tier_server.py on the receiver node.
"""
import logging
import os
import queue
import re
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Set

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)

logger = logging.getLogger(__name__)
REQ = struct.Struct("!cIQ")
RSP = struct.Struct("!cQ")


def _recv_exact(sock, n, into=None):
    buf = into if into is not None else bytearray(n)
    view, got = memoryview(buf).cast("B"), 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("tier closed the connection")
        got += r
    return buf


def _as_bytes(t: torch.Tensor) -> memoryview:
    return memoryview(t.contiguous().view(torch.uint8).numpy()).cast("B")


class E39TierFile(HiCacheFile):
    def __init__(self, storage_config: HiCacheStorageConfig, kwargs=None):
        super().__init__(storage_config)
        extra = storage_config.extra_config or {}
        addr = extra.get("tier_addr")
        if isinstance(addr, str) and addr.startswith("env:"):
            addr = os.environ.get(addr[4:], "")
        m = re.fullmatch(r"(\d{1,3}(?:\.\d{1,3}){3}):(\d{4,5})", str(addr))
        if not m or not 1024 <= int(m.group(2)) < 32768:
            raise ValueError("E39TierFile needs tier_addr <ipv4>:<port below 32768>, got %r" % (addr,))
        self.tier_host, self.tier_port = m.group(1), int(m.group(2))
        self.tier_conns = int(extra.get("tier_conns", 4))
        self.tier_timeout = float(extra.get("tier_timeout_s", 60))
        if not 1 <= self.tier_conns <= 16:
            raise ValueError("tier_conns must be 1 to 16")
        self._pool: "queue.Queue[Optional[socket.socket]]" = queue.Queue()
        for _ in range(self.tier_conns):
            self._pool.put(None)  # lazy connections, one slot per connection
        self._exec = ThreadPoolExecutor(self.tier_conns, thread_name_prefix="e39tier")
        st, nonce = self._call(b"N")  # fail at startup when the tier is not there
        if st != b"H":
            raise ConnectionError("tier at %s:%d did not answer hello" % (self.tier_host, self.tier_port))
        self.tier_nonce = nonce.decode()
        logger.info("[E39TIER] connected addr=%s:%d nonce=%s conns=%d suffix=%s", self.tier_host, self.tier_port,
                    self.tier_nonce, self.tier_conns, self.config_suffix)

    # ---- transport ----
    def _connect(self):
        s = socket.create_connection((self.tier_host, self.tier_port), timeout=self.tier_timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    def _run(self, frames, sink):
        """Send every frame on one pooled connection, then read every reply in order (pipelined).

        frames: list of (op, key, payload or None). sink(i, status, sock, n) consumes reply i's n payload bytes.
        A transport error closes the connection and reports status None for every unanswered frame.
        """
        sock = self._pool.get()
        done = 0
        try:
            if sock is None:
                sock = self._connect()
            for op, key, payload in frames:
                kb = key.encode()
                sock.sendall(REQ.pack(op, len(kb), len(payload) if payload is not None else 0) + kb)
                if payload is not None and len(payload):
                    sock.sendall(payload)
            for i in range(len(frames)):
                st, n = RSP.unpack(_recv_exact(sock, RSP.size))
                sink(i, st, sock, n)
                done += 1
        except (OSError, ConnectionError, ValueError) as e:
            logger.warning("[E39TIER] transport error after %d of %d replies: %r", done, len(frames), e)
            try:
                if sock is not None:
                    sock.close()
            finally:
                sock = None
            for i in range(done, len(frames)):
                sink(i, None, None, 0)
        finally:
            self._pool.put(sock)

    def _call(self, op, key="", payload=None):
        out = [None, b""]

        def sink(i, st, sock, n):
            out[0] = st
            if n:
                out[1] = bytes(_recv_exact(sock, n))
        self._run([(op, key, payload)], sink)
        return out[0], out[1]

    def _fan(self, frames, sink):
        """Split frames round-robin over the connections, keep each reply's original index."""
        if not frames:
            return
        k = min(self.tier_conns, len(frames))
        parts = [list(range(j, len(frames), k)) for j in range(k)]

        def one(idx):
            self._run([frames[i] for i in idx], lambda i, st, sock, n: sink(idx[i], st, sock, n))
        list(self._exec.map(one, parts))

    def _puts(self, keys, values) -> List[bool]:
        ok = [False] * len(keys)

        def sink(i, st, sock, n):
            if n:
                _recv_exact(sock, n)
            ok[i] = st in (b"A", b"E")  # E: the page is already there, as HiCacheFile's existing-file skip
        self._fan([(b"P", k, _as_bytes(v)) for k, v in zip(keys, values)], sink)
        return ok

    def _gets(self, keys, targets) -> List[bool]:
        ok = [False] * len(keys)

        def sink(i, st, sock, n):
            if st == b"H":
                dst = _as_bytes(targets[i])
                if n == len(dst):
                    _recv_exact(sock, n, dst)
                    ok[i] = True
                    return
                logger.warning("[E39TIER] size mismatch for %s: %d bytes, expected %d", keys[i], n, len(dst))
            if n:
                _recv_exact(sock, n)
        self._fan([(b"G", k, None) for k in keys], sink)
        return ok

    # ---- HiCacheFile interface, same key strings ----
    def get(self, key: str, target_location: torch.Tensor, target_sizes: Optional[Any] = None):
        return target_location if self._gets([self._get_suffixed_key(key)], [target_location])[0] else None

    def batch_get(self, keys: List[str], target_locations: List[torch.Tensor], target_sizes: Optional[Any] = None):
        ok = self._gets([self._get_suffixed_key(k) for k in keys], target_locations)
        return [t if good else None for t, good in zip(target_locations, ok)]

    def set(self, key: str, value: Optional[Any] = None, target_location: Optional[Any] = None,
            target_sizes: Optional[Any] = None) -> bool:
        return self._puts([self._get_suffixed_key(key)], [value])[0]

    def batch_set(self, keys: List[str], values: Optional[Any] = None, target_locations: Optional[Any] = None,
                  target_sizes: Optional[Any] = None) -> bool:
        return all(self._puts([self._get_suffixed_key(k) for k in keys], list(values)))

    def exists(self, key: str) -> bool:
        return self._call(b"X", self._get_suffixed_key(key))[0] == b"H"

    def _collect_existing_component_keys(self, keys: List[str],
                                         pool_transfers: Optional[List[PoolTransfer]] = None) -> Set[str]:
        names = [self._get_component_key(k) for k in keys]
        for transfer in pool_transfers or []:
            names += [self._get_component_key(k, transfer.name) for k in keys]
        names = list(dict.fromkeys(names))
        if not names:
            return set()
        st, bits = self._call(b"Q", "", "\n".join(names).encode())
        if st != b"H" or len(bits) != len(names):
            return set()  # an unreadable tier is a miss, never a hit
        return {n + ".bin" for n, b in zip(names, bits) if b == ord("1")}

    def _v2_pages(self, transfers: List[PoolTransfer], results):
        """Per page: (result list, index, storage key, host pool, page offset), with HiCacheFile's length check."""
        pages = []
        for transfer in transfers:
            host_pool = self.registered_pools[transfer.name]
            keys = transfer.keys or []
            page_size = getattr(host_pool, "page_size", 1) or 1
            idx = transfer.host_indices
            results[transfer.name] = [False] * len(keys)
            if idx is None or idx.numel() != len(keys) * page_size:
                logger.error("E39TierFile v2 indices length mismatch for %s: expected %s, got %s", transfer.name,
                             len(keys) * page_size, idx.numel() if idx is not None else 0)
                continue
            for i, key in enumerate(keys):
                pages.append((results[transfer.name], i, self._get_suffixed_key(self._log_key(transfer.name, key)),
                              host_pool, idx[i * page_size].item()))
        return pages

    def batch_get_v2(self, transfers: List[PoolTransfer], extra_info: Optional[HiCacheStorageExtraInfo] = None):
        results: dict = {}
        pages = self._v2_pages(transfers, results)
        targets = [p[3].get_dummy_flat_data_page() for p in pages]
        ok = self._gets([p[2] for p in pages], targets)
        for (res, i, _, host_pool, offset), t, good in zip(pages, targets, ok):
            if good:
                host_pool.set_from_flat_data_page(offset, t)
                res[i] = True
        return results

    def batch_set_v2(self, transfers: List[PoolTransfer], extra_info: Optional[HiCacheStorageExtraInfo] = None):
        results: dict = {}
        pages = self._v2_pages(transfers, results)
        ok = self._puts([p[2] for p in pages], [p[3].get_data_page(p[4], flat=True) for p in pages])
        for (res, i, *_), good in zip(pages, ok):
            res[i] = good
        return results

    def clear(self) -> bool:
        # The tier's lifetime and wipe belong to the B4F draw (its driver stops the server), never to a client.
        logger.warning("[E39TIER] clear refused: the draw owns the tier")
        return False
