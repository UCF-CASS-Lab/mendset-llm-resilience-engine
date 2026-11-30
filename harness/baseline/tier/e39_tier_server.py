#!/usr/bin/env python3
"""fast tier: KV pages in host RAM on the receiver node, standard library only.

  request  "!cIQ" op, key length, payload length, then the key (utf-8) and the payload
  response "!cQ"  status, payload length, then the payload
  ops: P put-if-absent (status A accepted, E existed, F refused at the cap), G get (H hit + bytes, M miss),
       X exists (H or M), Q multi-exists (payload: keys joined by newline, response payload one b"0" or b"1" per key),
       S snapshot (H + JSON), N hello (H + the nonce), C clear (always F: the tier belongs to the draw, not a client),
       K set the cap (payload: decimal bytes, evicts down to it at once; the driver's admission after the receiver starts)
Snapshot: key count, bytes, the order-free key-set digest (sum of sha256(key) mod 2**256, so a reader rebuilds it from
the put log lines with seq <= the snapshot's seq), the last accepted put, refusals, gets and the peers seen.
Usage: e39_tier_server.py --host <ip> --port <port> --cap-bytes <n> --dir <dir> --nonce <hex32> --deadline-epoch <s>
       e39_tier_server.py snapshot --addr <ip:port> [--out <file>]   (client side, one request)
       e39_tier_server.py setcap --addr <ip:port> --cap <bytes>
The server writes <dir>/server.json (pid, start times, nonce, cap, bind) once it listens and exits by itself at the
deadline, so no tier outlives its draw even if the driver dies.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import socket
import socketserver
import struct
import sys
import threading
import time

REQ = struct.Struct("!cIQ")
RSP = struct.Struct("!cQ")
MASK = (1 << 256) - 1
MAX_KEY = 4096
MAX_PAGE = 1 << 31  # 2 GiB per value, far above any HiCache page


def key_digest(keys):
    total = 0
    for k in keys:
        total = (total + int.from_bytes(hashlib.sha256(k.encode()).digest(), "big")) & MASK
    return "%064x" % total


def recv_exact(sock, n, into=None):
    buf = into if into is not None else bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("peer closed")
        got += r
    return buf


def drain(sock, n):
    scratch = bytearray(min(n, 1 << 20) or 1)
    while n > 0:
        r = sock.recv_into(scratch, min(n, len(scratch)))
        if r == 0:
            raise ConnectionError("peer closed")
        n -= r


class Tier:
    """Key store with one lock. The put.log line of a put or an eviction is written and flushed under that lock, so a
    snapshot (taken under it) never names a seq whose line is not in put.log. used + reserved <= cap always holds: a
    put reserves its bytes (evicting least recent keys first) before it reads its payload. An evicted page still being
    sent to a reader stays in memory until that send ends: at most one page per connection beyond the cap."""

    WAIT_S = 30.0  # a fitting put waits this long for in-flight reservations to land before it is refused

    def __init__(self, cap, log_path, nonce):
        self.cap, self.nonce = cap, nonce
        self.data, self.lock = collections.OrderedDict(), threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.pending = set()
        self.used = self.reserved = self.seq = 0
        self.digest = 0
        self.refused = self.refused_bytes = self.existed = self.evicted = self.evicted_bytes = 0
        self.gets = self.get_hits = self.get_bytes = self.exists_q = 0
        self.first_get = self.last_get = self.last_put = None
        self.peers = {}
        self.log = open(log_path, "a", buffering=1)
        self.glog = open(os.path.join(os.path.dirname(log_path), "get.log"), "a", buffering=1)
        self.glog_lock = threading.Lock()

    def _line(self, rec):
        """Under self.lock."""
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def _evict_for(self, n):
        """Under self.lock: drop least recent keys until n more bytes fit beside the held and reserved bytes."""
        while self.data and self.used + self.reserved + n > self.cap:
            k, v = self.data.popitem(last=False)
            self.used -= len(v)
            self.seq += 1
            self.evicted += 1
            self.evicted_bytes += len(v)
            self.digest = (self.digest - int.from_bytes(hashlib.sha256(k.encode()).digest(), "big")) & MASK
            self._line({"seq": self.seq, "evict": k, "b": len(v), "wall_ns": time.time_ns(), "mono_ns": time.monotonic_ns()})

    def set_cap(self, cap):
        with self.lock:
            if cap <= 0 or self.reserved > cap:
                return False
            self.cap = cap
            self._evict_for(0)
            self.cond.notify_all()
            return True

    def put(self, sock, key, n, peer=""):
        with self.lock:
            if n > self.cap:  # larger than the whole cap: refused, nothing evicted
                self.refused += 1
                self.refused_bytes += n
                verdict = b"F"
            elif key in self.data or key in self.pending:
                if key in self.data:
                    self.data.move_to_end(key)  # a repeated put is a match: the key becomes the most recent
                self.existed += 1
                verdict = b"E"
            else:
                deadline = time.monotonic() + self.WAIT_S
                while True:
                    self._evict_for(n)
                    if self.used + self.reserved + n <= self.cap:
                        self.reserved += n
                        self.pending.add(key)
                        verdict = None
                        break
                    left = deadline - time.monotonic()
                    if left <= 0 or not self.reserved:  # nothing in flight can free room
                        self.refused += 1
                        self.refused_bytes += n
                        verdict = b"F"
                        break
                    self.cond.wait(left)
        if verdict is not None:
            drain(sock, n)
            return verdict
        try:
            value = recv_exact(sock, n)
        except BaseException:
            with self.lock:
                self.reserved -= n
                self.pending.discard(key)
                self.cond.notify_all()
            raise
        with self.lock:
            self.reserved -= n
            self.pending.discard(key)
            self.data[key] = value  # the reservation kept used + reserved within the cap since it was taken
            self.used += n
            self.seq += 1
            self.digest = (self.digest + int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")) & MASK
            wall, mono = time.time_ns(), time.monotonic_ns()
            self.last_put = {"seq": self.seq, "wall_ns": wall, "mono_ns": mono}
            self._line({"seq": self.seq, "k": key, "b": n, "peer": peer, "wall_ns": wall, "mono_ns": mono})
            self.cond.notify_all()
        return b"A"

    def touch(self, keys):
        """Under self.lock: a matched key becomes the most recent."""
        for k in keys:
            if k in self.data:
                self.data.move_to_end(k)

    def get(self, key, peer):
        with self.lock:
            v = self.data.get(key)
            self.gets += 1
            now = time.monotonic_ns()
            self.first_get = self.first_get or now
            self.last_get = now
            if v is not None:
                self.data.move_to_end(key)
                self.get_hits += 1
                self.get_bytes += len(v)
        rec = {"k": key, "b": len(v) if v is not None else 0, "hit": v is not None, "peer": peer,
               "wall_ns": time.time_ns(), "mono_ns": now}
        with self.glog_lock:
            self.glog.write(json.dumps(rec) + "\n")
            self.glog.flush()
        return v

    def snapshot(self):
        with self.lock:
            return {"schema": "e39.tier.snapshot.v1", "nonce": self.nonce, "pid": os.getpid(),
                    "keys": len(self.data), "bytes": self.used, "seq": self.seq, "key_set_digest": "%064x" % self.digest,
                    "last_put": self.last_put, "cap_bytes": self.cap, "refused_puts": self.refused,
                    "refused_bytes": self.refused_bytes, "existing_puts": self.existed,
                    "evicted_keys": self.evicted, "evicted_bytes": self.evicted_bytes, "gets": self.gets,
                    "get_hits": self.get_hits, "get_bytes": self.get_bytes, "exists_queries": self.exists_q,
                    "first_get_mono_ns": self.first_get, "last_get_mono_ns": self.last_get,
                    "peers": dict(self.peers), "wall_ns": time.time_ns(), "mono_ns": time.monotonic_ns()}


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        t = self.server.tier
        s = self.request
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with t.lock:
            t.peers[self.client_address[0]] = t.peers.get(self.client_address[0], 0) + 1
        try:
            while True:
                try:
                    op, klen, n = REQ.unpack(recv_exact(s, REQ.size))
                except ConnectionError:
                    return
                if klen > MAX_KEY or n > MAX_PAGE:
                    return  # a malformed frame ends the connection, never the server
                key = bytes(recv_exact(s, klen)).decode() if klen else ""
                out = b""
                if op == b"P":
                    st = t.put(s, key, n, self.client_address[0])
                else:
                    payload = recv_exact(s, n) if n else b""
                    if op == b"G":
                        v = t.get(key, self.client_address[0])
                        st, out = (b"H", v) if v is not None else (b"M", b"")
                    elif op == b"X":
                        with t.lock:
                            t.exists_q += 1
                            st = b"H" if key in t.data else b"M"
                            t.touch([key])
                    elif op == b"Q":
                        keys = bytes(payload).decode().split("\n") if n else []
                        with t.lock:
                            t.exists_q += len(keys)
                            out = b"".join(b"1" if k in t.data else b"0" for k in keys)
                            t.touch(keys)
                        st = b"H"
                    elif op == b"S":
                        st, out = b"H", json.dumps(t.snapshot()).encode()
                    elif op == b"K":
                        ok = t.set_cap(int(bytes(payload).decode()))
                        st, out = (b"H", str(t.cap).encode()) if ok else (b"F", b"")
                    elif op == b"N":
                        st, out = b"H", t.nonce.encode()
                    else:  # C and anything unknown
                        st = b"F"
                s.sendall(RSP.pack(st, len(out)))
                if out:
                    s.sendall(out)
        except (ConnectionError, OSError):
            return


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = False
    request_queue_size = 256


def request(addr, op, key="", payload=b"", timeout=30):
    host, port = addr.rsplit(":", 1)
    with socket.create_connection((host, int(port)), timeout=timeout) as s:
        kb = key.encode()
        s.sendall(REQ.pack(op, len(kb), len(payload)) + kb + payload)
        st, n = RSP.unpack(recv_exact(s, RSP.size))
        return st, bytes(recv_exact(s, n)) if n else b""


def serve(a):
    if not re.fullmatch(r"[0-9a-f]{32}", a.nonce):
        raise SystemExit("nonce must be 32 hex characters")
    if a.cap_bytes <= 0 or not 1024 <= a.port < 32768:
        raise SystemExit("cap must be positive and the port in 1024..32767")
    os.makedirs(a.dir, exist_ok=True)
    meta_path = os.path.join(a.dir, "server.json")
    if os.path.exists(meta_path):
        raise SystemExit("server.json exists, one tier per directory")
    tier = Tier(a.cap_bytes, os.path.join(a.dir, "put.log"), a.nonce)
    srv = Server((a.host, a.port), Handler)
    srv.tier = tier
    start_wall, start_mono = time.time_ns(), time.monotonic_ns()
    with open(meta_path + ".tmp", "w") as f:
        json.dump({"schema": "e39.tier.server.v1", "pid": os.getpid(), "host": socket.gethostname().split(".")[0],
                   "bind": f"{a.host}:{a.port}", "nonce": a.nonce, "cap_bytes": a.cap_bytes,
                   "start_wall_ns": start_wall, "start_mono_ns": start_mono, "deadline_epoch": a.deadline_epoch,
                   "argv": sys.argv}, f)
    os.replace(meta_path + ".tmp", meta_path)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()
    while time.time() < a.deadline_epoch:
        time.sleep(min(5.0, max(0.1, a.deadline_epoch - time.time())))
    srv.shutdown()
    with open(os.path.join(a.dir, "deadline_exit.json"), "w") as f:
        json.dump(tier.snapshot(), f)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["setcap"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("--addr", required=True)
        ap.add_argument("--cap", type=int, required=True)
        a = ap.parse_args(argv[1:])
        st, body = request(a.addr, b"K", payload=str(a.cap).encode())
        print("CAP", body.decode() if st == b"H" else "refused")
        return 0 if st == b"H" else 1
    if argv[:1] == ["snapshot"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("--addr", required=True)
        ap.add_argument("--out")
        a = ap.parse_args(argv[1:])
        st, body = request(a.addr, b"S", timeout=5)
        if st != b"H":
            raise SystemExit("snapshot refused")
        snap = json.loads(body)
        snap["client_wall_ns"] = time.time_ns()
        text = json.dumps(snap, indent=1) + "\n"
        if a.out:
            with open(a.out + ".tmp", "w") as f:
                f.write(text)
            os.replace(a.out + ".tmp", a.out)
        else:
            sys.stdout.write(text)
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--cap-bytes", type=int, required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--nonce", required=True)
    ap.add_argument("--deadline-epoch", type=float, required=True)
    return serve(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
