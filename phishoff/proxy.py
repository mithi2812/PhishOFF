"""PhishOff DNS filtering proxy (UDP, stdlib only).

Clients point at this proxy -> each query is scored -> BLOCK answers locally (NXDOMAIN/REFUSED/
SINKHOLE), everything else is forwarded to the upstream resolver. Verdicts are logged as JSON lines
and blocked domains are persisted to an RPZ zone so a production resolver (BIND/Unbound/Knot) can
enforce the same policy without this proxy.

    python main.py serve --listen 127.0.0.1:5353 --upstream 1.1.1.1
    dig @127.0.0.1 -p 5353 paypa1-secure-login.tk
"""
from __future__ import annotations
import json
import socket
import threading
import time
from .dnswire import parse_question, build_block_response
from .engine import PhishOff


def log_record(v, ts: str | None = None) -> dict:
    """One JSON line per verdict - the format the dashboard reads."""
    return {"ts": ts or time.strftime("%Y-%m-%dT%H:%M:%S"), "domain": v.domain, "action": v.action,
            "risk": v.risk_score, "confidence": round(v.confidence, 3), "category": v.category,
            "components": v.components, "reasons": [str(r) for r in v.reasons[:4]],
            "latency_ms": v.latency_ms}


class DNSProxy:
    def __init__(self, engine: PhishOff, listen=("127.0.0.1", 5353), upstream=("1.1.1.1", 53),
                 block_mode: str = "NXDOMAIN", sinkhole_ip: str = "0.0.0.0", log_path: str | None = "phishoff.log.jsonl",
                 rpz_path: str | None = "rpz/phishoff.rpz", rpz_flush_s: float = 30.0, upstream_timeout: float = 3.0,
                 log_allowed: bool = True):
        self.engine, self.listen, self.upstream = engine, listen, upstream
        self.block_mode, self.sinkhole_ip = block_mode, sinkhole_ip
        self.log_path, self.rpz_path, self.rpz_flush_s = log_path, rpz_path, rpz_flush_s
        self.upstream_timeout = upstream_timeout
        self.log_allowed = log_allowed
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._last_flush = 0.0
        self._lock = threading.Lock()

    def _log(self, v):
        if not self.log_path:
            return
        rec = log_record(v)
        with self._lock, open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _forward(self, data: bytes) -> bytes | None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(self.upstream_timeout)
        try:
            s.sendto(data, self.upstream)
            return s.recvfrom(4096)[0]
        except OSError:
            return None
        finally:
            s.close()

    def handle(self, data: bytes) -> bytes | None:
        try:
            _, qname, qtype = parse_question(data)
        except Exception:
            return None
        v = self.engine.analyze(qname, qtype)
        if v.action != "ALLOW" or self.log_allowed:
            self._log(v)
        if v.action == "BLOCK":
            if self.rpz_path and time.time() - self._last_flush > self.rpz_flush_s:
                self.engine.export_rpz(self.rpz_path)
                self._last_flush = time.time()
            return build_block_response(data, self.block_mode, self.sinkhole_ip)
        return self._forward(data)

    def _worker(self, data, addr):
        resp = self.handle(data)
        if resp and self._sock:
            self._sock.sendto(resp, addr)

    def serve_forever(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(self.listen)
        self._sock.settimeout(1.0)
        print(f"[PhishOff] listening on {self.listen[0]}:{self.listen[1]} -> upstream {self.upstream[0]}")
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            threading.Thread(target=self._worker, args=(data, addr), daemon=True).start()
        if self.rpz_path:
            self.engine.export_rpz(self.rpz_path)

    def stop(self):
        self._stop.set()
