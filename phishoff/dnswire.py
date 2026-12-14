"""Minimal DNS wire-format helpers using only the standard library."""
from __future__ import annotations
import random
import socket
import struct

QTYPES = {1: "A", 2: "NS", 5: "CNAME", 15: "MX", 16: "TXT", 28: "AAAA", 10: "NULL", 255: "ANY"}
QTYPE_NUM = {v: k for k, v in QTYPES.items()}
RCODES = {0: "NOERROR", 1: "FORMERR", 2: "SERVFAIL", 3: "NXDOMAIN", 4: "NOTIMP", 5: "REFUSED"}


def build_query(name: str, qtype: str = "A", qid: int | None = None) -> bytes:
    qid = random.randint(0, 0xFFFF) if qid is None else qid
    header = struct.pack("!HHHHHH", qid, 0x0100, 1, 0, 0, 0)
    qname = b"".join(bytes([len(p)]) + p.encode() for p in name.rstrip(".").split(".")) + b"\x00"
    return header + qname + struct.pack("!HH", QTYPE_NUM.get(qtype, 1), 1)


def _read_name(data: bytes, off: int) -> tuple[str, int]:
    labels, jumped, end = [], False, off
    for _ in range(128):
        ln = data[off]
        if ln == 0:
            off += 1
            break
        if ln & 0xC0 == 0xC0:
            ptr = ((ln & 0x3F) << 8) | data[off + 1]
            if not jumped:
                end = off + 2
            off, jumped = ptr, True
            continue
        labels.append(data[off + 1: off + 1 + ln].decode(errors="replace"))
        off += 1 + ln
    if not jumped:
        end = off
    return ".".join(labels), end


def parse_question(data: bytes) -> tuple[int, str, str]:
    """Return (qid, qname, qtype) of the first question."""
    qid = struct.unpack("!H", data[:2])[0]
    name, off = _read_name(data, 12)
    qtype = struct.unpack("!H", data[off: off + 2])[0]
    return qid, name, QTYPES.get(qtype, str(qtype))


def parse_response(data: bytes) -> dict:
    """Return {rcode, ips, ttls, ns_count}."""
    qid, flags, qd, an, ns, ar = struct.unpack("!HHHHHH", data[:12])
    off = 12
    for _ in range(qd):
        _, off = _read_name(data, off)
        off += 4
    ips, ttls = [], []
    for _ in range(an):
        _, off = _read_name(data, off)
        rtype, _, ttl, rdlen = struct.unpack("!HHIH", data[off: off + 10])
        off += 10
        if rtype == 1 and rdlen == 4:
            ips.append(socket.inet_ntoa(data[off: off + 4])); ttls.append(ttl)
        elif rtype == 28 and rdlen == 16:
            ips.append(socket.inet_ntop(socket.AF_INET6, data[off: off + 16])); ttls.append(ttl)
        off += rdlen
    return {"rcode": RCODES.get(flags & 0xF, str(flags & 0xF)), "ips": ips, "ttls": ttls, "ns_count": ns}


def build_block_response(query: bytes, mode: str = "NXDOMAIN", sinkhole_ip: str = "0.0.0.0") -> bytes:
    """Reply to `query` with NXDOMAIN, REFUSED, or a sinkhole A record."""
    qid = query[:2]
    _, qend = _read_name(query, 12)
    question = query[12: qend + 4]
    rd = query[2] & 0x01
    if mode == "SINKHOLE":
        flags = 0x8180 | (rd << 8) & 0x0100
        hdr = qid + struct.pack("!HHHHH", flags & 0xFFFF, 1, 1, 0, 0)
        ans = b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 60, 4) + socket.inet_aton(sinkhole_ip)
        return hdr + question + ans
    rcode = 5 if mode == "REFUSED" else 3
    flags = 0x8180 | rcode
    return qid + struct.pack("!HHHHH", flags, 1, 0, 0, 0) + question


def udp_query(server: str, name: str, qtype: str = "A", timeout: float = 3.0, port: int = 53) -> dict:
    """Send one UDP query; returns parse_response dict or {'rcode':'TIMEOUT',...}."""
    q = build_query(name, qtype)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout)
    try:
        s.sendto(q, (server, port))
        data, _ = s.recvfrom(4096)
        return parse_response(data)
    except (socket.timeout, OSError):
        return {"rcode": "TIMEOUT", "ips": [], "ttls": [], "ns_count": 0}
    finally:
        s.close()
