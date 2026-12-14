"""Shared helpers: domain parsing, entropy, character statistics."""
from __future__ import annotations
import math
import os
import re
from collections import Counter

# Fallback multi-part suffixes, used only if public_suffix_icann.dat is missing.
MULTI_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au",
    "co.in", "net.in", "org.in", "gov.in", "ac.in", "co.jp", "com.br",
    "com.cn", "co.za", "com.mx", "co.nz", "com.sg", "com.tr",
}
VOWELS = set("aeiou")
_LABEL_RE = re.compile(r"^[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?$")


def normalize(domain: str) -> str:
    d = domain.strip().lower().rstrip(".")
    d = re.sub(r"^[a-z]+://", "", d)
    return d.split("/")[0].split(":")[0]


def _load_psl():
    """ICANN public-suffix rules bundled in public_suffix_icann.dat -> (rules, wildcards, exceptions)."""
    rules, wild, exc = set(), set(), set()
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_suffix_icann.dat")
    try:
        with open(path, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("//")]
    except OSError:
        return MULTI_SUFFIXES, set(), set()
    for r in lines:
        neg, r = r.startswith("!"), r.lstrip("!")
        if not r.isascii():
            try:
                r = ".".join(p if p == "*" else p.encode("idna").decode() for p in r.split("."))
            except UnicodeError:
                continue
        if neg:
            exc.add(r)
        elif r.startswith("*."):
            wild.add(r[2:])
        else:
            rules.add(r)
    return rules, wild, exc


_PSL_RULES, _PSL_WILD, _PSL_EXC = _load_psl()


def _suffix_len(parts: list[str]) -> int:
    """Number of trailing labels forming the public suffix (Public Suffix List algorithm, default rule '*')."""
    for i in range(len(parts)):
        cand = ".".join(parts[i:])
        if cand in _PSL_EXC:
            return len(parts) - i - 1
        if cand in _PSL_RULES:
            return len(parts) - i
        if i + 1 < len(parts) and ".".join(parts[i + 1:]) in _PSL_WILD:
            return len(parts) - i
    return 1


def split_domain(domain: str) -> tuple[str, str, str]:
    """Return (subdomain, registrable_label, suffix)."""
    d = normalize(domain)
    parts = d.split(".")
    if len(parts) < 2:
        return "", d, ""
    suffix_len = _suffix_len(parts)
    if len(parts) <= suffix_len:          # the name is itself a public suffix, e.g. "co.uk"
        suffix_len = len(parts) - 1
    suffix = ".".join(parts[-suffix_len:])
    label = parts[-suffix_len - 1]
    sub = ".".join(parts[: -suffix_len - 1])
    return sub, label, suffix


def registrable(domain: str) -> str:
    _, label, suffix = split_domain(domain)
    return f"{label}.{suffix}" if suffix else label


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values())


def is_valid_domain(domain: str) -> bool:
    d = normalize(domain)
    if not d or len(d) > 253 or "." not in d:
        return False
    return all(_LABEL_RE.match(p) for p in d.split("."))
