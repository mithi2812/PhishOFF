"""WHOIS/RDAP + DNS metadata providers.

Providers (all return `DNSMetadata`, or an empty one on failure so the pipeline never blocks):
  * RDAPProvider   - live lookup via rdap.org (stdlib urllib), with on-disk JSON cache and timeout
  * DNSProvider    - A/NS/MX/TTL via stdlib resolver socket (optional, best-effort)
  * StaticProvider - dict-backed provider for tests, demos and offline evaluation
  * CompositeProvider - chain providers, first available wins
"""
from __future__ import annotations
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from typing import Protocol
from .features import DNSMetadata
from .utils import registrable


class MetadataProvider(Protocol):
    def lookup(self, domain: str) -> DNSMetadata: ...


def _parse_dt(s: str | None):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_rdap(doc: dict, now: datetime | None = None) -> DNSMetadata:
    """Convert an RDAP JSON document into DNSMetadata."""
    now = now or datetime.now(timezone.utc)
    events = {e.get("eventAction"): _parse_dt(e.get("eventDate")) for e in doc.get("events", [])}
    reg, exp = events.get("registration"), events.get("expiration")
    meta = DNSMetadata()
    if reg:
        meta.domain_age_days = max((now - reg).total_seconds() / 86400, 0)
    if reg and exp:
        meta.registration_length_days = (exp - reg).total_seconds() / 86400
    if exp:
        meta.days_to_expiry = (exp - now).total_seconds() / 86400
    meta.nameserver_count = len(doc.get("nameservers", [])) or None
    for ent in doc.get("entities", []):
        if "registrar" in ent.get("roles", []):
            for item in (ent.get("vcardArray") or [None, []])[1]:
                if item and item[0] == "fn":
                    meta.registrar = item[3]
    blob = json.dumps(doc).lower()
    meta.privacy_protected = any(k in blob for k in ("redacted for privacy", "privacy", "proxy", "whoisguard"))
    return meta


class RDAPProvider:
    def __init__(self, cache_path: str = "data/rdap_cache.json", timeout: float = 4.0, ttl_s: int = 7 * 86400):
        self.cache_path, self.timeout, self.ttl_s = cache_path, timeout, ttl_s
        self._cache: dict = {}
        if os.path.exists(cache_path):
            try:
                with open(cache_path) as f:
                    self._cache = json.load(f)
            except (OSError, ValueError):
                self._cache = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            with open(self.cache_path, "w") as f:
                json.dump(self._cache, f)
        except OSError:
            pass

    def lookup(self, domain: str) -> DNSMetadata:
        key = registrable(domain)
        hit = self._cache.get(key)
        if hit and time.time() - hit["ts"] < self.ttl_s:
            return parse_rdap(hit["doc"])
        try:
            with urllib.request.urlopen(f"https://rdap.org/domain/{key}", timeout=self.timeout) as r:
                doc = json.load(r)
        except Exception:
            return DNSMetadata()  # fail open: classifier falls back to lexical features
        self._cache[key] = {"ts": time.time(), "doc": doc}
        self._save()
        return parse_rdap(doc)


class StaticProvider:
    def __init__(self, table: dict[str, DNSMetadata]):
        self.table = {registrable(k): v for k, v in table.items()}

    def lookup(self, domain: str) -> DNSMetadata:
        return self.table.get(registrable(domain), DNSMetadata())


class CompositeProvider:
    def __init__(self, *providers: MetadataProvider):
        self.providers = providers

    def lookup(self, domain: str) -> DNSMetadata:
        for p in self.providers:
            m = p.lookup(domain)
            if m.available:
                return m
        return DNSMetadata()
