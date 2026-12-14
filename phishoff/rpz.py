"""Response Policy Zone (RPZ) enforcement.

Writes a standards-style RPZ master file (BIND 9 / Knot / PowerDNS compatible):
    bad.example.com   CNAME .        -> NXDOMAIN
    *.bad.example.com CNAME .        -> NXDOMAIN for all subdomains
    bad.example.com   CNAME *.       -> NODATA
    bad.example.com   A  <sinkhole>  -> walled-garden / block page
Also exports Unbound and dnsmasq blocklists for resolvers without RPZ support.
"""
from __future__ import annotations
import os
import time
from .utils import normalize, registrable

ACTIONS = ("NXDOMAIN", "NODATA", "SINKHOLE")


class RPZWriter:
    def __init__(self, zone: str = "rpz.phishoff.local", mode: str = "NXDOMAIN",
                 sinkhole_ip: str = "192.0.2.1", ttl: int = 300, wildcard: bool = True):
        if mode not in ACTIONS:
            raise ValueError(f"mode must be one of {ACTIONS}")
        self.zone, self.mode, self.sinkhole_ip, self.ttl, self.wildcard = zone, mode, sinkhole_ip, ttl, wildcard
        self.entries: dict[str, dict] = {}   # name -> {risk, category, reason}

    def add(self, domain: str, risk: float = 1.0, category: str = "", reason: str = "", whole_domain: bool = True):
        name = registrable(domain) if whole_domain else normalize(domain)
        prev = self.entries.get(name)
        if not prev or risk > prev["risk"]:
            self.entries[name] = {"risk": risk, "category": category, "reason": reason}

    def remove(self, domain: str):
        self.entries.pop(registrable(domain), None)

    def _rdata(self) -> str:
        return {"NXDOMAIN": "CNAME .", "NODATA": "CNAME *.", "SINKHOLE": f"A {self.sinkhole_ip}"}[self.mode]

    def render(self, serial: int | None = None) -> str:
        serial = serial or int(time.time())
        out = [
            f"; PhishOff RPZ - generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} - {len(self.entries)} entries",
            f"$TTL {self.ttl}",
            f"@ IN SOA localhost. root.localhost. ({serial} 3600 600 86400 {self.ttl})",
            "  IN NS localhost.",
            "",
        ]
        rd = self._rdata()
        for name, info in sorted(self.entries.items(), key=lambda kv: -kv[1]["risk"]):
            note = f"; risk={round(info['risk'] * 100)} cat={info['category']} {info['reason']}".rstrip()
            out.append(note.replace("\n", " "))
            out.append(f"{name}.{self.zone}. IN {rd}")
            if self.wildcard:
                out.append(f"*.{name}.{self.zone}. IN {rd}")
        return "\n".join(out) + "\n"

    def write(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(self.render())
        os.replace(tmp, path)  # atomic swap so the resolver never reads a partial zone
        return path

    @classmethod
    def read(cls, path: str, **kw) -> "RPZWriter":
        w = cls(**kw)
        suffix = f".{w.zone}."
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith((";", "$", "@", "IN")) or line.startswith("*."):
                    continue
                name = line.split()[0]
                if name.endswith(suffix):
                    w.entries[name[: -len(suffix)]] = {"risk": 1.0, "category": "", "reason": "loaded"}
        return w

    # --- alternative exports -------------------------------------------------------
    def to_unbound(self) -> str:
        kind = {"NXDOMAIN": "always_nxdomain", "NODATA": "always_null", "SINKHOLE": "redirect"}[self.mode]
        lines = []
        for n in sorted(self.entries):
            lines.append(f'local-zone: "{n}." {kind}')
            if self.mode == "SINKHOLE":
                lines.append(f'local-data: "{n}. A {self.sinkhole_ip}"')
        return "\n".join(lines) + "\n"

    def to_dnsmasq(self) -> str:
        ip = "" if self.mode != "SINKHOLE" else self.sinkhole_ip
        return "\n".join(f"address=/{n}/{ip}" for n in sorted(self.entries)) + "\n"


# ----------------------------------------------------------------------------------------------
# RPZ as the *first line of defence*: load policy zones (curated feeds of known-malicious domains)
# and answer from them before any ML runs. Supports the standard RPZ triggers/actions:
#     name.zone.          CNAME .              -> block (NXDOMAIN)
#     name.zone.          CNAME *.             -> block (NODATA)
#     name.zone.          A <ip>               -> block (sinkhole / walled garden)
#     name.zone.          CNAME rpz-passthru.  -> explicitly allow (bypass all later checks)
#     *.name.zone.        ...                  -> same action for every subdomain
# ----------------------------------------------------------------------------------------------
class RPZPolicy:
    """In-memory RPZ policy built from one or more zone files. Lookups are O(labels)."""

    def __init__(self):
        self.exact: dict[str, tuple[str, str]] = {}      # name -> (action, zone_label)
        self.wild: dict[str, tuple[str, str]] = {}       # parent -> (action, zone_label)
        self.zones: list[str] = []

    @staticmethod
    def _action(rdata: str) -> str:
        r = rdata.lower()
        if "rpz-passthru" in r:
            return "PASSTHRU"
        if "rpz-drop" in r:
            return "DROP"
        return "BLOCK"

    def load(self, path: str, label: str | None = None) -> "RPZPolicy":
        label = label or os.path.splitext(os.path.basename(path))[0]
        origin = None
        with open(path) as f:
            for raw in f:
                line = raw.split(";", 1)[0].strip()
                if not line:
                    continue
                if line.upper().startswith("$ORIGIN"):
                    origin = line.split()[1].rstrip(".").lower()
                    continue
                if line.startswith(("$", "@")) or line.upper().startswith(("IN ", "NS ")):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                owner = parts[0].rstrip(".").lower()
                rdata = " ".join(parts[parts.index("IN") + 1:] if "IN" in parts else parts[1:])
                # strip the zone apex: "evil.tk.rpz.phishoff.local" -> "evil.tk"
                zone_apex = origin
                if zone_apex is None:
                    for z in ("rpz.phishoff.local",):
                        if owner.endswith("." + z):
                            zone_apex = z
                if zone_apex and owner.endswith("." + zone_apex):
                    owner = owner[: -len(zone_apex) - 1]
                act = (self._action(rdata), label)
                if owner.startswith("*."):
                    self.wild[owner[2:]] = act
                else:
                    self.exact[owner] = act
        self.zones.append(label)
        return self

    @classmethod
    def from_dir(cls, directory: str) -> "RPZPolicy":
        pol = cls()
        if directory and os.path.isdir(directory):
            for fn in sorted(os.listdir(directory)):
                if fn.endswith((".rpz", ".zone")):
                    pol.load(os.path.join(directory, fn))
        return pol

    def match(self, domain: str) -> tuple[str, str, str] | None:
        """Return (action, zone_label, matched_name) or None. Exact match wins over wildcard."""
        d = normalize(domain)
        if d in self.exact:
            return (*self.exact[d], d)
        parts = d.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[i:])
            if parent in self.wild:
                return (*self.wild[parent], "*." + parent)
        return None

    def __len__(self):
        return len(self.exact) + len(self.wild)
