#!/usr/bin/env python3
"""PhishOff command-line interface.

  python main.py train [--csv real.csv] [--n 10000]     train the Random Forest
  python main.py check DOMAIN [DOMAIN ...]               score domains: risk, confidence, explanations
  python main.py batch domains.txt [--rpz out.rpz]       score a file, export blocked to RPZ
  python main.py serve [--listen H:P] [--upstream IP]    run the DNS filtering proxy
  python main.py web [--port 8080] [--demo]              live web dashboard with a domain checker
  python main.py dashboard [--demo]                      static HTML dashboard from the proxy log
  python main.py censor DOMAIN --local IP --ref IP ...   censorship-awareness probe (needs network)
  python main.py variants BRAND                          show the typo variants generated for a brand
  python main.py importance                              global Random Forest feature importance
  python main.py eval                                    ablation/baseline comparison
  python main.py compare                                 RF vs LR/DT/GB + calibration + threshold tuning

Optional detection layers (check / batch / serve / web):
  --whois                    live WHOIS/RDAP metadata (needs network; cached; fails open)  [alias: --rdap]
  --resolvers IP [IP ...]    compare answers across independent resolvers (needs network; fails open)
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _engine(args, rdap=False):
    from phishoff.engine import PhishOff
    from phishoff.metadata import RDAPProvider
    from phishoff.rpz import RPZWriter
    from phishoff.censorship import ResolverComparator
    rdap = rdap or getattr(args, "rdap", False)
    prov = RDAPProvider(os.path.join(ROOT, "data", "rdap_cache.json")) if rdap else None
    res = getattr(args, "resolvers", None)
    comparator = ResolverComparator(res) if res else None
    return PhishOff(metadata_provider=prov, rpz=RPZWriter(mode=getattr(args, "rpz_mode", "NXDOMAIN")),
                    resolver_checker=comparator)


def _layers(p):
    p.add_argument("--whois", "--rdap", dest="rdap", action="store_true", help="live WHOIS/RDAP metadata")
    p.add_argument("--resolvers", nargs="+", metavar="IP", help="resolver comparison, e.g. 1.1.1.1 8.8.8.8 9.9.9.9")


def _print(v, as_json=False):
    if as_json:
        print(json.dumps(v.to_dict(), indent=2)); return
    icon = {"BLOCK": "[X] BLOCK  ", "MONITOR": "[!] MONITOR", "ALLOW": "[ok] ALLOW "}[v.action]
    print(f"{icon} risk={v.risk_score:3d}/100  confidence={v.confidence:.0%} ({v.confidence_level})  {v.category:<24} {v.domain}")
    c = v.components
    if c:
        print("      components: " + "  ".join(f"{k}={val:.2f}" for k, val in c.items()))
    for r in v.reasons[:5]:
        print(f"      - {r}")
    if v.censorship:
        print(f"      context: {v.censorship['cause']} ({v.censorship['confidence']:.0%}) - {v.censorship['reasons'][0]}")


def main():
    ap = argparse.ArgumentParser(prog="phishoff", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train"); p.add_argument("--csv"); p.add_argument("--n", type=int, default=10000)
    p = sub.add_parser("check"); p.add_argument("domains", nargs="+"); _layers(p)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("batch"); p.add_argument("file"); p.add_argument("--rpz", default="rpz/phishoff.rpz")
    p.add_argument("--rpz-mode", default="NXDOMAIN", choices=["NXDOMAIN", "NODATA", "SINKHOLE"]); _layers(p)
    p = sub.add_parser("serve"); p.add_argument("--listen", default="127.0.0.1:5353"); p.add_argument("--upstream", default="1.1.1.1")
    p.add_argument("--mode", default="NXDOMAIN", choices=["NXDOMAIN", "REFUSED", "SINKHOLE"]); _layers(p)
    p.add_argument("--log", default=os.path.join(ROOT, "phishoff.log.jsonl"))
    p = sub.add_parser("web"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8080)
    p.add_argument("--log", default=os.path.join(ROOT, "phishoff.log.jsonl")); p.add_argument("--demo", action="store_true",
                   help="start from the demo log (results/demo_log.jsonl)"); _layers(p)
    p = sub.add_parser("variants"); p.add_argument("brand")
    sub.add_parser("importance")
    p = sub.add_parser("censor"); p.add_argument("domain"); p.add_argument("--local", required=True)
    p.add_argument("--ref", nargs="+", default=["1.1.1.1", "8.8.8.8"])
    sub.add_parser("eval"); sub.add_parser("compare")
    p = sub.add_parser("dashboard"); p.add_argument("--demo", action="store_true")
    a = ap.parse_args()

    if a.cmd == "train":
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--n", str(a.n)]
        if a.csv: cmd += ["--csv", a.csv]
        sys.exit(subprocess.call(cmd, cwd=ROOT))
    if a.cmd == "compare":
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "compare_models.py")], cwd=ROOT))
    if a.cmd == "dashboard":
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "dashboard.py")] + (["--demo"] if a.demo else [])
        sys.exit(subprocess.call(cmd, cwd=ROOT))
    if a.cmd == "eval":
        sys.exit(subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "evaluate.py")], cwd=ROOT))

    if a.cmd == "variants":
        from phishoff.typosquat import generate_variants
        groups = {}
        for v, t in generate_variants(a.brand).items():
            groups.setdefault(t, []).append(v)
        print(f"{sum(map(len, groups.values()))} variants generated for '{a.brand}':")
        for t, vs in sorted(groups.items()):
            print(f"  {t:<26} ({len(vs):>3})  " + ", ".join(sorted(vs)[:8]) + (" ..." if len(vs) > 8 else ""))
        return
    if a.cmd == "importance":
        from phishoff.model import DomainClassifier
        clf = DomainClassifier.load(os.path.join(ROOT, "models", "phishoff_rf.joblib"))
        pairs = sorted(zip(clf.feature_names, clf.rf.feature_importances_), key=lambda t: -t[1])
        print("Random Forest global feature importance (mean decrease in impurity):")
        for n, w in pairs:
            print(f"  {n:<22} {w:6.3f}  " + "#" * int(round(w * 100)))
        return
    if a.cmd == "web":
        from phishoff import webapp
        log = a.log
        if a.demo:
            log = os.path.join(ROOT, "results", "demo_log.jsonl")
            if not os.path.exists(log):
                subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "dashboard.py"), "--demo"], cwd=ROOT)
        webapp.serve(_engine(a), a.host, a.port, log, ROOT, whois=a.rdap, resolvers=bool(a.resolvers))
        return

    if a.cmd == "check":
        e = _engine(a)
        for d in a.domains:
            _print(e.analyze(d), a.json)
    elif a.cmd == "batch":
        e = _engine(a)
        n = {"ALLOW": 0, "MONITOR": 0, "BLOCK": 0}
        with open(a.file) as f:
            for line in f:
                d = line.strip()
                if d and not d.startswith("#"):
                    v = e.analyze(d); n[v.action] += 1; _print(v)
        path = e.export_rpz(a.rpz)
        print(f"\nSummary: {n}  | RPZ written -> {path} ({len(e.rpz.entries)} entries)")
    elif a.cmd == "serve":
        from phishoff.proxy import DNSProxy
        host, port = a.listen.rsplit(":", 1)
        e = _engine(a)
        try:
            DNSProxy(e, (host, int(port)), (a.upstream, 53), block_mode=a.mode, log_path=a.log).serve_forever()
        except KeyboardInterrupt:
            print("\nstopped. stats:", e.stats)
    elif a.cmd == "censor":
        from phishoff import censorship
        e = _engine(a)
        v = e.analyze(a.domain)
        loc, refs = censorship.observe_live(a.domain, a.local, a.ref)
        e.with_censorship_context(v, loc, refs)
        _print(v)
        print(f"      local={loc.rcode} {loc.ips}  refs={[(r.resolver, r.rcode, r.ips) for r in refs]}")


if __name__ == "__main__":
    main()
