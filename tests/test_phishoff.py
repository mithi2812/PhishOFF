import os
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phishoff import censorship, dnswire
from phishoff.engine import PhishOff
from phishoff.features import DNSMetadata, FEATURE_NAMES, vectorize
from phishoff.metadata import parse_rdap, StaticProvider
from phishoff.proxy import DNSProxy
from phishoff.rpz import RPZWriter
from phishoff.tunneling import TunnelMonitor, query_score
from phishoff.typosquat import TypoSquatDetector, levenshtein
from phishoff.utils import split_domain, registrable, shannon_entropy, is_valid_domain
from phishoff.wordlist import coverage


class TestUtils(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_domain("a.b.example.co.uk"), ("a.b", "example", "co.uk"))
        self.assertEqual(registrable("https://WWW.Example.com/path"), "example.com")

    def test_entropy_and_validity(self):
        self.assertGreater(shannon_entropy("xk3j9qz0"), shannon_entropy("aaaaaaaa"))
        self.assertTrue(is_valid_domain("good-site.com"))
        self.assertFalse(is_valid_domain("bad@site.com"))
        self.assertFalse(is_valid_domain("nodots"))

    def test_word_coverage(self):
        self.assertGreater(coverage("bluecoffee"), 0.9)
        self.assertLess(coverage("xjkqpzvbnm"), 0.2)


class TestFeatures(unittest.TestCase):
    def test_vector_shape_with_and_without_metadata(self):
        self.assertEqual(len(vectorize("example.com")), len(FEATURE_NAMES))
        meta = DNSMetadata(10, 365, 355, None, True, 2, 1, 60, False)
        self.assertEqual(len(vectorize("example.com", meta)), len(FEATURE_NAMES))

    def test_rdap_parse(self):
        doc = {"events": [{"eventAction": "registration", "eventDate": "2020-01-01T00:00:00Z"},
                          {"eventAction": "expiration", "eventDate": "2021-01-01T00:00:00Z"}],
               "nameservers": [{}, {}]}
        m = parse_rdap(doc)
        self.assertGreater(m.domain_age_days, 365)
        self.assertEqual(m.nameserver_count, 2)
        self.assertAlmostEqual(m.registration_length_days, 366, delta=1)


class TestTypo(unittest.TestCase):
    def setUp(self):
        self.t = TypoSquatDetector()

    def test_levenshtein(self):
        self.assertEqual(levenshtein("google", "gooogle"), 1)
        self.assertEqual(levenshtein("", "abc"), 3)

    def test_detects_variants(self):
        for d in ["gooogle.com", "paypa1.com", "faceb00k.com", "paypal-login.tk", "amazon.verify.evil.top"]:
            self.assertGreaterEqual(self.t.analyze(d).score, 0.6, d)

    def test_exact_brand_not_flagged(self):
        for d in ["google.com", "www.paypal.com", "amazon.in"]:
            self.assertEqual(self.t.analyze(d).score, 0.0, d)


class TestTunneling(unittest.TestCase):
    def test_encoded_payload(self):
        r = query_score("mfrggzdfmztwq2lknnwg23tpobyxe43uovwgy3bamjzg6.t.evil.com", "TXT")
        self.assertGreaterEqual(r.score, 0.5)

    def test_normal_queries_low(self):
        for d in ["www.example.com", "mail.google.com", "api-12.shop.example.org"]:
            self.assertLess(query_score(d).score, 0.3, d)

    def test_behavioural_burst(self):
        m = TunnelMonitor()
        scores = [m.observe(f"s{i}x.exfil.net", now=100 + i * 0.5).score for i in range(40)]
        self.assertGreaterEqual(max(scores), 0.5)

    def test_cdn_exempt(self):
        m = TunnelMonitor()
        scores = [m.observe(f"d{i}.cloudfront.net", now=100 + i * 0.5).score for i in range(50)]
        self.assertLess(max(scores), 0.5)


class TestRPZ(unittest.TestCase):
    def test_render_modes(self):
        w = RPZWriter(mode="NXDOMAIN"); w.add("bad.example.tk", 0.9, "phishing", "test")
        txt = w.render(serial=1)
        self.assertIn("example.tk.rpz.phishoff.local. IN CNAME .", txt)
        self.assertIn("*.example.tk.rpz.phishoff.local. IN CNAME .", txt)
        self.assertIn('always_nxdomain', w.to_unbound())
        self.assertIn("address=/example.tk/", w.to_dnsmasq())
        sh = RPZWriter(mode="SINKHOLE"); sh.add("bad.tk")
        self.assertIn("IN A 192.0.2.1", sh.render())

    def test_roundtrip_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "z.rpz")
            w = RPZWriter(); w.add("evil.tk"); w.add("worse.ml"); w.write(p)
            r = RPZWriter.read(p)
            self.assertEqual(set(r.entries), {"evil.tk", "worse.ml"})

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            RPZWriter(mode="BOGUS")


class TestCensorship(unittest.TestCase):
    def O(self, rc, ips=()):
        return censorship.Observation("x", rc, list(ips))

    def test_security_block_not_attributed_to_censorship(self):
        v = censorship.assess(self.O("NXDOMAIN"), [self.O("NOERROR", ["1.2.3.4"])], security_flagged=True)
        self.assertEqual(v.cause, "SECURITY_BLOCK")

    def test_possible_censorship(self):
        v = censorship.assess(self.O("NXDOMAIN"), [self.O("NOERROR", ["93.184.216.34"])])
        self.assertEqual(v.cause, "POSSIBLE_CENSORSHIP")
        v = censorship.assess(self.O("NOERROR", ["127.0.0.1"]), [self.O("NOERROR", ["93.184.216.34"])])
        self.assertEqual(v.cause, "POSSIBLE_CENSORSHIP")

    def test_nonexistent_and_ok(self):
        self.assertEqual(censorship.assess(self.O("NXDOMAIN"), [self.O("NXDOMAIN")]).cause, "NONEXISTENT")
        self.assertEqual(censorship.assess(self.O("NOERROR", ["8.8.8.8"]), [self.O("NOERROR", ["8.8.8.8"])]).cause, "OK")
        self.assertEqual(censorship.assess(self.O("TIMEOUT"), [self.O("TIMEOUT")]).cause, "DNS_FAILURE")


class TestWire(unittest.TestCase):
    def test_query_roundtrip_and_block(self):
        q = dnswire.build_query("evil.example.tk", "TXT", qid=0x1234)
        qid, name, qt = dnswire.parse_question(q)
        self.assertEqual((qid, name, qt), (0x1234, "evil.example.tk", "TXT"))
        r = dnswire.parse_response(dnswire.build_block_response(q, "NXDOMAIN"))
        self.assertEqual(r["rcode"], "NXDOMAIN")
        r = dnswire.parse_response(dnswire.build_block_response(dnswire.build_query("a.tk"), "SINKHOLE", "192.0.2.9"))
        self.assertEqual(r["ips"], ["192.0.2.9"])


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "phishoff_rf.joblib")),
                     "run `python main.py train` first")
class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = PhishOff()

    def test_allowlisted_is_benign(self):
        self.assertEqual(self.e.analyze("www.google.com").action, "ALLOW")

    def test_phish_blocked_with_reasons(self):
        v = self.e.analyze("paypa1-secure-login.tk", enforce=False)
        self.assertEqual(v.action, "BLOCK")
        self.assertTrue(v.reasons)
        self.assertGreater(v.risk_score, 60)

    def test_dga_blocked(self):
        self.assertEqual(self.e.analyze("xjkqpzvbnmtwlr.xyz", enforce=False).action, "BLOCK")

    def test_benign_allowed(self):
        self.assertEqual(self.e.analyze("bluecoffee.com", enforce=False).action, "ALLOW")

    def test_new_domain_metadata_raises_risk(self):
        old = self.e.analyze("sunrise-bakery.com", meta=DNSMetadata(5000, 3650, 800, None, False, 4, 4, 3600, True), enforce=False)
        new = self.e.analyze("sunrise-bakery.net", meta=DNSMetadata(1, 365, 364, None, True, 2, 1, 60, False), enforce=False)
        self.assertGreater(new.risk, old.risk)

    def test_tunneling_detected(self):
        v = self.e.analyze("mfrggzdfmztwq2lknnwg23tpobyxe43uovwgy3bamjzg6.t.evil-dns.com", "TXT", enforce=False)
        self.assertEqual(v.action, "BLOCK")
        self.assertEqual(v.category, "tunneling")

    def test_static_blocklist_fast_path(self):
        v = self.e.analyze("anything.malware-test.phishoff.invalid", enforce=False)
        self.assertEqual(v.action, "BLOCK")

    def test_invalid_input_safe(self):
        self.assertEqual(self.e.analyze("not a domain!!").action, "ALLOW")

    def test_blocks_populate_rpz(self):
        e = PhishOff()
        e.analyze("faceb00k-verify.top")
        self.assertIn("faceb00k-verify.top", e.rpz.entries)

    def test_censorship_context(self):
        v = self.e.analyze("paypa1.com", enforce=False)
        self.e.with_censorship_context(v, censorship.Observation("l", "NXDOMAIN"), [censorship.Observation("r", "NOERROR", ["1.1.1.1"])])
        self.assertEqual(v.censorship["cause"], "SECURITY_BLOCK")

    def test_explanations_sum_to_probability(self):
        p, bias, contribs = self.e.clf.explain("kqzxwvbn.top")
        self.assertAlmostEqual(p, self.e.clf.predict_proba("kqzxwvbn.top"), places=3)


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "phishoff_rf.joblib")),
                     "run `python main.py train` first")
class TestProxyEndToEnd(unittest.TestCase):
    def test_block_and_forward(self):
        # fake upstream that answers every query with 203.0.113.7
        up = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); up.bind(("127.0.0.1", 0)); up.settimeout(5)
        up_port = up.getsockname()[1]

        def upstream():
            for _ in range(1):
                try:
                    data, addr = up.recvfrom(4096)
                except OSError:
                    return
                import struct
                hdr = data[:2] + struct.pack("!HHHHH", 0x8180, 1, 1, 0, 0)
                _, end = dnswire._read_name(data, 12)
                ans = b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 30, 4) + socket.inet_aton("203.0.113.7")
                up.sendto(hdr + data[12:end + 4] + ans, addr)
        threading.Thread(target=upstream, daemon=True).start()

        eng = PhishOff()
        proxy = DNSProxy(eng, upstream=("127.0.0.1", up_port), log_path=None, rpz_path=None)
        blocked = proxy.handle(dnswire.build_query("paypa1-secure-login.tk"))
        self.assertEqual(dnswire.parse_response(blocked)["rcode"], "NXDOMAIN")
        allowed = proxy.handle(dnswire.build_query("bluecoffee.com"))
        self.assertEqual(dnswire.parse_response(allowed)["ips"], ["203.0.113.7"])
        up.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)


# ---------------------------------------------------------------------------------------------
# Added for the PhishOff paper alignment: RPZ first line, variant generation, resolver comparison,
# confidence scoring, dashboard + web API.
# ---------------------------------------------------------------------------------------------
from phishoff.typosquat import generate_variants          # noqa: E402
from phishoff.rpz import RPZPolicy                         # noqa: E402
from phishoff import dashboard as dash                     # noqa: E402
from phishoff.proxy import log_record                      # noqa: E402


class TestVariantGeneration(unittest.TestCase):
    def test_families_present(self):
        v = generate_variants("google")
        self.assertNotIn("google", v)
        for label, tech in [("gogle", "omission"), ("gooogle", "repetition"), ("googel", "transposition"),
                            ("g0ogle", "homoglyph"), ("goo-gle", "hyphenation")]:
            self.assertEqual(v.get(label), tech, label)

    def test_detector_uses_variants(self):
        t = TypoSquatDetector()
        r = t.analyze("googel.com")          # transposition: 2 edits, missed by edit distance alone
        self.assertGreaterEqual(r.score, 0.8)
        self.assertTrue(any("generated transposition variant" in x for x in r.reasons))

    def test_variant_plus_extra_words(self):
        r = TypoSquatDetector().analyze("faceboook-login.top")
        self.assertGreaterEqual(r.score, 0.9)
        self.assertTrue(any("with extra words" in x for x in r.reasons))

    def test_dictionary_words_not_indexed(self):
        t = TypoSquatDetector()
        self.assertNotIn("cloud", t.variant_index)   # omission of icloud is an ordinary word
        self.assertEqual(TypoSquatDetector().analyze("google.com").score, 0.0)


class TestRPZPolicy(unittest.TestCase):
    ZONE = """$TTL 300
$ORIGIN rpz.phishoff.local.
@ IN SOA localhost. root.localhost. (1 3600 600 86400 300)
  IN NS localhost.
bad.example.tk      IN CNAME .
*.bad.example.tk    IN CNAME .
safe.example.org    IN CNAME rpz-passthru.
"""

    def _policy(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "feed.rpz"), "w") as f:
            f.write(self.ZONE)
        return d, RPZPolicy.from_dir(d)

    def test_match_exact_wildcard_passthru(self):
        _, p = self._policy()
        self.assertEqual(p.match("bad.example.tk")[0], "BLOCK")
        self.assertEqual(p.match("x.y.bad.example.tk")[0], "BLOCK")
        self.assertEqual(p.match("safe.example.org")[0], "PASSTHRU")
        self.assertIsNone(p.match("example.tk"))

    def test_rpz_is_first_line_of_defence(self):
        d, _ = self._policy()
        e = PhishOff(rpz_feeds=d)
        v = e.analyze("login.bad.example.tk", enforce=False)
        self.assertEqual((v.action, v.category), ("BLOCK", "rpz/known-malicious"))
        self.assertEqual(v.components, {"rpz": 1.0})           # decided before the ML layer ran
        self.assertGreaterEqual(v.confidence, 0.99)
        self.assertEqual(e.analyze("safe.example.org").category, "rpz/passthru")

    def test_writer_output_loads_as_policy(self):
        w = RPZWriter(); w.add("evil.tk", 0.9)
        with tempfile.TemporaryDirectory() as d:
            w.write(os.path.join(d, "out.rpz"))
            self.assertEqual(RPZPolicy.from_dir(d).match("www.evil.tk")[0], "BLOCK")


class TestResolverComparison(unittest.TestCase):
    O = censorship.Observation

    def test_agreement_is_clean(self):
        r = censorship.compare_observations([self.O("a", "NOERROR", ["93.184.216.34"]), self.O("b", "NOERROR", ["93.184.216.34"])])
        self.assertEqual(r.score, 0.0)

    def test_bogon_answer_flagged(self):
        r = censorship.compare_observations([self.O("isp", "NOERROR", ["127.0.0.1"]), self.O("1.1.1.1", "NOERROR", ["93.184.216.34"])])
        self.assertGreaterEqual(r.score, 0.6)

    def test_existence_disagreement(self):
        r = censorship.compare_observations([self.O("isp", "NXDOMAIN"), self.O("1.1.1.1", "NOERROR", ["93.184.216.34"])])
        self.assertGreaterEqual(r.score, 0.4)

    def test_fails_open_without_answers(self):
        r = censorship.compare_observations([self.O("a", "TIMEOUT"), self.O("b", "TIMEOUT")])
        self.assertEqual(r.score, 0.0)

    def test_engine_fuses_resolver_signal(self):
        fake = {"isp": ["10.10.10.10"], "ref1": ["93.184.216.34"], "ref2": ["93.184.216.34"]}
        comp = censorship.ResolverComparator(list(fake), query_fn=lambda s, d: self.O(s, "NOERROR", fake[s]))
        with_r = PhishOff(resolver_checker=comp).analyze("my-garden-shop.com", enforce=False)
        without = PhishOff().analyze("my-garden-shop.com", enforce=False)
        self.assertIn("resolver", with_r.components)
        self.assertGreater(with_r.risk, without.risk)
        self.assertTrue(any(r.source == "resolver" for r in with_r.reasons))


class TestConfidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = PhishOff()

    def test_range_and_levels(self):
        for d in ("paypa1-secure-login.tk", "bluecoffee.com", "my-garden-shop.com", "gooogle.com"):
            v = self.e.analyze(d, enforce=False)
            self.assertTrue(0.0 <= v.confidence <= 1.0, d)
            self.assertIn(v.confidence_level, ("high", "medium", "low"))
            self.assertIn("confidence", v.to_dict())

    def test_clear_cases_are_confident(self):
        self.assertGreaterEqual(self.e.analyze("paypa1-secure-login.tk", enforce=False).confidence, 0.85)
        self.assertGreaterEqual(self.e.analyze("bluecoffee.com", enforce=False).confidence, 0.85)

    def test_cache_returns_queried_name(self):
        e = PhishOff()
        e.analyze("a.faceb00k-verify.top", enforce=False)
        self.assertEqual(e.analyze("b.faceb00k-verify.top", enforce=False).domain, "b.faceb00k-verify.top")


class TestDashboardAndWeb(unittest.TestCase):
    def test_payload_and_render(self):
        e = PhishOff()
        recs = [log_record(e.analyze(d, enforce=False), "2026-10-07T09:00:00")
                for d in ("paypa1-secure-login.tk", "bluecoffee.com", "googel.com", "malware-test.phishoff.invalid")]
        p = dash.build_payload(recs, {"accuracy": 0.99, "top_features": [["suspicious_tld", 0.3]]})
        self.assertEqual(p["total"], 4)
        self.assertEqual(p["counts"]["ALLOW"], 1)
        self.assertIn("paypal", dict(p["brands"]))
        self.assertEqual(p["layers"][0]["count"], 1)            # RPZ layer caught one
        html_out = dash.render(p)
        self.assertNotIn("__PHISHOFF_DATA__", html_out)
        self.assertIn("PhishOff", html_out)

    def test_render_escapes_script_close(self):
        p = dash.build_payload([{"ts": "", "domain": "x.tk", "action": "BLOCK", "risk": 90, "category": "</script><b>",
                                 "reasons": [], "components": {}}])
        self.assertNotIn("</script><b>", dash.render(p))

    def test_web_check_endpoint(self):
        import json as _j
        import urllib.request
        from http.server import ThreadingHTTPServer
        from phishoff.webapp import make_handler
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "log.jsonl")
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(PhishOff(), log, d, False, False))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                req = urllib.request.Request(url + "/api/check", data=_j.dumps({"domain": "gooogle.com"}).encode(),
                                             headers={"Content-Type": "application/json"})
                v = _j.load(urllib.request.urlopen(req, timeout=10))
                self.assertEqual(v["action"], "BLOCK")
                self.assertIn("confidence", v)
                stats = _j.load(urllib.request.urlopen(url + "/api/stats", timeout=10))
                self.assertEqual(stats["total"], 1)
                page = urllib.request.urlopen(url + "/", timeout=10).read().decode()
                self.assertIn('"live": true', page)
            finally:
                srv.shutdown(); srv.server_close()
