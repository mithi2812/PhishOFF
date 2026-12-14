"""Live PhishOff web dashboard (stdlib only).

    python main.py web [--port 8080] [--log phishoff.log.jsonl] [--demo] [--whois] [--resolvers 1.1.1.1 8.8.8.8]

Routes
  GET  /             dashboard rendered from the current log, with a working "Check a domain" box
  GET  /api/stats    the dashboard payload as JSON
  POST /api/check    {"domain": "..."} -> full verdict JSON (risk, confidence, components, reasons);
                     every check is appended to the log so it shows up on the next refresh
"""
from __future__ import annotations
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import dashboard
from .proxy import log_record

MAX_BODY = 4096


def make_handler(engine, log_path: str, base: str, whois: bool, resolvers: bool):
    lock = threading.Lock()

    def payload():
        with lock:
            recs = dashboard.load_log(log_path)
        return dashboard.build_payload(recs, dashboard.load_metrics(base), engine.policy, live=True,
                                       whois_enabled=whois or None, resolver_enabled=resolvers or None)

    class Handler(BaseHTTPRequestHandler):
        server_version = "PhishOff"

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/dashboard"):
                self._send(200, dashboard.render(payload()).encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/stats":
                self._json(200, payload())
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            else:
                self._json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/check":
                return self._json(404, {"error": "Not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json(400, {"error": "Send a JSON body like {\"domain\": \"example.com\"}"})
            try:
                domain = str(json.loads(self.rfile.read(n)).get("domain", "")).strip()
            except (ValueError, AttributeError):
                return self._json(400, {"error": "Body is not valid JSON"})
            if not domain or len(domain) > 253:
                return self._json(400, {"error": "Enter a domain name, for example example.com"})
            with lock:
                v = engine.analyze(domain)
                if v.category == "invalid":
                    return self._json(400, {"error": f"'{domain}' is not a valid domain name"})
                with open(log_path, "a") as f:
                    f.write(json.dumps(log_record(v)) + "\n")
            self._json(200, v.to_dict())

        def log_message(self, fmt, *args):  # quieter console: one line per request
            print(f"[web] {self.address_string()} {fmt % args}")

    return Handler


def serve(engine, host: str = "127.0.0.1", port: int = 8080, log_path: str = "phishoff.log.jsonl",
          base: str = ".", whois: bool = False, resolvers: bool = False):
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    httpd = ThreadingHTTPServer((host, port), make_handler(engine, log_path, base, whois, resolvers))
    print(f"[PhishOff] dashboard on http://{host}:{port}/   (log: {log_path})  Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return httpd
