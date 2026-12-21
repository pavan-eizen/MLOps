"""Tiny webhook receiver for Alertmanager: appends every alert to stack/data/alerts.log. Stand-in for email / Slack / pager."""
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LOG = Path(__file__).resolve().parent / "data" / "alerts.log"


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            for a in body.get("alerts", []):
                f.write(f"{time.strftime('%H:%M:%S')} [{a['status'].upper()}] {a['labels'].get('alertname')} "
                        f"model v{a['labels'].get('model_version', '?')} - {a.get('annotations', {}).get('summary', '')}\n")
        self.send_response(200); self.end_headers()

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", 9095), H).serve_forever()
