#!/usr/bin/env python3
"""Local HTTP pickup-scan risk gate API & demo UI for R2."""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from router import classify_reason_codes, customer_resolution_message, route_action  # noqa: E402

_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Saffron Retail — R2 Returns Risk Gate</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem}
input,select,textarea{width:100%;padding:.4rem;margin:.25rem 0}button{padding:.5rem 1rem;margin-top:.5rem}
pre{background:#f4f4f4;padding:1rem;border-radius:6px}</style></head>
<body><h2>Saffron Retail — Pickup-Scan Returns Risk Gate</h2>
<label>Probability of Abuse (0-1):</label><input id="p" type="number" step="0.01" value="0.72">
<label>Category:</label><input id="cat" value="Women Ethnic">
<button onclick="score()">Evaluate Routing</button>
<pre id="out"></pre>
<script>
async function score(){
  const r = await fetch('/api/route',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prob:parseFloat(document.getElementById('p').value),category:document.getElementById('cat').value})});
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}
</script></body></html>"""


def run_server(port: int = 8087) -> None:
    policy = json.loads((SRC_DIR.parent / "config" / "risk_policy.json").read_text(encoding="utf-8"))
    t_ins = float(policy["thresholds"]["inspect"])
    t_esc = float(policy["thresholds"]["escalate"])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_HTML.encode("utf-8"))

        def do_POST(self) -> None:
            if self.path != "/api/route":
                self.send_error(404)
                return
            t0 = time.perf_counter()
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            p = float(payload.get("prob", 0.05))
            cat = str(payload.get("category", "Women Ethnic"))
            dec = "escalate" if p >= t_esc else ("inspect" if p >= t_ins else "auto_approve")
            is_fit = bool(payload.get("is_fit_signal", False))
            codes, fast_lane = classify_reason_codes(
                dec,
                is_fit_signal=is_fit,
                prior_same_text=int(payload.get("prior_same_text", 0)),
                prior_returns_30d=int(payload.get("prior_returns_30d", 0)),
                shared_cluster_links=int(payload.get("shared_cluster_links", 0)),
            )
            res = {
                "decision": dec,
                "route_action": route_action(dec),
                "fast_lane": fast_lane,
                "reason_codes": codes,
                "confidence": p,
                "customer_message": customer_resolution_message(dec, cat, is_fit),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(res).encode("utf-8"))

    print(f"R2 Returns Risk Gate running on http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8087)
    run_server(ap.parse_args().port)
