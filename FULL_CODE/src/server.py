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
<style>body{font-family:system-ui,sans-serif;max-width:820px;margin:1.5rem auto;padding:0 1rem}
input,select{width:100%;padding:.4rem;margin:.25rem 0}button{padding:.5rem 1rem;margin-top:.5rem}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:1rem 0}
.kpi{background:#f8fafc;border:1px solid #cbd5e1;padding:.8rem;border-radius:6px}
pre{background:#f4f4f4;padding:1rem;border-radius:6px}</style></head>
<body><h2>Saffron Retail — Pickup-Scan Returns Risk Gate</h2>
<div class="kpis">
  <div class="kpi"><b>Fraud Value Blocked:</b> <span id="fraudKpi">~66% precision / 0 genuine escalated</span></div>
  <div class="kpi"><b>Genuine Buyers Auto-Approved (Empathy):</b> <span id="empKpi">97.96%</span></div>
</div>
<label>Probability of Abuse (0-1):</label><input id="p" type="number" step="0.01" value="0.72" oninput="score()">
<label>Inspect Threshold: <span id="tiVal">0.42</span></label><input id="ti" type="range" min="0.1" max="0.9" step="0.01" value="0.42" oninput="score()">
<label>Escalate Threshold: <span id="teVal">0.97</span></label><input id="te" type="range" min="0.5" max="0.99" step="0.01" value="0.97" oninput="score()">
<label>Category:</label><input id="cat" value="Women Ethnic">
<label><input type="checkbox" id="fit" checked style="width:auto"> Genuine Fit/Size Signal</label><br>
<button onclick="score()">Evaluate Routing</button>
<pre id="out"></pre>
<script>
async function score(){
  const ti = parseFloat(document.getElementById('ti').value);
  const te = parseFloat(document.getElementById('te').value);
  document.getElementById('tiVal').textContent = ti.toFixed(2);
  document.getElementById('teVal').textContent = te.toFixed(2);
  const r = await fetch('/api/route',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prob:parseFloat(document.getElementById('p').value),category:document.getElementById('cat').value,
      is_fit_signal:document.getElementById('fit').checked,inspect_thresh:ti,escalate_thresh:te})});
  document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
}
score();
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
            ti = float(payload.get("inspect_thresh", t_ins))
            te = float(payload.get("escalate_thresh", t_esc))
            dec = "escalate" if p >= te else ("inspect" if p >= ti else "auto_approve")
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
