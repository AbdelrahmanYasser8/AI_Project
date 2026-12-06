"""Local server for the Student Analysis app.

The Electron window (main.cjs) starts this with  py server.py --port N  and loads
http://127.0.0.1:N/. It runs the checks and the preprocessing from phase1.py once, then serves:

  GET  /              the page (public/)
  GET  /api/screens   every screen: text, charts, tables, questions (screens.py)
  POST /api/reload    read the CSV files and DECISIONS.md again and run everything again
"""
import argparse
import json
import math
import mimetypes
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent))
import phase1 as P  # noqa: E402
import screens  # noqa: E402

PUBLIC = APP / "public"
STATE = {}
LOCK = threading.Lock()   # one analysis at a time


def run_analysis():
    train, test, fixed = P.load()
    STATE["screens"] = screens.build({
        "train": train, "test": test, "valid": P.valid_only(train), "valid_test": P.valid_only(test),
        "R": P.analyze(train, test, fixed), "D": P.preprocess(train, test)})


def clean_json(o):
    if hasattr(o, "item"):           # numpy scalars
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    return o


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(clean_json(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/screens":
                return self.send(200, STATE["screens"])
            f = (PUBLIC / (path.lstrip("/") or "index.html")).resolve()
            if PUBLIC not in f.parents or not f.is_file():
                return self.send(404, {"error": "not found"})
            return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        except Exception as e:  # report to the page instead of dropping the request
            traceback.print_exc()
            return self.send(500, {"error": str(e)})

    def do_POST(self):
        if urlparse(self.path).path != "/api/reload":
            return self.send(404, {"error": "not found"})
        try:
            with LOCK:
                run_analysis()
            return self.send(200, STATE["screens"])
        except Exception as e:
            traceback.print_exc()
            return self.send(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5390)
    args = ap.parse_args()
    run_analysis()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"READY {args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
