"""Loopback-only synthetic challenge lab; Python standard library only."""
import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("index.html")
LOCK = threading.Lock()
CHALLENGES = {}
TTL = 120
LIMIT = 256

def issue():
    with LOCK:
        now = time.monotonic()
        for key in list(CHALLENGES):
            if CHALLENGES[key][1] <= now:
                del CHALLENGES[key]
        if len(CHALLENGES) >= LIMIT:
            return None
        key = secrets.token_urlsafe(24)
        answer = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(5))
        CHALLENGES[key] = (answer, now + TTL)
        return {"id": key, "fixture": answer, "expires_in": TTL}

def verify(key, answer):
    if not isinstance(key, str) or not isinstance(answer, str):
        return False
    with LOCK:
        entry = CHALLENGES.pop(key, None)
    return bool(entry and entry[1] > time.monotonic() and
                hmac.compare_digest(entry[0].encode(), answer.encode()))

class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, kind="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/challenge":
            data = issue()
            self.send(200 if data else 429, data or {"error": "lab capacity"})
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/verify":
            return self.send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError()
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError()
            ok = verify(data.get("id"), data.get("answer"))
        except (ValueError, UnicodeError):
            return self.send(400, {"error": "invalid request"})
        self.send(200, {"verified": ok})

if __name__ == "__main__":
    print("Synthetic lab: http://127.0.0.1:8080", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
