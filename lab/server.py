"""Loopback-only synthetic challenge lab with local ONNX inference."""
import hmac
import base64
import io
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from inference import ModelError, ModelRunner, default_model_path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

PAGE = Path(__file__).with_name("index.html")
MODEL_PATH = default_model_path()
ALPHABET = os.environ.get("KOKO_CHALLENGE_ALPHABET", "0123456789abcdefghijklmnopqrstuvwxyz")
LOCK = threading.Lock()
CHALLENGES = {}
MODEL = None
MODEL_ERROR = None
TTL = 120
LIMIT = 256


def model():
    global MODEL, MODEL_ERROR
    if MODEL is not None or MODEL_ERROR is not None:
        return MODEL
    try:
        MODEL = ModelRunner(MODEL_PATH)
    except ModelError as exc:
        MODEL_ERROR = str(exc)
    return MODEL


def render(answer):
    if Image is None:
        raise RuntimeError("install lab dependencies with `py -m pip install -r requirements-lab.txt`")
    image = Image.new("RGB", (192, 64), (230, 234, 240))
    draw = ImageDraw.Draw(image)
    font_path = os.environ.get("KOKO_FONT", "C:/Windows/Fonts/consolab.ttf")
    try:
        font = ImageFont.truetype(font_path, 42)
    except OSError:
        font = ImageFont.load_default()
    draw.text((96, 32), answer, font=font, fill=(36, 54, 75), anchor="mm")
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def data_url(image):
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")

def issue():
    with LOCK:
        now = time.monotonic()
        for key in list(CHALLENGES):
            if CHALLENGES[key][1] <= now:
                del CHALLENGES[key]
        if len(CHALLENGES) >= LIMIT:
            return None
        key = secrets.token_urlsafe(24)
        answer = "".join(secrets.choice(ALPHABET) for _ in range(5))
        image = render(answer)
        CHALLENGES[key] = (answer, now + TTL, image)
        return {"id": key, "image": data_url(image), "expires_in": TTL}

def verify(key, answer):
    if not isinstance(key, str) or not isinstance(answer, str):
        return False
    with LOCK:
        entry = CHALLENGES.pop(key, None)
    return bool(entry and entry[1] > time.monotonic() and
                hmac.compare_digest(entry[0].encode(), answer.encode()))


def prediction(key):
    if not isinstance(key, str):
        raise ValueError("invalid challenge id")
    runner = model()
    if runner is None:
        raise ModelError(MODEL_ERROR or "model unavailable")
    with LOCK:
        entry = CHALLENGES.get(key)
    if not entry or entry[1] <= time.monotonic():
        raise ValueError("challenge expired")
    return runner.predict(entry[2])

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
        elif self.path.startswith("/predict?id="):
            key = self.path.split("=", 1)[1]
            try:
                self.send(200, prediction(key))
            except (ModelError, ValueError) as exc:
                self.send(503 if isinstance(exc, ModelError) else 404, {"error": str(exc)})
        elif self.path == "/health":
            runner = model()
            self.send(200, {
                "ok": runner is not None,
                "model": str(MODEL_PATH),
                "error": MODEL_ERROR,
            })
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
        except (ValueError, UnicodeError):
            return self.send(400, {"error": "invalid request"})

        result = {}
        try:
            result["inference"] = prediction(data.get("id"))
        except (ModelError, ValueError) as exc:
            result["inference_error"] = str(exc)
        result["verified"] = verify(data.get("id"), data.get("answer"))
        self.send(200, result)

if __name__ == "__main__":
    print("Synthetic lab: http://127.0.0.1:8080", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
