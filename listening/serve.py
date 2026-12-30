"""Private listening room, bound to this Mac's Tailscale IP or loopback only."""

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address, ip_network
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from .library import RATE, load

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).with_name("web")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/engine.js": ("engine.js", "text/javascript; charset=utf-8"),
    "/player.js": ("player.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
    "/touch.png": (ROOT / "apple/Assets.xcassets/AppIcon.appiconset/Cutline.png", "image/png"),
}
TAILNET = ip_network("100.64.0.0/10")
MLX = Path(
    os.environ.get("CUTLINE_MLX_PYTHON", ROOT.parent / "lfm-audio-inference-lab/.venv/bin/python")
)
LIMIT = 60 * RATE * 2


def device_ips(data):
    """Serve the host Mac and iOS peers owned by the same tailnet user."""
    mac = data["Self"]
    ip = next(x for x in mac["TailscaleIPs"] if ip_address(x) in TAILNET)
    if not mac.get("UserID") or data.get("BackendState") != "Running":
        raise RuntimeError("Start Tailscale on this Mac first.")
    allow = {ip}
    for peer in data.get("Peer", {}).values():
        if peer.get("UserID") == mac["UserID"] and peer.get("OS", "").lower() == "ios":
            allow.update(x for x in peer["TailscaleIPs"] if ip_address(x) in TAILNET)
    if len(allow) == 1:
        raise RuntimeError("No iOS device on this Tailscale account.")
    return ip, allow


def addresses():
    cli = shutil.which("tailscale") or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    status = subprocess.run(
        [cli, "status", "--json"], timeout=12, stdout=subprocess.PIPE, check=True
    )
    return device_ips(json.loads(status.stdout))


def analyze(pcm):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    # The child reads PCM only and exits after each request, releasing model memory.
    result = subprocess.run(
        [str(MLX), "-m", "listening.analyze"],
        input=pcm,
        cwd=ROOT,
        env=env,
        timeout=150,
        capture_output=True,
        check=True,
    )
    data = json.loads(result.stdout)
    if data.get("samples") * 2 != len(pcm) or not data.get("signals"):
        raise ValueError("Incomplete result")
    return data


def encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def comparison_policy(page):
    """Allow the single embedded player script on the read-only comparison page."""
    if page.count(b"<script>") != 1 or page.count(b"</script>") != 1:
        raise ValueError("Expected the standalone Cutline player")
    script = page.split(b"<script>", 1)[1].split(b"</script>", 1)[0]
    value = base64.b64encode(hashlib.sha256(script).digest()).decode("ascii")
    return (
        f"default-src 'none'; script-src 'sha256-{value}'; style-src 'unsafe-inline'; "
        "connect-src 'none'; media-src blob:; frame-ancestors 'none'; "
        "object-src 'none'; base-uri 'none'; form-action 'none'"
    )


def handler(allowed, clips, samples, worker=analyze, *, comparison=None):
    busy = BoundedSemaphore()
    meta = encode(dict(clips=clips, canAnalyze=MLX.is_file()))
    audio = {"/pcm/" + key: value for key, value in samples.items()}
    policy = comparison_policy(comparison) if comparison is not None else None

    class Room(BaseHTTPRequestHandler):
        server_version = "Cutline"
        sys_version = ""
        timeout = 25

        def log_message(self, *args):
            pass

        def send(self, code, data=b"", kind="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header(
                "Content-Security-Policy",
                policy or "default-src 'none'; script-src 'self'; connect-src 'self'; "
                "style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src blob:; "
                "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def permitted(self, *, upload=False):
            host, port = self.server.server_address[:2]
            authority = f"{host}:{port}"
            if self.client_address[0] not in allowed or self.headers.get("Host") != authority:
                return False
            origin = self.headers.get("Origin")
            if upload or origin:
                if origin != "http://" + authority:
                    return False
            return self.headers.get("Sec-Fetch-Site", "none") in {"same-origin", "none"} or (
                not upload and urlsplit(self.path).path == "/"
            )

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            if not self.permitted():
                return self.send(403)
            path = urlsplit(self.path).path
            if comparison is not None:
                if path != "/":
                    return self.send(404)
                return self.send(200, comparison, "text/html; charset=utf-8")
            if path in FILES:
                name, mime = FILES[path]
                try:
                    return self.send(200, (STATIC / name).read_bytes(), mime)
                except FileNotFoundError:
                    return self.send(404)
            if path == "/library.json":
                return self.send(200, meta)
            if path in audio:
                return self.send(200, audio[path], "application/octet-stream")
            return self.send(404)

        def do_POST(self):
            if comparison is not None:
                return self.send(405)
            if not self.permitted(upload=True) or self.headers.get("X-Cutline") != "pcm16":
                return self.send(403)
            if self.path != "/analyze":
                return self.send(404)
            if self.headers.get("Content-Type") != "application/octet-stream" or self.headers.get(
                "Transfer-Encoding"
            ):
                return self.send(415)
            size = self.headers.get("Content-Length", "")
            if (
                not size.isdecimal()
                or len(size) > 8
                or not RATE // 2 <= int(size) <= LIMIT
                or int(size) % 2
            ):
                return self.send(413)
            if not busy.acquire(blocking=False):
                return self.send(429)
            try:
                pcm = self.rfile.read(int(size))
                if len(pcm) != int(size):
                    return self.send(400)
                return self.send(200, encode(worker(pcm)))
            except subprocess.TimeoutExpired:
                return self.send(504)
            except (OSError, ValueError, subprocess.SubprocessError):
                print("Audio analysis failed. Check the local MLX environment.", file=sys.stderr)
                return self.send(503)
            finally:
                busy.release()

    return Room


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Serve a loopback-only test instance")
    parser.add_argument("--port", type=int)
    pages = parser.add_mutually_exclusive_group()
    pages.add_argument(
        "--comparison",
        action="store_true",
        help="Serve only the rendered Earlybird comparison on port 8769",
    )
    pages.add_argument(
        "--recovery",
        action="store_true",
        help="Serve only the second classifier listening comparison on port 8770",
    )
    pages.add_argument(
        "--tuned",
        action="store_true",
        help="Serve only the tuned Nemotron listening comparison on port 8771",
    )
    args = parser.parse_args()
    ip, allowed = ("127.0.0.1", {"127.0.0.1"}) if args.local else addresses()
    if args.tuned:
        name, target, port = "Tuned Nemotron", "nemotron-finetune/continuous/listen.html", 8771
    elif args.recovery:
        name, target, port = "Recovery", "earlybird-recovery/continuous/listen.html", 8770
    elif args.comparison:
        name, target, port = "Earlybird", "earlybird-pilot/listen/index.html", 8769
    else:
        target, port = None, 8768
    if args.port is not None:
        port = args.port
    if target:
        page = (ROOT / "artifacts/detection" / target).read_bytes()
        app = handler(allowed, [], {}, worker=None, comparison=page)
        description = name + " comparison · playback only"
    else:
        clips, samples = load()
        app = handler(allowed, clips, samples)
        description = f"{len(clips)} clips"
    with ThreadingHTTPServer((ip, port), app) as srv:
        print(f"Cutline   http://{ip}:{srv.server_port}/   ·   {description}", flush=True)
        print("Keep this window open while listening. Press Control-C to stop.", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
